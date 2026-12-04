"""Rule-based content-type classification for Chemistry content blocks.

Reads chemistry_dedup_blocks.jsonl and writes chemistry_content_typed.jsonl.
Every row is kept with its original fields unchanged; these are added:

    content_type             one of LABELS (content blocks), else None
    content_type_source      "rule" (content blocks), else None
    content_type_cue         short reason for the label, else None
    content_type_confidence  "high" | "low" (content blocks), else None
    needs_llm                True when the block should go to the LLM pass

A block needs the LLM pass when it is list_item / other, low confidence,
labelled only by inheritance from a marker, or inside a revision,
practical or marking-scheme section. Duplicates never need it: they take
their canonical block's label at merge time.

How labels are chosen, in order:
1. Tables: observation/inference header, numeric share -> data_table,
   otherwise comparison_table.
2. Marker lines (short lead-ins such as "Procedure", "Observation",
   "Chemical equation") take their own label and start a context state.
3. Block cues: text-art structures, diagram references, equations,
   definitions, questions, imperatives, observation words, calculations.
4. Inheritance from the current marker state (low confidence).
5. Fallbacks: labelled short line -> list_item, prose ->
   explanatory_notes, else other.
The marker state resets on every heading, parent change and blank line,
and expires STATE_SPAN blocks after its marker.
"""

import json
import re
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data" / "processed" / "chemistry"
INPUT_FILE = DATA / "chemistry_dedup_blocks.jsonl"
OUTPUT_FILE = DATA / "chemistry_content_typed.jsonl"

LABELS = [
    "explanatory_notes", "definition", "example", "calculation",
    "experiment", "procedure", "observation", "explanation",
    "comparison_table", "data_table", "chemical_equation",
    "structural_formula", "revision_question", "answer",
    "visual_reference", "list_item", "other",
]

# A marker's context state lasts at most this many following blocks.
STATE_SPAN = 12

NON_TEACHING = {"practical_section", "marking_scheme", "revision_section"}

LABEL_RE = r"^\s*(?:\(?\d{1,3}[.)]|\(?[a-zA-Z][.):]|\(?[ivxIVX]{1,5}[.)]|[-•*])\s*"

# Marker lines, matched against the lower-cased, letters-only text.
# Order matters: the first match wins.
MARKERS = [
    ("revision_question", r"\bquestions?$|^(sample |practice |revision )?questions?\b|^practice$"),
    ("answer", r"^(answers?|marking scheme)\b"),
    ("experiment", r"^(experiment|set ?up of (the )?apparatus|you are provided with|"
                   r"method (i+|\d)|apparatus)\b"),
    ("procedure", r"^procedures?\b"),
    ("observation", r"^(sample )?(observations?|results?)\b|^observe\b"),
    ("explanation", r"^explanations?\b"),
    ("calculation", r"^(sample )?(calculations?|working|substituting|mathematically)\b"),
    ("example", r"^(practice |worked |sample )?(examples?|eg|solution)\b"),
    ("chemical_equation", r"^(balanced )?(stoichiometric |chemical |ionic |overall |redox |"
                          r"half |word |chemicalionic )*(ionic |redox )?equations?\b"),
    ("structural_formula", r"^structural formulae?\b"),
    ("visual_reference", r"^(diagram|energy cycle diagram|sketch|graph)\b"),
    ("explanatory_notes", r"^(note|caution|nb)\b"),
]
# Markers that start a context state for the following blocks.
STATEFUL = {"revision_question", "answer", "experiment", "procedure",
            "observation", "explanation", "calculation", "example"}

CHEM = r"(?:\b[A-Z][a-z]?\d*(?:\((?:s|l|g|aq)\))|\b(?:[A-Z][a-z]?\d*){2,}\b)"
ARROW = r"(->|→|⇌|⟶|<-+>|⇌)"
DEF_STRONG = (r"\b(is|are) (defined as|called|known as|referred to as)\b|\brefers? to\b")
DEF_WEAK = (r"\bis the (process|ability|property|measure|amount|number|mass|energy|"
            r"heat|study)\b|^[A-Z][\w\- ()]{1,40} (is|are) (a|an|the) [^,]{3,60}"
            r"(which|that|whose|where|in which)\b")
QSTART = (r"^(state|explain|calculate|name|write|draw|identify|give|describe|suggest|"
          r"what|which|how|why|determine|define|distinguish|complete|plot|sketch|use|"
          r"compare|show|predict|list)\b")
IMPER = (r"^(put|place|add|heat|measure|pour|take|weigh|record|repeat|dip|transfer|"
         r"fill|stir|burn|lower|pass|using|use|half[- ]fill|warm|boil|shake|filter|"
         r"allow|clamp|connect|insert|collect|cover|scoop|introduce|test|light|"
         r"remove|wash|dissolve|titrate|pipette)\b")
OBS = (r"\b(effervescence|bubbles|precipitate|ppt|turns? (?:\w+ )?(?:blue|red|green|"
       r"white|yellow|black|brown|milky|orange|colourless|purple)|decolouri[sz]|"
       r"colourless|white fumes|pop sound|burns with|glows|relights|dissolves)\b")
CALC = r"(=|moles?\b|\bmol\b|cm3|dm-?3|\bkj\b|\bx\s?10)"


def load_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def raw_text(record):
    if record.get("block_type") == "table":
        return " | ".join(
            cell.get("text", "")
            for row in record.get("rows") or []
            for cell in row.get("cells", [])
        )
    return record.get("text") or ""


def strip_labels(text):
    for _ in range(2):
        text = re.sub(LABEL_RE, "", text, count=1)
    return text


def marker_key(text):
    return re.sub(r"[^a-z ]", "", strip_labels(text).lower()).strip()


def table_cells(record):
    cells = [c.get("text", "").strip()
             for row in record.get("rows") or [] for c in row.get("cells", [])]
    return [c for c in cells if c]


def is_text_art(text):
    """Structural formulas typed as letters and bonds, e.g. 'H   C   H'."""
    toks = text.split()
    if len(toks) < 2 or re.search(ARROW, text):
        return False
    ok = all(re.fullmatch(r"[A-Z][a-z]?\d*|[-=|\\/+≡–]+|\(?[A-Z]?[a-z]?\d*\)?", t)
             for t in toks)
    return ok and sum(len(t) <= 2 for t in toks) / len(toks) > 0.7


def classify(record, text, state, section_role):
    """Return (label, cue, confidence, inherited, new_state)."""
    body = strip_labels(text).strip()

    if record.get("block_type") == "table":
        cells = table_cells(record)
        header = " ".join(cells[:4]).lower()
        numeric = (sum(bool(re.fullmatch(r"[-+]?[\d.,\s x×^/*-]+(?:\w{0,4}\d?)?", c))
                       for c in cells) / len(cells)) if cells else 0
        if re.search(r"observation|inference|result", header):
            return "observation", "table header observation/inference", "high", False, state
        if numeric >= 0.35:
            return "data_table", f"table numeric cells {numeric:.0%}", "high", False, state
        return "comparison_table", f"table text cells", "high", False, state

    key = marker_key(text)
    if key and len(key) <= 45 and len(text) <= 60:
        for label, pattern in MARKERS:
            if re.search(pattern, key):
                new_state = label if label in STATEFUL else None
                return label, "marker line", "high", False, new_state

    if is_text_art(text):
        return "structural_formula", "text-art structure", "high", False, state
    if re.search(r"\b(diagram|sketch|figure|graph|set[- ]?up) (below|above|shows|illustrat)",
                 text, re.I):
        return "visual_reference", "refers to a diagram", "high", False, state
    if "∆H" in text and "=" not in text and len(text.split()) <= 8:
        return "visual_reference", "energy cycle fragment", "low", False, state
    if re.search(ARROW, text) and re.search(CHEM, text):
        return "chemical_equation", "arrow and formula", "high", False, state
    if re.search(ARROW, text) and "+" in text and len(text) < 200:
        return "chemical_equation", "word/structural equation", "high", False, state
    if re.search(DEF_STRONG, body):
        return "definition", "definition phrase", "high", False, state
    if re.search(DEF_WEAK, body):
        return "definition", "'X is a ... which' pattern", "low", False, state

    numbered = re.match(r"^\s*\(?\d{1,2}[.)]", text)
    if text.endswith("?"):
        return "revision_question", "ends with ?", "high", False, state
    if re.search(QSTART, body, re.I) and (
            section_role == "revision_section" or numbered
            or state in ("revision_question", "answer")):
        return "revision_question", "question verb", "high", False, state

    if re.search(IMPER, body, re.I):
        if state in ("procedure", "experiment"):
            return "procedure", "imperative in experiment", "high", False, state
        if len(body) < 200 and state not in ("explanation", "example", "calculation"):
            return "procedure", "imperative", "low", False, state

    if re.search(CALC, text, re.I) and re.search(r"\d", text) and len(body) < 160:
        return "calculation", "calculation line", "high", False, state

    if state == "observation":
        return "observation", "after Observation marker", "low", True, state
    if (re.search(OBS, text, re.I) and len(text) < 120
            and state in (None, "experiment", "procedure")):
        return "observation", "observation words", "low", False, state
    if state in ("explanation", "example", "experiment", "procedure", "answer",
                 "revision_question", "calculation"):
        return state, f"after {state} marker", "low", True, state

    if section_role == "marking_scheme":
        return "answer", "in marking scheme", "low", False, state
    if section_role == "revision_section":
        return "revision_question", "in revision section", "low", False, state

    if re.match(LABEL_RE, text) and len(body) < 140:
        return "list_item", "labelled short item", "low", False, state
    if len(body) >= 60 and re.search(r"[a-z]{3,} [a-z]{3,} [a-z]{3,}", body):
        conf = "high" if len(body) >= 120 else "low"
        return "explanatory_notes", "prose", conf, False, state
    return "other", "no rule", "low", False, state


def main():
    records = load_jsonl(INPUT_FILE)
    by_id = {r.get("block_id"): r for r in records if r.get("block_id")}

    output = []
    state = None
    state_age = 0
    prev_parent = None
    for record in records:
        out = dict(record)
        out.update(content_type=None, content_type_source=None, content_type_cue=None,
                   content_type_confidence=None, needs_llm=False)

        if record.get("hierarchy_role") != "content":
            state = None
            output.append(out)
            continue
        if record.get("parent_block_id") != prev_parent:
            state = None
        prev_parent = record.get("parent_block_id")

        text = raw_text(record).strip()
        if not text:
            state = None
            out.update(content_type="other", content_type_source="rule",
                       content_type_cue="empty", content_type_confidence="high")
            output.append(out)
            continue

        section = record.get("section_block_id")
        section_role = by_id[section].get("hierarchy_role") if section else None
        if state_age >= STATE_SPAN:
            state = None
        label, cue, conf, inherited, state = classify(record, text, state, section_role)
        state_age = 0 if cue == "marker line" else state_age + 1

        out.update(content_type=label, content_type_source="rule",
                   content_type_cue=cue, content_type_confidence=conf)
        out["needs_llm"] = (not record.get("is_duplicate")) and (
            label in ("list_item", "other") or conf == "low" or inherited
            or section_role in NON_TEACHING)
        output.append(out)

    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        for out in output:
            f.write(json.dumps(out, ensure_ascii=False) + "\n")

    content = [o for o in output if o["content_type"]]
    counts = Counter(o["content_type"] for o in content)
    print("CONTENT TYPE CLASSIFICATION (rules)")
    print("=" * 40)
    print(f"Records: {len(output)}  content blocks: {len(content)}")
    for label in LABELS:
        n = counts.get(label, 0)
        print(f"  {label:20}{n:6}  {n / len(content):6.1%}")
    print(f"High confidence: {sum(o['content_type_confidence'] == 'high' for o in content)}")
    print(f"needs_llm: {sum(o['needs_llm'] for o in content)}")
    print(f"\nOutput: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
