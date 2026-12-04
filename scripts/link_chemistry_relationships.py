"""Link Chemistry questions, answers, references and experiment parts.

Reads chemistry_content_typed_merged.jsonl and writes
    chemistry_relationships.jsonl  one edge per line:
        source_block_id, target_block_id, relation, confidence, cue
    relationships_report.txt       counts, coverage and sample edges

Relations
  question_has_subquestion
      A numbered question ("1.", "2)") -> its lettered parts ("(a)"),
      and a lettered part -> its roman parts ("(i)"), inside the same
      section and question number, never across a heading (open questions
      are closed at every parent change). Parts must look like questions
      (question verb, "?", mark allocation or revision_question label).
  question_has_answer
      Never from adjacency alone. Two sources:
      (1) MARKS SCHEME: answer lines under a numbered part of the marking
          scheme belong to that part (same section and number path). The
          same answers are also linked to the matching question outside
          the marking scheme when the number path AND the question text
          match (same form).
      (2) Explicit "Answer" / "Ans" / "Solution:" marker blocks: the
          marker and the lines after it (until the next numbered part)
          answer the question part with the same number path just before
          it in the same section.
  question_has_inline_answer  (confidence "low", cue "position")
      The booklet usually writes the answer straight after the question
      with no "Answer" label. For a numbered question part (or a
      revision_question block with a question cue) that has no strict
      answer, the answer-like lines that follow it are linked, one edge per
      line (order = block order), stopping at the next question, numbered
      part, heading, marker line or section change, and after at most
      INLINE_MAX lines. Kept separate from question_has_answer.
  Both answer relations skip stray lines: bare numbers ("1000", "3") and
  mark allocations ("(1mk)").
  question_references_table / question_references_diagram
      A question that says "table/diagram/figure/graph/flow chart/set-up
      below|above" -> the nearest table in that direction within the same
      section (at most REF_WINDOW blocks), or for diagrams the nearest
      block with drawings/pictures or a visual_reference/structural_formula
      label within DIAGRAM_WINDOW blocks (always low confidence).
  experiment_has_procedure / _observation / _explanation
      An experiment marker ("Experiment ...", "You are provided with") ->
      the Procedure / Observation / Explanation marker lines that follow
      it in the same section, until the next experiment marker.
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data" / "processed" / "chemistry"
INPUT_FILE = DATA / "chemistry_content_typed_merged.jsonl"
OUTPUT_FILE = DATA / "chemistry_relationships.jsonl"
REPORT_FILE = DATA / "relationships_report.txt"

REF_WINDOW = 15
# Diagrams were mostly lost in extraction (only ~60 blocks keep drawings or
# pictures), so diagram links are only made to a very near block and are
# always low confidence.
DIAGRAM_WINDOW = 4
INLINE_MAX = 8
STRAY_RE = re.compile(r"^\s*([-+=>\s]*[\d.,/x×√\s]+|\(?\s*\d\s*(mks?|marks?)\s*\)?\.?|"
                      r"\(?\s*(mks?|marks?)\s*\)?)\s*$", re.I)
ANSWER_RELATIONS = {"question_has_answer", "question_has_inline_answer"}
TEXT_MATCH = 0.6

NUM_RE = re.compile(r"^\s*\(?(\d{1,2})\s*[.)]\s*(?!\d)")
ROMAN = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii"]
ROMAN_RE = re.compile(r"^\s*\(?(" + "|".join(sorted(ROMAN, key=len, reverse=True))
                      + r")\s*[.)]", re.I)
LETTER_RE = re.compile(r"^\s*\(?([a-hj-z])\s*[.)]", re.I)
QUESTION_RE = re.compile(
    r"^(state|explain|calculate|name|write|draw|identify|give|describe|suggest|"
    r"what|which|how|why|determine|define|distinguish|complete|plot|sketch|use|"
    r"compare|show|predict|list|find|deduce|classify|select|arrange)\b", re.I)
MARKS_RE = re.compile(r"\(\s*\d\s*(mks?|marks?)\s*\)", re.I)
ANSWER_MARKER_RE = re.compile(r"^\s*(answers?|ans|solutions?)\s*[:.\-]?\s*$|"
                              r"^\s*(ans|answer|solution)\s*[:\-]", re.I)
REF_RE = re.compile(r"\b(table|diagram|figure|graph|flow ?chart|set[- ]?up|apparatus|"
                    r"sketch|curve)s?\b[^.?]{0,40}?\b(below|above)\b|"
                    r"\b(below|above)\b[^.?]{0,10}\b(table|diagram|figure|graph)", re.I)
EXPERIMENT_RE = re.compile(r"^\s*(\(?\w{1,3}[.)]\s*)?(experiment\b|you are provided with)",
                           re.I)
WORD_RE = re.compile(r"[a-z0-9]+")


def load_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def text_of(record):
    if record.get("block_type") == "table":
        return " | ".join(c.get("text", "") for row in record.get("rows") or []
                          for c in row.get("cells", []))
    return record.get("text") or ""


def strip_labels(text):
    for _ in range(3):
        text = re.sub(r"^\s*\(?(\d{1,2}|[a-zA-Z]|[ivxIVX]{1,4})\s*[.)]\s*", "", text, count=1)
    return text.strip()


def words(text):
    return set(WORD_RE.findall(strip_labels(text).lower()))


def overlap(a, b):
    wa, wb = words(a), words(b)
    if len(wa) < 3 or len(wb) < 3:
        return 0.0
    return len(wa & wb) / max(len(wa), len(wb))


def is_stray(text):
    return not text.strip() or bool(STRAY_RE.match(text))


def question_cue(text):
    """Question wording in the text itself (ignores the content label)."""
    body = strip_labels(text)
    return bool(text.rstrip().endswith("?") or QUESTION_RE.match(body) or MARKS_RE.search(text))


def is_question(record, text):
    body = strip_labels(text)
    return bool(record.get("content_type") == "revision_question"
                or text.rstrip().endswith("?") or QUESTION_RE.match(body)
                or MARKS_RE.search(text))


def label_parts(text, prev_letter):
    """Return list of (level, value) labels at the start of the text.

    Handles stacked labels such as "a)(i)" and the i/v/x ambiguity: after
    letter "h", "(i)" is the letter i, otherwise a roman numeral.
    """
    parts = []
    rest = text
    for _ in range(3):
        m = NUM_RE.match(rest)
        if m and not parts:
            parts.append((1, m.group(1)))
            rest = rest[m.end():]
            continue
        m = ROMAN_RE.match(rest)
        if m and not (m.group(1).lower() == "i" and prev_letter == "h"):
            parts.append((3, m.group(1).lower()))
            rest = rest[m.end():]
            continue
        m = LETTER_RE.match(rest) or (re.match(r"^\s*\(?(i)\s*[.)]", rest, re.I)
                                       if prev_letter == "h" else None)
        if m:
            parts.append((2, m.group(1).lower()))
            prev_letter = m.group(1).lower()
            rest = rest[m.end():]
            continue
        break
    return parts


def main():
    records = load_jsonl(INPUT_FILE)
    by_id = {r.get("block_id"): r for r in records if r.get("block_id")}
    content = [r for r in records if r.get("hierarchy_role") == "content"]

    # ---- number paths per section -------------------------------------
    path_of, labelled = {}, {}
    state = {}
    for r in content:
        sec = r.get("section_block_id") or r.get("subtopic_block_id") or r.get("topic_block_id")
        st = state.setdefault(sec, {1: None, 2: None, 3: None})
        parts = label_parts(text_of(r), st[2])
        for level, value in parts:
            st[level] = value
            for lower in range(level + 1, 4):
                st[lower] = None
        path_of[r["block_id"]] = (sec, st[1], st[2], st[3])
        labelled[r["block_id"]] = max((lv for lv, _ in parts), default=0)

    edges = []
    seen = set()

    def add(src, dst, relation, confidence, cue):
        key = (src, dst, relation)
        if relation in ANSWER_RELATIONS and is_stray(text_of(by_id[dst])):
            return
        if src != dst and key not in seen:
            seen.add(key)
            edges.append({"source_block_id": src, "target_block_id": dst,
                          "relation": relation, "confidence": confidence, "cue": cue})

    # ---- question_has_subquestion --------------------------------------
    # Open questions are closed at every heading (parent change), so a
    # sub-question edge never crosses a heading.
    owner = {}   # (sec, num) -> numbered question block; (sec, num, letter) -> part
    prev_parent = None
    for r in content:
        bid, t = r["block_id"], text_of(r)
        if r.get("parent_block_id") != prev_parent:
            owner.clear()
            prev_parent = r.get("parent_block_id")
        sec, num, letter, roman = path_of[bid]
        level = labelled[bid]
        if not level:
            continue
        if level == 1:
            # any numbered block can be a question stem ("2. Chlorine is
            # prepared by ..."); edges are only made to question-like parts
            owner[(sec, num)] = bid
        elif level == 2:
            if is_question(r, t):
                owner[(sec, num, letter)] = bid
                parent = owner.get((sec, num))
                if parent:
                    add(parent, bid, "question_has_subquestion", "high",
                        f"part ({letter}) of question {num}")
        elif level == 3 and is_question(r, t):
            parent = owner.get((sec, num, letter)) or (owner.get((sec, num)) if not letter else None)
            if parent:
                add(parent, bid, "question_has_subquestion", "high",
                    f"part ({roman}) of {num or ''}{'(' + letter + ')' if letter else ''}")

    # ---- question_has_answer --------------------------------------------
    ms_ids = {r["block_id"] for r in records if r.get("hierarchy_role") == "marking_scheme"}
    answers_of = defaultdict(list)   # question block -> answer blocks
    cue_of = {}

    def collect(start_index, stop_on_question=True):
        """Answer lines after position start_index until the next labelled part."""
        out = []
        q = content[start_index]
        sec = path_of[q["block_id"]][0]
        for r in content[start_index + 1:]:
            if path_of[r["block_id"]][0] != sec or r.get("parent_block_id") != q.get("parent_block_id"):
                break
            if r.get("content_type_cue") == "marker line" or r.get("content_type") == "procedure" \
                    or re.match(r"^\s*(sample )?table \d", text_of(r), re.I):
                break
            if labelled[r["block_id"]] or (stop_on_question and is_question(r, text_of(r))
                                           and r.get("content_type") != "calculation"):
                break
            out.append(r["block_id"])
        return out

    index_of = {r["block_id"]: i for i, r in enumerate(content)}
    for i, r in enumerate(content):
        if r.get("section_block_id") in ms_ids and labelled[r["block_id"]] \
                and is_question(r, text_of(r)):
            ans = collect(i)
            if ans:
                answers_of[r["block_id"]] = ans
                cue_of[r["block_id"]] = "marking scheme part " + "/".join(
                    x for x in path_of[r["block_id"]][1:] if x)
        elif ANSWER_MARKER_RE.match(text_of(r)):
            # nearest earlier question part in the same section
            sec = path_of[r["block_id"]][0]
            for j in range(i - 1, max(-1, i - 30), -1):
                q = content[j]
                if path_of[q["block_id"]][0] != sec:
                    break
                if labelled[q["block_id"]] and is_question(q, text_of(q)):
                    if path_of[q["block_id"]][1:] == path_of[r["block_id"]][1:]:
                        answers_of[q["block_id"]].extend([r["block_id"]] + collect(i))
                        cue_of[q["block_id"]] = "explicit answer marker, same number path"
                    break

    for q, ans in answers_of.items():
        for a in ans:
            add(q, a, "question_has_answer", "high", cue_of[q])

    # Marking-scheme parts -> matching question outside the marking scheme.
    ms_parts = [q for q in answers_of if by_id[q].get("section_block_id") in ms_ids]
    # Key on (form, letter, roman); the question number must agree unless
    # one side has none (worked copies in the notes are often unnumbered).
    candidates = defaultdict(list)
    for r in content:
        if r.get("section_block_id") in ms_ids or not labelled[r["block_id"]]:
            continue
        if is_question(r, text_of(r)):
            _, num, letter, roman = path_of[r["block_id"]]
            candidates[(r.get("form_level"), letter, roman)].append((num, r["block_id"]))
    for q in ms_parts:
        _, num, letter, roman = path_of[q]
        pool = [c for n, c in candidates[(by_id[q].get("form_level"), letter, roman)]
                if n == num or n is None or num is None]
        scored = [(overlap(text_of(by_id[q]), text_of(by_id[c])), c) for c in pool]
        scored = [s for s in scored if s[0] >= TEXT_MATCH]
        if not scored:
            continue
        best_score = max(s for s, _ in scored)
        for score, c in scored:
            if score == best_score:
                for a in answers_of[q]:
                    add(c, a, "question_has_answer",
                        "high" if score >= 0.85 else "low",
                        f"marking scheme {'/'.join(x for x in path_of[q][1:] if x)}, "
                        f"text match {score:.2f}")

    # ---- question_has_inline_answer (low confidence, by position) -------
    strict = {e["source_block_id"] for e in edges if e["relation"] == "question_has_answer"}
    record_pos = {r.get("block_id"): i for i, r in enumerate(records)}
    for r in content:
        bid, t = r["block_id"], text_of(r)
        if bid in strict or by_id.get(r.get("section_block_id"), {}).get("hierarchy_role") \
                == "marking_scheme":
            continue
        if not ((labelled[bid] and is_question(r, t))
                or (r.get("content_type") == "revision_question" and question_cue(t))):
            continue
        taken = 0
        for nxt in records[record_pos[bid] + 1:]:
            nt = text_of(nxt)
            if (nxt.get("hierarchy_role") != "content"
                    or nxt.get("parent_block_id") != r.get("parent_block_id")
                    or labelled[nxt["block_id"]] or question_cue(nt)
                    or nxt.get("content_type_cue") == "marker line"
                    or ANSWER_MARKER_RE.match(nt)):
                break
            if is_stray(nt):
                continue
            add(bid, nxt["block_id"], "question_has_inline_answer", "low", "position")
            taken += 1
            if taken >= INLINE_MAX:
                break

    # ---- question_references_table / _diagram ---------------------------
    def is_diagram(r):
        v = r.get("visual_elements") or {}
        return bool(v.get("drawings") or v.get("pictures")
                    or r.get("content_type") in ("visual_reference", "structural_formula"))

    in_section = defaultdict(list)
    for r in records:
        if r.get("hierarchy_role") == "content":
            sec = r.get("section_block_id") or r.get("subtopic_block_id") or r.get("topic_block_id")
            in_section[sec].append(r)
    pos_in_section = {r["block_id"]: (sec, k) for sec, rs in in_section.items()
                      for k, r in enumerate(rs)}

    embedded = 0
    for r in content:
        t = text_of(r)
        m = REF_RE.search(t)
        if not m or r.get("block_type") == "table":
            continue
        if not (is_question(r, t) or "answer" in t.lower()
                or r.get("content_type") in ("visual_reference",)):
            continue
        noun = (m.group(1) or m.group(4) or "").lower()
        v = r.get("visual_elements") or {}
        if noun != "table" and (v.get("drawings") or v.get("pictures")):
            embedded += 1      # the diagram is inside the question block itself
            continue
        direction = (m.group(2) or m.group(3)).lower()
        want_table = noun == "table"
        sec, k = pos_in_section[r["block_id"]]
        rs = in_section[sec]
        window = REF_WINDOW if want_table else DIAGRAM_WINDOW
        rng = (range(k + 1, min(len(rs), k + 1 + window)) if direction == "below"
               else range(k - 1, max(-1, k - 1 - window), -1))
        for j in rng:
            target = rs[j]
            if want_table and target.get("block_type") == "table":
                add(r["block_id"], target["block_id"], "question_references_table", "high",
                    f"'table {direction}', {abs(j - k)} blocks away")
                break
            if not want_table and is_diagram(target) and not (
                    labelled[target["block_id"]] and is_question(target, text_of(target))) \
                    and not REF_RE.search(text_of(target)):
                add(r["block_id"], target["block_id"], "question_references_diagram", "low",
                    f"'{noun} {direction}', {abs(j - k)} blocks away")
                break

    # ---- experiment_has_* ------------------------------------------------
    MARKER_REL = {"procedure": "experiment_has_procedure",
                  "observation": "experiment_has_observation",
                  "explanation": "experiment_has_explanation"}
    for sec, rs in in_section.items():
        current = None
        for r in rs:
            t = text_of(r).strip()
            if EXPERIMENT_RE.match(t) and len(t) < 160:
                current = r["block_id"]
                continue
            if current and r.get("content_type_cue") == "marker line" \
                    and r.get("content_type") in MARKER_REL:
                add(current, r["block_id"], MARKER_REL[r["content_type"]], "high",
                    f"'{t[:30]}' marker in same section")

    # ---- validation -------------------------------------------------------
    problems = Counter()
    for e in edges:
        s, d = by_id.get(e["source_block_id"]), by_id.get(e["target_block_id"])
        if not s or not d:
            problems["missing id"] += 1
        elif s.get("form_level") != d.get("form_level"):
            problems["cross form"] += 1
        if e["source_block_id"] == e["target_block_id"]:
            problems["self link"] += 1
        if e["relation"] in ANSWER_RELATIONS and d:
            dt = text_of(d)
            if d.get("hierarchy_role") != "content":
                problems["answer target is a heading"] += 1
            elif labelled[d["block_id"]] and is_question(d, dt) or question_cue(dt) \
                    and e["relation"] == "question_has_inline_answer":
                problems["answer target is a question"] += 1
    if problems:
        raise SystemExit(f"Validation failed: {dict(problems)}")

    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        for e in edges:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    # ---- report -------------------------------------------------------------
    counts = Counter(e["relation"] for e in edges)
    conf = Counter((e["relation"], e["confidence"]) for e in edges)
    rq = [r["block_id"] for r in content if r.get("content_type") == "revision_question"]
    strict_answered = {e["source_block_id"] for e in edges if e["relation"] == "question_has_answer"}
    answered = {e["source_block_id"] for e in edges if e["relation"] in ANSWER_RELATIONS}
    # a revision question counts as answered if it or its parent question has an answer
    parent_q = {e["target_block_id"]: e["source_block_id"] for e in edges
                if e["relation"] == "question_has_subquestion"}
    rq_answered = sum(1 for q in rq if q in answered or parent_q.get(q) in answered)
    asked = [r["block_id"] for r in content
             if labelled[r["block_id"]] and is_question(r, text_of(r))]
    asked_answered = sum(1 for q in asked if q in answered)
    asked_strict = sum(1 for q in asked if q in strict_answered)
    rq_strict = sum(1 for q in rq if q in strict_answered or parent_q.get(q) in strict_answered)

    def short(bid):
        return re.sub(r"\s+", " ", text_of(by_id[bid]))[:70]

    lines = ["CHEMISTRY RELATIONSHIP REPORT", "=" * 70, "",
             f"Edges: {len(edges)}  (validated: ids exist, same form, no self-links)", ""]
    for rel, n in sorted(counts.items()):
        lines.append(f"  {rel:30}{n:6}   high {conf[(rel, 'high')]}, low {conf[(rel, 'low')]}")
    lines += ["",
              f"revision_question blocks with any answer edge (self or parent): "
              f"{rq_answered}/{len(rq)} ({rq_answered / max(1, len(rq)):.1%}); "
              f"strict only {rq_strict}",
              f"diagram references whose drawing sits in the question block itself "
              f"(no edge needed): {embedded}",
              f"labelled question parts with any answer edge: "
              f"{asked_answered}/{len(asked)} ({asked_answered / max(1, len(asked)):.1%}); "
              f"strict only {asked_strict}", ""]
    for rel in sorted(counts):
        lines.append(f"--- {rel} (sample)")
        sample = [e for e in edges if e["relation"] == rel]
        if rel == "question_has_inline_answer":
            import random
            random.seed(42)
            picked = set(random.sample(sorted({e["source_block_id"] for e in sample}), 10))
            sample = [e for e in sample if e["source_block_id"] in picked]
            step = 1
        else:
            step = max(1, len(sample) // 10)
        for e in sample[::step][:10 if rel != "question_has_inline_answer" else 60]:
            lines.append(f"  {e['source_block_id'][6:]} -> {e['target_block_id'][6:]} "
                         f"[{e['confidence']}] {e['cue']}")
            lines.append(f"      Q: {short(e['source_block_id'])}")
            lines.append(f"      T: {short(e['target_block_id'])}")
        lines.append("")
    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("RELATIONSHIP LINKING COMPLETE")
    print("=" * 40)
    print("\n".join(lines[3:3 + len(counts) + 5]))
    print(f"\nOutput: {OUTPUT_FILE}\nReport: {REPORT_FILE}")


if __name__ == "__main__":
    main()
