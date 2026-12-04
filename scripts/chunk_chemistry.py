"""Structure-aware chunking of the Chemistry booklet for embedding.

Inputs (data/processed/chemistry/):
    chemistry_content_typed_merged.jsonl  hierarchy + dedup + content_type
    chemistry_relationships.jsonl         question / experiment / table links
Outputs:
    chemistry_chunks.jsonl
    chunk_report.txt

Token estimate
    No tokenizer is installed, so tokens are estimated as
    ceil(len(text) / 3.5). That is close to (slightly above) what
    XLM-R based tokenizers (multilingual-E5, BGE-M3) produce for English
    and formula-heavy text; it is a planning estimate, not an exact count.
    The budget is applied to embed_text (heading path + text), so chunks
    fit multilingual-E5's 512-token window:
        TARGET_MIN 150, TARGET_MAX 380, HARD_MAX 480.

Rules
- Never cut inside a block. A single block above HARD_MAX (big table)
  becomes its own chunk with oversize=True.
- Hard boundaries: any heading (form, topic, subtopic, section,
  subsection, revision / practical / marking-scheme section). Chunks
  never cross them.
- Atomic units (kept together; split only when above HARD_MAX):
    question + sub-questions + answers (strict and inline links),
    experiment marker + following procedure/observation/explanation
    (up to the next experiment marker),
    table + its introducing sentence + the question that references it,
    chemical equation + the sentence before it,
    a run of worked example / calculation lines (+ the line before it).
  A unit is the contiguous block span covering its linked blocks.
  Oversize units are split at question-part / marker / answer-line
  boundaries; for question units the stem is repeated at the top of each
  later part (recorded in repeated_stem_block_id, not in source_block_ids).
- Units are packed greedily up to TARGET_MAX; a chunk still below
  TARGET_MIN may take the next unit if it stays within HARD_MAX; a
  leftover below TINY tokens merges into the previous chunk of the same
  heading when it fits HARD_MAX.
- Blocks with duplicate_in_run=True are skipped (copied passages); isolated
  duplicates are kept. Short lines (< 40 chars, never compared by dedup)
  lying inside a copied run are skipped with it, so no orphan "Observation"
  or equation lines are left behind. A whole heading group is skipped when
  >= 60% of its non-blank content blocks duplicate another form's
  canonical blocks (reworded copies would otherwise leave fragments).
  Blank blocks are skipped. All are listed in the report.
- source_page is null: page mapping is not done yet.
"""

import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data" / "processed" / "chemistry"
INPUT_FILE = DATA / "chemistry_content_typed_merged.jsonl"
RELATIONS_FILE = DATA / "chemistry_relationships.jsonl"
OUTPUT_FILE = DATA / "chemistry_chunks.jsonl"
REPORT_FILE = DATA / "chunk_report.txt"

CHARS_PER_TOKEN = 3.5
TARGET_MIN = 150
TARGET_MAX = 380
HARD_MAX = 480
TINY = 80
RUN_GAP = 6       # as in mark_chemistry_duplicates.py
SHORT_LINE = 40   # dedup's MIN_CHARS: shorter lines were never compared
GROUP_COPY_SHARE = 0.6

QA_RELATIONS = {"question_has_subquestion", "question_has_answer",
                "question_has_inline_answer"}
EXPERIMENT_RELATIONS = {"experiment_has_procedure", "experiment_has_observation",
                        "experiment_has_explanation"}
SECTION_KINDS = {"revision_section": "revision", "practical_section": "practical",
                 "marking_scheme": "marking_scheme"}
LABEL_RE = re.compile(r"^\s*\(?(\d{1,2}|[a-zA-Z]|[ivxIVX]{1,4})\s*[.)]")
TABLE_INTRO_RE = re.compile(r"\btable\b|:\s*$", re.I)
EXPERIMENT_RE = re.compile(r"^\s*(\(?\w{1,3}[.)]\s*)?(experiment\b|you are provided with)",
                           re.I)


def load_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def tokens(text):
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def clean(text):
    return re.sub(r"[ \t ]+", " ", re.sub(r"\s*\n\s*", " ", text or "")).strip()


def cell_text(cell):
    """Cell text with its paragraphs kept apart.

    The extractor's cell "text" glues paragraphs together with no separator
    ("0","2","3" -> "023", "Mass","number" -> "Massnumber"). Join them
    instead: no space after a trailing "/", a space for wrapped words or a
    following "(...)", otherwise "; ".
    """
    paras = [clean(p.get("text", "")) for p in cell.get("paragraphs") or []]
    paras = [p for p in paras if p]
    if not paras:
        return clean(cell.get("text", ""))
    out = paras[0]
    for nxt in paras[1:]:
        if out.endswith(("/", "-")):
            sep = ""
        elif nxt.startswith("(") or (out[-1].isalpha() and nxt[0].islower()):
            sep = " "
        else:
            sep = "; "
        out += sep + nxt
    return out


def render_table(record):
    """Markdown-style rows aligned to the Word grid.

    Horizontally merged cells (gridSpan) are padded with empty cells and
    gridBefore/gridAfter positions are filled, so columns line up with the
    header; a vertically merged continuation cell repeats the value above;
    rows with no text at all are dropped.
    """
    rows, above = [], {}
    for row in record.get("rows") or []:
        cells = [""] * row.get("grid_before", 0)
        for c in row.get("cells", []):
            start = c.get("grid_start", len(cells))
            if c.get("vertical_merge") == "continue":
                text = above.get(start, "")
            else:
                text = cell_text(c)
                above[start] = text
            cells += [text] + [""] * (max(c.get("grid_span", 1), 1) - 1)
        cells += [""] * row.get("grid_after", 0)
        if any(cells):
            rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def render(record):
    if record.get("block_type") == "table":
        return render_table(record)
    return clean(record.get("text"))


def render_legacy(record):
    """The pre-fix table rendering (cell texts glued, no grid alignment).

    Used only for sizing and kind decisions, so that chunk boundaries, ids
    and kinds stay exactly as they were while the chunk text uses render().
    """
    if record.get("block_type") == "table":
        rows = []
        for row in record.get("rows") or []:
            cells = [clean(c.get("text", "")) for c in row.get("cells", [])]
            rows.append("| " + " | ".join(cells) + " |")
        return "\n".join(rows)
    return clean(record.get("text"))


class Chunker:
    def __init__(self):
        self.records = load_jsonl(INPUT_FILE)
        self.by_id = {r.get("block_id"): r for r in self.records if r.get("block_id")}
        self.meta = next(r for r in self.records if r.get("record_type") == "document_metadata")
        self.edges = load_jsonl(RELATIONS_FILE)
        self.text = {}
        self.size_text = {}  # render_legacy(): drives boundaries so chunk ids stay stable
        self.skipped = {"duplicate_in_run": [], "inside_copied_run": [], "blank": [],
                        "mostly_copied_group": []}
        self.skipped_groups = []
        self.inside_run = self.short_lines_inside_runs()

    def short_lines_inside_runs(self):
        """Short non-duplicate lines sitting inside a copied passage.

        Dedup ignores lines under 40 characters ("Observation", short
        equations), so when a copied passage is skipped those lines would
        be left behind as orphans. A short line lying between two
        duplicate_in_run blocks (gap <= RUN_GAP, same parent) is treated as
        part of the copy and skipped too.
        """
        inside = set()
        last = None
        for i, r in enumerate(self.records):
            if not r.get("duplicate_in_run"):
                continue
            if last is not None and i - last <= RUN_GAP + 1 and \
                    self.records[last].get("parent_block_id") == r.get("parent_block_id"):
                for k in range(last + 1, i):
                    m = self.records[k]
                    if m.get("hierarchy_role") == "content" and not m.get("is_duplicate") \
                            and len(clean(render_legacy(m))) < SHORT_LINE:
                        inside.add(m["block_id"])
            last = i
        return inside

    # ---------------------------------------------------------------- groups
    def heading_groups(self):
        """Lists of kept content blocks between two headings (hard boundaries)."""
        raw, current, key = [], [], None
        for r in self.records:
            if r.get("hierarchy_role") != "content":
                if current:
                    raw.append(current)
                current, key = [], None
                continue
            k = (r.get("form_level"), r.get("topic_block_id"), r.get("subtopic_block_id"),
                 r.get("section_block_id"), r.get("subsection_block_id"),
                 r.get("parent_block_id"))
            if key is not None and k != key and current:
                raw.append(current)
                current = []
            key = k
            current.append(r)
        if current:
            raw.append(current)

        groups = []
        for blocks in raw:
            if self.mostly_other_form_copy(blocks):
                continue
            kept = []
            for r in blocks:
                if r.get("duplicate_in_run"):
                    self.skipped["duplicate_in_run"].append(r["block_id"])
                    continue
                if r["block_id"] in self.inside_run:
                    self.skipped["inside_copied_run"].append(r["block_id"])
                    continue
                text = render(r)
                if not text.strip(" |\n"):
                    self.skipped["blank"].append(r["block_id"])
                    continue
                self.text[r["block_id"]] = text
                self.size_text[r["block_id"]] = render_legacy(r)
                kept.append(r)
            if kept:
                groups.append(kept)
        return groups

    def mostly_other_form_copy(self, blocks):
        """Skip a whole heading group that is mostly a copy from another form.

        When >= GROUP_COPY_SHARE of the group's non-blank content blocks are
        duplicates whose canonical block is in another form, the group is a
        reworded copy (e.g. Form 3 Carbon repeating Form 2); skipping only
        the exact matches would leave fragments, so the whole group goes.
        """
        nonblank = [r for r in blocks if render_legacy(r).strip(" |\n")]
        if not nonblank:
            return False
        copies = [r for r in nonblank if r.get("is_duplicate") and
                  self.by_id[r["duplicate_of_block_id"]].get("form_level") != r.get("form_level")]
        if len(copies) / len(nonblank) < GROUP_COPY_SHARE:
            return False
        parent = blocks[0].get("parent_block_id")
        canon_parents = Counter(self.by_id[r["duplicate_of_block_id"]].get("parent_block_id")
                                for r in copies)
        canon_parent = canon_parents.most_common(1)[0][0]
        self.skipped_groups.append({
            "heading_block_id": parent,
            "heading": clean(self.by_id[parent].get("text")) if parent else None,
            "form_level": blocks[0].get("form_level"),
            "blocks": len(nonblank),
            "other_form_duplicates": len(copies),
            "unique_dropped": [r["block_id"] for r in nonblank if not r.get("is_duplicate")],
            "canonical_heading_block_id": canon_parent,
            "canonical_heading": clean(self.by_id[canon_parent].get("text")) if canon_parent else None,
            "canonical_form": self.by_id[canon_parent].get("form_level") if canon_parent else None,
        })
        for r in blocks:
            self.skipped["mostly_copied_group"].append(r["block_id"])
        return True

    # ----------------------------------------------------------------- units
    def units(self, group):
        """Split a heading group into atomic units: lists of positions."""
        pos = {r["block_id"]: i for i, r in enumerate(group)}
        n = len(group)
        spans = []

        def span(a, b, kind):
            if a is not None and b is not None and a != b:
                spans.append((min(a, b), max(a, b)))

        # question + sub-questions + answers, and table references
        for e in self.edges:
            s, t = pos.get(e["source_block_id"]), pos.get(e["target_block_id"])
            if e["relation"] in QA_RELATIONS or e["relation"] == "question_references_table":
                span(s, t, "qa")

        # experiment marker -> up to the next experiment marker (only when
        # it has linked procedure/observation/explanation markers)
        exp_targets = defaultdict(list)
        for e in self.edges:
            if e["relation"] in EXPERIMENT_RELATIONS and e["source_block_id"] in pos \
                    and e["target_block_id"] in pos:
                exp_targets[pos[e["source_block_id"]]].append(pos[e["target_block_id"]])
        starts = sorted(i for i, r in enumerate(group) if EXPERIMENT_RE.match(self.text[r["block_id"]]))
        for i in sorted(exp_targets):
            later = [s for s in starts if s > i]
            end = (later[0] - 1) if later else n - 1
            span(i, max(end, max(exp_targets[i])), "experiment")

        for i, r in enumerate(group):
            ctype = r.get("content_type")
            # table + introducing sentence
            if r.get("block_type") == "table" and i > 0 and \
                    TABLE_INTRO_RE.search(self.text[group[i - 1]["block_id"]]):
                span(i - 1, i, "table")
            # chemical equation + preceding sentence
            if ctype == "chemical_equation" and i > 0:
                span(i - 1, i, "equation")
            # worked example / calculation runs (+ the line before)
            if ctype in ("calculation", "example") and i > 0:
                span(i - 1, i, "worked")

        # merge overlapping spans into units
        units, merged = [], []
        for (a, b) in sorted(spans):
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        i = 0
        m = 0
        while i < n:
            if m < len(merged) and merged[m][0] == i:
                units.append(list(range(merged[m][0], merged[m][1] + 1)))
                i = merged[m][1] + 1
                m += 1
            else:
                units.append([i])
                i += 1
        return units

    def stem_extra(self, stem):
        return f"(continued) {self.size_text[stem]}\n" if stem else ""

    def unit_tokens(self, group, unit, extra=""):
        return tokens(extra + "\n".join(self.size_text[group[k]["block_id"]] for k in unit))

    def split_unit(self, group, unit, path_tokens):
        """Split an oversize unit at question/marker/answer boundaries."""
        ids = [group[k]["block_id"] for k in unit]
        sources = {e["source_block_id"] for e in self.edges if e["relation"] in QA_RELATIONS}
        stem = next((b for b in ids if b in sources), None)
        is_question = stem is not None
        stem_text = self.stem_extra(stem)

        def cut_ok(k):
            r = group[k]
            t = self.text[r["block_id"]]
            return bool(LABEL_RE.match(t) or r.get("content_type_cue") == "marker line"
                        or r.get("content_type") in ("revision_question", "answer"))

        parts, current = [], []
        for k in unit:
            extra = stem_text if parts and is_question else ""
            budget = HARD_MAX - path_tokens
            if current and self.unit_tokens(group, current + [k], extra) > TARGET_MAX \
                    and (cut_ok(k) or self.unit_tokens(group, current + [k], extra) > budget):
                parts.append(current)
                current = []
            current.append(k)
        if current:
            parts.append(current)
        return [(p, stem if (i > 0 and is_question) else None) for i, p in enumerate(parts)]

    # ------------------------------------------------------------------ main
    def heading_info(self, r):
        info = {"form_level": r.get("form_level")}
        parts = [f"Form {r.get('form_level')}"] if r.get("form_level") else []
        for level in ("topic", "subtopic", "section", "subsection"):
            bid = r.get(f"{level}_block_id")
            heading = clean(self.by_id[bid].get("text")) if bid else None
            info[f"{level}_id"] = bid
            info[f"{level}_heading"] = heading
            if heading:
                parts.append(heading)
        info["heading_path"] = " > ".join(parts)
        return info

    def make_chunk(self, group, positions, stem=None):
        blocks = [group[k] for k in positions]
        info = self.heading_info(blocks[0])
        lines = [self.text[b["block_id"]] for b in blocks]
        if stem:
            lines.insert(0, f"(continued) {self.text[stem]}")
        text = "\n".join(lines)
        embed = info["heading_path"] + "\n" + text
        size_lines = [self.size_text[b["block_id"]] for b in blocks]
        if stem:
            size_lines.insert(0, f"(continued) {self.size_text[stem]}")
        size_text = "\n".join(size_lines)
        ids = [b["block_id"] for b in blocks]
        id_set = set(ids)
        types = Counter(b.get("content_type") for b in blocks)

        section = blocks[0].get("section_block_id")
        section_role = self.by_id[section].get("hierarchy_role") if section else None
        qa_links = sum(1 for e in self.edges if e["relation"] in QA_RELATIONS
                       and e["source_block_id"] in id_set and e["target_block_id"] in id_set)
        exp_links = sum(1 for e in self.edges if e["relation"] in EXPERIMENT_RELATIONS
                        and e["source_block_id"] in id_set)
        table_tokens = sum(tokens(self.size_text[b["block_id"]]) for b in blocks
                           if b.get("block_type") == "table")
        worked = types["calculation"] + types["example"]
        if section_role in SECTION_KINDS:
            kind = SECTION_KINDS[section_role]
        elif qa_links or stem:
            kind = "question_answer"
        elif exp_links:
            kind = "experiment"
        elif table_tokens >= tokens(size_text) / 2:
            kind = "table"
        elif worked >= len(blocks) / 2:
            kind = "worked_example"
        else:
            kind = "teaching"

        low_answer = any(e["relation"] == "question_has_inline_answer"
                         and e["target_block_id"] in id_set for e in self.edges)
        return {
            "chunk_id": f"chem_f{info['form_level'] or 0}_{ids[0]}",
            "source_document_id": self.meta.get("source_document_id"),
            "source_block_ids": ids,
            "repeated_stem_block_id": stem,
            **info,
            "chunk_kind": kind,
            "content_types": dict(types.most_common()),
            "has_low_confidence_answer": low_answer,
            "token_estimate": tokens(embed),
            "oversize": tokens(embed) > HARD_MAX,
            "text": text,
            "embed_text": embed,
            "source_page": None,
        }

    def run(self):
        chunks = []
        groups = self.heading_groups()
        for group in groups:
            path_tokens = tokens(self.heading_info(group[0])["heading_path"] + "\n")
            pieces = []   # (positions, stem)
            for unit in self.units(group):
                if path_tokens + self.unit_tokens(group, unit) > HARD_MAX and len(unit) > 1:
                    pieces.extend(self.split_unit(group, unit, path_tokens))
                else:
                    pieces.append((unit, None))

            packed = []   # [positions, stem]
            for positions, stem in pieces:
                size = path_tokens + self.unit_tokens(group, positions)
                if packed and stem is None:
                    cur = packed[-1][0]
                    extra = self.stem_extra(packed[-1][1])
                    combined = path_tokens + self.unit_tokens(group, cur + positions, extra)
                    cur_size = path_tokens + self.unit_tokens(group, cur, extra)
                    if combined <= TARGET_MAX or (cur_size < TARGET_MIN and combined <= HARD_MAX):
                        cur.extend(positions)
                        continue
                packed.append([list(positions), stem])

            # merge tiny leftovers into the previous chunk of the same heading
            final = []
            for positions, stem in packed:
                size = path_tokens + self.unit_tokens(group, positions)
                if final and stem is None and size < TINY:
                    prev = final[-1]
                    if path_tokens + self.unit_tokens(group, prev[0] + positions,
                                                      self.stem_extra(prev[1])) <= HARD_MAX:
                        prev[0].extend(positions)
                        continue
                final.append([positions, stem])
            for positions, stem in final:
                chunks.append(self.make_chunk(group, positions, stem))
        return chunks, groups


def validate(chunker, chunks):
    problems = []
    content = [r["block_id"] for r in chunker.records if r.get("hierarchy_role") == "content"]
    skipped = set().union(*chunker.skipped.values())
    seen = Counter(b for c in chunks for b in c["source_block_ids"])
    missing = [b for b in content if b not in skipped and seen[b] == 0]
    twice = [b for b, n in seen.items() if n > 1]
    if missing:
        problems.append(f"{len(missing)} content blocks not in any chunk, e.g. {missing[:5]}")
    if twice:
        problems.append(f"{len(twice)} blocks in more than one chunk, e.g. {twice[:5]}")
    if any(b in skipped for b in seen):
        problems.append("a skipped block appears in a chunk")
    order = {r.get("block_id"): i for i, r in enumerate(chunker.records)}
    ids = Counter(c["chunk_id"] for c in chunks)
    if any(n > 1 for n in ids.values()):
        problems.append("chunk ids are not unique")
    for c in chunks:
        blocks = [chunker.by_id[b] for b in c["source_block_ids"]]
        idx = [order[b] for b in c["source_block_ids"]]
        if idx != sorted(idx):
            problems.append(f"{c['chunk_id']}: ids out of order")
        keys = {(b.get("form_level"), b.get("topic_block_id"), b.get("subtopic_block_id"),
                 b.get("section_block_id"), b.get("subsection_block_id"),
                 b.get("parent_block_id")) for b in blocks}
        if len(keys) > 1:
            problems.append(f"{c['chunk_id']}: crosses a heading boundary")
        # no heading between the first and last block
        for k in range(idx[0], idx[-1] + 1):
            if chunker.records[k].get("hierarchy_role") != "content":
                problems.append(f"{c['chunk_id']}: contains a heading")
                break
        if c["token_estimate"] > HARD_MAX and not (
                len(c["source_block_ids"]) == 1 or c["oversize"]):
            problems.append(f"{c['chunk_id']}: over hard max")
    # Q&A groups: a question and its answers/sub-questions share a chunk,
    # unless the later chunk repeats the stem.
    # Links whose ends sit under different headings cannot be kept
    # together (headings are hard boundaries); they are counted separately.
    chunk_of = {b: c for c in chunks for b in c["source_block_ids"]}
    split_qa = 0
    chunker.cross_heading_links = []
    for e in chunker.edges:
        if e["relation"] not in QA_RELATIONS:
            continue
        a, b = chunk_of.get(e["source_block_id"]), chunk_of.get(e["target_block_id"])
        if not a or not b or a is b:
            continue
        if chunker.by_id[e["source_block_id"]].get("parent_block_id") != \
                chunker.by_id[e["target_block_id"]].get("parent_block_id"):
            chunker.cross_heading_links.append(e)
        elif b.get("repeated_stem_block_id") is None:
            split_qa += 1
    if split_qa:
        problems.append(f"{split_qa} question links split without a repeated stem")
    return problems


def main():
    chunker = Chunker()
    chunks, groups = chunker.run()
    problems = validate(chunker, chunks)

    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    toks = sorted(c["token_estimate"] for c in chunks)
    p90 = toks[int(len(toks) * 0.9)]
    oversize = [c for c in chunks if c["oversize"]]
    tiny = [c for c in chunks if c["token_estimate"] < TINY]
    lines = [
        "CHEMISTRY CHUNK REPORT", "=" * 70, "",
        f"Chunks: {len(chunks)} from {len(groups)} heading groups",
        f"Token estimate (ceil(chars/{CHARS_PER_TOKEN}), on embed_text): "
        f"min {toks[0]}, median {int(statistics.median(toks))}, p90 {p90}, max {toks[-1]}",
        f"In target {TARGET_MIN}-{TARGET_MAX}: "
        f"{sum(TARGET_MIN <= t <= TARGET_MAX for t in toks)}; below {TARGET_MIN}: "
        f"{sum(t < TARGET_MIN for t in toks)}; above {TARGET_MAX}: {sum(t > TARGET_MAX for t in toks)}",
        f"Tiny chunks (< {TINY} tokens): {len(tiny)} ({len(tiny) / len(chunks):.1%})",
        f"Question splits with repeated stem: "
        f"{sum(1 for c in chunks if c['repeated_stem_block_id'])}",
        f"Chunks with low-confidence answers: "
        f"{sum(c['has_low_confidence_answer'] for c in chunks)}",
        f"Skipped blocks: duplicate_in_run {len(chunker.skipped['duplicate_in_run'])}, "
        f"short lines inside copied runs {len(chunker.skipped['inside_copied_run'])}, "
        f"blank {len(chunker.skipped['blank'])}, "
        f"whole mostly-copied groups {len(chunker.skipped_groups)} "
        f"({len(chunker.skipped['mostly_copied_group'])} blocks)",
        "Validation: " + ("OK" if not problems else "; ".join(problems[:10])),
        f"Question links crossing a heading (not kept together, by design): "
        f"{len(chunker.cross_heading_links)} "
        f"{Counter(e['relation'] for e in chunker.cross_heading_links).most_common()}",
        "", "By chunk_kind:",
    ]
    for k, n in Counter(c["chunk_kind"] for c in chunks).most_common():
        lines.append(f"  {k:16}{n:6}")
    lines.append("\nBy form:")
    for k, n in sorted(Counter(c["form_level"] for c in chunks).items(), key=lambda x: str(x[0])):
        lines.append(f"  Form {k}: {n}")
    lines.append(f"\nOversize chunks ({len(oversize)}):")
    for c in oversize:
        lines.append(f"  {c['chunk_id']} {c['token_estimate']} tokens, "
                     f"{len(c['source_block_ids'])} blocks, {c['chunk_kind']}")
    lines.append("\nSkipped duplicate_in_run block ids:")
    skipped = chunker.skipped["duplicate_in_run"]
    for i in range(0, len(skipped), 10):
        lines.append("  " + " ".join(b[6:] for b in skipped[i:i + 10]))
    lines.append(f"\nSkipped mostly-copied heading groups (>= {GROUP_COPY_SHARE:.0%} "
                 f"duplicates of another form):")
    for g in chunker.skipped_groups:
        lines.append(f"  F{g['form_level']} {g['heading_block_id']} \"{(g['heading'] or '')[:50]}\": "
                     f"{g['other_form_duplicates']}/{g['blocks']} copies of F{g['canonical_form']} "
                     f"{g['canonical_heading_block_id']} \"{(g['canonical_heading'] or '')[:40]}\"; "
                     f"non-duplicate blocks dropped {len(g['unique_dropped'])}: "
                     + " ".join(b[6:] for b in g["unique_dropped"]))
    lines.append("Skipped short lines inside copied runs:")
    inside = chunker.skipped["inside_copied_run"]
    for i in range(0, len(inside), 10):
        lines.append("  " + " ".join(b[6:] for b in inside[i:i + 10]))
    if chunker.skipped["blank"]:
        lines.append("Skipped blank block ids: " + " ".join(b[6:] for b in chunker.skipped["blank"]))

    lines.append("\nSAMPLE CHUNKS")
    for kind in ("teaching", "question_answer", "experiment", "table"):
        pool = [c for c in chunks if c["chunk_kind"] == kind
                and TARGET_MIN <= c["token_estimate"] <= TARGET_MAX]
        if not pool:
            continue
        c = pool[len(pool) // 3]
        lines += ["", "-" * 70,
                  f"{kind}: {c['chunk_id']}  ({c['token_estimate']} tokens, "
                  f"{len(c['source_block_ids'])} blocks)",
                  f"heading_path: {c['heading_path']}",
                  f"content_types: {c['content_types']}", "", c["text"]]
    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines[:lines.index("\nOversize chunks (" + str(len(oversize)) + "):") + 1]))
    for c in oversize[:15]:
        print(f"  {c['chunk_id']} {c['token_estimate']} tokens, {len(c['source_block_ids'])} blocks")
    print(f"\nOutput: {OUTPUT_FILE}\nReport: {REPORT_FILE}")


if __name__ == "__main__":
    main()
