"""Mark repeated Chemistry content blocks without deleting anything.

The combined Form 1-4 booklet repeats some passages in more than one
place (e.g. Chemistry of Carbon in Form 2 and Form 3). This script keeps
every record unchanged and adds:

    is_duplicate           bool
    duplicate_of_block_id  canonical block id (first occurrence) or None
    duplicate_group_id     "dup_<canonical block id>" for every member
                           of a group (canonical included), else None
    duplicate_match        "exact" | "normalized" | None
    duplicate_scope        "cross_topic" | "same_topic" | None
    duplicate_in_run       True when part of a copied passage (>= 3
                           consecutive duplicates of consecutive
                           canonical blocks); False for isolated repeats
                           such as template sentences in worked examples

Rules:
- Only content blocks are considered; headings are never marked.
- Paragraphs need >= MIN_CHARS characters after normalisation, so short
  lines ("Observation", "Solution", formulas) are never matched.
- Tables are compared by their normalised cell text with the same limit.
- The canonical copy is the first teaching occurrence (not inside a
  practical, marking-scheme or revision section); if every copy is
  non-teaching, the first occurrence in document order.
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data" / "processed" / "chemistry"

INPUT_FILE = DATA / "chemistry_hierarchical_blocks.jsonl"
OUTPUT_FILE = DATA / "chemistry_dedup_blocks.jsonl"
REPORT_FILE = DATA / "duplicate_report.txt"

MIN_CHARS = 40

# A duplicate belongs to a "run" when at least MIN_RUN duplicates follow
# each other (gaps <= RUN_GAP blocks) and copy blocks that also follow
# each other in the canonical copy.
RUN_GAP = 6
MIN_RUN = 3

# Copies inside these sections lose to a teaching copy when choosing
# the canonical block.
NON_TEACHING = {"practical_section", "marking_scheme", "revision_section"}

# Leading list labels such as "1.", "(a)", "b)", "(iv)", "I.", "A:".
LABEL_RE = re.compile(
    r"^\s*(?:\(?\d{1,3}[.)]|\(?[a-zA-Z][.):]|\(?[ivxIVX]{1,5}[.)])\s*"
)
PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
SPACE_RE = re.compile(r"\s+")


def load_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def raw_text(record):
    if record.get("block_type") == "table":
        cells = []
        for row in record.get("rows") or []:
            for cell in row.get("cells", []) if isinstance(row, dict) else row:
                if isinstance(cell, dict):
                    cells.append(cell.get("text", ""))
                else:
                    cells.append(str(cell))
        return " | ".join(cells)
    return record.get("text") or ""


def normalize(text):
    text = text.strip()
    # Strip up to two stacked labels, e.g. "(a)(i)".
    for _ in range(2):
        text = LABEL_RE.sub("", text, count=1)
    text = text.lower()
    text = PUNCT_RE.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip()


def exact_key(record):
    return SPACE_RE.sub(" ", raw_text(record)).strip()


def main():
    records = load_jsonl(INPUT_FILE)
    by_id = {r.get("block_id"): r for r in records if r.get("block_id")}

    # Pass 1: group content blocks by normalised text.
    groups = defaultdict(list)   # normalised text -> block ids in order
    for record in records:
        if record.get("hierarchy_role") == "content":
            norm = normalize(raw_text(record))
            if len(norm) >= MIN_CHARS:
                groups[norm].append(record["block_id"])

    # Pass 2: choose the canonical copy of each group. Teaching content
    # wins over practical / marking-scheme / revision copies; otherwise
    # the first occurrence in the booklet.
    def is_teaching(block_id):
        section = by_id[block_id].get("section_block_id")
        return not (section and by_id[section].get("hierarchy_role") in NON_TEACHING)

    canonical_of = {}            # block id -> canonical block id
    members = defaultdict(list)  # canonical id -> duplicate ids
    for ids in groups.values():
        if len(ids) < 2:
            continue
        teaching = [b for b in ids if is_teaching(b)]
        canonical = teaching[0] if teaching else ids[0]
        for b in ids:
            if b != canonical:
                canonical_of[b] = canonical
                members[canonical].append(b)

    output = []
    for record in records:
        out = dict(record)
        out["is_duplicate"] = False
        out["duplicate_of_block_id"] = None
        out["duplicate_group_id"] = None
        out["duplicate_match"] = None

        canonical = canonical_of.get(record.get("block_id"))
        if canonical:
            same = exact_key(record) == exact_key(by_id[canonical])
            out["is_duplicate"] = True
            out["duplicate_of_block_id"] = canonical
            out["duplicate_group_id"] = f"dup_{canonical}"
            out["duplicate_match"] = "exact" if same else "normalized"
        output.append(out)

    # Give canonical copies their group id too.
    for out in output:
        if out.get("block_id") in members:
            out["duplicate_group_id"] = f"dup_{out['block_id']}"

    # Scope and run information, so later stages can tell a repeated
    # passage (a run of duplicates copying a run of canonical blocks)
    # from a single template sentence reused inside one topic.
    index_of = {o.get("block_id"): i for i, o in enumerate(output)}
    dup_positions = [i for i, o in enumerate(output) if o["is_duplicate"]]
    run_of = {}
    run = []
    for i in dup_positions:
        j = index_of[output[i]["duplicate_of_block_id"]]
        if run and i - run[-1][0] <= RUN_GAP and 0 < j - run[-1][1] <= RUN_GAP * 2:
            run.append((i, j))
        else:
            run = [(i, j)]
        for k, _ in run:
            run_of[k] = run
    for i, o in enumerate(output):
        o["duplicate_scope"] = None
        o["duplicate_in_run"] = None
        if o["is_duplicate"]:
            canon = output[index_of[o["duplicate_of_block_id"]]]
            o["duplicate_scope"] = (
                "same_topic"
                if canon.get("topic_block_id") == o.get("topic_block_id")
                else "cross_topic"
            )
            o["duplicate_in_run"] = len(run_of[i]) >= MIN_RUN

    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        for out in output:
            f.write(json.dumps(out, ensure_ascii=False) + "\n")

    # Summary report.
    dups = [o for o in output if o["is_duplicate"]]

    def topic_name(block_id):
        if not block_id:
            return "(no topic)"
        text = (by_id[block_id].get("text") or "").strip()
        return SPACE_RE.sub(" ", text)[:40]

    form_pairs = Counter(
        (by_id[o["duplicate_of_block_id"]].get("form_level"), o.get("form_level"))
        for o in dups
    )
    topic_pairs = Counter(
        (topic_name(by_id[o["duplicate_of_block_id"]].get("topic_block_id")),
         topic_name(o.get("topic_block_id")))
        for o in dups
    )

    # Contiguous ranges of duplicates (gap <= 6 blocks).
    ranges = []
    for o in dups:
        i = o["block_index"]
        j = by_id[o["duplicate_of_block_id"]]["block_index"]
        if ranges and i - ranges[-1]["end"] <= 6 and abs(j - ranges[-1]["c_end"]) <= 12:
            ranges[-1].update(end=i, c_end=j)
            ranges[-1]["n"] += 1
        else:
            ranges.append(dict(start=i, end=i, c_start=j, c_end=j, n=1,
                               form=o.get("form_level"),
                               c_form=by_id[o["duplicate_of_block_id"]].get("form_level")))

    with REPORT_FILE.open("w", encoding="utf-8") as f:
        f.write("CHEMISTRY DUPLICATE REPORT\n" + "=" * 70 + "\n\n")
        f.write(f"Records: {len(output)}\n")
        f.write(f"Duplicate blocks: {len(dups)} "
                f"(exact {sum(o['duplicate_match'] == 'exact' for o in dups)}, "
                f"normalized {sum(o['duplicate_match'] == 'normalized' for o in dups)})\n")
        f.write(f"Duplicate groups: {len(members)}\n")
        f.write("Scope: " + ", ".join(
            f"{k} {v}" for k, v in Counter(o["duplicate_scope"] for o in dups).items()) + "\n")
        f.write(f"In copied passages (runs): {sum(o['duplicate_in_run'] for o in dups)}; "
                f"isolated repeats: {sum(not o['duplicate_in_run'] for o in dups)}\n\n")
        f.write("By form (canonical form -> duplicate form):\n")
        for (a, b), n in sorted(form_pairs.items(), key=lambda x: -x[1]):
            f.write(f"  Form {a} -> Form {b}: {n}\n")
        f.write("\nBy topic (canonical topic -> duplicate topic):\n")
        for (a, b), n in topic_pairs.most_common():
            f.write(f"  {n:4}  {a}  ->  {b}\n")
        f.write("\nRanges (duplicate block range <- canonical range, count):\n")
        for r in ranges:
            f.write(f"  F{r['form']} block_{r['start']:06d}-block_{r['end']:06d} <- "
                    f"F{r['c_form']} block_{r['c_start']:06d}-block_{r['c_end']:06d} "
                    f"({r['n']})\n")

    print("DUPLICATE MARKING COMPLETE")
    print("=" * 40)
    print(f"Records: {len(output)}")
    print(f"Duplicate blocks: {len(dups)}")
    print(f"Duplicate groups: {len(members)}")
    print(f"\nOutput: {OUTPUT_FILE}")
    print(f"Report: {REPORT_FILE}")


if __name__ == "__main__":
    main()
