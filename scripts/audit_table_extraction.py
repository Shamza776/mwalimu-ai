"""Audit how Word tables survive extraction and chunking.

Compares every body-level table in the source DOCX with its table block in
chemistry_blocks.jsonl (same order) and with how it is rendered inside
chemistry_chunks.jsonl, and counts problems by type:

  joined_paragraphs     a cell with 2+ paragraphs whose text was glued together
                        with no separator ("0","2","3" -> "023")
  numbers_run_together  ...the subset where 2+ of those paragraphs are numbers
  line_breaks_lost      a cell with <w:br/> line breaks, glued the same way
  super_sub_lost        a cell with superscript/subscript runs (isotope or
                        ion notation such as 35/17 Cl) rendered flat ("3517Cl")
  vmerge_continue       vertically merged cell: the continuation is rendered as
                        an empty cell (value shown only in the first row)
  grid_span             horizontally merged cell: the row has fewer cells than
                        the header, so the columns shift in the rendered row
  ragged_rows           rows whose cell count differs from the first row
  empty_rows            rows where every cell is empty
  nested_tables         cells that contain another table
  not_in_chunks         table blocks that are not part of any chunk

Writes data/processed/chemistry/table_audit_report.txt and prints a summary.
"""

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chunk_chemistry import render  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
DOCX = BASE / "data" / "raw" / "chemistry" / "CHEMISTRY-NOTES-FORM-1-4-BOOKLET-G.docx"
DATA = BASE / "data" / "processed" / "chemistry"
BLOCKS = DATA / "chemistry_blocks.jsonl"
CHUNKS = DATA / "chemistry_chunks.jsonl"
REPORT = DATA / "table_audit_report.txt"
NUM_RE = re.compile(r"^[-+]?\d+(\.\d+)?$")


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def cell_paragraph_texts(tc):
    out = []
    for p in tc.findall(qn("w:p")):
        t = "".join(node.text or "" for node in p.iter(qn("w:t"))).strip()
        if t:
            out.append(t)
    return out


def has_vert_align(tc):
    for va in tc.iter(qn("w:vertAlign")):
        if va.get(qn("w:val")) in ("superscript", "subscript"):
            return True
    return False


def main():
    doc = Document(str(DOCX))
    docx_tables = [child for child in doc.element.body if child.tag == qn("w:tbl")]
    blocks = [r for r in load_jsonl(BLOCKS) if r.get("block_type") == "table"]
    chunks = load_jsonl(CHUNKS)
    in_chunk = {}
    for c in chunks:
        for bid in c["source_block_ids"]:
            in_chunk[bid] = c["chunk_id"]

    counts = Counter()
    tables_with = defaultdict(set)
    examples = defaultdict(list)
    lines = [f"DOCX tables: {len(docx_tables)}   table blocks: {len(blocks)}   "
             f"table blocks in chunks: {sum(b['block_id'] in in_chunk for b in blocks)}"]

    def flag(kind, block_id, detail, n=1):
        counts[kind] += n
        tables_with[kind].add(block_id)
        if len(examples[kind]) < 8:
            examples[kind].append(f"{block_id}: {detail}")

    for tbl, block in zip(docx_tables, blocks):
        bid = block["block_id"]
        rows_xml = tbl.findall(qn("w:tr"))
        if len(rows_xml) != block["row_count"]:
            flag("row_count_mismatch", bid, f"docx {len(rows_xml)} rows, block {block['row_count']}")
        header_len = len(block["rows"][0]["cells"]) if block["rows"] else 0
        for tr, row in zip(rows_xml, block["rows"]):
            cells = row["cells"]
            if cells and all(not c["text"].strip() for c in cells):
                flag("empty_rows", bid, f"row {row['row_index']}")
            if len(cells) != header_len:
                flag("ragged_rows", bid, f"row {row['row_index']}: {len(cells)} cells vs header {header_len}")
            for tc, cell in zip(tr.findall(qn("w:tc")), cells):
                paras = cell_paragraph_texts(tc)
                where = f"row {row['row_index']} col {cell['grid_start']}"
                if len(paras) > 1:
                    flag("joined_paragraphs", bid, f"{where}: {paras[:5]} -> {cell['text'][:40]!r}")
                    if sum(bool(NUM_RE.match(p)) for p in paras) >= 2:
                        flag("numbers_run_together", bid,
                             f"{where}: {paras[:5]} -> {cell['text'][:40]!r}")
                if tc.findall(".//" + qn("w:br")) and cell["text"]:
                    flag("line_breaks_lost", bid, f"{where}: {cell['text'][:50]!r}")
                if has_vert_align(tc):
                    flag("super_sub_lost", bid, f"{where}: {cell['text'][:40]!r}")
                if cell["vertical_merge"] == "continue":
                    flag("vmerge_continue", bid, f"{where} (rendered empty)")
                if cell["grid_span"] > 1:
                    flag("grid_span", bid, f"{where} spans {cell['grid_span']} columns: "
                                           f"{cell['text'][:30]!r}")
                if cell["nested_table_count"]:
                    flag("nested_tables", bid, f"{where}: {cell['nested_table_count']} nested")
        if bid not in in_chunk:
            flag("not_in_chunks", bid, "skipped (duplicate/blank)")

    lines.append("")
    lines.append(f"{'problem':22} {'cells/rows':>10} {'tables':>7}")
    for kind in ("joined_paragraphs", "numbers_run_together", "line_breaks_lost",
                 "super_sub_lost", "vmerge_continue", "grid_span", "ragged_rows",
                 "empty_rows", "nested_tables", "row_count_mismatch", "not_in_chunks"):
        lines.append(f"{kind:22} {counts[kind]:>10} {len(tables_with[kind]):>7}")
    for kind, ex in examples.items():
        lines.append(f"\n[{kind}] examples:")
        lines += [f"  {e}" for e in ex]
    # one rendered example as it appears in a chunk
    sample = next((b for b in blocks if b["block_id"] == "block_002679"), None)
    if sample:
        lines.append("\nRendered in chunk " + in_chunk.get(sample["block_id"], "-") + ":")
        lines += ["  " + x for x in render(sample).splitlines()[:4]]
    text = "\n".join(lines)
    REPORT.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
