
import json
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn


DOCX = Path(
    "data/raw/chemistry/CHEMISTRY-NOTES-FORM-1-4-BOOKLET-G.docx"
)

JSONL = Path(
    "data/processed/chemistry/chemistry_blocks.jsonl"
)

TARGET_IDS = [
    "block_001482",
    "block_001484",
    "block_002414",
    "block_002587",
    "block_005776",
]


def get_table_metadata():
    metadata = {}

    with JSONL.open(encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)

            if record.get("block_type") == "table":
                metadata[record["block_id"]] = (
                    record["block_index"]
                )

    return metadata


def get_value(element, tag):
    if element is None:
        return None

    child = element.find(qn(tag))

    if child is None:
        return None

    return child.get(qn("w:val"))


def main():
    document = Document(DOCX)
    targets = get_table_metadata()

    target_indexes = {
        targets[target]
        for target in TARGET_IDS
        if target in targets
    }

    block_index = 0

    for child in document.element.body:

        if child.tag == qn("w:p"):
            from docx.text.paragraph import Paragraph

            paragraph = Paragraph(child, document)

            if not paragraph.text.strip():
                continue

            block_index += 1

        elif child.tag == qn("w:tbl"):
            block_index += 1

            if block_index not in target_indexes:
                continue

            target_id = next(
                (
                    name for name, index in targets.items()
                    if index == block_index
                ),
                "unknown"
            )

            print("\n" + "=" * 80)
            print(target_id)
            print("=" * 80)

            tbl_pr = child.tblPr
            tbl_grid = child.tblGrid

            grid_columns = (
                len(tbl_grid.findall(qn("w:gridCol")))
                if tbl_grid is not None else 0
             )

            print("Declared grid columns:", grid_columns)

            for row_index, row in enumerate(child.tr_lst):

                tr_pr = row.trPr

                grid_before = get_value(
                    tr_pr, "w:gridBefore"
                )

                grid_after = get_value(
                    tr_pr, "w:gridAfter"
                )

                physical_cells = row.tc_lst

                print(f"\nRow {row_index}")
                print("Physical cells:", len(physical_cells))
                print("Grid before:", grid_before)
                print("Grid after:", grid_after)

                for cell_index, cell in enumerate(physical_cells):

                    tc_pr = cell.tcPr

                    grid_span = get_value(
                        tc_pr, "w:gridSpan"
                    )

                    vertical_merge = get_value(
                        tc_pr, "w:vMerge"
                    )

                    text = "".join(
                        cell.itertext()
                    ).strip()

                    print({
                        "cell_index": cell_index,
                        "text": text[:120],
                        "grid_span": grid_span,
                        "vertical_merge": vertical_merge,
                    })


if __name__ == "__main__":
    main()
