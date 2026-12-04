import json
from pathlib import Path
from collections import Counter

from docx import Document
from docx.text.paragraph import Paragraph
from docx.table import Table
from docx.oxml.ns import qn


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DOCX_FILE = Path(
    "data/raw/chemistry/CHEMISTRY-NOTES-FORM-1-4-BOOKLET-G.docx"
)

OUTPUT_DIR = Path("data/processed/chemistry")

OUTPUT_FILE = OUTPUT_DIR / "chemistry_blocks.jsonl"


# --------------------------------------------------
# DOCUMENT HELPERS
# --------------------------------------------------

def get_run_formatting(run):
    """Extract formatting information from a text run."""

    color = None

    if run.font.color and run.font.color.rgb:
        color = str(run.font.color.rgb)

    return {
        "text": run.text,
        "bold": run.bold,
        "italic": run.italic,
        "underline": run.underline,
        "font_size": (
            run.font.size.pt if run.font.size else None
        ),
        "font_name": run.font.name,
        "color": color,
    }


def get_paragraph_data(paragraph, block_index):
    """Extract paragraph text and formatting."""

    text = paragraph.text.strip()

    runs = [
        get_run_formatting(run)
        for run in paragraph.runs
        if run.text
    ]

    nonempty_runs = [
        run for run in runs if run["text"].strip()
    ]

    entirely_bold = (
        bool(nonempty_runs)
        and all(run["bold"] is True for run in nonempty_runs)
    )

    paragraph_properties = paragraph._p.pPr

    num_pr = (
        paragraph_properties.find(qn("w:numPr"))
        if paragraph_properties is not None
        else None
    )

    numbering = None

    if num_pr is not None:
        num_id = num_pr.find(qn("w:numId"))
        ilvl = num_pr.find(qn("w:ilvl"))

        numbering = {
            "num_id": (
                num_id.get(qn("w:val"))
                if num_id is not None else None
            ),
            "level": (
                ilvl.get(qn("w:val"))
                if ilvl is not None else None
            ),
        }

    return {
        "block_id": f"block_{block_index:06d}",
        "block_index": block_index,
        "block_type": "paragraph",
        "text": text,
        "style": paragraph.style.name,
        "alignment": (
            str(paragraph.alignment)
            if paragraph.alignment is not None
            else None
        ),
        "formatting": {
            "entirely_bold": entirely_bold,
            "runs": runs,
        },
        "numbering": numbering,
        "visual_elements": {
            "drawings": len(
                paragraph._p.xpath(".//w:drawing")
            ),
            "pictures": len(
                paragraph._p.xpath(".//w:pict")
            ),
            "embedded_objects": len(
                paragraph._p.xpath(".//w:object")
            ),
            "math_elements": len(
                paragraph._p.xpath(".//m:oMath")
            ),
        },
    }



def get_table_data(table, block_index):
    """Extract physical Word table cells and their logical grid positions."""

    extracted_rows = []

    table_xml = table._tbl
    table_grid = table_xml.tblGrid

    declared_grid_columns = (
        len(table_grid.findall(qn("w:gridCol")))
        if table_grid is not None else 0
    )

    for row_index, row_xml in enumerate(table_xml.tr_lst):

        tr_pr = row_xml.trPr

        # Word allows rows to omit grid positions at the beginning/end.
        grid_before = 0
        grid_after = 0

        if tr_pr is not None:
            before_element = tr_pr.find(qn("w:gridBefore"))
            after_element = tr_pr.find(qn("w:gridAfter"))

            if before_element is not None:
                grid_before = int(
                    before_element.get(qn("w:val"), "0")
                )

            if after_element is not None:
                grid_after = int(
                    after_element.get(qn("w:val"), "0")
                )

        extracted_cells = []
        grid_position = grid_before

        # Read physical XML cells directly.
        for cell_index, cell_xml in enumerate(row_xml.tc_lst):

            tc_pr = cell_xml.tcPr

            grid_span = 1
            vertical_merge = None

            if tc_pr is not None:

                span_element = tc_pr.find(qn("w:gridSpan"))

                if span_element is not None:
                    grid_span = int(
                        span_element.get(qn("w:val"), "1")
                    )

                vmerge_element = tc_pr.find(qn("w:vMerge"))

                if vmerge_element is not None:
                    vertical_merge = (
                        vmerge_element.get(qn("w:val"))
                        or "continue"
                    )

            # Extract text from actual text nodes.
            text = "".join(
                node.text or ""
                for node in cell_xml.iter(qn("w:t"))
            ).strip()

            paragraphs = []

            for paragraph_xml in cell_xml.findall(qn("w:p")):

                paragraph = Paragraph(
                    paragraph_xml,
                    table._parent
                )

                if paragraph.text.strip():
                    paragraphs.append({
                        "text": paragraph.text.strip(),
                        "style": paragraph.style.name,
                        "runs": [
                            get_run_formatting(run)
                            for run in paragraph.runs
                            if run.text
                        ],
                    })

            extracted_cells.append({
                "cell_index": cell_index,
                "grid_start": grid_position,
                "grid_span": grid_span,
                "vertical_merge": vertical_merge,
                "text": text,
                "paragraphs": paragraphs,
                "nested_table_count": len(
                    cell_xml.findall(".//" + qn("w:tbl"))
                ),
            })

            grid_position += grid_span

        extracted_rows.append({
            "row_index": row_index,
            "grid_before": grid_before,
            "grid_after": grid_after,
            "cells": extracted_cells,
        })

    return {
        "block_id": f"block_{block_index:06d}",
        "block_index": block_index,
        "block_type": "table",
        "rows": extracted_rows,
        "row_count": len(extracted_rows),
        "declared_grid_columns": declared_grid_columns,
        "table_style": (
            table.style.name if table.style else None
        ),
    }



# --------------------------------------------------
# MAIN EXTRACTION
# --------------------------------------------------

def main():

    if not DOCX_FILE.exists():
        raise FileNotFoundError(
            f"Source document not found: {DOCX_FILE}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    document = Document(DOCX_FILE)
    body = document.element.body

    statistics = Counter()

    block_index = 0

    print("\n========== DOCX EXTRACTION ==========\n")

    with OUTPUT_FILE.open("w", encoding="utf-8") as output:

        # Document metadata record
        metadata = {
            "record_type": "document_metadata",
            "source_document_id": "chemistry_form_1_4",
            "source_file": DOCX_FILE.name,
            "source_format": "docx",
        }

        output.write(
            json.dumps(metadata, ensure_ascii=False) + "\n"
        )

        # Traverse Word body in original order.
        for child in body:

            if child.tag == qn("w:p"):

                paragraph = Paragraph(child, document)

                if not paragraph.text.strip():
                    continue

                block_index += 1

                block = get_paragraph_data(
                    paragraph,
                    block_index
                )

                statistics["paragraphs"] += 1

                statistics["drawings"] += (
                    block["visual_elements"]["drawings"]
                )

                statistics["math_elements"] += (
                    block["visual_elements"]["math_elements"]
                )

            elif child.tag == qn("w:tbl"):

                table = Table(child, document)

                block_index += 1

                block = get_table_data(
                    table,
                    block_index
                )

                statistics["tables"] += 1

                statistics["table_rows"] += (
                    block["row_count"]
                )

                statistics["table_cells"] += sum(
                    len(row["cells"])
                    for row in block["rows"]
                )

            else:
                continue

            output.write(
                json.dumps(block, ensure_ascii=False) + "\n"
            )

    # --------------------------------------------------
    # EXTRACTION SUMMARY
    # --------------------------------------------------

    print("Extraction completed successfully.\n")

    print(f"Source: {DOCX_FILE}")
    print(f"Output: {OUTPUT_FILE}")

    print("\n========== STATISTICS ==========")

    for key, value in statistics.items():
        print(f"{key.replace('_', ' ').title()}: {value}")

    print(f"Total content blocks: {block_index}")

    print("\n========== OUTPUT FILE ==========")
    print(f"Size: {OUTPUT_FILE.stat().st_size / 1024:.2f} KB")

    print("\nNext: inspect the extracted JSONL records.")


if __name__ == "__main__":
    main()

