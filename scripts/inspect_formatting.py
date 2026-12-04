
from pathlib import Path
from docx import Document
from docx.text.paragraph import Paragraph
from docx.table import Table
from docx.oxml.ns import qn

DOCX_FILE = Path(
    "data/raw/chemistry/CHEMISTRY-NOTES-FORM-1-4-BOOKLET-G.docx"
)

document = Document(DOCX_FILE)
body = document.element.body

paragraph_count = 0
table_count = 0
heading_candidates = []

print("\n========== FULL DOCUMENT SCAN ==========\n")

for index, child in enumerate(body):

    if child.tag == qn("w:p"):

        paragraph = Paragraph(child, document)
        text = paragraph.text.strip()

        if not text:
            continue

        paragraph_count += 1

        nonempty_runs = [
            run for run in paragraph.runs
            if run.text.strip()
        ]

        # Check whether all non-empty runs are explicitly bold
        entirely_bold = (
            bool(nonempty_runs)
            and all(run.bold is True for run in nonempty_runs)
        )

        if entirely_bold:
            heading_candidates.append({
                "block": index,
                "text": text,
                "length": len(text)
            })

    elif child.tag == qn("w:tbl"):

        table = Table(child, document)
        table_count += 1

        if table_count <= 15:
            print(f"\nTABLE {table_count}")
            print(f"Document block: {index}")
            print(f"Rows: {len(table.rows)}")

            for row in table.rows[:3]:
                print([
                    cell.text.strip().replace("\n", " | ")
                    for cell in row.cells
                ])


print("\n========== SCAN SUMMARY ==========")

print(f"Paragraphs: {paragraph_count}")
print(f"Tables: {table_count}")
print(f"Entirely bold paragraphs: {len(heading_candidates)}")

print("\n========== BOLD PARAGRAPH CANDIDATES ==========")

for item in heading_candidates[:150]:
    print(
        f"[Block {item['block']}] "
        f"[{item['length']} chars] "
        f"{item['text'][:180]}"
    )
