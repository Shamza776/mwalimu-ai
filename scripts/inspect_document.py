
from pathlib import Path
from docx import Document
import pymupdf

DATA_DIR = Path("data/raw/chemistry")

DOCX_FILE = DATA_DIR / "CHEMISTRY-NOTES-FORM-1-4-BOOKLET-G.docx"
PDF_FILE = DATA_DIR / "CHEMISTRY-NOTES-FORM-1-4-BOOKLET-G (1).pdf"


def inspect_docx():
    print("\n========== DOCX INSPECTION ==========")

    document = Document(DOCX_FILE)

    paragraphs = document.paragraphs
    tables = document.tables
    inline_shapes = document.inline_shapes

    nonempty_paragraphs = [
        p for p in paragraphs if p.text.strip()
    ]

    total_table_rows = sum(len(table.rows) for table in tables)
    total_table_cells = sum(
        len(row.cells)
        for table in tables
        for row in table.rows
    )

    print(f"Total paragraphs: {len(paragraphs)}")
    print(f"Non-empty paragraphs: {len(nonempty_paragraphs)}")
    print(f"Tables: {len(tables)}")
    print(f"Table rows: {total_table_rows}")
    print(f"Table cells: {total_table_cells}")
    print(f"Inline shapes: {len(inline_shapes)}")

    print("\nFirst 10 non-empty paragraphs:")

    for paragraph in nonempty_paragraphs[:10]:
        print("-", paragraph.text[:200])


def inspect_pdf():
    print("\n========== PDF INSPECTION ==========")

    pdf = pymupdf.open(PDF_FILE)

    total_pages = len(pdf)
    total_images = 0
    total_drawings = 0
    total_text_chars = 0

    for page in pdf:
        total_images += len(page.get_images(full=True))
        total_drawings += len(page.get_drawings())
        total_text_chars += len(page.get_text())

    print(f"Pages: {total_pages}")
    print(f"Embedded image instances: {total_images}")
    print(f"Vector drawing objects: {total_drawings}")
    print(f"Extracted text characters: {total_text_chars}")

    print("\nFirst page text preview:")
    print(pdf[0].get_text()[:1000])

    pdf.close()


if __name__ == "__main__":
    inspect_docx()
    inspect_pdf()
