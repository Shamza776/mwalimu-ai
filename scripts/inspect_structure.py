
from pathlib import Path
from docx import Document

DOCX_FILE = Path(
    "data/raw/chemistry/CHEMISTRY-NOTES-FORM-1-4-BOOKLET-G.docx"
)

document = Document(DOCX_FILE)

print("\n========== DOCUMENT STRUCTURE ==========\n")

# Inspect paragraphs and their styles
print("FIRST 60 NON-EMPTY PARAGRAPHS\n")

count = 0

for paragraph in document.paragraphs:
    if paragraph.text.strip():
        print(
            f"[{paragraph.style.name}] "
            f"{paragraph.text.strip()[:250]}"
        )

        count += 1

        if count == 60:
            break


# Inspect the first 10 tables
print("\n========== TABLE INSPECTION ==========\n")

for table_index, table in enumerate(document.tables[:10]):

    print(f"\nTABLE {table_index + 1}")
    print(f"Rows: {len(table.rows)}")
    print(f"Columns: {len(table.columns)}")

    for row in table.rows[:5]:
        values = [
            cell.text.strip().replace("\n", " | ")
            for cell in row.cells
        ]

        print(values)


# Inspect paragraph style distribution
print("\n========== PARAGRAPH STYLES ==========\n")

style_counts = {}

for paragraph in document.paragraphs:
    if paragraph.text.strip():
        style = paragraph.style.name
        style_counts[style] = style_counts.get(style, 0) + 1

for style, count in sorted(
    style_counts.items(),
    key=lambda item: item[1],
    reverse=True
):
    print(f"{style}: {count}")
