
import json
from pathlib import Path

SOURCE = Path(
    "data/processed/chemistry/chemistry_blocks.jsonl"
)

blocks = []

with SOURCE.open(encoding="utf-8") as file:
    for line in file:
        record = json.loads(line)

        if record.get("block_type"):
            blocks.append(record)


def get_flags(table):
    flags = []

    rows = table["rows"]
    cells = [
        cell
        for row in rows
        for cell in row["cells"]
    ]

    if not cells:
        return ["EMPTY_TABLE"]

    total_cells = len(cells)
    empty_cells = sum(
        not cell["text"].strip()
        for cell in cells
    )

    empty_ratio = empty_cells / total_cells

    max_cell_length = max(
        len(cell["text"])
        for cell in cells
    )

    if empty_ratio >= 0.35:
        flags.append("HIGH_EMPTY_CELL_RATIO")

    if max_cell_length > 250:
        flags.append("VERY_LONG_CELL")

    if any(
        len(row["cells"]) != len(rows[0]["cells"])
        for row in rows
    ):
        flags.append("INCONSISTENT_ROW_WIDTH")

    if any(
        cell["nested_table_count"] > 0
        for cell in cells
    ):
        flags.append("NESTED_TABLE")

    if len(rows) <= 2 and total_cells > 12:
        flags.append("WIDE_DATA_TABLE")

    return flags


print("\n========== TABLE AUDIT ==========\n")

flagged_count = 0

for index, block in enumerate(blocks):
    if block["block_type"] != "table":
        continue

    flags = get_flags(block)

    if not flags:
        continue

    flagged_count += 1

    print("\n" + "-" * 80)
    print(block["block_id"])
    print("Rows:", block["row_count"])
    print("Flags:", ", ".join(flags))

    # Display nearby paragraphs for context
    for nearby in blocks[max(0, index - 2):index + 3]:
        if nearby["block_type"] == "paragraph":
            print(
                nearby["block_id"],
                nearby["text"][:200]
            )

print("\n========== SUMMARY ==========")
print("Tables inspected:", sum(
    b["block_type"] == "table" for b in blocks
))
print("Tables flagged:", flagged_count)
