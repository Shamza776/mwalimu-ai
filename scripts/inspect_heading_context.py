
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

blocks_file = ROOT / "data/processed/chemistry/chemistry_classified.jsonl"
candidates_file = ROOT / "data/processed/chemistry/filtered_heading_candidates.txt"
output_file = ROOT / "data/processed/chemistry/heading_context.txt"

# Load the extracted and classified blocks.
blocks = {}

with blocks_file.open(encoding="utf-8") as f:
    for line in f:
        record = json.loads(line)
        block_id = record.get("block_id")
        if block_id:
            blocks[block_id] = record

# Preserve the original block order.
ordered_ids = list(blocks.keys())
positions = {block_id: i for i, block_id in enumerate(ordered_ids)}

# Get candidate block IDs from the filtered heading report.
candidate_ids = []

with candidates_file.open(encoding="utf-8") as f:
    for line in f:
        match = re.search(r"(block_\d{6})", line)
        if match:
            block_id = match.group(1)
            if block_id in blocks:
                candidate_ids.append(block_id)

def get_text(record):
    if record.get("block_type") == "paragraph":
        return record.get("text", "").replace("\n", " | ")

    if record.get("block_type") == "table":
        rows = []
        for row in record.get("rows", []):
            cells = [
                cell.get("text", "").replace("\n", " / ")
                for cell in row.get("cells", [])
            ]
            rows.append(" || ".join(cells))
        return " | ".join(rows)

    return str(record.get("text", ""))

def shorten(text, limit=220):
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit] + "..."

with output_file.open("w", encoding="utf-8") as out:
    for candidate_id in candidate_ids:
        pos = positions[candidate_id]

        out.write("\n" + "=" * 90 + "\n")
        out.write(f"CANDIDATE: {candidate_id}\n")
        out.write("=" * 90 + "\n")

        start = max(0, pos - 2)
        end = min(len(ordered_ids), pos + 3)

        for i in range(start, end):
            block_id = ordered_ids[i]
            record = blocks[block_id]
            marker = " >>> " if block_id == candidate_id else "     "

            out.write(
                f"{marker}{block_id} "
                f"[{record.get('block_type')}] "
                f"{shorten(get_text(record))}\n"
            )

print(f"Candidates inspected: {len(candidate_ids)}")
print(f"Context report: {output_file}")
