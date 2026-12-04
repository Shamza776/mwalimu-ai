
import json
import re
from pathlib import Path

INPUT = Path(
    "data/processed/chemistry/chemistry_blocks.jsonl"
)

OUTPUT = Path(
    "data/processed/chemistry/heading_candidates.txt"
)


def is_heading_candidate(record):
    text = record.get("text", "").strip()

    if not text:
        return False

    formatting = record.get("formatting", {})
    style = record.get("style") or ""

    entirely_bold = formatting.get("entirely_bold", False)

    is_heading_style = "heading" in style.lower()

    is_uppercase = (
        len(text) > 2
        and text == text.upper()
        and re.search(r"[A-Z]", text)
    )

    is_short_bold = (
        entirely_bold
        and len(text) <= 120
    )

    return (
        is_heading_style
        or is_uppercase
        or is_short_bold
    )


records = []

with INPUT.open(encoding="utf-8") as f:
    for line in f:
        record = json.loads(line)

        if record.get("block_type") in {
            "paragraph",
            "table",
        }:
            records.append(record)


candidates = []

for i, record in enumerate(records):

    if record.get("block_type") != "paragraph":
        continue

    if not is_heading_candidate(record):
        continue

    previous = (
        records[i - 1]
        if i > 0 else None
    )

    following = (
        records[i + 1]
        if i + 1 < len(records) else None
    )

    candidates.append({
        "current": record,
        "previous": previous,
        "following": following,
    })


with OUTPUT.open("w", encoding="utf-8") as f:

    for item in candidates:

        current = item["current"]
        previous = item["previous"]
        following = item["following"]

        f.write("\n" + "=" * 80 + "\n")

        if previous:
            f.write(
                f"PREVIOUS: {previous.get('text', '[TABLE]')}\n"
            )

        f.write(
            f"CANDIDATE [{current.get('block_id')}]: "
            f"{current['text']}\n"
        )

        f.write(
            f"STYLE: {current.get('style')}\n"
        )

        f.write(
            f"ENTIRELY BOLD: "
            f"{current.get('formatting', {}).get('entirely_bold')}\n"
        )

        if following:
            f.write(
                f"FOLLOWING: {following.get('text', '[TABLE]')}\n"
            )


print("========== HEADING CANDIDATE INSPECTION ==========")
print("Content blocks inspected:", len(records))
print("Heading candidates:", len(candidates))
print("Report saved to:", OUTPUT)
