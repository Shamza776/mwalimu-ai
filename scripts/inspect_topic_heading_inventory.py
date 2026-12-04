
import json
import re
from pathlib import Path
from collections import Counter, defaultdict

INPUT_FILE = Path(
    "data/processed/chemistry/chemistry_classified.jsonl"
)

OUTPUT_FILE = Path(
    "data/processed/chemistry/topic_heading_inventory.txt"
)


def is_uppercase_heading(text):
    letters = [char for char in text if char.isalpha()]

    if len(letters) < 3:
        return False

    uppercase_ratio = sum(
        char.isupper() for char in letters
    ) / len(letters)

    return uppercase_ratio >= 0.80


def main():
    candidates = defaultdict(list)
    counts = Counter()

    with INPUT_FILE.open(encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)

            if record.get("block_type") != "paragraph":
                continue

            text = record.get("text", "").strip()

            if not text or len(text) > 120:
                continue

            if not is_uppercase_heading(text):
                continue

            if len(text.split()) < 2:
                continue

            form = record.get("form_level")

            candidates[form].append({
                "block_id": record.get("block_id"),
                "text": text,
                "style": record.get("style"),
                "entirely_bold": record.get(
                    "formatting", {}
                ).get("entirely_bold", False)
            })

            counts[form] += 1

    OUTPUT_FILE.parent.mkdir(
        parents=True, exist_ok=True
    )

    with OUTPUT_FILE.open(
        "w", encoding="utf-8"
    ) as output:

        for form in sorted(
            candidates,
            key=lambda value: value or 0
        ):
            output.write(
                f"\n{'=' * 90}\n"
                f"FORM {form}\n"
                f"{'=' * 90}\n"
            )

            for item in candidates[form]:
                output.write(
                    f"\n{item['block_id']} | "
                    f"Bold: {item['entirely_bold']} | "
                    f"Style: {item['style']}\n"
                    f"{item['text']}\n"
                )

    print("\n========== TOPIC HEADING INVENTORY ==========")

    for form in sorted(
        counts,
        key=lambda value: value or 0
    ):
        print(
            f"Form {form}: {counts[form]} candidates"
        )

    print(f"\nTotal candidates: {sum(counts.values())}")
    print(f"Report saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
