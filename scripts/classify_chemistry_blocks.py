
import json
import re
from pathlib import Path
from collections import Counter

INPUT_FILE = Path(
    "data/processed/chemistry/chemistry_blocks.jsonl"
)

OUTPUT_FILE = Path(
    "data/processed/chemistry/chemistry_classified.jsonl"
)

FORM_PATTERN = re.compile(
    r"\bCHEMISTRY\s+FORM\s+"
    r"(ONE|TWO|THREE|FOUR|1|2|3|4)"
    r"\s+NOTES\b",
    re.IGNORECASE,
)

FORM_NUMBERS = {
    "ONE": 1,
    "TWO": 2,
    "THREE": 3,
    "FOUR": 4,
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 4,
}


def detect_form_heading(text):
    match = FORM_PATTERN.search(text.strip())

    if not match:
        return None

    return FORM_NUMBERS[match.group(1).upper()]


def main():
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    active_form = None

    total_records = 0
    form_counts = Counter()
    boundaries = []

    with INPUT_FILE.open(
        "r", encoding="utf-8"
    ) as source, OUTPUT_FILE.open(
        "w", encoding="utf-8"
    ) as destination:

        for line in source:
            record = json.loads(line)
            total_records += 1

            # Work on a separate record; never modify the source file.
            classified = dict(record)

            text = record.get("text", "")

            detected_form = detect_form_heading(text)

            if detected_form is not None:
                active_form = detected_form

                classified["form_level"] = active_form
                classified["structural_role"] = "form_heading"
                classified["form_assignment_method"] = (
                    "explicit_form_heading"
                )

                boundaries.append({
                    "block_id": record.get("block_id"),
                    "form_level": active_form,
                    "heading": text.strip()
                })

            elif record.get("record_type") == "document_metadata":
                classified["form_level"] = None
                classified["structural_role"] = "document_metadata"
                classified["form_assignment_method"] = "not_applicable"

            else:
                classified["form_level"] = active_form

                if active_form is None:
                    classified["structural_role"] = "unassigned"
                    classified["form_assignment_method"] = (
                        "before_first_form_heading"
                    )
                else:
                    classified["structural_role"] = "content"
                    classified["form_assignment_method"] = (
                        "inherited_from_form_boundary"
                    )

            if classified["form_level"] is not None:
                form_counts[classified["form_level"]] += 1

            destination.write(
                json.dumps(classified, ensure_ascii=False) + "\n"
            )

    print("\n========== FORM CLASSIFICATION ==========")
    print(f"Total records processed: {total_records}")
    print(f"Output: {OUTPUT_FILE}")

    print("\nForm boundaries detected:")

    for boundary in boundaries:
        print(
            f"{boundary['block_id']} | "
            f"Form {boundary['form_level']} | "
            f"{boundary['heading']}"
        )

    print("\nRecords assigned to each form:")

    for form in sorted(form_counts):
        print(f"Form {form}: {form_counts[form]} records")

    print(f"\nTotal boundaries: {len(boundaries)}")


if __name__ == "__main__":
    main()
