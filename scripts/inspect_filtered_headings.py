
import json
import re
from pathlib import Path
from collections import defaultdict

INPUT_FILE = Path(
    "data/processed/chemistry/chemistry_classified.jsonl"
)

OUTPUT_FILE = Path(
    "data/processed/chemistry/filtered_heading_candidates.txt"
)


def is_likely_heading(text):
    text = text.strip()

    if not text or len(text) > 120:
        return False

    letters = [c for c in text if c.isalpha()]

    if len(letters) < 4:
        return False

    if sum(c.isupper() for c in letters) / len(letters) < 0.80:
        return False

    # Exclude obvious equations and structural formulae.
    if any(symbol in text for symbol in ["=", "→", "->", "←"]):
        return False

    # Identify meaningful alphabetic words, excluding chemical
    # symbols such as H, O, C, Cl, SO4, CH3, etc.
    words = re.findall(r"[A-Za-z]+", text)
    meaningful_words = [
        word for word in words if len(word) >= 3
    ]

    # Ordinary headings generally contain multiple meaningful words.
    if len(meaningful_words) >= 2:
        return True

    # Retain short numbered or lettered headings such as:
    # 3. IRON
    # A: CARBON
    # B. HALOGENS
    if len(meaningful_words) == 1:
        return bool(
            re.match(
                r"^(?:[A-Z]|\d+|[IVX]+)[.) :]",
                text,
                re.IGNORECASE
            )
        )

    return False


def main():
    candidates = defaultdict(list)

    with INPUT_FILE.open(encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)

            if record.get("block_type") != "paragraph":
                continue

            text = record.get("text", "").strip()

            if is_likely_heading(text):
                candidates[record.get("form_level")].append(
                    (
                        record.get("block_id"),
                        text,
                        record.get("formatting", {}).get(
                            "entirely_bold", False
                        )
                    )
                )

    with OUTPUT_FILE.open("w", encoding="utf-8") as output:
        for form in sorted(candidates):
            output.write(f"\n{'=' * 80}\nFORM {form}\n")
            output.write(f"{'=' * 80}\n")

            for block_id, text, bold in candidates[form]:
                output.write(
                    f"\n{block_id} | Bold: {bold}\n{text}\n"
                )

    print("FILTERED HEADING CANDIDATES")

    for form in sorted(candidates):
        print(f"Form {form}: {len(candidates[form])}")

    print(f"Total: {sum(map(len, candidates.values()))}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
