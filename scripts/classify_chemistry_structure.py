
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data/processed/chemistry/chemistry_classified.jsonl"
CANDIDATES_FILE = ROOT / "data/processed/chemistry/filtered_heading_candidates.txt"
OUTPUT_FILE = ROOT / "data/processed/chemistry/chemistry_heading_classification.jsonl"


def classify_heading(text):
    """Assign a conservative first-pass heading classification."""

    value = " ".join(text.split()).strip()
    upper = value.upper()

    # Clear non-heading patterns that slipped through the filter.
    if re.search(r"\b\d+\s*°?\s*C\b", upper):
        return "possible_false_positive", None, 0.95, True, "Temperature expression"

    if re.fullmatch(
        r"[\w\d\s()+\-/,]+",
        value
    ) and re.search(r"\b(HCL|HNO3|HCOOH|CH3COOH)\b", upper):
        return "possible_false_positive", None, 0.90, True, "Chemical formula list"

    # Clear special sections.
    if re.search(r"\b(COMPREHENSIVE REVISION QUESTIONS|SAMPLE REVISION QUESTIONS)\b", upper):
        return "revision_section", "section", 0.95, False, "Explicit revision heading"

    if "MARKS SCHEME" in upper:
        return "marking_scheme", "section", 0.95, False, "Explicit marking-scheme heading"

    if "PRACTICAL" in upper:
        return "practical_section", "section", 0.90, False, "Practical-work heading"

    # Mixed headings such as "CHEMISTRY OF CARBON / A: CARBON"
    # need context to determine their actual level.
    if "/" in value:
        return "ambiguous_heading", None, 0.40, True, "Combined or compound heading"

    # Lettered sections: A. ATMOSPHERE, B. OXYGEN, etc.
    if re.match(r"^[A-H]\s*[\.:]\s*", upper):
        return "subtopic_candidate", "subtopic", 0.75, True, "Lettered heading; parent needs confirmation"

    # Roman-numbered sections: (i), (ii), (iii), etc.
    if re.match(r"^\(?[IVX]+\)?\s*[\.:]?\s+", upper):
        return "section_candidate", "section", 0.65, True, "Roman-numbered heading"

    # Numbered sections: 1. SODIUM, 2. ALUMINIUM, etc.
    if re.match(r"^\d+\s*[\.:]\s*", upper):
        return "section_candidate", "section", 0.65, True, "Numbered heading"

    # Unnumbered uppercase heading candidates.
    if value == upper and len(re.findall(r"[A-Z]{2,}", upper)) >= 2:
        return "topic_candidate", "topic", 0.70, True, "Unnumbered uppercase heading; hierarchy needs confirmation"

    return "ambiguous_heading", None, 0.30, True, "Could not confidently classify"


# Load original classified blocks.
blocks = {}

with INPUT_FILE.open(encoding="utf-8") as file:
    for line in file:
        record = json.loads(line)
        block_id = record.get("block_id")
        if block_id:
            blocks[block_id] = record


# Extract candidate IDs from the existing filtered report.
candidate_ids = []

with CANDIDATES_FILE.open(encoding="utf-8") as file:
    for line in file:
        match = re.search(r"block_\d{6}", line)
        if match and match.group() in blocks:
            if match.group() not in candidate_ids:
                candidate_ids.append(match.group())


counts = Counter()
review_count = 0

with OUTPUT_FILE.open("w", encoding="utf-8") as output:
    for block_id in candidate_ids:
        source = blocks[block_id]
        text = source.get("text", "").strip()

        if not text:
            continue

        if source.get("structural_role") == "form_heading":
             role = "form_heading"
             level = "form"
             confidence = 1.0
             needs_review = False
             reason = "Already identified by the Form-level classifier"
        else:
                role, level, confidence, needs_review, reason = classify_heading(text)

        result = {
            "source_block_id": block_id,
            "form_level": source.get("form_level"),
            "heading_text": text,
            "proposed_role": role,
            "proposed_level": level,
            "confidence": confidence,
            "needs_review": needs_review,
            "reason": reason,
            "classification_method": "python_rules_v1"
        }

        output.write(json.dumps(result, ensure_ascii=False) + "\n")

        counts[role] += 1
        if needs_review:
            review_count += 1


print(f"Candidates processed: {len(candidate_ids)}")
print(f"Classifications: {dict(counts)}")
print(f"Flagged for review: {review_count}")
print(f"Output: {OUTPUT_FILE}")
