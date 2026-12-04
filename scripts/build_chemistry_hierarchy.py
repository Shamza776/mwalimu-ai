
import json
from pathlib import Path
from collections import Counter

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data" / "processed" / "chemistry"

SOURCE_FILE = DATA / "chemistry_classified.jsonl"
CLASSIFICATION_FILE = DATA / "chemistry_heading_classification.jsonl"
OUTPUT_FILE = DATA / "chemistry_hierarchical_blocks.jsonl"
REVIEW_FILE = DATA / "hierarchy_review.txt"


def load_jsonl(path):
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON in {path}, line {line_number}: {exc}"
                    )
    return records



# Explicit corrections based on our manual inspection.
ROLE_OVERRIDES = {
    # Form 1
    "block_000229": "topic",       # CLASSIFICATION OF SUBSTANCES
    "block_000310": "topic",       # METHODS OF SEPARATING MIXTURES
    "block_000556": "topic",       # AIR OXYGEN AND COMBUSTION
    "block_000557": "subtopic",    # A. THE ATMOSPHERE
    "block_000687": "subtopic",    # B. OXYGEN
    "block_001023": "topic",       # WATER AND HYDROGEN
    "block_001024": "subtopic",    # A. WATER
    "block_001123": "section",     # REACTION OF WATER WITH METALS (under A. Water)
    "block_001237": "subtopic",    # HYDROGEN (B. Hydrogen under Water and Hydrogen)
    "block_001438": "topic",       # ACIDS, BASES AND INDICATORS
    "block_001439": "subtopic",    # INTRODUCTION TO ACIDS, BASES AND INDICATORS

    # Form 2
    "block_001627": "topic",       # INTRODUCTION TO ELECTROLYSIS (ELECTROLYTIC CELL)
    "block_001734": "topic",       # CHEMICAL BONDING AND STRUCTURE
    "block_002130": "subtopic",    # B. CHEMICAL STRUCTURE
    "block_002401": "subtopic",    # C. PERIODICITY OF BONDING AND STRUCTURE
    "block_004192": "topic",       # INTRODUCTION TO SALTS

    # Chemical Structure (002130) sections. Source repeats "b)".
    "block_002134": "section",     # (i)Simple molecular structure
    "block_002219": "section",     # (ii) Giant structure
    "block_002225": "section",     # a) giant covalent/atomic structure
    "block_002306": "section",     # b) giant ionic structure
    "block_002329": "section",     # b) giant metallic structure
    "block_001735": "subtopic",
    "block_001744": "section",
    "block_001991": "section",
    "block_002069": "section",

    # These A/B/C headings are sibling topic-level entries.
    "block_002644": "topic",
    "block_002881": "topic",
    "block_003169": "topic",

    # Chemistry of Carbon is a composite topic heading.
    "block_003558": "topic",
    "block_003607": "subtopic",

    # Form 3
    "block_004528": "topic",       # CHEMISTRY OF CARBON
    "block_004529": "subtopic",    # CHEMISTRY OF CARBON / A: CARBON (kept as its own record)
    "block_004578": "subtopic",    # B: COMPOUNDS OF CARBON
    "block_005163": "topic",       # CHEMISTRY OF CHLORINE
    "block_005164": "subtopic",    # A. CHLORINE
    "block_005389": "subtopic",    # B: THE HALOGENS
    "block_005487": "subtopic",    # C. HYDROGEN CHLORIDE
    "block_005638": "subtopic",    # D: CHLORIDE (Cl-) SALTS
    "block_005934": "topic",       # CHEMISTRY OF NITROGEN
    "block_005935": "subtopic",    # A. NITROGEN
    "block_005976": "subtopic",    # B. OXIDES OF NITROGEN
    "block_006136": "subtopic",    # C. AMMONIA (NH3)
    "block_006537": "topic",       # CHEMISTRY OF SULPHUR
    "block_006538": "subtopic",    # A. SULPHUR (S)
    "block_006669": "subtopic",    # B. COMPOUNDS OF SULPHUR
    "block_007570": "topic",       # ORGANIC CHEMISTRY 1 & 2
    "block_007579": "subtopic",    # A. HYDROCARBONS (HCs)
    "block_009979": "topic",       # THE MOLE

    # The Mole: source-lettered subtopics (source repeats "(c)" for
    # Volumetric analysis; label preserved, not renumbered).
    "block_009980": "subtopic",    # (a)Gas laws
    "block_010180": "subtopic",    # (b)Introduction to the mole, molar masses and RAMs
    "block_010307": "subtopic",    # (c)Empirical and molecular formula
    "block_010509": "subtopic",    # (d)Molar gas volume
    "block_010566": "subtopic",    # (e)Gravimetric analysis (not bold in source)
    "block_010605": "subtopic",    # (f)Gay Lussac's law
    "block_010652": "subtopic",    # (g) Ionic equations
    "block_010663": "section",     # (a)Precipitation of an insoluble salt
    "block_010692": "section",     # (b)Neutralization
    "block_010723": "subtopic",    # (h)Molar solutions
    "block_010896": "subtopic",    # (c)Volumetric analysis/Titration
    "block_011029": "section",     # (a)Sample Titration Practice 1 (Simple Titration)
    "block_011052": "section",     # (b)Sample Titration Practice 2 (Redox Titration)
    "block_011108": "section",     # (c)Sample Titration Practice 3 (Back titration)
    "block_011175": "section",     # (d)Sample titration practice 4 (Multiple titration)
    "block_011274": "section",     # Practice example 5.(Determining equation for a reaction)
    "block_011287": "section",     # Theoretical Practice examples

    # Nitrogen: A. Nitrogen sections (source repeats "c)").
    "block_005936": "section",     # a) Occurrence
    "block_005939": "section",     # b) Isolation of nitrogen from the air
    "block_005950": "section",     # c) Nitrogen from fractional distillation of air
    "block_005959": "section",     # c) School laboratory preparation of Nitrogen
    "block_005961": "section",     # d.Properties of Nitrogen gas(Questions)
    # B. Oxides of Nitrogen (source repeats "ii)").
    "block_005981": "section",     # i) Nitrogen (I) oxide(N2O)
    "block_006022": "section",     # ii) Nitrogen (II) oxide (NO)
    "block_006065": "section",     # ii) Nitrogen (IV) oxide (NO2)
    # C. Ammonia (no "c)" heading in source).
    "block_006138": "section",     # a) Occurrence
    "block_006141": "section",     # b)Preparation
    "block_006254": "section",     # d).Manufacture of Ammonia /Haber process
    "block_006276": "section",     # e) Nitric(V)acid (HNO3)

    # Sulphur: A. Sulphur sections.
    "block_006540": "section",     # A. Occurrence.
    "block_006545": "section",     # B. Extraction of Sulphur from Fraschs process
    "block_006556": "section",     # C. Allotropes of Sulphur.
    "block_006567": "section",     # D. Heating Sulphur.
    "block_006578": "section",     # E. Physical and Chemical properties of Sulphur
    "block_006635": "section",     # 6. Revision Practice (kept inside A. Sulphur)
    # B. Compounds of Sulphur.
    "block_006676": "section",     # (i) Sulphur(IV)oxide(SO2)
    "block_006877": "section",     # (ii) Sulphur(VI)oxide(SO3)
    "block_006904": "section",     # (iii) Sulphuric(VI)acid(H2SO4)
    "block_007211": "section",     # (iv) Hydrogen sulphide(H2S)
    "block_007371": "section",     # (v)Sulphate (VI) and Sulphate(IV) salts

    # Organic: hydrocarbon families, alkanol intro, polymer types.
    "block_007585": "section",     # (i) Alkanes
    "block_007842": "section",     # (ii) Alkenes
    "block_008508": "section",     # (iii) Alkynes
    "block_008692": "section",     # (A) INTRODUCTION. (Alkanols)
    "block_009535": "section",     # (a)addition polymerization
    "block_009769": "section",     # (b)Condensation polymerization

    # Alkanols: sections beneath inferred parent block_008691.
    "block_008702": "section",
    "block_008750": "section",
    "block_008776": "section",
    "block_009017": "section",

    # Alkanoic acids: sections beneath inferred parent block_009024.
    "block_009037": "section",
    "block_009073": "section",
    "block_009118": "section",

    # Organic Chemistry sibling subtopics.
    "block_009266": "subtopic",
    "block_009273": "section",
    "block_009325": "section",
    "block_009500": "subtopic",

    # Form 4
    "block_011407": "topic",       # ACIDS, BASES AND SALTS
    "block_011408": "subtopic",    # A. ACIDS AND BASES
    "block_013064": "topic",       # CHEMISTRY OF METALS

    # Form 4: Chemistry of Metals sections.
    "block_013074": "section",
    "block_013277": "section",
    "block_013343": "section",
    "block_013403": "section",
    "block_013523": "section",

    # Electrochemistry sections.
    "block_013737": "section",
    "block_013952": "section",
    "block_014162": "section",

    # Radioactivity subtopics.
    "block_014750": "subtopic",
    "block_014882": "subtopic",
    "block_014907": "subtopic",
    "block_014975": "subtopic",
    "block_014991": "subtopic",
    "block_015008": "subtopic",

    # Kinetics and equilibrium: topic-level entries for now.
    "block_015177": "topic",
    "block_015638": "topic",
}


# These candidates are chemical structures, formulas, or measurements,
# not document headings. Their source records remain in the output.
EXCLUDED_CANDIDATES = {
    "block_004198",
    "block_008238",
    "block_008252",
    "block_008741",
    "block_008748",
    "block_009060",
    "block_009063",
    "block_009067",
    "block_009296",
    "block_009298",
    "block_009300",
    "block_009908",
    "block_011670",
    "block_012022",
    "block_012045",
}


# Genuine headings not detected by the candidate-generation script.
INFERRED_HEADINGS = {
    "block_013732": {
        "role": "topic",
        "text": "ELECTROCHEMISTRY",
        "confidence": 0.95,
        "reason": "Verified parent heading from surrounding content",
    },

    "block_014749": {
        "role": "topic",
        "text": "RADIOACTIVITY",
        "confidence": 0.95,
        "reason": "Verified parent heading from surrounding content",
    },

    "block_008691": {
        "role": "subtopic",
        "text": "B. ALKANOLS",
        "confidence": 0.95,
        "reason": "Inferred parent heading from surrounding Alkanols sections",
    },

    "block_009024": {
        "role": "subtopic",
        "text": "B. ALKANOIC ACIDS",
        "confidence": 0.95,
        "reason": "Inferred parent heading from surrounding Alkanoic Acids sections",
    },

    "block_009025": {
        "role": "section",
        "text": "A. INTRODUCTION",
        "confidence": 0.90,
        "reason": "Introduction section under Alkanoic Acids",
    },
}


# Two source blocks forming one logical heading.
HEADING_CONTINUATIONS = {
    "block_015178": {
        "logical_heading_id": "heading_block_015177",
        "continues_block_id": "block_015177",
        "reason": "Subtitle belonging to the preceding heading",
    }
}



def main():
    if not SOURCE_FILE.exists():
        raise FileNotFoundError(SOURCE_FILE)

    if not CLASSIFICATION_FILE.exists():
        raise FileNotFoundError(CLASSIFICATION_FILE)

    blocks = load_jsonl(SOURCE_FILE)
    classifications = load_jsonl(CLASSIFICATION_FILE)

    block_lookup = {
        record.get("block_id"): record
        for record in blocks
        if record.get("block_id")
    }

    classification_lookup = {
        record["source_block_id"]: record
        for record in classifications
        if record.get("source_block_id")
    }

    # A stack of the current structural context.
    current_form = None
    current_topic = None
    current_subtopic = None
    current_section = None
    current_subsection = None

    counts = Counter()
    review_items = []

    output_records = []

    for original in blocks:
        record = dict(original)
        block_id = record.get("block_id")

        # The document metadata record is not part of the hierarchy.
        if record.get("record_type") == "document_metadata":
            record["hierarchy_role"] = "document_metadata"
            record["unresolved_heading_role"] = None
            for field in ("parent_block_id", "topic_block_id",
                          "subtopic_block_id", "section_block_id",
                          "subsection_block_id",
                          "hierarchy_confidence", "hierarchy_reason",
                          "logical_heading_id"):
                record[field] = None
            counts[record["hierarchy_role"]] += 1
            output_records.append(record)
            continue

        # Preserve the original form assignment.
        form_level = record.get("form_level")

        # Start with the proposed heading classification.
        classification = classification_lookup.get(block_id, {})
        proposed_role = classification.get("proposed_role")

        role = proposed_role
        confidence = classification.get("confidence")
        reason = classification.get("reason", "")

        # Apply explicit exclusions and corrections.
        if block_id in EXCLUDED_CANDIDATES:
            role = None
            confidence = None
            reason = "Excluded false-positive heading candidate"

        elif block_id in ROLE_OVERRIDES:
            role = ROLE_OVERRIDES[block_id]
            confidence = 0.95
            reason = "Manually corrected using inspected document context"

        elif block_id in INFERRED_HEADINGS:
            inferred = INFERRED_HEADINGS[block_id]
            role = inferred["role"]
            confidence = inferred["confidence"]
            reason = inferred["reason"]

        # Handle split heading continuation.
        continuation = HEADING_CONTINUATIONS.get(block_id)

        if continuation:
            role = "heading_continuation"
            confidence = 0.95
            reason = continuation["reason"]

        # Unresolved candidates are not structural headings: they must
        # not open or close any hierarchy level. They stay in the review.
        proposed_unresolved_role = None
        if role and (role.endswith("_candidate")
                     or role == "ambiguous_heading"):
            proposed_unresolved_role = role
            role = None

        # Reset hierarchy when a new form begins.
        if role == "form_heading":
            current_form = block_id
            current_topic = None
            current_subtopic = None
            current_section = None

        parent_block_id = None

        # Any heading at section level or above closes the open subsection.
        if role in {"form_heading", "topic", "subtopic", "section",
                    "revision_section", "practical_section",
                    "marking_scheme"}:
            current_subsection = None

        if role == "topic":
            parent_block_id = current_form
            current_topic = block_id
            current_subtopic = None
            current_section = None

        elif role == "subtopic":
            parent_block_id = current_topic or current_form
            current_subtopic = block_id
            current_section = None

        elif role == "section":
            parent_block_id = (
                current_subtopic
                or current_topic
                or current_form
            )
            current_section = block_id

        elif role == "subsection":
            parent_block_id = (
                current_section
                or current_subtopic
                or current_topic
                or current_form
            )
            current_subsection = block_id

        elif role == "revision_section":
            parent_block_id = current_topic or current_form
            current_subtopic = None
            current_section = block_id

        elif role in {"practical_section", "marking_scheme"}:
            parent_block_id = current_form
            current_topic = None
            current_subtopic = None
            current_section = block_id

        elif role == "heading_continuation":
            parent_block_id = continuation["continues_block_id"]

        # Determine the current topic context for every record.
        if role == "topic":
            topic_id = block_id
            subtopic_id = None
            section_id = None

        elif role == "subtopic":
            topic_id = current_topic
            subtopic_id = block_id
            section_id = None

        elif role == "section":
            topic_id = current_topic
            subtopic_id = current_subtopic
            section_id = block_id

        elif role == "subsection":
            topic_id = current_topic
            subtopic_id = current_subtopic
            section_id = current_section

        elif role in {"revision_section", "practical_section",
                      "marking_scheme"}:
            topic_id = current_topic
            subtopic_id = None
            section_id = block_id

        elif role == "heading_continuation":
            topic_id = current_topic
            subtopic_id = current_subtopic
            section_id = current_section

        else:
            topic_id = current_topic
            subtopic_id = current_subtopic
            section_id = current_section
            # Ordinary content (no structural role) hangs off the
            # innermost open heading. Form headings keep parent None.
            if role is None:
                parent_block_id = (
                    current_subsection
                    or current_section
                    or current_subtopic
                    or current_topic
                    or current_form
                )

        # Structural headings above subsection level reset it above, so
        # this is the heading itself, the open subsection, or None.
        subsection_id = current_subsection

        # Add hierarchy metadata without deleting original fields.
        record["hierarchy_role"] = role or "content"
        record["unresolved_heading_role"] = proposed_unresolved_role
        record["parent_block_id"] = parent_block_id
        record["topic_block_id"] = topic_id
        record["subtopic_block_id"] = subtopic_id
        record["section_block_id"] = section_id
        record["subsection_block_id"] = subsection_id
        record["hierarchy_confidence"] = confidence
        record["hierarchy_reason"] = reason

        if role in {"topic", "subtopic", "section", "subsection",
                    "form_heading", "revision_section",
                    "practical_section", "marking_scheme"}:
            record["logical_heading_id"] = f"heading_{block_id}"

        elif continuation:
            record["logical_heading_id"] = continuation[
                "logical_heading_id"
            ]

        else:
            record["logical_heading_id"] = None

        # Flag uncertain candidate headings for manual review.
        if (
            proposed_role == "ambiguous_heading"
            or (
                proposed_role
                and proposed_role.endswith("_candidate")
                and block_id not in ROLE_OVERRIDES
            )
        ):
            review_items.append({
                "block_id": block_id,
                "form_level": form_level,
                "text": record.get("text", ""),
                "proposed_role": proposed_role,
                "assigned_role": role,
                "confidence": confidence,
                "reason": reason,
            })

        counts[record["hierarchy_role"]] += 1
        output_records.append(record)

    # Write the hierarchy-enriched JSONL.
    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        for record in output_records:
            f.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    # Write a review report.
    with REVIEW_FILE.open("w", encoding="utf-8") as f:
        f.write("CHEMISTRY HIERARCHY REVIEW\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Candidates requiring review: {len(review_items)}\n\n")

        for item in review_items:
            f.write(
                f"{item['block_id']} | Form {item['form_level']} | "
                f"{item['proposed_role']} -> {item['assigned_role']}\n"
            )
            f.write(f"Text: {item['text']}\n")
            f.write(f"Confidence: {item['confidence']}\n")
            f.write(f"Reason: {item['reason']}\n")
            f.write("-" * 70 + "\n")

    print("\nHIERARCHY BUILD COMPLETE")
    print("=" * 40)
    print(f"Source blocks: {len(blocks)}")
    print(f"Output blocks: {len(output_records)}")
    print(f"Review items: {len(review_items)}")

    print("\nHierarchy role counts:")
    for role, count in sorted(counts.items()):
        print(f"{role}: {count}")

    print(f"\nOutput: {OUTPUT_FILE}")
    print(f"Review: {REVIEW_FILE}")


if __name__ == "__main__":
    main()
