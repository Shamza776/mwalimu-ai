
import json
from pathlib import Path

SOURCE = Path(
    "data/processed/chemistry/chemistry_blocks.jsonl"
)

TARGET_IDS = {
    "block_009851",
    "block_015773",
    "block_002610",
    "block_002565",
    "block_016102",
}


def load_blocks():
    blocks = []

    with SOURCE.open(encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)

            if record.get("block_type"):
                blocks.append(record)

    return blocks


def main():
    blocks = load_blocks()

    index_by_id = {
        block["block_id"]: index
        for index, block in enumerate(blocks)
    }

    for target_id in TARGET_IDS:
        if target_id not in index_by_id:
            print(f"\nNot found: {target_id}")
            continue

        index = index_by_id[target_id]

        print("\n" + "=" * 90)
        print(f"TARGET: {target_id}")
        print("=" * 90)

        # Show two blocks before and after the table
        start = max(0, index - 2)
        end = min(len(blocks), index + 3)

        for block in blocks[start:end]:
            print("\n" + "-" * 70)
            print(
                block["block_id"],
                "|",
                block["block_type"]
            )

            if block["block_type"] == "paragraph":
                print(block["text"])

            elif block["block_type"] == "table":
                for row_index, row in enumerate(block["rows"]):
                    cells = [
                        cell["text"]
                        for cell in row["cells"]
                    ]

                    print(f"Row {row_index}: {cells}")


if __name__ == "__main__":
    main()
