"""Look up a full Chemistry note (chunk) for the "open the source" view.

Shared by the FastAPI backend (GET /notes/{chunk_id}) and the Streamlit UI,
so a student can click a source and read the original note with its
heading path and previous/next notes.
"""

import json
from functools import lru_cache
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
CHUNKS_FILE = BASE / "data" / "processed" / "chemistry" / "chemistry_chunks.jsonl"


@lru_cache(maxsize=1)
def _chunks():
    with CHUNKS_FILE.open(encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f if line.strip()]
    return chunks, {c["chunk_id"]: i for i, c in enumerate(chunks)}


def reload():
    """Forget the cached chunks (after the chunks file is rebuilt)."""
    _chunks.cache_clear()


def get_note(chunk_id):
    """Full note as a dict, or None if the id is unknown.

    prev/next follow the booklet order and stay inside the same form.
    """
    chunks, index = _chunks()
    i = index.get(chunk_id)
    if i is None:
        return None
    c = chunks[i]

    def neighbour(j):
        if 0 <= j < len(chunks) and chunks[j]["form_level"] == c["form_level"]:
            return chunks[j]["chunk_id"]
        return None

    return {
        "chunk_id": c["chunk_id"],
        "form": c["form_level"],
        "kind": c["chunk_kind"],
        "heading_path": c["heading_path"],
        "breadcrumb": c["heading_path"].split(" > "),
        "topic": c.get("topic_heading"),
        "subtopic": c.get("subtopic_heading"),
        "section": c.get("section_heading"),
        "text": c["text"],
        "has_low_confidence_answer": bool(c.get("has_low_confidence_answer")),
        "image_ids": c.get("image_ids") or [],
        "prev_chunk_id": neighbour(i - 1),
        "next_chunk_id": neighbour(i + 1),
    }
