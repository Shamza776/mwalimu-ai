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
IMAGES_FILE = BASE / "data" / "processed" / "chemistry" / "images.jsonl"


@lru_cache(maxsize=1)
def _chunks():
    with CHUNKS_FILE.open(encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f if line.strip()]
    return chunks, {c["chunk_id"]: i for i, c in enumerate(chunks)}


@lru_cache(maxsize=1)
def _figures():
    if not IMAGES_FILE.exists():
        return {}
    with IMAGES_FILE.open(encoding="utf-8") as f:
        return {r["image_id"]: r for r in (json.loads(line) for line in f if line.strip())
                if r.get("ok")}


def _hidden(image_id):
    r = _figures().get(image_id) or {}
    return bool(r.get("likely_blank") or r.get("hidden"))


def reload():
    """Forget the cached chunks and figures (after the files are rebuilt)."""
    _chunks.cache_clear()
    _figures.cache_clear()


def get_figure(image_id):
    """Figure info for display, or None: image_id, chunk_id, heading_path,
    caption (the booklet's own caption line, or None). The AI description is
    left out on purpose: it is for search only. Hidden figures give None."""
    r = _figures().get(image_id)
    if r is None or _hidden(image_id):
        return None
    caption = " ".join((r.get("caption_line") or "").split()) or None
    return {"image_id": image_id, "chunk_id": r.get("chunk_id"),
            "heading_path": r.get("heading_path") or "",
            "caption": caption[:200] if caption else None}


def get_note(chunk_id):
    """Full note as a dict, or None if the id is unknown.

    prev/next follow the booklet order and stay inside the same form.
    image_ids leaves out figures marked likely_blank (empty crops) or hidden
    (visual review: blank, bad crop, duplicate, not a figure).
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
        "image_ids": [i for i in c.get("image_ids") or []
                      if not _hidden(i)],
        "prev_chunk_id": neighbour(i - 1),
        "next_chunk_id": neighbour(i + 1),
    }
