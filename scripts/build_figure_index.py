"""Build the figure search index (separate from the note index).

Indexes every figure that is linked to a note (images.jsonl, ok=True and
chunk_id set). The indexed text is the figure caption (figure_captions.py)
plus the AI description when there is one (describe_figures.py). Figures
marked hidden (visual review: blank, bad crop, duplicate, not a figure) or
likely_blank are indexed by their booklet caption only, with shown=False:
they can lift their note in search but are never shown (the AI description
of a blank crop is made up, so it is left out). The AI
description is used for search only, never shown to the tutor as a fact.

  - Chroma collection chemistry_figures_bge_m3 (BGE-M3, cosine), one row per
    figure: id = image_id, metadata = chunk_id, form_level, topic_id,
    chunk_kind (of the linked note), heading_path, has_ai_description.
  - BM25 index storage/keyword/chemistry_figures_bm25.json (same tokenizer and
    scoring as the note BM25, keyword_index.py).

Notes, chunk ids and the note index are not touched. Re-run after
figure_captions.py whenever captions or descriptions change; rows of figures
that are no longer linked are removed from the figure collection.

Usage:
    python scripts/build_figure_index.py
"""

import json
import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from keyword_index import B, BIGRAMS, K1, terms  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data" / "processed" / "chemistry"
IMAGES_FILE = DATA / "images.jsonl"
CHUNKS_FILE = DATA / "chemistry_chunks.jsonl"
CHROMA_DIR = BASE / "storage" / "chroma"
FIGURE_COLLECTION = "chemistry_figures_bge_m3"
FIGURE_BM25_FILE = BASE / "storage" / "keyword" / "chemistry_figures_bm25.json"
MODEL = "BAAI/bge-m3"


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def shown(r):
    return not (r.get("likely_blank") or r.get("hidden"))


def figure_text(r):
    text = r.get("caption") or ""
    if r.get("ai_description") and shown(r):
        text += " Picture: " + r["ai_description"]
    return text


def main():
    chunks = {c["chunk_id"]: c for c in load_jsonl(CHUNKS_FILE)}
    figs = [r for r in load_jsonl(IMAGES_FILE)
            if r.get("ok") and r.get("chunk_id") in chunks and r.get("caption")]
    if not figs:
        raise SystemExit("No captioned, linked figures: run figure_captions.py first")
    texts = [figure_text(r) for r in figs]
    meta = []
    for r in figs:
        c = chunks[r["chunk_id"]]
        meta.append({"chunk_id": r["chunk_id"], "form_level": int(c.get("form_level") or 0),
                     "topic_id": c.get("topic_id") or "", "chunk_kind": c.get("chunk_kind") or "",
                     "heading_path": c.get("heading_path") or "",
                     "has_ai_description": bool(r.get("ai_description")) and shown(r),
                     "shown": shown(r)})

    # BM25 (the BM25 class in keyword_index.py reads this layout)
    docs = [Counter(terms(t)) for t in texts]
    index = {
        "k1": K1, "b": B, "bigrams": BIGRAMS,
        "chunk_ids": [r["image_id"] for r in figs],  # here: figure ids
        "meta": [{k: m[k] for k in ("form_level", "topic_id", "chunk_kind", "chunk_id", "shown")}
                 for m in meta],
        "doc_len": [sum(d.values()) for d in docs],
        "tf": [dict(d) for d in docs],
        "df": dict(Counter(t for d in docs for t in d)),
    }
    FIGURE_BM25_FILE.parent.mkdir(parents=True, exist_ok=True)
    FIGURE_BM25_FILE.write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")

    # Dense
    import chromadb
    from chromadb.config import Settings
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL, device="cpu")
    emb = model.encode(texts, batch_size=8, normalize_embeddings=True,
                       show_progress_bar=False, convert_to_numpy=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR),
                                       settings=Settings(anonymized_telemetry=False))
    col = client.get_or_create_collection(FIGURE_COLLECTION, metadata={"hnsw:space": "cosine", "embedding_model": MODEL})
    ids = [r["image_id"] for r in figs]
    col.upsert(ids=ids, embeddings=emb.tolist(), documents=texts, metadatas=meta)
    stale = sorted(set(col.get(include=[])["ids"]) - set(ids))
    if stale:
        col.delete(ids=stale)
    n_ai = sum(m["has_ai_description"] for m in meta)
    n_shown = sum(m["shown"] for m in meta)
    print(f"Figure index: {len(figs)} figures ({n_shown} shown, {len(figs) - n_shown} "
          f"caption only/hidden; {n_ai} with AI description) -> "
          f"Chroma {FIGURE_COLLECTION} ({col.count()} rows, {len(stale)} stale removed), "
          f"BM25 {FIGURE_BM25_FILE.name} ({len(index['df'])} terms)")


if __name__ == "__main__":
    main()
