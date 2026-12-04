"""Build the ChromaDB index of Chemistry chunks (BGE-M3 embeddings).

Reads chemistry_chunks.jsonl and the cached BGE-M3 embeddings written by
benchmark_embeddings.py (data/processed/chemistry/embeddings/bge-m3.npy +
bge-m3.json). The cache is only used when its chunk ids match the chunks
file in the same order; otherwise the chunks are re-encoded with BGE-M3
(offline, normalized) and the cache is refreshed.

Index: PersistentClient at storage/chroma/ (gitignored), collection
"chemistry_bge_m3" with cosine distance.

Usage:
    python scripts/build_chroma_index.py            # upsert (idempotent)
    python scripts/build_chroma_index.py --rebuild  # delete + rebuild
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data" / "processed" / "chemistry"
CHUNKS_FILE = DATA / "chemistry_chunks.jsonl"
EMB_NPY = DATA / "embeddings" / "bge-m3.npy"
EMB_META = DATA / "embeddings" / "bge-m3.json"
CHROMA_DIR = BASE / "storage" / "chroma"

COLLECTION = "chemistry_bge_m3"
MODEL = "BAAI/bge-m3"
BATCH = 500


def load_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_embeddings(chunks):
    ids = [c["chunk_id"] for c in chunks]
    if EMB_NPY.exists() and EMB_META.exists():
        meta = json.loads(EMB_META.read_text())
        if meta.get("chunk_ids") == ids:
            emb = np.load(EMB_NPY)
            print(f"Using cached BGE-M3 embeddings {emb.shape}")
            return emb
        print("Cached embeddings do not match the chunks file; re-encoding")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL, device="cpu")
    emb = model.encode([c["embed_text"] for c in chunks], batch_size=16,
                       normalize_embeddings=True, show_progress_bar=True,
                       convert_to_numpy=True).astype(np.float32)
    EMB_NPY.parent.mkdir(parents=True, exist_ok=True)
    np.save(EMB_NPY, emb)
    EMB_META.write_text(json.dumps({"model": MODEL, "chunk_ids": ids}))
    return emb


def metadata(chunk):
    """Chroma metadata values must be str/int/float/bool (no None)."""
    return {
        "subject": "chemistry",
        "source_document_id": chunk.get("source_document_id") or "",
        "form_level": int(chunk.get("form_level") or 0),
        "topic_id": chunk.get("topic_id") or "",
        "subtopic_id": chunk.get("subtopic_id") or "",
        "section_id": chunk.get("section_id") or "",
        "subsection_id": chunk.get("subsection_id") or "",
        "heading_path": chunk.get("heading_path") or "",
        "chunk_kind": chunk.get("chunk_kind") or "",
        "has_low_confidence_answer": bool(chunk.get("has_low_confidence_answer")),
        "token_estimate": int(chunk.get("token_estimate") or 0),
        "source_block_ids": ",".join(chunk.get("source_block_ids") or []),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rebuild", action="store_true",
                        help="delete the collection and build it again")
    args = parser.parse_args()

    import chromadb
    from chromadb.config import Settings

    chunks = load_jsonl(CHUNKS_FILE)
    emb = load_embeddings(chunks)
    if len(emb) != len(chunks):
        raise SystemExit(f"{len(emb)} embeddings for {len(chunks)} chunks")

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False))
    if args.rebuild:
        try:
            client.delete_collection(COLLECTION)
            print(f"Deleted collection {COLLECTION}")
        except Exception:  # collection did not exist
            pass
    collection = client.get_or_create_collection(
        COLLECTION, metadata={"hnsw:space": "cosine", "embedding_model": MODEL})

    for start in range(0, len(chunks), BATCH):
        part = chunks[start:start + BATCH]
        collection.upsert(
            ids=[c["chunk_id"] for c in part],
            documents=[c["text"] for c in part],
            embeddings=emb[start:start + BATCH].tolist(),
            metadatas=[metadata(c) for c in part],
        )
        print(f"  upserted {start + len(part)}/{len(chunks)}")

    print(f"Collection {COLLECTION}: {collection.count()} items at {CHROMA_DIR}")


if __name__ == "__main__":
    main()
