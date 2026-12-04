"""Re-embed only the chunks whose text changed, in the cache and in Chroma.

Use after re-running chunk_chemistry.py when chunk ids/order are unchanged
but some chunk texts changed (e.g. the table rendering fix). A chunk counts
as changed when its text differs from the document stored in Chroma. The
changed chunks are encoded with BGE-M3 (embed_text, normalized), their rows
in bge-m3.npy are replaced, and their Chroma rows (embedding, document,
metadata) are upserted. Refuses to run if the chunk ids differ from the
cache, which needs a full build_chroma_index.py --rebuild instead.

Usage:
    python scripts/update_changed_embeddings.py [--dry-run]
"""

import argparse
import json
import os

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from build_chroma_index import (CHROMA_DIR, CHUNKS_FILE, COLLECTION, EMB_META,  # noqa: E402
                                EMB_NPY, MODEL, load_jsonl, metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="only list changed chunks")
    args = parser.parse_args()

    import chromadb
    from chromadb.config import Settings

    chunks = load_jsonl(CHUNKS_FILE)
    ids = [c["chunk_id"] for c in chunks]
    meta = json.loads(EMB_META.read_text())
    if meta.get("chunk_ids") != ids:
        raise SystemExit("Chunk ids differ from the embedding cache: run "
                         "build_chroma_index.py --rebuild instead")
    collection = chromadb.PersistentClient(
        path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False)
    ).get_collection(COLLECTION)
    stored = collection.get(ids=ids, include=["documents"])
    docs = dict(zip(stored["ids"], stored["documents"]))
    changed = [i for i, c in enumerate(chunks) if docs.get(c["chunk_id"]) != c["text"]]
    print(f"{len(changed)} of {len(chunks)} chunks changed")
    for i in changed[:10]:
        print("  ", ids[i])
    if args.dry_run or not changed:
        return

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL, device="cpu")
    new = model.encode([chunks[i]["embed_text"] for i in changed], batch_size=8,
                       normalize_embeddings=True, show_progress_bar=True,
                       convert_to_numpy=True).astype(np.float32)
    emb = np.load(EMB_NPY)
    old = emb[changed].copy()
    emb[changed] = new
    np.save(EMB_NPY, emb)
    collection.upsert(
        ids=[ids[i] for i in changed],
        embeddings=new.tolist(),
        documents=[chunks[i]["text"] for i in changed],
        metadatas=[metadata(chunks[i]) for i in changed],
    )
    sims = (old * new).sum(axis=1)
    print(f"Updated {len(changed)} rows in {EMB_NPY.name} and Chroma; cosine(old, new) "
          f"min {sims.min():.3f} median {np.median(sims):.3f}")


if __name__ == "__main__":
    main()
