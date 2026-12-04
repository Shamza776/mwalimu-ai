"""Search the Chemistry ChromaDB index with BGE-M3.

Usage:
    python scripts/search_chemistry.py "query" [--form 3] [--topic block_007573]
                                       [--kinds teaching,question_answer] [-k 5]

From Python:
    from search_chemistry import search
    hits = search("Rate ya reaction inaongezeka aje?", form=4, k=5)

Each hit: chunk_id, score (cosine similarity = 1 - Chroma cosine distance),
heading_path, kind, form_level, snippet (and full text under "text").
The model and the collection are loaded once per process. Runs offline
(HF_HUB_OFFLINE=1) because BGE-M3 is already in the local cache.
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

BASE = Path(__file__).resolve().parents[1]
CHROMA_DIR = BASE / "storage" / "chroma"
COLLECTION = "chemistry_bge_m3"
MODEL = "BAAI/bge-m3"
SNIPPET = 240

_model = None
_collection = None


def get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL, device="cpu")
    return _model


def get_collection():
    global _collection
    if _collection is None:
        import chromadb
        from chromadb.config import Settings
        client = chromadb.PersistentClient(
            path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False))
        _collection = client.get_collection(COLLECTION)
    return _collection


def build_where(form=None, topic_id=None, kinds=None):
    conditions = []
    if form:
        conditions.append({"form_level": int(form)})
    if topic_id:
        conditions.append({"topic_id": topic_id})
    if kinds:
        kinds = list(kinds)
        conditions.append({"chunk_kind": kinds[0]} if len(kinds) == 1
                          else {"chunk_kind": {"$in": kinds}})
    if not conditions:
        return None
    return conditions[0] if len(conditions) == 1 else {"$and": conditions}


def encode_queries(queries):
    return get_model().encode(list(queries), normalize_embeddings=True,
                              convert_to_numpy=True).tolist()


def search(query, form=None, topic_id=None, kinds=None, k=5, query_embedding=None):
    embedding = query_embedding if query_embedding is not None else encode_queries([query])[0]
    result = get_collection().query(
        query_embeddings=[embedding], n_results=k,
        where=build_where(form, topic_id, kinds),
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for cid, doc, meta, dist in zip(result["ids"][0], result["documents"][0],
                                    result["metadatas"][0], result["distances"][0]):
        hits.append({
            "chunk_id": cid,
            "score": round(1 - dist, 4),
            "heading_path": meta.get("heading_path"),
            "kind": meta.get("chunk_kind"),
            "form_level": meta.get("form_level"),
            "snippet": " ".join(doc.split())[:SNIPPET],
            "text": doc,
        })
    return hits


def main():
    parser = argparse.ArgumentParser(description="Search Chemistry chunks (BGE-M3 + Chroma)")
    parser.add_argument("query")
    parser.add_argument("--form", type=int, choices=[1, 2, 3, 4])
    parser.add_argument("--topic", dest="topic_id")
    parser.add_argument("--kinds", help="comma list, e.g. teaching,question_answer")
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args()

    kinds = [x.strip() for x in args.kinds.split(",")] if args.kinds else None
    for rank, hit in enumerate(search(args.query, args.form, args.topic_id, kinds, args.k), 1):
        print(f"{rank}. {hit['score']:.3f}  [{hit['kind']}] {hit['chunk_id']}")
        print(f"   {hit['heading_path']}")
        print(f"   {hit['snippet']}")


if __name__ == "__main__":
    main()
