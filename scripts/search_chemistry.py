"""Search Chemistry chunks: BGE-M3 dense (ChromaDB), BM25 keywords, or hybrid.

Usage:
    python scripts/search_chemistry.py "query" [--form 3] [--topic block_007573]
                                       [--kinds teaching,question_answer] [-k 5]
                                       [--mode dense|bm25|hybrid]

From Python:
    from search_chemistry import search
    hits = search("Rate ya reaction inaongezeka aje?", form=4, k=5)

Modes: "dense" (BGE-M3 + Chroma), "bm25" (keyword index, keyword_index.py),
"hybrid" (weighted Reciprocal Rank Fusion of the top 50 of each).

Each hit: chunk_id, score (dense: cosine similarity; bm25: BM25 score;
hybrid: RRF score), heading_path, kind, form_level,
has_low_confidence_answer, topic_id, dense_top_score (best dense cosine for
the query; None in bm25 mode), snippet (and full text under "text").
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

# Hybrid search: Reciprocal Rank Fusion of the top CANDIDATES dense and BM25
# results. DEFAULT_MODE / DEFAULT_WEIGHTS (dense, bm25) were chosen with
# eval_chroma_retrieval.py.
CANDIDATES = 50
RRF_K = 60
DEFAULT_MODE = "hybrid"
DEFAULT_WEIGHTS = (1.0, 1.0)

_model = None
_collection = None
_bm25 = None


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


def get_bm25():
    global _bm25
    if _bm25 is None:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from keyword_index import BM25
        _bm25 = BM25()
    return _bm25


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


def dense_ranked(query, form=None, topic_id=None, kinds=None, n=50, query_embedding=None):
    embedding = query_embedding if query_embedding is not None else encode_queries([query])[0]
    result = get_collection().query(
        query_embeddings=[embedding], n_results=n,
        where=build_where(form, topic_id, kinds), include=["distances"])
    return [(cid, 1 - d) for cid, d in zip(result["ids"][0], result["distances"][0])]


def bm25_ranked(query, form=None, topic_id=None, kinds=None, n=50):
    return get_bm25().search(query, form=form, topic_id=topic_id, kinds=kinds, k=n)


def rrf(rankings, weights, k=RRF_K):
    """Weighted Reciprocal Rank Fusion: sum of w / (k + rank)."""
    scores = {}
    for ranking, w in zip(rankings, weights):
        for rank, (cid, _) in enumerate(ranking, 1):
            scores[cid] = scores.get(cid, 0.0) + w / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])


def search(query, form=None, topic_id=None, kinds=None, k=5, query_embedding=None,
           mode=None, weights=None):
    """mode: "dense" (BGE-M3 + Chroma), "bm25" (keywords) or "hybrid" (RRF of both).

    Hybrid falls back to dense if BM25 finds nothing (e.g. no known words).
    """
    mode = mode or DEFAULT_MODE
    weights = weights or DEFAULT_WEIGHTS
    dense_top = None  # best cosine similarity, used by rag_tutor's "not in notes" check
    if mode == "dense":
        ranked = dense_ranked(query, form, topic_id, kinds, k, query_embedding)
        dense_top = ranked[0][1] if ranked else None
    elif mode == "bm25":
        ranked = bm25_ranked(query, form, topic_id, kinds, k)
    elif mode == "hybrid":
        dense = dense_ranked(query, form, topic_id, kinds, CANDIDATES, query_embedding)
        dense_top = dense[0][1] if dense else None
        keyword = bm25_ranked(query, form, topic_id, kinds, CANDIDATES)
        ranked = rrf([dense, keyword], weights) if keyword else dense
    else:
        raise ValueError(f"unknown mode {mode!r}")
    ranked = ranked[:k]
    if not ranked:
        return []

    ids = [cid for cid, _ in ranked]
    got = get_collection().get(ids=ids, include=["documents", "metadatas"])
    found = {cid: (doc, meta) for cid, doc, meta in
             zip(got["ids"], got["documents"], got["metadatas"])}
    hits = []
    for cid, score in ranked:
        doc, meta = found[cid]
        hits.append({
            "chunk_id": cid,
            "score": round(score, 4),
            "mode": mode,
            "heading_path": meta.get("heading_path"),
            "kind": meta.get("chunk_kind"),
            "form_level": meta.get("form_level"),
            "has_low_confidence_answer": bool(meta.get("has_low_confidence_answer")),
            "topic_id": meta.get("topic_id"),
            "dense_top_score": None if dense_top is None else round(dense_top, 4),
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
    parser.add_argument("--mode", choices=["dense", "bm25", "hybrid"])
    args = parser.parse_args()

    kinds = [x.strip() for x in args.kinds.split(",")] if args.kinds else None
    for rank, hit in enumerate(search(args.query, args.form, args.topic_id, kinds, args.k,
                                         mode=args.mode), 1):
        print(f"{rank}. {hit['score']:.3f}  [{hit['kind']}] {hit['chunk_id']}")
        print(f"   {hit['heading_path']}")
        print(f"   {hit['snippet']}")


if __name__ == "__main__":
    main()
