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

Figure search (hybrid mode, figures=True by default; MWALIMU_FIGURE_SEARCH=0
turns it off): the figure index (build_figure_index.py: captions + AI
descriptions of the booklet figures, dense + BM25) is searched too. When the
question asks for a picture (FIGURE_INTENT_RE: diagram, mchoro, graph, set
up...), the figures' notes are added to the fusion as a third ranked list
(weight FIGURE_WEIGHT). Each hit then carries matched_figures: the ids of
its figures that matched the question, best first. Note text and chunk ids
are unchanged; figure text is used for ranking only.

Each hit: chunk_id, score (dense: cosine similarity; bm25: BM25 score;
hybrid: RRF score), heading_path, kind, form_level,
has_low_confidence_answer, topic_id, dense_top_score (best dense cosine for
the query; None in bm25 mode), snippet (and full text under "text").
The model and the collection are loaded once per process. Runs offline
(HF_HUB_OFFLINE=1) when BGE-M3 is already in the local Hugging Face cache;
otherwise (a fresh server, e.g. Streamlit Cloud) the model is downloaded once.
"""

import argparse
import json
import os
import re
from pathlib import Path



def _model_cached(repo="BAAI/bge-m3"):
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
    except ImportError:
        return False
    snaps = Path(HF_HUB_CACHE) / ("models--" + repo.replace("/", "--")) / "snapshots"
    return any(snaps.glob("*/pytorch_model.bin")) or any(snaps.glob("*/model.safetensors"))


if _model_cached():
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

FIGURE_COLLECTION = "chemistry_figures_bge_m3"
FIGURE_BM25_FILE = BASE / "storage" / "keyword" / "chemistry_figures_bm25.json"
FIGURE_SEARCH = os.getenv("MWALIMU_FIGURE_SEARCH", "1") != "0"
FIGURE_WEIGHT = 1.0      # weight of the figure list in the RRF (chosen with eval_figure_search.py)
FIGURE_CANDIDATES = 20
# A figure counts as "matched" (shown first in the UI) when its dense cosine is
# at least FIGURE_MIN_SCORE and within FIGURE_MARGIN of the best figure.
FIGURE_MIN_SCORE = 0.5
FIGURE_MARGIN = 0.1
# Questions that ask for a picture (English, Kiswahili, Sheng). Words that
# name a concept rather than a picture ("curve", "mkunjo", "structure") are
# left out: "Mkunjo wa uyeyushaji unaonyesha nini?" asks about the idea.
FIGURE_INTENT_RE = re.compile(
    r"\b(diagrams?|figures?|fig|pictures?|images?|draw(?:ing|n)?|sketch|graphs?|charts?|"
    r"set[- ]?ups?|apparatus|flow ?charts?|scheme|illustrat\w*|show me|"
    r"mchoro|michoro|picha|chora|onyesha|nionyeshe|grafu|chati|vifaa|seti ?up)\b", re.I)

_model = None
_collection = None
_bm25 = None
_figure_collection = None
_figure_bm25 = None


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


def get_figure_collection():
    """The figure collection, or None if build_figure_index.py has not run."""
    global _figure_collection
    if _figure_collection is None:
        get_collection()
        import chromadb
        from chromadb.config import Settings
        client = chromadb.PersistentClient(
            path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False))
        try:
            _figure_collection = client.get_collection(FIGURE_COLLECTION)
        except Exception:  # noqa: BLE001 - not built yet
            _figure_collection = False
    return _figure_collection or None


def get_figure_bm25():
    global _figure_bm25
    if _figure_bm25 is None:
        get_bm25()  # puts scripts/ on sys.path
        from keyword_index import BM25
        _figure_bm25 = (BM25(json.loads(FIGURE_BM25_FILE.read_text(encoding="utf-8")))
                        if FIGURE_BM25_FILE.exists() else False)
    return _figure_bm25 or None


def hidden_figures():
    """Ids of figures indexed for their booklet caption only (blank, clipped or
    duplicate pictures, visual review): they can lift their note in search but
    are never shown as a matched figure."""
    bm = get_figure_bm25()
    if bm is None:
        return set()
    return {fid for fid, m in zip(bm.ids, bm.meta) if m.get("shown") is False}


def wants_figure(query):
    return bool(FIGURE_INTENT_RE.search(query or ""))


def figure_ranked(query, form=None, topic_id=None, kinds=None, query_embedding=None,
                  n=FIGURE_CANDIDATES, include_hidden=False):
    """Figures for the query, best first: [(image_id, chunk_id, rrf, cosine)].

    RRF of figure dense and figure BM25; empty if the index is missing.
    Hidden figures (hidden_figures()) are left out unless include_hidden.
    """
    col = get_figure_collection()
    if col is None:
        return []
    embedding = query_embedding if query_embedding is not None else encode_queries([query])[0]
    res = col.query(query_embeddings=[embedding], n_results=min(n, col.count()),
                    where=build_where(form, topic_id, kinds),
                    include=["distances", "metadatas"])
    chunk_of = {fid: m["chunk_id"] for fid, m in zip(res["ids"][0], res["metadatas"][0])}
    cosine = {fid: 1 - d for fid, d in zip(res["ids"][0], res["distances"][0])}
    dense = list(cosine.items())
    keyword = []
    bm = get_figure_bm25()
    if bm is not None:
        keyword = bm.search(query, form=form, topic_id=topic_id, kinds=kinds, k=n)
        for i, fid in enumerate(bm.ids):
            chunk_of.setdefault(fid, bm.meta[i]["chunk_id"])
        # cosine for keyword-only hits (not in the dense top n), so they can
        # still pass the "matched" threshold
        missing = [fid for fid, _ in keyword if fid not in cosine]
        if missing:
            got = col.get(ids=missing, include=["embeddings"])
            for fid, e in zip(got["ids"], got["embeddings"]):
                cosine[fid] = float(sum(a * b for a, b in zip(embedding, e)))
    fused = rrf([dense, keyword], (1.0, 1.0)) if keyword else dense
    hidden = set() if include_hidden else hidden_figures()
    return [(fid, chunk_of[fid], s, cosine.get(fid)) for fid, s in fused
            if fid in chunk_of and fid not in hidden]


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
           mode=None, weights=None, figures=None, figure_weight=None, figure_intent=None):
    """mode: "dense" (BGE-M3 + Chroma), "bm25" (keywords) or "hybrid" (RRF of both).

    Hybrid falls back to dense if BM25 finds nothing (e.g. no known words).
    figures (hybrid only; default FIGURE_SEARCH): also search the figure index;
    its notes join the fusion when the query asks for a picture
    (figure_intent=None means "detect with FIGURE_INTENT_RE", True/False forces it).
    """
    mode = mode or DEFAULT_MODE
    weights = weights or DEFAULT_WEIGHTS
    figures = FIGURE_SEARCH if figures is None else figures
    figure_weight = FIGURE_WEIGHT if figure_weight is None else figure_weight
    intent = wants_figure(query) if figure_intent is None else figure_intent
    fig_hits = []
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
        if figures and intent:
            if query_embedding is None:
                query_embedding = encode_queries([query])[0]
            fig_hits = figure_ranked(query, form, topic_id, kinds, query_embedding,
                                     include_hidden=True)
            if fig_hits and figure_weight:
                by_chunk = list(dict.fromkeys(cid for _, cid, _, _ in fig_hits))
                lists = [dense, keyword, [(cid, 0) for cid in by_chunk]]
                ranked = rrf(lists, (*weights, figure_weight)) if keyword else rrf(
                    [dense, lists[2]], (weights[0], figure_weight))
    else:
        raise ValueError(f"unknown mode {mode!r}")
    ranked = ranked[:k]
    if not ranked:
        return []
    # hidden figures lift their note (above) but are never shown
    hidden = hidden_figures() if fig_hits else set()
    fig_hits = [f for f in fig_hits if f[0] not in hidden]
    best_fig = max((cos or 0 for _, _, _, cos in fig_hits), default=0)
    fig_floor = max(FIGURE_MIN_SCORE, best_fig - FIGURE_MARGIN)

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
            "matched_figures": [fid for fid, fcid, _, cos in fig_hits
                                if fcid == cid and (cos or 0) >= fig_floor],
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
        if hit["matched_figures"]:
            print(f"   matched figures: {', '.join(hit['matched_figures'])}")


if __name__ == "__main__":
    main()
