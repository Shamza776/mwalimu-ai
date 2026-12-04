"""Run the 80-query retrieval eval through ChromaDB and compare with the benchmark.

Uses search_chemistry.search (BGE-M3 + collection "chemistry_bge_m3") in two
settings: all forms, and filtered to the query's form. Prints R@1/5/10 and
MRR@10 overall and by language, and the difference from the numbers
benchmark_embeddings.py reported for BGE-M3 (brute-force cosine over the
same embeddings). Small differences can come from Chroma's approximate
(HNSW) search; anything above rounding is listed per query.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from search_chemistry import encode_queries, search  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
EVAL_FILE = BASE / "data" / "eval" / "chemistry_retrieval_eval.jsonl"

# BGE-M3 numbers from data/processed/chemistry/embedding_benchmark_report.txt
EXPECTED = {
    "all forms": {"R@1": 0.61, "R@5": 0.86, "R@10": 0.94, "MRR@10": 0.729},
    "same form": {"R@1": 0.66, "R@5": 0.91, "R@10": 0.99, "MRR@10": 0.780},
}
KS = (1, 5, 10)


def load_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def metrics(ranks):
    n = len(ranks)
    out = {f"R@{k}": sum(1 for r in ranks if r and r <= k) / n for k in KS}
    out["MRR@10"] = sum(1 / r for r in ranks if r) / n
    return out


def main():
    queries = load_jsonl(EVAL_FILE)
    embeddings = encode_queries(q["query"] for q in queries)
    ok = True
    for setting in ("all forms", "same form"):
        ranks, by_lang = [], defaultdict(list)
        for q, emb in zip(queries, embeddings):
            form = q.get("form_level") if setting == "same form" else None
            hits = search(q["query"], form=form, k=10, query_embedding=emb)
            ids = [h["chunk_id"] for h in hits]
            gold = set(q["gold_chunk_ids"])
            rank = next((i + 1 for i, cid in enumerate(ids) if cid in gold), None)
            ranks.append(rank)
            by_lang[q["language"]].append(rank)
        m = metrics(ranks)
        print(f"[{setting}] " + "  ".join(f"{k} {v:.3f}" for k, v in m.items()))
        for lang in sorted(by_lang):
            lm = metrics(by_lang[lang])
            print(f"    {lang:6} " + "  ".join(f"{k} {v:.2f}" for k, v in lm.items())
                  + f"  (n={len(by_lang[lang])})")
        diffs = {k: round(m[k] - EXPECTED[setting][k], 3) for k in m}
        worst = max(abs(v) for v in diffs.values())
        status = "MATCH" if worst <= 0.006 else "DIFFERS"
        ok &= status == "MATCH"
        print(f"    vs benchmark: {diffs}  -> {status}")
    print("\nRESULT:", "Chroma matches the benchmark" if ok else
          "Chroma differs from the benchmark (see above)")


if __name__ == "__main__":
    main()
