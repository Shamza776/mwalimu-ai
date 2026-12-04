"""Run the 80-query retrieval eval: dense (Chroma) vs BM25 vs hybrid (RRF).

Settings: all forms, and filtered to the query's form. Reports R@1/5/10 and
MRR@10 overall and by language for each configuration, checks that dense
search through Chroma matches the brute-force BGE-M3 benchmark, and names
the best configuration by R@5, then MRR@10 (all configurations are listed;
with 80 queries, differences of one or two queries are noise).
"""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from search_chemistry import encode_queries, get_bm25, get_collection, search  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
EVAL_FILE = BASE / "data" / "eval" / "chemistry_retrieval_eval.jsonl"

# BGE-M3 numbers from data/processed/chemistry/embedding_benchmark_report.txt
EXPECTED_DENSE = {
    "all forms": {"R@1": 0.61, "R@5": 0.86, "R@10": 0.94, "MRR@10": 0.729},
    "same form": {"R@1": 0.66, "R@5": 0.91, "R@10": 0.99, "MRR@10": 0.780},
}
CONFIGS = [
    ("dense", "dense", None),
    ("bm25", "bm25", None),
    ("hybrid 1:1", "hybrid", (1.0, 1.0)),
    ("hybrid 1:0.5", "hybrid", (1.0, 0.5)),
    ("hybrid 0.5:1", "hybrid", (0.5, 1.0)),
]
KS = (1, 5, 10)


def load_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def metrics(ranks):
    n = len(ranks)
    out = {f"R@{k}": sum(1 for r in ranks if r and r <= k) / n for k in KS}
    out["MRR@10"] = sum(1 / r for r in ranks if r) / n
    return out


def line(name, m, n=None):
    return (f"  {name:14} R@1 {m['R@1']:.3f}  R@5 {m['R@5']:.3f}  R@10 {m['R@10']:.3f}  "
            f"MRR@10 {m['MRR@10']:.3f}" + (f"  (n={n})" if n else ""))


def main():
    queries = load_jsonl(EVAL_FILE)
    get_collection(), get_bm25()
    embeddings = encode_queries(q["query"] for q in queries)
    results = {}
    timing = defaultdict(list)
    for setting in ("all forms", "same form"):
        print(f"\n[{setting}]")
        for name, mode, weights in CONFIGS:
            ranks, by_lang = [], defaultdict(list)
            for q, emb in zip(queries, embeddings):
                form = q.get("form_level") if setting == "same form" else None
                t = time.perf_counter()
                hits = search(q["query"], form=form, k=10, query_embedding=emb,
                              mode=mode, weights=weights)
                timing[name].append(time.perf_counter() - t)
                ids = [h["chunk_id"] for h in hits]
                gold = set(q["gold_chunk_ids"])
                rank = next((i + 1 for i, cid in enumerate(ids) if cid in gold), None)
                ranks.append(rank)
                by_lang[q["language"]].append(rank)
            m = metrics(ranks)
            results[(setting, name)] = m
            print(line(name, m))
            for lang in ("en", "sw", "mixed", "sheng"):
                lm = metrics(by_lang[lang])
                print(f"      {lang:6} R@1 {lm['R@1']:.2f}  R@5 {lm['R@5']:.2f}  "
                      f"R@10 {lm['R@10']:.2f}  MRR@10 {lm['MRR@10']:.2f}")
            if name == "dense":
                diffs = {k: round(m[k] - EXPECTED_DENSE[setting][k], 3) for k in m}
                status = "MATCH" if max(abs(v) for v in diffs.values()) <= 0.006 else "DIFFERS"
                print(f"      dense vs benchmark: {diffs} -> {status}")

    print("\nBest by R@5, then MRR@10 (averaged over both settings):")
    ranked = sorted(
        CONFIGS, key=lambda c: (
            -sum(results[(s, c[0])]["R@5"] for s in ("all forms", "same form")),
            -sum(results[(s, c[0])]["MRR@10"] for s in ("all forms", "same form"))))
    for name, _, _ in ranked:
        a, f = results[("all forms", name)], results[("same form", name)]
        print(f"  {name:14} R@5 {a['R@5']:.3f} / {f['R@5']:.3f}   "
              f"MRR@10 {a['MRR@10']:.3f} / {f['MRR@10']:.3f}   "
              f"search {1000 * sum(timing[name]) / len(timing[name]):.0f} ms/query "
              f"(query already encoded)")
    print(f"\nBest: {ranked[0][0]}")


if __name__ == "__main__":
    main()
