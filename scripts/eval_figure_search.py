"""Evaluate figure search: figure-seeking queries and the main 80-query set.

1. data/eval/chemistry_figure_eval.jsonl (queries that ask for a diagram,
   with gold_image_ids and gold_chunk_ids):
     - note R@1 / R@5: a gold note in the top 1 / 5 notes;
     - fig@5: a gold figure among the matched_figures of the top 5 notes
       (what the UI shows);
     - figure-index hit@1 / hit@5: the figure index alone (figure_ranked).
2. data/eval/chemistry_retrieval_eval.jsonl (the main 80 queries): R@1/R@5
   per language, to check that adding figures does not hurt normal questions,
   and the lowest top dense score (the 0.42 "not in notes" threshold).

Both are run with figures off (the old hybrid 1:1) and with figures on at
several figure weights, for all forms and for the query's own form.
"always w0.5" fuses figures for every query, not only those that ask for a
picture, to show what the intent check protects.

Usage:
    python scripts/eval_figure_search.py
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from search_chemistry import encode_queries, figure_ranked, search  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
FIG_EVAL = BASE / "data" / "eval" / "chemistry_figure_eval.jsonl"
MAIN_EVAL = BASE / "data" / "eval" / "chemistry_retrieval_eval.jsonl"
REPORT = BASE / "data" / "eval" / "figure_search_report.txt"
# (name, figures on, figure weight, intent: None = detect from the query, True = always)
CONFIGS = [("figures off", False, 0.0, None), ("figures w0.5", True, 0.5, None),
           ("figures w1.0", True, 1.0, None), ("figures w2.0", True, 2.0, None),
           ("always w0.5", True, 0.5, True)]


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def rank_of(ids, gold):
    return next((i + 1 for i, x in enumerate(ids) if x in gold), None)


def main():
    out = []

    def say(s=""):
        print(s, flush=True)
        out.append(s)

    figq = load_jsonl(FIG_EVAL)
    mainq = load_jsonl(MAIN_EVAL)
    fig_emb = encode_queries(q["query"] for q in figq)
    main_emb = encode_queries(q["query"] for q in mainq)

    for setting in ("all forms", "same form"):
        say(f"\n=== {setting} ===")
        say(f"Figure queries (n={len(figq)}):")
        hit1 = hit5 = 0
        for q, emb in zip(figq, fig_emb):
            form = q["form_level"] if setting == "same form" else None
            figs = [f for f, _, _, _ in figure_ranked(q["query"], form=form, query_embedding=emb)]
            r = rank_of(figs, set(q["gold_image_ids"]))
            hit1 += bool(r and r <= 1)
            hit5 += bool(r and r <= 5)
        say(f"  figure index alone: hit@1 {hit1 / len(figq):.2f}  hit@5 {hit5 / len(figq):.2f}")
        for name, on, w, intent in CONFIGS:
            r1 = r5 = f5 = 0
            misses = []
            for q, emb in zip(figq, fig_emb):
                form = q["form_level"] if setting == "same form" else None
                hits = search(q["query"], form=form, k=5, query_embedding=emb,
                              figures=on, figure_weight=w, figure_intent=intent)
                r = rank_of([h["chunk_id"] for h in hits], set(q["gold_chunk_ids"]))
                r1 += bool(r and r <= 1)
                r5 += bool(r and r <= 5)
                shown = [f for h in hits for f in h["matched_figures"]]
                ok = bool(set(shown) & set(q["gold_image_ids"]))
                f5 += ok
                if on and not ok:
                    misses.append(q["query_id"])
            n = len(figq)
            say(f"  {name:13} note R@1 {r1 / n:.2f}  R@5 {r5 / n:.2f}  fig@5 {f5 / n:.2f}"
                + (f"  (no gold figure shown: {', '.join(misses)})" if misses else ""))

        say(f"Main retrieval queries (n={len(mainq)}):")
        for name, on, w, intent in CONFIGS:
            ranks, by_lang, tops = [], defaultdict(list), []
            for q, emb in zip(mainq, main_emb):
                form = q.get("form_level") if setting == "same form" else None
                hits = search(q["query"], form=form, k=10, query_embedding=emb,
                              figures=on, figure_weight=w, figure_intent=intent)
                r = rank_of([h["chunk_id"] for h in hits], set(q["gold_chunk_ids"]))
                ranks.append(r)
                by_lang[q["language"]].append(r)
                tops.append(hits[0]["dense_top_score"] if hits else 0)

            def rk(rs, k):
                return sum(1 for r in rs if r and r <= k) / len(rs)
            langs = "  ".join(f"{lang} {rk(by_lang[lang], 1):.2f}/{rk(by_lang[lang], 5):.2f}"
                              for lang in ("en", "sw", "mixed", "sheng"))
            say(f"  {name:13} R@1 {rk(ranks, 1):.3f}  R@5 {rk(ranks, 5):.3f}  "
                f"R@10 {rk(ranks, 10):.3f}  | R@1/R@5 {langs}  | min top {min(tops):.3f}")
    REPORT.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"\nWrote {REPORT}")


if __name__ == "__main__":
    main()
