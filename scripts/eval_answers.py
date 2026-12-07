"""Answer-quality eval for the RAG tutor (Stage 13), without an LLM judge.

Reads data/eval/chemistry_answer_eval.jsonl. For each item the tutor
(rag_tutor.ask) answers the question; the answer is scored by key-point
coverage: a key point counts as covered when any of its "match_any"
phrases appears in the normalized answer (lowercase, unicode-normalized,
whitespace collapsed; also tried with spaces removed so "P1 V1" matches
"P1V1"). Items with should_refuse=True pass when the tutor refuses (the
"not in notes" shortcut, or a refusal phrase in the answer).

Each run is saved line by line to data/eval/answer_runs/<run>.jsonl so an
interrupted run resumes where it stopped (same --run name). Free-tier
friendly: --sleep seconds between LLM calls (rag_tutor already backs off
on HTTP 429).

Usage:
    python scripts/eval_answers.py [--run NAME] [--limit N] [--ids ans_a01,ans_a28]
                                   [--sleep 8] [--report-only]
"""

import argparse
import json
import re
import sys
import time
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

BASE = Path(__file__).resolve().parents[1]
EVAL_FILE = BASE / "data" / "eval" / "chemistry_answer_eval.jsonl"
RUNS_DIR = BASE / "data" / "eval" / "answer_runs"
LANGS = ("en", "sw", "mixed", "sheng", "off-topic")

# Phrases that mean "this is not in my notes" (English / Kiswahili / mixed).
REFUSAL_MARKERS = [
    "not in my", "not in the notes", "not covered", "notes do not", "notes don't",
    "not something covered", "cannot find", "could not find", "can't find",
    "won't guess", "will not guess", "only help you with",
    "sijapata", "haipo kwenye", "sitabahatisha", "si kwenye notes",
    "haiko kwa notes", "haiko kwenye notes",
    "not contained in", "not in your", "haimo kwenye", "haimo katika", "haimo ndani", "haipo katika",
]


def load_jsonl(path):
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def normalize(text):
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = text.replace("₂", "2").replace("₁", "1").replace("₃", "3").replace("₄", "4")
    text = re.sub(r"[*_`#>]", " ", text)  # markdown
    return re.sub(r"\s+", " ", text).strip()


def covered(answer_norm, phrases):
    squashed = answer_norm.replace(" ", "")
    for p in phrases:
        p = normalize(p)
        if p and (p in answer_norm or p.replace(" ", "") in squashed):
            return True
    return False


def looks_refused(answer):
    a = normalize(answer)
    return any(m in a for m in REFUSAL_MARKERS)


def score(item, result):
    answer = result.get("answer") or ""
    refused = bool(result.get("refused")) or looks_refused(answer)
    if item["should_refuse"]:
        return {"refused": refused, "passed": refused, "coverage": None, "missed": []}
    norm = normalize(answer)
    hits = [covered(norm, kp["match_any"]) for kp in item["expected_key_points"]]
    coverage = sum(hits) / len(hits) if hits else 0.0
    return {"refused": refused, "passed": (not refused) and coverage >= 0.5,
            "coverage": round(coverage, 3),
            "missed": [kp["point"] for kp, h in zip(item["expected_key_points"], hits) if not h]}


def run_items(items, run_file, sleep):
    import rag_tutor

    done = {r["id"] for r in load_jsonl(run_file) if not r.get("error")}
    todo = [it for it in items if it["id"] not in done]
    print(f"{len(done)} already done in {run_file.name}; {len(todo)} to run")
    if not todo:
        return
    llms = rag_tutor.get_llms()
    for n, item in enumerate(todo, 1):
        print(f"[{n}/{len(todo)}] {item['id']} ({item['language']}): {item['question']}")
        t = time.perf_counter()
        row = {"id": item["id"], "language": item["language"], "form": item["form"],
               "question": item["question"],
               "time": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        try:
            res = rag_tutor.ask(item["question"], form=item["form"], llms=llms)
            row.update({
                "answer": res["answer"], "model": res["model"],
                "refused_shortcut": res["refused"], "top_score": res["top_score"],
                "retrieved": [d.metadata["chunk_id"] for d in res["docs"]],
                "gold_retrieved": bool(set(item["source_chunk_ids"])
                                       & {d.metadata["chunk_id"] for d in res["docs"]}),
                "latency_s": round(time.perf_counter() - t, 2),
                "ttft_s": res.get("ttft"),
                "attempts": [f"{a['model']}:{a['outcome']}" for a in res.get("attempts") or []],
            })
            row.update(score(item, {"answer": res["answer"], "refused": res["refused"]}))
        except Exception as e:  # noqa: BLE001 - keep going; the item is retried on resume
            row.update({"error": f"{type(e).__name__}: {str(e)[:200]}",
                        "latency_s": round(time.perf_counter() - t, 2)})
        with run_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        status = row.get("error") or (f"passed={row['passed']} coverage={row['coverage']} "
                                      f"refused={row['refused']} {row['latency_s']}s")
        print(f"    {status}")
        if n < len(todo) and not row.get("refused_shortcut"):
            time.sleep(sleep)


def report(items, run_file):
    by_id = {it["id"]: it for it in items}
    rows = {}
    for r in load_jsonl(run_file):  # last line per id wins
        if r["id"] in by_id:
            rows[r["id"]] = r
    ok = [r for r in rows.values() if not r.get("error")]
    errors = [r for r in rows.values() if r.get("error")]
    lines = [f"Answer eval report: {run_file.name}",
             f"items run: {len(ok)} ok, {len(errors)} errors (of {len(items)} selected)", ""]

    def summary(name, rs):
        if not rs:
            return
        answerable = [r for r in rs if not by_id[r["id"]]["should_refuse"]]
        refusals = [r for r in rs if by_id[r["id"]]["should_refuse"]]
        parts = [f"{name:10} n={len(rs):2}  pass {sum(r['passed'] for r in rs)}/{len(rs)}"]
        if answerable:
            cov = sum(r["coverage"] for r in answerable) / len(answerable)
            wrong_ref = sum(r["refused"] for r in answerable)
            gold = sum(r.get("gold_retrieved", False) for r in answerable)
            parts.append(f"key-point coverage {cov:.2f}  wrongly refused {wrong_ref}"
                         f"  gold chunk retrieved {gold}/{len(answerable)}")
        if refusals:
            parts.append(f"refused {sum(r['refused'] for r in refusals)}/{len(refusals)} "
                         f"(shortcut {sum(r['refused_shortcut'] for r in refusals)})")
        lat = sorted(r["latency_s"] for r in rs)
        parts.append(f"latency median {lat[len(lat) // 2]:.1f}s max {lat[-1]:.1f}s")
        lines.append("  ".join(parts))

    summary("overall", ok)
    by_lang = defaultdict(list)
    for r in ok:
        by_lang[r["language"]].append(r)
    for lang in LANGS:
        summary(lang, by_lang.get(lang, []))
    models = sorted({r.get("model") or "?" for r in ok})
    lines += ["", "models: " + ", ".join(models), "", "per item:"]
    for r in ok:
        lines.append(f"  {r['id']} [{r['language']}] passed={r['passed']} coverage={r['coverage']} "
                     f"refused={r['refused']} top_score={r['top_score']} {r['latency_s']}s "
                     f"{r.get('model')}")
        if r.get("missed"):
            lines.append(f"      missed: {'; '.join(r['missed'])}")
    for r in errors:
        lines.append(f"  {r['id']} ERROR {r['error']}")
    text = "\n".join(lines)
    report_file = run_file.with_suffix(".report.txt")
    report_file.write_text(text + "\n", encoding="utf-8")
    print("\n" + text + f"\n\nReport written to {report_file}")


def main():
    parser = argparse.ArgumentParser(description="Answer-quality eval for the RAG tutor")
    parser.add_argument("--run", default=None, help="run name (resume by reusing it)")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--ids", help="comma list of item ids")
    parser.add_argument("--sleep", type=float, default=8.0,
                        help="seconds between LLM calls (free-tier rate limits)")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()

    items = load_jsonl(EVAL_FILE)
    if args.ids:
        wanted = [x.strip() for x in args.ids.split(",")]
        items = [it for it in items if it["id"] in wanted]
    if args.limit:
        items = items[:args.limit]
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    run = args.run or datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M")
    run_file = RUNS_DIR / f"{run}.jsonl"
    if not args.report_only:
        run_items(items, run_file, args.sleep)
    report(items, run_file)


if __name__ == "__main__":
    main()
