"""Benchmark embedding models for Chemistry retrieval (BGE-M3 vs multilingual-E5).

Inputs:
    data/processed/chemistry/chemistry_chunks.jsonl   (embed_text)
    data/eval/chemistry_retrieval_eval.jsonl          (80 queries, gold chunk ids)
Outputs:
    data/processed/chemistry/embeddings/<model>.npy (+ <model>.json with chunk ids)
    data/processed/chemistry/embedding_benchmark_report.txt

Usage:
    python scripts/benchmark_embeddings.py --download     # fetch models (resumable)
    python scripts/benchmark_embeddings.py                # run the benchmark
    python scripts/benchmark_embeddings.py --models e5-base bge-m3

Models (sentence-transformers, normalized dense vectors, cosine search):
    bge-m3     BAAI/bge-m3                    no prefixes, max 8192 tokens
    e5-large   intfloat/multilingual-e5-large "query: " / "passage: ", max 512
    e5-base    intfloat/multilingual-e5-base  fallback if e5-large is unavailable

Metrics: recall@1/@5/@10 (any gold chunk in the top k) and MRR@10, overall,
by language and by query_style; in two settings: all chunks, and chunks of
the query's form only. Encoding time and peak process RAM are recorded.
Each model's own tokenizer counts chunk tokens (with prefix and special
tokens) to show how many chunks exceed 512 (E5 truncates) and 8192 (BGE-M3).
Kiswahili / mixed / Sheng queries are pending native review, so results for
those languages are provisional.
"""

import argparse
import json
import resource
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data" / "processed" / "chemistry"
CHUNKS_FILE = DATA / "chemistry_chunks.jsonl"
EVAL_FILE = BASE / "data" / "eval" / "chemistry_retrieval_eval.jsonl"
EMB_DIR = DATA / "embeddings"
REPORT_FILE = DATA / "embedding_benchmark_report.txt"

MODELS = {
    "bge-m3": {"hf": "BAAI/bge-m3", "query": "", "passage": "", "max_seq": 8192},
    "e5-large": {"hf": "intfloat/multilingual-e5-large", "query": "query: ",
                 "passage": "passage: ", "max_seq": 512},
    "e5-base": {"hf": "intfloat/multilingual-e5-base", "query": "query: ",
                "passage": "passage: ", "max_seq": 512},
}
KS = (1, 5, 10)
CHECKPOINT_BATCHES = 5   # save partial embeddings every 5 batches
DOWNLOAD_TRIES = 3


def load_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def peak_ram_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


# ---------------------------------------------------------------- download

def download(names):
    from huggingface_hub import snapshot_download

    done = []
    for name in names:
        repo = MODELS[name]["hf"]
        for attempt in range(1, DOWNLOAD_TRIES + 1):
            try:
                print(f"[{name}] downloading {repo} (attempt {attempt})")
                path = Path(snapshot_download(
                    repo,
                    # weights for sentence-transformers only; skip ONNX etc.
                    # BGE-M3 ships pytorch_model.bin (no model.safetensors)
                    allow_patterns=["*.json", "*.txt", "*.model", "*.safetensors",
                                    "pytorch_model.bin", "sentencepiece*",
                                    "tokenizer*", "1_Pooling/*", "modules.json"],
                    ignore_patterns=["onnx/*"],
                ))
                size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
                print(f"[{name}] ok: {size / 1e9:.2f} GB at {path}")
                done.append(name)
                break
            except Exception as e:  # network errors vary by library version
                print(f"[{name}] failed: {type(e).__name__}: {str(e)[:200]}")
        else:
            print(f"[{name}] gave up after {DOWNLOAD_TRIES} attempts")
            if name == "e5-large" and "e5-base" not in names:
                print("Falling back to e5-base")
                done += download(["e5-base"])
    return done


# ---------------------------------------------------------------- encoding

def encode_chunks(name, model, chunks, batch_size):
    cfg = MODELS[name]
    ids = [c["chunk_id"] for c in chunks]
    npy, meta = EMB_DIR / f"{name}.npy", EMB_DIR / f"{name}.json"
    if npy.exists() and meta.exists() and json.loads(meta.read_text()).get("chunk_ids") == ids:
        print(f"[{name}] using cached embeddings {npy.name}")
        return np.load(npy), 0.0
    texts = [cfg["passage"] + c["embed_text"] for c in chunks]
    EMB_DIR.mkdir(parents=True, exist_ok=True)

    # Resumable: encode in slices and checkpoint after each one, so a laptop
    # sleep or disconnect only loses the current slice.
    part_npy = EMB_DIR / f"{name}.partial.npy"
    part_meta = EMB_DIR / f"{name}.partial.json"
    parts, done, prior_s = [], 0, 0.0
    if part_npy.exists() and part_meta.exists():
        pm = json.loads(part_meta.read_text())
        if pm.get("chunk_ids") == ids:
            parts = [np.load(part_npy)]
            done = pm["done"]
            prior_s = pm.get("seconds", 0.0)
            print(f"[{name}] resuming from checkpoint: {done}/{len(texts)} chunks done")
    start = time.time()
    step = batch_size * CHECKPOINT_BATCHES
    while done < len(texts):
        part = model.encode(texts[done:done + step], batch_size=batch_size,
                            normalize_embeddings=True, show_progress_bar=False,
                            convert_to_numpy=True).astype(np.float32)
        parts.append(part)
        done += len(part)
        np.save(part_npy, np.concatenate(parts))
        part_meta.write_text(json.dumps({"chunk_ids": ids, "done": done,
                                         "seconds": prior_s + time.time() - start}))
        print(f"[{name}] encoded {done}/{len(texts)} chunks "
              f"({time.time() - start:.0f}s this run)", flush=True)
    emb = np.concatenate(parts)
    seconds = prior_s + time.time() - start
    np.save(npy, emb)
    part_npy.unlink(missing_ok=True)
    part_meta.unlink(missing_ok=True)
    meta.write_text(json.dumps({"model": cfg["hf"], "chunk_ids": ids,
                                "encode_seconds": round(seconds, 1)}))
    return emb, seconds


def token_counts(name, model, chunks):
    cfg = MODELS[name]
    tok = model.tokenizer
    counts = [len(tok(cfg["passage"] + c["embed_text"], add_special_tokens=True,
                      truncation=False)["input_ids"]) for c in chunks]
    return counts


# ---------------------------------------------------------------- metrics

def evaluate(scores, queries, chunks, form_filter):
    forms = np.array([c["form_level"] for c in chunks])
    ids = [c["chunk_id"] for c in chunks]
    results = []
    for qi, q in enumerate(queries):
        s = scores[qi].copy()
        if form_filter and q.get("form_level"):
            s[forms != q["form_level"]] = -np.inf
        top = np.argsort(-s)[:10]
        ranked = [ids[i] for i in top]
        gold = set(q["gold_chunk_ids"])
        rank = next((r + 1 for r, cid in enumerate(ranked) if cid in gold), None)
        results.append({"query": q, "ranked": ranked, "rank": rank})
    return results


def summarise(results):
    n = len(results)
    if not n:
        return {}
    out = {f"R@{k}": sum(1 for r in results if r["rank"] and r["rank"] <= k) / n for k in KS}
    out["MRR@10"] = sum(1 / r["rank"] for r in results if r["rank"]) / n
    out["n"] = n
    return out


def fmt(m):
    return (f"R@1 {m['R@1']:.2f}  R@5 {m['R@5']:.2f}  R@10 {m['R@10']:.2f}  "
            f"MRR@10 {m['MRR@10']:.3f}  (n={m['n']})")


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", nargs="+", default=["bge-m3", "e5-large"],
                        choices=list(MODELS))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--download", action="store_true", help="only download the models")
    args = parser.parse_args()

    if args.download:
        download(args.models)
        return

    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(max(1, torch.get_num_threads()))
    chunks = load_jsonl(CHUNKS_FILE)
    queries = load_jsonl(EVAL_FILE)
    by_id = {c["chunk_id"]: c for c in chunks}
    missing = [g for q in queries for g in q["gold_chunk_ids"] if g not in by_id]
    if missing:
        raise SystemExit(f"Gold ids not in chunks file: {missing[:5]}")

    lines = ["EMBEDDING BENCHMARK (Chemistry)", "=" * 70,
             f"Chunks: {len(chunks)}  Queries: {len(queries)}  "
             f"(sw/mixed/sheng queries pending native review: provisional)", ""]
    summary_rows = []
    for name in args.models:
        cfg = MODELS[name]
        print(f"\n[{name}] loading {cfg['hf']}")
        t0 = time.time()
        model = SentenceTransformer(cfg["hf"], device="cpu")
        model.max_seq_length = cfg["max_seq"]
        load_s = time.time() - t0

        counts = token_counts(name, model, chunks)
        emb, enc_s = encode_chunks(name, model, chunks, args.batch_size)
        q_start = time.time()
        q_emb = model.encode([cfg["query"] + q["query"] for q in queries],
                             batch_size=args.batch_size, normalize_embeddings=True,
                             convert_to_numpy=True)
        q_s = time.time() - q_start
        scores = q_emb @ emb.T

        lines += [f"--- {name} ({cfg['hf']})",
                  f"load {load_s:.0f}s, encode chunks {enc_s:.0f}s"
                  f"{' (cached)' if enc_s == 0 else ''}, encode queries {q_s:.1f}s, "
                  f"peak RAM {peak_ram_mb():.0f} MB, dim {emb.shape[1]}",
                  f"chunk tokens (own tokenizer, incl. prefix): max {max(counts)}, "
                  f"median {int(np.median(counts))}, > 512: {sum(c > 512 for c in counts)}, "
                  f"> 8192: {sum(c > 8192 for c in counts)}"]
        over = sorted(((c, chunks[i]["chunk_id"]) for i, c in enumerate(counts) if c > 512),
                      reverse=True)
        if over:
            lines.append("  over 512: " + ", ".join(f"{cid} ({c})" for c, cid in over[:15]))

        for setting, form_filter in (("all chunks", False), ("same form only", True)):
            res = evaluate(scores, queries, chunks, form_filter)
            overall = summarise(res)
            summary_rows.append((name, setting, overall))
            lines += ["", f"  [{setting}] overall: {fmt(overall)}"]
            groups = defaultdict(list)
            for r in res:
                groups[("language", r["query"]["language"])].append(r)
                groups[("style", r["query"]["query_style"])].append(r)
            for key in sorted(groups):
                lines.append(f"    {key[0]:8} {key[1]:16} {fmt(summarise(groups[key]))}")
            if not form_filter:
                fails = [r for r in res if r["rank"] != 1]
                picked, seen_lang = [], set()
                for r in fails:     # spread examples across languages
                    if r["query"]["language"] not in seen_lang:
                        picked.append(r)
                        seen_lang.add(r["query"]["language"])
                for r in fails:
                    if len(picked) >= 5:
                        break
                    if r not in picked:
                        picked.append(r)
                lines.append(f"  failures (top-1 not gold): {len(fails)}; examples:")
                for r in picked[:5]:
                    q = r["query"]
                    lines.append(f"    {q['query_id']} [{q['language']}] {q['query']}")
                    lines.append(f"      gold:  {by_id[q['gold_chunk_ids'][0]]['heading_path']}")
                    lines.append(f"      top-1: {by_id[r['ranked'][0]]['heading_path']}"
                                 f"  (gold rank {r['rank'] or '>10'})")
        lines.append("")
        del model

    lines += ["SUMMARY", "-" * 70]
    for name, setting, m in summary_rows:
        lines.append(f"  {name:9} {setting:15} {fmt(m)}")
    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nReport: {REPORT_FILE}")


if __name__ == "__main__":
    main()
