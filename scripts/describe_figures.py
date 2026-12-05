"""Describe the booklet figures with a free Gemini vision model (resumable).

For each extracted figure (images.jsonl, ok=True) asks Gemini for a short,
factual English description of what is drawn (apparatus, labels, axes).
The descriptions are AI-generated and are used only to help search find
figures; they are never given to the tutor as facts.

Checkpoint: data/processed/chemistry/figure_descriptions.jsonl, one line per
described figure (image_id, ai_description, model, date, ai_generated).
Figures already in it are skipped, so the script can be stopped and run again.
A 429 moves to the next model; when every model has hit its daily quota the
script stops cleanly ("run again tomorrow"). figure_captions.py merges the
descriptions into images.jsonl.

Usage:
    python scripts/describe_figures.py [--limit N] [--sleep 4] [--ids img_000001,...]
"""

import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data" / "processed" / "chemistry"
IMAGES_FILE = DATA / "images.jsonl"
CHUNKS_FILE = DATA / "chemistry_chunks.jsonl"
OUT = DATA / "figure_descriptions.jsonl"

# Free-tier vision models, tried in order. flash-lite first so the tutor
# keeps most of the gemini-3.5-flash quota. Override: DESCRIBE_MODELS="a,b".
MODELS = ["gemini-3.5-flash-lite", "gemini-flash-latest", "gemini-3.5-flash"]

PROMPT = """This picture is a figure from a Kenyan KCSE secondary-school chemistry booklet.
It appears in the section: {section}
Describe only what is drawn, factually, in plain English, in at most 80 words:
the apparatus or diagram type, the labels you can read, axes and their labels if it
is a graph, and what the figure shows. Use the section name only to name the subject.
Do not invent values, labels or steps you cannot see. Plain text, one paragraph,
no markdown, no LaTeX."""


def load_jsonl(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def is_429(err):
    text = str(err)
    return "429" in text or "RESOURCE_EXHAUSTED" in text


def is_daily(err):
    text = str(err).lower()
    return "perday" in text or "per day" in text or "daily" in text


def clean(text):
    return " ".join(text.replace("**", "").replace("* ", "").split())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--limit", type=int, help="describe at most N figures this run")
    parser.add_argument("--sleep", type=float, default=4.0, help="seconds between calls")
    parser.add_argument("--ids", help="comma list of image ids (default: all)")
    args = parser.parse_args()

    from dotenv import load_dotenv
    load_dotenv(BASE / ".env")
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise SystemExit("GEMINI_API_KEY is not set in .env")
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=key)
    models = [m.strip() for m in (os.getenv("DESCRIBE_MODELS") or "").split(",")
              if m.strip()] or list(MODELS)
    sections = {c["chunk_id"]: c["heading_path"] for c in load_jsonl(CHUNKS_FILE)}
    done = {r["image_id"] for r in load_jsonl(OUT)}
    todo = [r for r in load_jsonl(IMAGES_FILE) if r.get("ok") and r["image_id"] not in done]
    if args.ids:
        wanted = set(args.ids.split(","))
        todo = [r for r in todo if r["image_id"] in wanted]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(done)} already described, {len(todo)} to do, models {models}", flush=True)

    exhausted = set()
    n_ok = n_fail = 0
    for i, rec in enumerate(todo, 1):
        img = (DATA / rec["file"]).read_bytes()
        section = sections.get(rec.get("chunk_id")) or "Chemistry"
        prompt = PROMPT.format(section=section)
        text = model = None
        for attempt in range(3):
            live = [m for m in models if m not in exhausted]
            if not live:
                break
            for m in live:
                try:
                    r = client.models.generate_content(
                        model=m, contents=[types.Part.from_bytes(data=img, mime_type="image/png"),
                                           prompt])
                    text, model = clean(r.text or ""), m
                    break
                except Exception as err:  # noqa: BLE001 - report and try the next model
                    if is_429(err):
                        if is_daily(err):
                            exhausted.add(m)
                            print(f"  {m}: daily quota reached", flush=True)
                        continue
                    print(f"  {rec['image_id']} {m}: {str(err)[:160]}", flush=True)
            if text:
                break
            time.sleep(20 * (attempt + 1))  # all models busy: back off
        if len(exhausted) == len(models):
            print("All models hit their daily quota: stopping. Run again tomorrow "
                  "(already-described figures are kept).", flush=True)
            break
        if not text:
            n_fail += 1
            print(f"[{i}/{len(todo)}] {rec['image_id']} failed (will retry next run)", flush=True)
            continue
        with OUT.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"image_id": rec["image_id"], "ai_description": text,
                                "model": model, "date": dt.date.today().isoformat(),
                                "ai_generated": True}, ensure_ascii=False) + "\n")
        n_ok += 1
        print(f"[{i}/{len(todo)}] {rec['image_id']} {model}: {text[:90]}", flush=True)
        time.sleep(args.sleep)
    total = len(load_jsonl(OUT))
    n_all = sum(1 for r in load_jsonl(IMAGES_FILE) if r.get("ok"))
    print(f"Done this run: {n_ok} described, {n_fail} failed. "
          f"Total described {total} of {n_all}.", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
