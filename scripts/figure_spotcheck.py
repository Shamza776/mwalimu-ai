"""Make an HTML contact sheet to check figure-to-note links by eye.

Picks N random linked figures (fixed seed) and shows each picture next to
the note it is linked to and the text just before/after it in the booklet.
Output: data/processed/chemistry/figure_spotcheck.html (self-contained).

Usage:
    python scripts/figure_spotcheck.py [-n 30] [--seed 7] [--copy-to DIR]
"""

import argparse
import base64
import html
import json
import random
import shutil
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data" / "processed" / "chemistry"
OUT = DATA / "figure_spotcheck.html"


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("-n", type=int, default=30)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--copy-to", help="also copy the sheet to this folder")
    args = parser.parse_args()

    images = [r for r in load_jsonl(DATA / "images.jsonl") if r.get("ok") and r.get("chunk_id")]
    chunks = {c["chunk_id"]: c for c in load_jsonl(DATA / "chemistry_chunks.jsonl")}
    blocks = {b["block_id"]: b for b in load_jsonl(DATA / "chemistry_blocks.jsonl")
              if b.get("block_id")}
    pick = sorted(random.Random(args.seed).sample(images, min(args.n, len(images))),
                  key=lambda r: r["image_id"])

    def btext(bid):
        b = blocks.get(bid) or {}
        if b.get("block_type") == "table":
            return "[table]"
        return (b.get("text") or "")[:160]

    rows = []
    for k, r in enumerate(pick, 1):
        img = base64.b64encode((DATA / r["file"]).read_bytes()).decode()
        c = chunks[r["chunk_id"]]
        where = (f"PDF page {r['pdf']['page']}" if isinstance(r.get("pdf"), dict)
                 else "DOCX picture")
        rows.append(f"""
<section>
  <div class="img"><img src="data:image/png;base64,{img}" alt="{r['image_id']}"></div>
  <div class="txt">
    <h2>{k}. {r['image_id']} <small>{r['source']} · {where}</small></h2>
    <p class="before">Before: {html.escape(btext(r['prev_block_id']))}</p>
    <p class="after">After: {html.escape(btext(r['next_block_id']))}</p>
    <p class="path">Linked note: <b>{html.escape(c['heading_path'])}</b> ({c['chunk_id']})</p>
    <pre>{html.escape(c['text'][:600])}{'…' if len(c['text']) > 600 else ''}</pre>
    <p class="check">☐ correct note &nbsp; ☐ wrong note &nbsp; ☐ bad crop (cut / extra text)</p>
  </div>
</section>""")
    page = f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Figure spot-check</title><style>
body{{font-family:system-ui,sans-serif;margin:16px;background:#fafafa;color:#222}}
section{{display:flex;flex-wrap:wrap;gap:16px;background:#fff;border:1px solid #ddd;
border-radius:8px;padding:12px;margin:12px 0}}
.img{{flex:1 1 320px;max-width:520px}} .img img{{max-width:100%;border:1px solid #eee}}
.txt{{flex:2 1 360px}} h2{{font-size:16px;margin:0 0 6px}} small{{color:#777;font-weight:normal}}
pre{{white-space:pre-wrap;font-size:12px;background:#f4f4f4;padding:8px;border-radius:4px}}
.before,.after{{font-size:13px;color:#555;margin:2px 0}} .check{{font-size:14px}}
</style></head><body>
<h1>Figure spot-check ({len(pick)} of {len(images)} linked figures, seed {args.seed})</h1>
<p>For each figure: is it linked to the right note, and is the picture complete
(no missing parts, no unrelated text)?</p>
{''.join(rows)}
</body></html>"""
    OUT.write_text(page, encoding="utf-8")
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")
    if args.copy_to:
        dest = Path(args.copy_to) / OUT.name
        shutil.copyfile(OUT, dest)  # copyfile: no chmod (fails on /mnt/c)
        print(f"Copied to {dest}")


if __name__ == "__main__":
    main()
