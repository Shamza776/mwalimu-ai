"""Give every extracted figure a caption for search (no LLM).

For each figure in images.jsonl the caption is built from:
  - the nearest caption-like line around it ("The diagram below shows...",
    "Study the set up...", "Fig", "graph", "scheme"), up to 4 blocks before
    or 1 block after the figure;
  - the heading breadcrumb of its note (or of the nearest note);
  - the text-box labels read from the Word drawing (label_text);
  - one or two sentences of the text just before and after it.

Writes back to images.jsonl: caption (the text indexed for search),
caption_line, caption_source (caption_before / caption_after / nearby_text /
labels_only), heading_path, and, when describe_figures.py has described the
figure, ai_description / ai_model / ai_date / ai_generated, and likely_blank
(the description says the picture is empty: a crop that missed the drawing),
and hidden / review_verdict from the visual review (figure_review.jsonl): a
figure whose verdict (after fixes) is blank, bad_crop, duplicate or
not_a_figure is hidden from the figure index and the note view. Re-run after
extract_docx_images.py, describe_figures.py or a review change; it is idempotent.

Usage:
    python scripts/figure_captions.py
"""

import json
import re
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data" / "processed" / "chemistry"
IMAGES_FILE = DATA / "images.jsonl"
BLOCKS_FILE = DATA / "chemistry_blocks.jsonl"
CHUNKS_FILE = DATA / "chemistry_chunks.jsonl"
DESCRIPTIONS_FILE = DATA / "figure_descriptions.jsonl"
REVIEW_FILE = DATA / "figure_review.jsonl"
HIDE_VERDICTS = {"blank", "bad_crop", "duplicate", "not_a_figure"}

CAPTION_RE = re.compile(
    r"\b(diagrams?|fig(?:ure)?\.?|graphs?|sketch|chart|curves?|set[- ]?up|apparatus|"
    r"scheme|flow ?chart|structure|shown below|below shows?|study the|illustrated)\b", re.I)
# The AI description says the picture is (nearly) empty: a PDF crop that missed
# the drawing. Such figures get likely_blank=True and are left out of the
# figure index and the note view until the crop is fixed.
BLANK_RE = re.compile(r"\b(?:completely|entirely) (?:blank|white|empty)|\bis blank\b|"
                      r"blank white|blank rectangular|empty white space", re.I)
BEFORE = 4   # blocks searched before the figure for a caption line
CONTEXT_CHARS = 220


def load_jsonl(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def num(block_id):
    return int(block_id.split("_")[1]) if block_id else None


def first_sentences(text, n_chars=CONTEXT_CHARS, last=False):
    text = " ".join((text or "").split())
    if len(text) <= n_chars:
        return text
    return ("…" + text[-n_chars:]) if last else (text[:n_chars] + "…")


def labels(label_text):
    """'KOH | KOH | Fat/oil | Fat/oil' -> 'KOH, Fat/oil' (text boxes repeat in VML fallbacks)."""
    seen = dict.fromkeys(x.strip() for x in (label_text or "").split("|") if x.strip())
    return ", ".join(seen)


def main():
    images = load_jsonl(IMAGES_FILE)
    blocks = {b["block_id"]: b for b in load_jsonl(BLOCKS_FILE) if b.get("block_id")}
    chunks = load_jsonl(CHUNKS_FILE)
    by_chunk = {c["chunk_id"]: c for c in chunks}
    block_chunk = {num(b): c["chunk_id"] for c in chunks for b in c["source_block_ids"]}
    descriptions = {r["image_id"]: r for r in load_jsonl(DESCRIPTIONS_FILE)}
    review = {r["image_id"]: r.get("verdict_after") or r["verdict"]
              for r in load_jsonl(REVIEW_FILE)}

    def text(i):
        b = blocks.get(f"block_{i:06d}") or {}
        return "" if b.get("block_type") == "table" else (b.get("text") or "").strip()

    def nearest_chunk(i):
        for d in range(0, 40):
            for j in (i - d, i + d):
                if j in block_chunk:
                    return block_chunk[j]
        return None

    stats = Counter()
    for r in images:
        if not r.get("ok"):
            continue
        prev_i = num(r.get("text_block_id")) or num(r.get("prev_block_id"))
        next_i = num(r.get("next_block_id"))
        line, source = None, None
        for i in range(prev_i, prev_i - BEFORE, -1):
            if CAPTION_RE.search(text(i)):
                line, source = text(i), "caption_before"
                break
        if not line and next_i and CAPTION_RE.search(text(next_i)):
            line, source = text(next_i), "caption_after"
        cid = r.get("chunk_id") or nearest_chunk(prev_i)
        heading = by_chunk[cid]["heading_path"] if cid in by_chunk else ""
        lab = labels(r.get("label_text"))
        before = first_sentences(text(prev_i), last=True)
        after = first_sentences(text(next_i)) if next_i else ""
        if not line:
            source = "nearby_text" if (before or after) else "labels_only"
        parts = [f"Figure in: {heading}." if heading else "",
                 f"Caption: {first_sentences(line, 300)}" if line else "",
                 f"Labels: {lab}." if lab else "",
                 f"Text before: {before}" if before and before != line else "",
                 f"Text after: {after}" if after and after != line else ""]
        r["caption"] = " ".join(p for p in parts if p)
        r["caption_line"] = line
        r["caption_source"] = source
        r["heading_path"] = heading
        r["caption_chunk_id"] = cid
        d = descriptions.get(r["image_id"])
        if d:
            r.update(ai_description=d["ai_description"], ai_model=d["model"],
                     ai_date=d["date"], ai_generated=True)
            stats["ai_description"] += 1
        else:
            for k in ("ai_description", "ai_model", "ai_date", "ai_generated"):
                r.pop(k, None)
        r["likely_blank"] = bool(d and BLANK_RE.search(d["ai_description"]))
        stats["likely_blank"] += r["likely_blank"]
        r["review_verdict"] = review.get(r["image_id"])
        r["hidden"] = r["review_verdict"] in HIDE_VERDICTS
        stats["hidden"] += r["hidden"]
        stats[source] += 1
        stats["with_labels"] += bool(lab)

    with IMAGES_FILE.open("w", encoding="utf-8") as f:
        for r in images:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_ok = sum(1 for r in images if r.get("ok"))
    print(f"Captioned {n_ok} figures: {dict(stats)}")


if __name__ == "__main__":
    main()
