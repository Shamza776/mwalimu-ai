"""Extract diagrams/pictures from the Chemistry DOCX and link them to notes.

The block extractor (extract_docx_blocks.py) skips text-less paragraphs, so
almost every picture and drawn diagram was dropped. This script walks the
DOCX body in the same order (same block_index counting: paragraphs with text
and tables), and collects each run of consecutive visual-only paragraphs
(plus visuals inside text paragraphs) as one figure:

  * a figure with a single PNG/JPG picture -> the picture file itself
  * EMF pictures and drawn diagrams (Word shapes, arrows, text boxes) ->
    cropped from the PDF with pymupdf, between the text of the block before
    and the block after the figure
  * MEDIA_FIGURES: figures whose PDF crop came out blank or clipped (the
    drawing is missing from the PDF) but whose real pictures are in the DOCX
    (found by the visual review, figure_review.jsonl) -> rebuilt from the
    DOCX pictures: raster pictures are joined side by side (or stacked), EMF
    pictures are converted with LibreOffice and trimmed to the drawing

Ids are stable in document order: img_000001, img_000002, ...
Outputs (all under data/, not in git):
  data/processed/chemistry/images/img_NNNNNN.png
  data/processed/chemistry/images.jsonl   one record per figure
and, with --link, adds "image_ids" to chemistry_chunks.jsonl (no other field,
id, count or order changes; no re-embedding needed). Re-run --link after
re-running chunk_chemistry.py.

Resumable: figures whose PNG already exists are not rendered again.

FIGURE_LINK_OVERRIDES puts a figure with a note other than its neighbouring
blocks give (wrong or missing links found by the visual review).

Usage:
    python scripts/extract_docx_images.py            # extract + link
    python scripts/extract_docx_images.py --link     # only (re)link chunks
    python scripts/extract_docx_images.py --recrop img_000011,img_000015
        # re-render only these figures (MEDIA_FIGURES rule), then link
"""

import argparse
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data" / "raw" / "chemistry"
DOCX = RAW / "CHEMISTRY-NOTES-FORM-1-4-BOOKLET-G.docx"
PDF = RAW / "CHEMISTRY-NOTES-FORM-1-4-BOOKLET-G (1).pdf"
DATA = BASE / "data" / "processed" / "chemistry"
BLOCKS = DATA / "chemistry_blocks.jsonl"
CHUNKS = DATA / "chemistry_chunks.jsonl"
IMAGES_DIR = DATA / "images"
IMAGES_FILE = DATA / "images.jsonl"

MAX_WIDTH = 1200     # px; larger pictures are scaled down
CROP_DPI = 150
MIN_CROP_HEIGHT = 40  # pt; smaller gaps are not a figure
MAX_CROP_HEIGHT = 520  # pt; cap so a missed anchor does not grab a whole page

# Figures rebuilt from their DOCX pictures (layout: "row" side by side,
# "column" stacked). Their PDF crop is blank or clipped because the drawing is
# missing from the PDF; the pictures were checked by eye. Figures whose
# pictures need the Word shapes drawn over them to be right (e.g. img_000205,
# img_000206: a Zn/Cu cell template relabelled with shapes) are not here.
MEDIA_FIGURES = {
    "img_000011": "row",     # sublimation, methods 1 and 2
    "img_000015": "row",     # candle burning in a gas jar of air
    "img_000059": "row",     # the periodic table
    "img_000061": "row",     # laboratory preparation of dry carbon(IV) oxide
    "img_000066": "row",     # EMF: detailed Solvay process flow diagram
    "img_000121": "column",  # Haber process flow charts
    "img_000126": "row",     # rhombic and monoclinic sulphur crystal shapes
    "img_000172": "row",     # EMF: temperature against time sketch
    "img_000175": "row",     # EMF: neutralisation temperature graph
    "img_000178": "column",  # EMF: rate results table and 1/t graph
    "img_000187": "row",     # EMF: flowing mercury-cathode cell
    "img_000239": "row",     # energy level diagrams, exothermic and endothermic
}
# image_id -> chunk_id, used instead of the neighbouring-block link
FIGURE_LINK_OVERRIDES = {
    "img_000029": "chem_f1_block_001165",  # steam over heated metal, method 2
    "img_000192": "chem_f4_block_013357",  # blast furnace -> its chemical process note
    "img_000211": "chem_f2_block_001655",  # electrolysis of molten binary salts cell
}
EMF_DPI = 200

NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "wps": "http://schemas.microsoft.com/office/word/2010/wordprocessingShape",
}


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def squash(text):
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


# --- 1. Walk the DOCX ------------------------------------------------------

def walk_docx():
    """Figures in document order, each with the block ids before/after it."""
    from docx import Document
    from docx.oxml.ns import qn
    from docx.text.paragraph import Paragraph

    document = Document(str(DOCX))
    rels = {r.rId: r.target_ref for r in document.part.rels.values()
            if "image" in r.reltype}
    figures, current = [], None
    block_index = 0

    def visuals(p):
        pics = [rels.get(b.get(qn("r:embed"))) for b in p.iter(qn("a:blip"))]
        shapes = len(p.findall(".//" + "{%s}wsp" % NS["wps"]))
        # VML w:pict duplicates the shapes as a fallback; count DrawingML only
        boxes = ["".join(t.text or "" for t in tb.iter(qn("w:t")))
                 for tb in p.iter(qn("w:txbxContent"))]
        return [x for x in pics if x], shapes, [b.strip() for b in boxes if b.strip()]

    def close():
        nonlocal current
        if current:
            current["next_block_id"] = f"block_{block_index + 1:06d}"
            figures.append(current)
            current = None

    for child in document.element.body:
        if child.tag == qn("w:p"):
            pics, shapes, boxes = visuals(child)
            has_text = bool(Paragraph(child, document).text.strip())
            if pics or shapes:
                if current is None:
                    current = {"prev_block_id": f"block_{block_index:06d}" if block_index else None,
                               "pictures": [], "shapes": 0, "labels": [],
                               "in_text_block": False}
                current["pictures"] += pics
                current["shapes"] += shapes
                current["labels"] += boxes
                if has_text:
                    # visual inside a paragraph that is itself a block
                    block_index += 1
                    current["in_text_block"] = True
                    current["text_block_id"] = f"block_{block_index:06d}"
                    current["next_block_id"] = f"block_{block_index + 1:06d}"
                    figures.append(current)
                    current = None
                continue
            if has_text:
                close()
                block_index += 1
        elif child.tag == qn("w:tbl"):
            close()
            block_index += 1
    close()
    return figures, block_index


# --- 2. Render -------------------------------------------------------------

class PdfLocator:
    """Find a block's text in the PDF (searching forward) and crop between blocks."""

    def __init__(self, blocks_by_id, pdf=PDF):
        import pymupdf
        self.pymupdf = pymupdf
        self.doc = pymupdf.open(pdf)
        self.pages = [squash(p.get_text("text")) for p in self.doc]
        self.blocks = blocks_by_id
        self.cursor = 0

    def snippet(self, block_id, end):
        b = self.blocks.get(block_id)
        if not b:
            return None
        if b.get("block_type") == "table":
            cells = [c["text"] for row in b["rows"] for c in row["cells"] if c["text"].strip()]
            text = (cells[-1] if end else cells[0]) if cells else ""
        else:
            text = b.get("text") or ""
        words = text.split()
        part = " ".join(words[-6:] if end else words[:6])
        return part if len(squash(part)) >= 8 else None

    def find_page(self, snippet, start):
        key = squash(snippet)[:40]
        for pno in range(start, len(self.pages)):  # forward only: booklet order
            if key in self.pages[pno]:
                return pno
        return None

    def rect(self, pno, snippet, last):
        """Bounding box of the snippet's words on the page (matched on squashed
        text, so case, spacing and punctuation differences do not matter)."""
        words = self.doc[pno].get_text("words")  # x0, y0, x1, y1, word, ...
        joined, owner = "", []
        for k, w in enumerate(words):
            sq = squash(w[4])
            joined += sq
            owner += [k] * len(sq)
        key = squash(snippet)[-30:] if last else squash(snippet)[:30]
        pos = joined.rfind(key) if last else joined.find(key)
        if not key or pos < 0:
            return None
        hit = words[owner[pos]:owner[pos + len(key) - 1] + 1]
        return self.pymupdf.Rect(min(w[0] for w in hit), min(w[1] for w in hit),
                                 max(w[2] for w in hit), max(w[3] for w in hit))

    def next_prose_top(self, page, top):
        """Top of the first paragraph of running text below `top` (a long text
        block), so a floating figure's crop does not run into the next section."""
        for b in sorted(page.get_text("blocks"), key=lambda b: b[1]):
            if b[1] > top + MIN_CROP_HEIGHT and len(" ".join(b[4].split())) > 90:
                return b[1] - 2
        return page.rect.y1

    def content_right(self, page):
        """Right edge of the page's text (the PDF has a grey comment margin)."""
        xs = [b[2] for b in page.get_text("blocks") if b[4].strip()]
        return min(max(xs) + 12, page.rect.x1) if xs else page.rect.x1 - 20

    def crop(self, fig, out_path):
        prev_s = self.snippet(fig.get("text_block_id") or fig["prev_block_id"], end=True)
        next_s = self.snippet(fig["next_block_id"], end=False)
        p_prev = self.find_page(prev_s, self.cursor) if prev_s else None
        start = p_prev if p_prev is not None else self.cursor
        p_next = self.find_page(next_s, start) if next_s else None
        if p_prev is None and p_next is None:
            return None, "anchor text not found in PDF"
        page_no = p_prev if p_prev is not None else p_next
        self.cursor = page_no
        page = self.doc[page_no]
        top = page.rect.y0 + 36
        if p_prev is not None:
            r = self.rect(p_prev, prev_s, last=True)
            if r:
                top = r.y1 + 2
        bottom = page.rect.y1 - 36
        if p_next == page_no:
            r = self.rect(p_next, next_s, last=False)
            if r and r.y0 > top:
                bottom = r.y0 - 2
        if bottom - top < MIN_CROP_HEIGHT:
            if p_next is not None and p_next != page_no:  # figure at top of next page
                page_no, page = p_next, self.doc[p_next]
                top = page.rect.y0 + 36
                r = self.rect(p_next, next_s, last=False)
                bottom = (r.y0 - 2) if r else top + MAX_CROP_HEIGHT
            if bottom - top < MIN_CROP_HEIGHT:
                return None, "no gap between anchor texts"
        bottom = min(bottom, top + MAX_CROP_HEIGHT, self.next_prose_top(page, top))
        clip = self.pymupdf.Rect(page.rect.x0 + 20, top, self.content_right(page), bottom)
        pix = page.get_pixmap(clip=clip, dpi=CROP_DPI)
        pix.save(str(out_path))
        return {"page": page_no + 1, "clip": [round(v, 1) for v in clip]}, None


def save_picture(zf, target, out_path):
    from PIL import Image
    import posixpath
    name = posixpath.normpath(posixpath.join("word", target))  # "../media/x" -> "media/x"
    with Image.open(io.BytesIO(zf.read(name))) as im:
        im = im.convert("RGBA") if im.mode in ("P", "LA") else im
        if im.width > MAX_WIDTH:
            im = im.resize((MAX_WIDTH, round(im.height * MAX_WIDTH / im.width)))
        im.save(out_path, "PNG", optimize=True)
        return im.width, im.height


def _emf_to_image(data, workdir):
    """EMF/WMF bytes -> PIL image trimmed to the drawing (LibreOffice + pymupdf)."""
    import subprocess
    import tempfile
    import pymupdf
    from PIL import Image
    with tempfile.TemporaryDirectory(dir=workdir) as tmp:
        tmp = Path(tmp)
        (tmp / "in.emf").write_bytes(data)
        subprocess.run(["soffice", "--headless", "--norestore",
                        f"-env:UserInstallation=file://{tmp}/profile",
                        "--convert-to", "pdf", "--outdir", str(tmp), str(tmp / "in.emf")],
                       check=True, capture_output=True, timeout=180)
        with pymupdf.open(tmp / "in.pdf") as doc:
            pix = doc[0].get_pixmap(dpi=EMF_DPI)
            im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    return _trim(im)


def _trim(im, pad=12):
    import numpy as np
    a = np.asarray(im.convert("L"))
    ys, xs = np.where(a < 245)
    if not len(xs):
        return im
    return im.crop((max(xs.min() - pad, 0), max(ys.min() - pad, 0),
                    min(xs.max() + pad, im.width), min(ys.max() + pad, im.height)))


def render_media(zf, targets, out_path, layout="row"):
    """Build one figure from its DOCX pictures (raster and EMF), joined in a row or column."""
    import posixpath
    from PIL import Image
    parts = []
    for target in targets:
        name = posixpath.normpath(posixpath.join("word", target))
        data = zf.read(name)
        if name.lower().endswith((".emf", ".wmf")):
            parts.append(_emf_to_image(data, out_path.parent))
        else:
            with Image.open(io.BytesIO(data)) as im:
                parts.append(im.convert("RGB"))
    gap = 20
    if layout == "row":
        h = min(p.height for p in parts)
        parts = [p.resize((round(p.width * h / p.height), h)) for p in parts]
        canvas = Image.new("RGB", (sum(p.width for p in parts) + gap * (len(parts) - 1), h), "white")
        x = 0
        for p in parts:
            canvas.paste(p, (x, 0))
            x += p.width + gap
    else:
        w = min(p.width for p in parts)
        parts = [p.resize((w, round(p.height * w / p.width))) for p in parts]
        canvas = Image.new("RGB", (w, sum(p.height for p in parts) + gap * (len(parts) - 1)), "white")
        y = 0
        for p in parts:
            canvas.paste(p, (0, y))
            y += p.height + gap
    if canvas.width > MAX_WIDTH:
        canvas = canvas.resize((MAX_WIDTH, round(canvas.height * MAX_WIDTH / canvas.width)))
    canvas.save(out_path, "PNG", optimize=True)
    return canvas.width, canvas.height


def recrop(ids):
    """Re-render only the given figures from their DOCX pictures; other records are untouched."""
    records = load_jsonl(IMAGES_FILE)
    by_id = {r["image_id"]: r for r in records}
    unknown = [i for i in ids if i not in MEDIA_FIGURES or i not in by_id]
    if unknown:
        raise SystemExit(f"Not in MEDIA_FIGURES or images.jsonl: {unknown}")
    with zipfile.ZipFile(DOCX) as zf:
        for i in ids:
            r = by_id[i]
            w, h = render_media(zf, r["docx_media"], IMAGES_DIR / f"{i}.png", MEDIA_FIGURES[i])
            r.update(source="docx_media_render", media_layout=MEDIA_FIGURES[i], ok=True)
            r.pop("pdf", None)
            r.pop("error", None)
            print(f"  {i}: {len(r['docx_media'])} picture(s) -> {w}x{h}")
    with IMAGES_FILE.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def extract():
    blocks = {b["block_id"]: b for b in load_jsonl(BLOCKS) if b.get("block_id")}
    figures, n_blocks = walk_docx()
    if n_blocks != len(blocks):
        raise SystemExit(f"Block count mismatch: walked {n_blocks}, blocks file {len(blocks)}")
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    locator = PdfLocator(blocks)
    records, stats = [], Counter()
    with zipfile.ZipFile(DOCX) as zf:
        for n, fig in enumerate(figures, 1):
            image_id = f"img_{n:06d}"
            out = IMAGES_DIR / f"{image_id}.png"
            rec = {"image_id": image_id, "file": f"images/{image_id}.png",
                   "prev_block_id": fig["prev_block_id"], "next_block_id": fig["next_block_id"],
                   "text_block_id": fig.get("text_block_id"),
                   "docx_media": fig["pictures"], "shape_count": fig["shapes"],
                   "label_text": " | ".join(fig["labels"])[:500]}
            simple = (len(fig["pictures"]) == 1 and not fig["shapes"]
                      and fig["pictures"][0].lower().endswith((".png", ".jpg", ".jpeg")))
            if image_id in MEDIA_FIGURES:
                rec["source"] = "docx_media_render"
                rec["media_layout"] = MEDIA_FIGURES[image_id]
                if not out.exists():
                    try:
                        render_media(zf, fig["pictures"], out, MEDIA_FIGURES[image_id])
                    except Exception as e:  # noqa: BLE001
                        rec["error"] = f"{type(e).__name__}"
            elif simple:
                rec["source"] = "docx_media"
                if not out.exists():
                    try:
                        save_picture(zf, fig["pictures"][0], out)
                    except Exception as e:  # noqa: BLE001
                        rec["error"] = f"{type(e).__name__}"
            else:
                rec["source"] = "pdf_crop"
                if out.exists():
                    rec["pdf"] = "cached"
                else:
                    where, err = locator.crop(fig, out)
                    rec["pdf"] = where
                    if err:
                        rec["error"] = err
            # keep the PDF cursor moving for docx pictures too
            if simple and rec.get("error") is None:
                s = locator.snippet(fig["next_block_id"], end=False)
                p = locator.find_page(s, locator.cursor) if s else None
                if p is not None:
                    locator.cursor = p
            rec["ok"] = out.exists() and "error" not in rec
            stats[(rec["source"], rec["ok"])] += 1
            records.append(rec)
            if n % 50 == 0:
                print(f"  {n}/{len(figures)} figures")
    with IMAGES_FILE.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Figures: {len(records)}  " + "  ".join(
        f"{src} {'ok' if ok else 'failed'}: {n}" for (src, ok), n in sorted(stats.items())))
    return records


# --- 3. Link to chunks -----------------------------------------------------

def link():
    records = [r for r in load_jsonl(IMAGES_FILE) if r.get("ok")]
    chunks = load_jsonl(CHUNKS)
    block_chunk = {b: i for i, c in enumerate(chunks) for b in c["source_block_ids"]}
    linked = {i: [] for i in range(len(chunks))}
    unlinked = 0
    chunk_index = {c["chunk_id"]: i for i, c in enumerate(chunks)}
    for r in records:
        override = FIGURE_LINK_OVERRIDES.get(r["image_id"])
        if override in chunk_index:
            linked[chunk_index[override]].append(r["image_id"])
            r["chunk_id"] = override
            continue
        # the block the figure sits in, else the block before it, else after it
        for bid in (r.get("text_block_id"), r["prev_block_id"], r["next_block_id"]):
            if bid in block_chunk:
                linked[block_chunk[bid]].append(r["image_id"])
                r["chunk_id"] = chunks[block_chunk[bid]]["chunk_id"]
                break
        else:
            unlinked += 1
    for i, c in enumerate(chunks):
        c["image_ids"] = linked[i]
    with CHUNKS.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    all_recs = load_jsonl(IMAGES_FILE)
    by_id = {r["image_id"]: r for r in records}
    with IMAGES_FILE.open("w", encoding="utf-8") as f:
        for r in all_recs:
            r["chunk_id"] = by_id.get(r["image_id"], {}).get("chunk_id")
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with_img = sum(1 for c in chunks if c["image_ids"])
    print(f"Linked {len(records) - unlinked} figures to {with_img} chunks "
          f"({unlinked} not linked: their neighbouring blocks are not in any chunk)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--link", action="store_true", help="only link images.jsonl to chunks")
    parser.add_argument("--recrop", help="comma-separated image ids to re-render (MEDIA_FIGURES)")
    args = parser.parse_args()
    if args.recrop:
        recrop([i.strip() for i in args.recrop.split(",") if i.strip()])
    elif not args.link:
        extract()
    link()


if __name__ == "__main__":
    main()
