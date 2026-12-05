"""Audit diagrams, graphs and other visuals (read-only).

Counts visuals in the source DOCX (media files, DrawingML pictures, shapes
and charts, VML pictures, OLE objects, equations) and in the PDF (page
images and vector drawings), shows what the extracted blocks keep of them,
and finds blocks / chunks / revision questions whose text points at a
visual that the tutor cannot see ("study the diagram", "the graph below").

Writes data/processed/chemistry/diagram_audit_report.txt.
"""

import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data" / "raw" / "chemistry"
DOCX = RAW / "CHEMISTRY-NOTES-FORM-1-4-BOOKLET-G.docx"
PDF = RAW / "CHEMISTRY-NOTES-FORM-1-4-BOOKLET-G (1).pdf"
DATA = BASE / "data" / "processed" / "chemistry"
BLOCKS = DATA / "chemistry_content_typed_merged.jsonl"
CHUNKS = DATA / "chemistry_chunks.jsonl"
REPORT = DATA / "diagram_audit_report.txt"

# Words that point at a visual. "below"/"above" alone are too common; only
# count them next to a visual noun or a set-up word.
VISUAL_RE = re.compile(
    r"\b(diagram|diagrams|figure|fig\.|graph|graphs|sketch|chart|curve|"
    r"set[- ]?up of apparatus|set[- ]?up|apparatus (?:below|above|shown)|"
    r"(?:shown|drawn|illustrated) (?:below|above)|study the|structure below|"
    r"table below|grid below|cooling curve|heating curve|energy level diagram)\b", re.I)


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def docx_counts(lines):
    with zipfile.ZipFile(DOCX) as z:
        media = [i for i in z.infolist()  # this file keeps images in /media, not word/media
                 if re.match(r"(word/)?media/", i.filename)]
        xml = z.read("word/document.xml").decode("utf-8", errors="replace")
        charts = [n for n in z.namelist() if n.startswith("word/charts/chart")]
        embeddings = [n for n in z.namelist() if n.startswith("word/embeddings/")]
    ext = Counter(Path(i.filename).suffix.lower() for i in media)
    lines.append("DOCX")
    lines.append(f"  media files: {len(media)} ({sum(i.file_size for i in media) / 1e6:.1f} MB) "
                 f"{dict(ext.most_common())}")
    counts = {
        "w:drawing (DrawingML)": xml.count("<w:drawing"),
        "  inline": xml.count("<wp:inline"),
        "  anchored/floating": xml.count("<wp:anchor"),
        "  a:blip (picture fills)": xml.count("<a:blip "),
        "  wps shapes (text boxes, arrows, lines)": xml.count("<wps:wsp"),
        "  wpg groups (shape groups)": xml.count("<wpg:wgp"),
        "  c:chart (Word charts)": xml.count("<c:chart "),
        "w:pict (VML)": xml.count("<w:pict"),
        "  v:imagedata (VML pictures)": xml.count("<v:imagedata"),
        "  v:shape": xml.count("<v:shape "),
        "w:object (OLE)": xml.count("<w:object"),
        "m:oMath (equations)": xml.count("<m:oMath>") + xml.count("<m:oMath "),
    }
    for k, v in counts.items():
        lines.append(f"  {k:42} {v}")
    progids = Counter(re.findall(r'ProgID="([^"]+)"', xml))
    lines.append("  where the visuals sit (body paragraphs vs table cells):")
    lines += ["    " + x for x in visual_locations()]
    lines.append(f"  OLE ProgIDs: {dict(progids)}")
    lines.append(f"  chart parts: {len(charts)}   embedded files: {len(embeddings)}")
    return counts


def visual_locations():
    """How many pictures/shapes sit in text-less body paragraphs (dropped by
    extract_docx_blocks.py), in paragraphs with text, and inside tables."""
    from docx import Document
    from docx.oxml.ns import qn

    body = Document(str(DOCX)).element.body
    out = Counter()
    for child in body:
        if child.tag == qn("w:p"):
            n_pic = len(child.xpath(".//a:blip"))
            n_shape = len(child.xpath(".//w:drawing")) + len(child.xpath(".//w:pict")) - n_pic
            text = "".join(t.text or "" for t in child.iter(qn("w:t"))
                           if not any(a.tag == qn("w:txbxContent") for a in t.iterancestors()))
            where = "text-less paragraph (dropped)" if not text.strip() else "paragraph with text"
            out[f"pictures in {where}"] += n_pic
            out[f"shapes/text boxes in {where}"] += max(n_shape, 0)
        elif child.tag == qn("w:tbl"):
            out["pictures in table cells"] += len(child.xpath(".//a:blip"))
            out["shapes in table cells"] += len(child.xpath(".//w:drawing")) + len(
                child.xpath(".//w:pict")) - len(child.xpath(".//a:blip"))
    return [f"{k:45} {v}" for k, v in sorted(out.items())]


def pdf_counts(lines):
    try:
        import pymupdf
    except ImportError:
        import fitz as pymupdf
    doc = pymupdf.open(PDF)
    imgs, draws, pages_img, pages_draw = 0, 0, 0, 0
    heavy = []
    for page in doc:
        n_img = len(page.get_images(full=True))
        n_draw = len(page.get_drawings())
        imgs += n_img
        draws += n_draw
        pages_img += n_img > 0
        pages_draw += n_draw > 20
        heavy.append((n_img + n_draw / 20, page.number + 1, n_img, n_draw))
    lines.append("\nPDF")
    lines.append(f"  pages: {len(doc)}   page images: {imgs} on {pages_img} pages   "
                 f"vector drawing paths: {draws} (pages with >20 paths: {pages_draw})")
    lines.append("  busiest pages (page: images, vector paths): " + ", ".join(
        f"p{p}: {i}, {d}" for _, p, i, d in sorted(heavy, reverse=True)[:8]))


def main():
    lines = []
    docx_counts(lines)
    pdf_counts(lines)

    records = [r for r in load_jsonl(BLOCKS) if r.get("block_id")]
    by_id = {r["block_id"]: r for r in records}
    chunks = load_jsonl(CHUNKS)
    in_chunk = {b: c["chunk_id"] for c in chunks for b in c["source_block_ids"]}

    visual_blocks = [r for r in records if r.get("block_type") == "paragraph" and any(
        (r.get("visual_elements") or {}).get(k) for k in ("drawings", "pictures",
                                                          "embedded_objects"))]
    textless = [r for r in visual_blocks if not (r.get("text") or "").strip()]
    lines.append("\nEXTRACTED BLOCKS")
    lines.append(f"  paragraph blocks holding a drawing/picture/OLE object: {len(visual_blocks)}"
                 f" ({len(textless)} with no text at all)")
    lines.append(f"  ...of which in a chunk: {sum(r['block_id'] in in_chunk for r in visual_blocks)}"
                 f" (the image itself is never kept; only the block's text, if any)")
    vis_types = Counter(r.get("content_type") for r in visual_blocks)
    lines.append(f"  content_type of those blocks: {dict(vis_types.most_common(6))}")

    # References to a visual in block text
    refs = [r for r in records if r.get("block_type") == "paragraph"
            and VISUAL_RE.search(r.get("text") or "")]
    ref_kinds = Counter(m.group(1).lower() for r in refs
                        for m in [VISUAL_RE.search(r["text"])])
    rq = [r for r in refs if r.get("content_type") == "revision_question"]
    all_rq = [r for r in records if r.get("content_type") == "revision_question"]
    lines.append(f"\n  blocks whose text refers to a visual: {len(refs)}; top cue words: "
                 f"{dict(ref_kinds.most_common(10))}")
    lines.append(f"  revision questions that refer to a visual: {len(rq)} of {len(all_rq)} "
                 f"({100 * len(rq) / max(len(all_rq), 1):.0f}%)")
    near_img = 0
    for r in refs:
        i = r["block_index"]
        if any(by_id.get(f"block_{j:06d}") in visual_blocks for j in range(i - 3, i + 4)):
            near_img += 1
    lines.append(f"  ...of the referring blocks, with an image within 3 blocks: {near_img}")

    chunk_refs = [c for c in chunks if VISUAL_RE.search(c["text"])]
    lines.append(f"\nCHUNKS referring to a visual: {len(chunk_refs)} of {len(chunks)}; by kind: "
                 f"{dict(Counter(c['chunk_kind'] for c in chunk_refs).most_common())}")
    topic = defaultdict(lambda: [0, 0])
    for c in chunks:
        parts = c["heading_path"].split(" > ")
        key = f"F{c['form_level']} {parts[1] if len(parts) > 1 else '?'}"
        topic[key][1] += 1
        if VISUAL_RE.search(c["text"]):
            topic[key][0] += 1
    lines.append("  top 10 topics (chunks referring to a visual / all chunks):")
    for key, (n, tot) in sorted(topic.items(), key=lambda x: -x[1][0])[:10]:
        lines.append(f"    {n:4} / {tot:4}  {key}")
    lines.append("\nExamples (revision questions):")
    for r in rq[:8]:
        lines.append(f"  {r['block_id']}: {r['text'][:110]}")

    text = "\n".join(lines)
    REPORT.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
