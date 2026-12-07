"""Topic panel for the chat: breadcrumb, subtopics and starter questions.

Built from the chunk headings and the booklet's own revision questions, with
no LLM call. Used by the Streamlit UI (in-process mode) and GET /guide (API).

    guide(form=2)                    -> the form's topics + starters
    guide(topic_id="block_005938")   -> the topic's subtopics + starters

Starter questions:
  - up to 3 revision questions from the topic's notes that stand on their own
    (start with What/Why/How/State/Explain/Name..., no "the diagram above",
    no lettered substances, no "the experiment");
  - English and Kiswahili templates from subtopic headings
    ("Explain <subtopic>", "Nieleze kuhusu <subtopic>").
"""

import json
import re
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
CHUNKS_FILE = BASE / "data" / "processed" / "chemistry" / "chemistry_chunks.jsonl"
N_STARTERS = 6

LEAD_RE = re.compile(r"^\s*(?:\(?[0-9ivx]{1,4}[.)]\s*|\(?[a-h]\)\s*|[-•]\s*)+", re.I)
QUESTION_START_RE = re.compile(
    r"^(what|why|how|which|name|state|explain|describe|give|define|distinguish|identify)\b", re.I)
# refers to something the student cannot see, or to an earlier part of the question
CONTEXT_RE = re.compile(
    r"\b(above|below|diagram|table|graph|figure|labell?ed|following|shown|study|step|"
    r"scheme|this|these|those|it|they|them|the reaction|the experiment|the observation|"
    r"the solution|the mixture|the gas|was|were|would|mks?|marks?|observed|observations?|"
    r"resulting|sample|letter|steps?|tube|precipitate|apparatus|balance|end point|"
    r"in place|being|formed|used to react|collected|you|your|then|other|one over|another|similar|the (?:compound|polymer|salt|substance|elements?|molecule|decay series|longest|deflagrating)|per 100g|∆H\d)\b|…|\.\.\.|"
    r"\?.+", re.I)
# the question names something chemical (a substance, process or property)
CHEM_RE = re.compile(
    r"\w+(?:ide|ate|ite|gen|ine|ium|ane|ene|yne|ol|oic)\b|\b(?:acid|base|alkali|salt|metal|"
    r"gas|oxide|ion|atom|molecule|bond|electrolysis|electrolyte|cell|reaction rate|rate|"
    r"equilibrium|energy|enthalpy|half-life|isotope|polymer|soap|detergent|fuel|mole|"
    r"solubility|indicator|ph|element|compound|mixture|separation|distillation|"
    r"filtration|chromatography|sulphur|carbon|nitrogen|ammonia|hydrogen|oxygen|chlorine|"
    r"water|air|combustion|rust|faraday|catalyst|temperature|pressure)s?\b", re.I)
HEADING_LEAD_RE = re.compile(r"^\s*(?:[A-Z][.:]|\(?[0-9ivx]{1,4}[.)]|\(?[a-z]\))\s*", re.I)


def load_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@lru_cache(maxsize=1)
def _chunks():
    return load_jsonl(CHUNKS_FILE)


def clean_heading(h):
    """'C. AMMONIA (NH3)' -> 'Ammonia (NH3)'; '4.Energy changes ...' -> 'Energy changes ...'."""
    h = " ".join((h or "").split())
    for _ in range(2):
        h = HEADING_LEAD_RE.sub("", h).strip()
    h = re.sub(r"\(\s*questions?\s*\)\s*$", "", h, flags=re.I).strip(" .:-")
    if h.isupper():  # keep formulas such as NH3, H2SO4 as they are
        h = " ".join(w if re.search(r"\d", w) else w.lower() for w in h.split())
        h = h[:1].upper() + h[1:]
    return h


def standalone_questions(chunks):
    """Booklet revision questions that make sense without their diagram or stem."""
    out = OrderedDict()
    for c in chunks:
        for line in c["text"].splitlines():
            q = LEAD_RE.sub("", line).strip()
            q = re.sub(r"\s*\(\s*\d\s*mks?\s*\)\s*", " ", q).strip()
            if (25 < len(q) < 130 and QUESTION_START_RE.match(q) and not CONTEXT_RE.search(q)
                    and CHEM_RE.search(q)
                    and not re.search(r"\b[A-Z]\b", q.replace("I ", "")) and not q.endswith(":")):
                q = q.rstrip(" .")
                q += "?" if re.match(r"^(what|why|how|which)\b", q, re.I) and not q.endswith("?") else ""
                q += "." if not q.endswith(("?", ".")) else ""
                out.setdefault(q.lower(), (q, c["chunk_id"]))
    return list(out.values())


def spread(items, n):
    """n items spread evenly through the list (first, middle..., last)."""
    if len(items) <= n:
        return list(items)
    step = (len(items) - 1) / max(n - 1, 1)
    return [items[round(i * step)] for i in range(n)]


def guide(form=None, topic_id=None):
    """{"breadcrumb", "title", "form", "topic_id", "subtopics", "starters"[{text, lang, chunk_id?}]}"""
    chunks = _chunks()
    if topic_id:
        chunks = [c for c in chunks if c.get("topic_id") == topic_id]
        if not chunks:
            return None
        form = int(chunks[0]["form_level"])
        title = clean_heading(chunks[0]["heading_path"].split(" > ")[1])
        subs = list(OrderedDict.fromkeys(clean_heading(c.get("subtopic_heading"))
                                         for c in chunks if c.get("subtopic_heading")))
        subs = [s for s in subs if s and s.lower() != title.lower()]
        breadcrumb = [f"Form {form}", title]
    elif form:
        chunks = [c for c in chunks if int(c["form_level"]) == int(form)]
        title = f"Form {form}"
        subs = list(OrderedDict.fromkeys(clean_heading(c["heading_path"].split(" > ")[1])
                                         for c in chunks if c.get("topic_id")))
        breadcrumb = [title]
    else:
        return None

    starters = []
    questions = standalone_questions(chunks)
    for q, cid in spread(questions, 3):
        starters.append({"text": q, "lang": "en", "chunk_id": cid})
    names = subs or [title]
    for name in spread(names, N_STARTERS - len(starters) - 2):
        starters.append({"text": f"Explain {name} (Form {form}).", "lang": "en"})
    picks = spread(names, 2)
    if picks:
        starters.append({"text": f"Nieleze kuhusu {picks[0]} kwa Kiswahili rahisi.", "lang": "sw"})
    if len(picks) > 1:
        starters.append({"text": f"Ni mambo gani muhimu ya {picks[-1]} ya kukumbuka kwa KCSE?",
                         "lang": "sw"})
    return {"breadcrumb": breadcrumb, "title": title, "form": form, "topic_id": topic_id,
            "subtopics": subs, "starters": starters[:N_STARTERS]}


def main():
    import argparse
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from chemistry_topics import load_topics
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--form", type=int)
    parser.add_argument("--topic")
    parser.add_argument("--all", action="store_true", help="print every topic")
    args = parser.parse_args()
    if args.all:
        for f in load_topics()["forms"]:
            for t in f["topics"]:
                g = guide(topic_id=t["topic_id"])
                print(f"\n## {' › '.join(g['breadcrumb'])}  [{t['topic_id']}]")
                print("   subtopics: " + "; ".join(g["subtopics"][:8]))
                for s in g["starters"]:
                    print(f"   - ({s['lang']}) {s['text']}")
        return
    print(json.dumps(guide(args.form, args.topic), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
