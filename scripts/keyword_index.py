"""BM25 keyword index for Chemistry chunks (pure Python, no extra packages).

Okapi BM25 (k1=1.5, b=0.75) over each chunk's embed_text (heading path +
text). Saved as JSON under storage/keyword/ (gitignored) together with the
chunk id order and the metadata used for filters.

Tokenizer: split on anything that is not a letter, digit or a trailing
charge sign, so chemical formulas stay whole ("H2SO4", "CO2", "Na+",
"SO42-"), then lowercase. Very common English and Kiswahili words are
dropped; no stemming. Adjacent-word pairs ("hydrogen_gas") are indexed as
extra terms so phrases count: "test for hydrogen gas" then prefers a note
about hydrogen gas over one about hydrogen chloride gas.

Usage:
    python scripts/keyword_index.py            # build the index
    python scripts/keyword_index.py "query"    # build if needed, then search
"""

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
CHUNKS_FILE = BASE / "data" / "processed" / "chemistry" / "chemistry_chunks.jsonl"
INDEX_FILE = BASE / "storage" / "keyword" / "chemistry_bm25.json"

K1 = 1.5
B = 0.75
BIGRAMS = True

TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[+-](?![A-Za-z0-9]))?")
STOPWORDS = set("""
a an the and or of to in on at by for from with as is are was were be been being
it its this that these those which what who whom how why when where do does did
can could will would should may might shall not no yes if then than there their
they them he she we you i me my your our us his her so such also into about up
out over under per each any all some more most other only very just
ni na ya wa za la kwa je nini gani aje huwa hii hiyo hizi hizo katika kutoka
kama au pia tu sana ile hiyo kuhusu kati hadi bila ili lakini kwamba yake zake
yao wake ndio ndiyo hapo pale tena nk
""".split())


def tokenize(text):
    tokens = []
    for raw in TOKEN_RE.findall(text or ""):
        tok = raw.lower()
        if len(tok) < 2 and not tok.isdigit():
            continue
        if tok in STOPWORDS:
            continue
        tokens.append(tok)
    return tokens


def terms(text):
    """Index/query terms: tokens plus (if BIGRAMS) adjacent token pairs."""
    toks = tokenize(text)
    if BIGRAMS:
        toks += [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
    return toks


def load_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build():
    chunks = load_jsonl(CHUNKS_FILE)
    docs = [Counter(terms(c["embed_text"])) for c in chunks]
    df = Counter(term for d in docs for term in d)
    index = {
        "k1": K1, "b": B, "bigrams": BIGRAMS,
        "chunk_ids": [c["chunk_id"] for c in chunks],
        "meta": [{"form_level": c.get("form_level"), "topic_id": c.get("topic_id"),
                  "chunk_kind": c.get("chunk_kind")} for c in chunks],
        "doc_len": [sum(d.values()) for d in docs],
        "tf": [dict(d) for d in docs],
        "df": dict(df),
    }
    INDEX_FILE.parent.mkdir(parents=True, exist_ok=True)
    INDEX_FILE.write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    print(f"BM25 index: {len(chunks)} chunks, {len(df)} terms -> {INDEX_FILE}")
    return index


class BM25:
    def __init__(self, index=None):
        if index is None:
            if not INDEX_FILE.exists():
                index = build()
            else:
                index = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
        self.ids = index["chunk_ids"]
        self.meta = index["meta"]
        self.tf = index["tf"]
        self.doc_len = index["doc_len"]
        self.avgdl = sum(self.doc_len) / len(self.doc_len)
        n = len(self.ids)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in index["df"].items()}
        self.k1, self.b = index["k1"], index["b"]
        self.bigrams = index.get("bigrams", False)

    def allowed(self, i, form=None, topic_id=None, kinds=None):
        m = self.meta[i]
        return ((not form or m["form_level"] == int(form))
                and (not topic_id or m["topic_id"] == topic_id)
                and (not kinds or m["chunk_kind"] in kinds))

    def search(self, query, form=None, topic_id=None, kinds=None, k=10):
        query_terms = [t for t in (terms(query) if self.bigrams else tokenize(query))
                       if t in self.idf]
        scores = []
        for i, tf in enumerate(self.tf):
            if not self.allowed(i, form, topic_id, kinds):
                continue
            norm = self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
            s = sum(self.idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + norm)
                    for t in query_terms if t in tf)
            if s > 0:
                scores.append((s, i))
        scores.sort(reverse=True)
        return [(self.ids[i], s) for s, i in scores[:k]]


if __name__ == "__main__":
    idx = build()
    if len(sys.argv) > 1:
        for cid, s in BM25(idx).search(" ".join(sys.argv[1:]), k=5):
            print(f"{s:7.3f}  {cid}")
