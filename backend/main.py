"""Mwalimu AI Chemistry API (FastAPI).

    GET  /health   -> status, chunk count, model names
    GET  /topics   -> forms 1-4 with their topics (topic_id + title)
    POST /ask      -> {question, form?, topic_id?, show_context?}
                      returns {answer, sources[], model, latency_ms, refused, context?}

The BGE-M3 encoder, Chroma collection, BM25 index and LLM clients are
loaded once at startup and reused. Run from the project root:

    .venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000
"""

import json
import sys
import time
from collections import Counter, defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "scripts"))

import rag_tutor  # noqa: E402
import search_chemistry  # noqa: E402

CHUNKS_FILE = BASE / "data" / "processed" / "chemistry" / "chemistry_chunks.jsonl"

STATE = {}


def load_topics():
    """{form: [{topic_id, title, chunks}]} from the chunk metadata (heading_path level 2)."""
    titles = defaultdict(Counter)
    with CHUNKS_FILE.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            c = json.loads(line)
            if not c.get("topic_id"):
                continue
            parts = c["heading_path"].split(" > ")
            titles[(c["form_level"], c["topic_id"])][parts[1] if len(parts) > 1 else "?"] += 1
    forms = defaultdict(list)
    for (form, topic_id), counter in sorted(titles.items()):
        forms[form].append({"topic_id": topic_id, "title": counter.most_common(1)[0][0],
                            "chunks": sum(counter.values())})
    return {"forms": [{"form": f, "topics": forms[f]} for f in sorted(forms)]}


@asynccontextmanager
async def lifespan(app: FastAPI):
    t = time.perf_counter()
    search_chemistry.get_model()
    search_chemistry.get_collection()
    search_chemistry.get_bm25()
    STATE["llms"] = rag_tutor.get_llms()
    STATE["topics"] = load_topics()
    STATE["topic_titles"] = {t["topic_id"]: t["title"]
                             for f in STATE["topics"]["forms"] for t in f["topics"]}
    STATE["startup_s"] = round(time.perf_counter() - t, 1)
    yield
    STATE.clear()


app = FastAPI(title="Mwalimu AI - KCSE Chemistry tutor", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    form: Optional[int] = Field(None, ge=1, le=4)
    topic_id: Optional[str] = None
    show_context: bool = False


class Source(BaseModel):
    chunk_id: str
    form: Optional[int]
    topic: Optional[str]
    heading: str
    score: float
    low_confidence_answer: bool = False


class AskResponse(BaseModel):
    answer: str
    sources: List[Source]
    model: Optional[str]
    latency_ms: int
    refused: bool
    top_score: Optional[float] = None
    context: Optional[str] = None


@app.get("/health")
def health():
    return {"status": "ok",
            "chunks": search_chemistry.get_collection().count(),
            "embedding_model": search_chemistry.MODEL,
            "llms": [name for name, _ in STATE.get("llms", [])],
            "min_dense_score": rag_tutor.MIN_DENSE_SCORE,
            "startup_s": STATE.get("startup_s")}


@app.get("/topics")
def topics():
    return STATE["topics"]


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    t = time.perf_counter()
    try:
        res = rag_tutor.ask(req.question.strip(), form=req.form, topic_id=req.topic_id,
                            llms=STATE["llms"])
    except RuntimeError as e:  # all LLM providers failed (e.g. rate limits)
        raise HTTPException(status_code=503, detail=str(e)) from None
    sources = [Source(chunk_id=d.metadata["chunk_id"], form=d.metadata["form"],
                      topic=STATE["topic_titles"].get(d.metadata.get("topic_id")),
                      heading=d.metadata["heading_path"], score=d.metadata["score"],
                      low_confidence_answer=d.metadata["has_low_confidence_answer"])
               for d in res["docs"]]
    return AskResponse(answer=res["answer"], sources=sources, model=res["model"],
                       latency_ms=int((time.perf_counter() - t) * 1000),
                       refused=res["refused"], top_score=res["top_score"],
                       context=rag_tutor.format_docs(res["docs"]) if req.show_context else None)
