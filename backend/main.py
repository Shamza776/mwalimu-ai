"""Mwalimu AI Chemistry API (FastAPI).

    GET  /health   -> status, chunk count, model names
    GET  /topics   -> forms 1-4 with their topics (topic_id + title)
    GET  /notes/{chunk_id} -> the full source note, breadcrumb, prev/next ids, image ids
    GET  /images/{image_id}.png -> a figure (diagram / set-up / graph) from the booklet
    POST /ask/stream -> same request as /ask; streams NDJSON lines:
                      {"type":"meta", sources, matched_figures, refused, top_score, search_query}
                      {"type":"token", "text"} ... then
                      {"type":"done", answer, model, figures, latency_ms, ttft_ms}
                      or {"type":"error", "detail"}
    GET  /guide?form=&topic_id= -> topic panel: breadcrumb, subtopics, starter questions
    POST /ask      -> {question, form?, topic_id?, show_context?, history?}
                      returns {answer, sources[], model, latency_ms, refused, context?,
                      search_query}; history (optional) = earlier turns
                      [{role: user|assistant, content}], oldest first
    POST /quiz     -> {topic_id? | query?, form?, lang, new} -> 5 multiple-choice
                      questions with the answer key (marking is done by the client)

The BGE-M3 encoder, Chroma collection, BM25 index and LLM clients are
loaded once at startup and reused. Run from the project root:

    .venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000
"""

import json
import re
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "scripts"))

import rag_tutor  # noqa: E402
import search_chemistry  # noqa: E402
from chemistry_notes import get_figure, get_note  # noqa: E402
from chemistry_topics import load_topics, topic_titles  # noqa: E402
import quiz as quiz_mod  # noqa: E402
from topic_guide import guide as topic_guide  # noqa: E402

STATE = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    t = time.perf_counter()
    search_chemistry.get_model()
    search_chemistry.get_collection()
    search_chemistry.get_bm25()
    STATE["llms"] = rag_tutor.get_llms()
    STATE["topics"] = load_topics()
    STATE["topic_titles"] = topic_titles(STATE["topics"])
    STATE["startup_s"] = round(time.perf_counter() - t, 1)
    yield
    STATE.clear()


# Native OpenTelemetry off: we do not export telemetry, and with the installed
# opentelemetry-api its request logger call fails (TypeError -> HTTP 500).
app = FastAPI(title="Mwalimu AI - KCSE Chemistry tutor", version="0.1.0", lifespan=lifespan,
              telemetry={"tracing": False, "metrics": False, "logs": False})
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=20000)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    form: Optional[int] = Field(None, ge=1, le=4)
    topic_id: Optional[str] = None
    show_context: bool = False
    history: List[Turn] = Field(default_factory=list, max_length=40)


class Source(BaseModel):
    chunk_id: str
    form: Optional[int]
    topic: Optional[str]
    heading: str
    score: float
    low_confidence_answer: bool = False
    image_ids: List[str] = []


class MatchedFigure(BaseModel):
    image_id: str
    chunk_id: Optional[str] = None
    heading: str = ""
    caption: Optional[str] = None  # the booklet's own caption line
    url: str


class AskResponse(BaseModel):
    answer: str
    sources: List[Source]
    model: Optional[str]
    latency_ms: int
    refused: bool
    top_score: Optional[float] = None
    context: Optional[str] = None
    figures: List[str] = []  # figure ids the answer refers to
    # figures matching a request for a diagram ("show me the set-up..."), best first
    matched_figures: List[MatchedFigure] = []
    search_query: Optional[str] = None  # what was searched (a follow-up joined to the last question)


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


class Note(BaseModel):
    chunk_id: str
    form: Optional[int]
    kind: Optional[str]
    heading_path: str
    breadcrumb: List[str]
    topic: Optional[str]
    subtopic: Optional[str]
    section: Optional[str]
    text: str
    has_low_confidence_answer: bool = False
    image_ids: List[str] = []
    prev_chunk_id: Optional[str]
    next_chunk_id: Optional[str]


@app.get("/notes/{chunk_id}", response_model=Note)
def note(chunk_id: str):
    found = get_note(chunk_id)
    if found is None:
        raise HTTPException(status_code=404, detail=f"no note {chunk_id!r}")
    return found


IMAGES_DIR = BASE / "data" / "processed" / "chemistry" / "images"


@app.get("/images/{image_id}.png")
def image(image_id: str):
    if not re.fullmatch(r"img_\d{6}", image_id):
        raise HTTPException(status_code=404, detail="bad image id")
    path = IMAGES_DIR / f"{image_id}.png"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"no image {image_id}")
    return FileResponse(path, media_type="image/png")


def matched_figure(image_id):
    f = get_figure(image_id) or {}
    return MatchedFigure(image_id=image_id, chunk_id=f.get("chunk_id"),
                         heading=f.get("heading_path") or "", caption=f.get("caption"),
                         url=f"/images/{image_id}.png")


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    t = time.perf_counter()
    try:
        res = rag_tutor.ask(req.question.strip(), form=req.form, topic_id=req.topic_id,
                            llms=STATE["llms"], history=[t.model_dump() for t in req.history])
    except RuntimeError as e:  # all LLM providers failed (e.g. rate limits)
        raise HTTPException(status_code=503, detail=str(e)) from None
    sources = [Source(chunk_id=d.metadata["chunk_id"], form=d.metadata["form"],
                      topic=STATE["topic_titles"].get(d.metadata.get("topic_id")),
                      heading=d.metadata["heading_path"], score=d.metadata["score"],
                      low_confidence_answer=d.metadata["has_low_confidence_answer"],
                      image_ids=d.metadata.get("image_ids") or [])
               for d in res["docs"]]
    return AskResponse(answer=res["answer"], sources=sources, model=res["model"],
                       latency_ms=int((time.perf_counter() - t) * 1000),
                       refused=res["refused"], top_score=res["top_score"],
                       figures=res["figures"],
                       matched_figures=[matched_figure(i) for i in res.get("matched_figures", [])],
                       search_query=res.get("search_query"),
                       context=rag_tutor.format_docs(res["docs"]) if req.show_context else None)


@app.post("/ask/stream")
def ask_stream(req: AskRequest):
    t = time.perf_counter()
    res = rag_tutor.ask_stream(req.question.strip(), form=req.form, topic_id=req.topic_id,
                               llms=STATE["llms"], history=[x.model_dump() for x in req.history])
    sources = [Source(chunk_id=d.metadata["chunk_id"], form=d.metadata["form"],
                      topic=STATE["topic_titles"].get(d.metadata.get("topic_id")),
                      heading=d.metadata["heading_path"], score=d.metadata["score"],
                      low_confidence_answer=d.metadata["has_low_confidence_answer"],
                      image_ids=d.metadata.get("image_ids") or []).model_dump()
               for d in res["docs"]]

    def lines():
        yield json.dumps({"type": "meta", "sources": sources, "refused": res["refused"],
                          "top_score": res["top_score"], "search_query": res["search_query"],
                          "matched_figures": [matched_figure(i).model_dump()
                                              for i in res["matched_figures"]]}) + "\n"
        parts = []
        try:
            for text in res["stream"]:
                parts.append(text)
                yield json.dumps({"type": "token", "text": text}, ensure_ascii=False) + "\n"
        except RuntimeError as e:  # all LLM providers failed
            yield json.dumps({"type": "error", "detail": str(e)}) + "\n"
            return
        answer = "".join(parts)
        used = res["used"]
        yield json.dumps({"type": "done", "answer": answer, "model": used.get("model"),
                          "figures": rag_tutor.figures_in(answer),
                          "latency_ms": int((time.perf_counter() - t) * 1000),
                          "ttft_ms": int(used["ttft"] * 1000) if used.get("ttft") else None,
                          "attempts": used.get("attempts") or []}, ensure_ascii=False) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson")


@app.get("/guide")
def guide(form: Optional[int] = None, topic_id: Optional[str] = None):
    found = topic_guide(form=form, topic_id=topic_id)
    if found is None:
        raise HTTPException(status_code=404, detail="give a known form or topic_id")
    return found


class QuizRequest(BaseModel):
    topic_id: Optional[str] = None
    query: Optional[str] = Field(None, max_length=500)  # e.g. "quiz me on acids"
    form: Optional[int] = Field(None, ge=1, le=4)
    lang: Literal["en", "sw"] = "en"
    new: bool = False


@app.post("/quiz")
def quiz(req: QuizRequest):
    topic_id = req.topic_id or quiz_mod.resolve_topic(req.query, req.form)
    if not topic_id or topic_id not in STATE["topic_titles"]:
        raise HTTPException(status_code=422, detail="pick a topic for the quiz")
    try:
        return quiz_mod.make_quiz(topic_id, req.lang, STATE["llms"], new=req.new)
    except RuntimeError as e:  # LLM providers failed or no valid questions
        raise HTTPException(status_code=503, detail=str(e)) from None
