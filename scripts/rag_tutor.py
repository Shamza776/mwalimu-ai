"""Mwalimu AI Chemistry tutor: LangChain RAG over the Chemistry notes.

retriever (hybrid BGE-M3 + BM25, search_chemistry.py) -> notes formatted
under their heading paths -> grounded tutor prompt -> chat model -> text.

LLM providers (keys from .env, never printed):
    OpenRouter  OPENROUTER_API_KEY  free models DEFAULT_FREE_MODELS, in order
                                    (or OPENROUTER_MODELS="a,b,c" / OPENROUTER_MODEL)
    Gemini      GEMINI_API_KEY      DEFAULT_GEMINI_MODELS in order (or GEMINI_MODELS /
                                    GEMINI_MODEL)
Gemini models are tried first, then the OpenRouter free models (order:
env MWALIMU_PROVIDER_ORDER="gemini,openrouter"). Answers are streamed. A
model that gives no first token within MWALIMU_FIRST_TOKEN_TIMEOUT seconds
(8), or answers 429 / quota, is skipped at once and "cools down" (60 s; a
daily quota a few hours), so later questions do not wait on it again. Only
when every model is cooling down does it wait. Once tokens have started, that
model finishes the answer.

"Not in notes" shortcut: if the best dense (BGE-M3 cosine) match is below
MIN_DENSE_SCORE, a fixed English + Kiswahili reply is returned and the LLM
is not called. The threshold was calibrated on the 80 retrieval-eval queries
(lowest in-domain top-1 score 0.423) and 18 off-topic queries; override with
env MWALIMU_MIN_SCORE, or switch the check off with --no-shortcut.

Usage:
    python scripts/rag_tutor.py "question" --form 3 [--kinds teaching,question_answer]
                                [-k 5] [--show-context] [--dry-run] [--no-shortcut]

Needs: langchain-core, langchain-openai and/or langchain-google-genai.
"""

import argparse
import os
import queue
import re
import sys
import threading
import time
from operator import itemgetter
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv

# No LangSmith tracing: student questions and notes must not leave the machine
# except in the one LLM request.
for _var in ("LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING", "LANGCHAIN_TRACING"):
    os.environ[_var] = "false"

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableBranch, RunnableLambda, RunnablePassthrough

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chat_memory import recent_history, standalone_query  # noqa: E402
from chemistry_notes import get_figure, get_note  # noqa: E402
from search_chemistry import search  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
OPENROUTER_API = "https://openrouter.ai/api/v1"
TEMPERATURE = 0.2
MAX_TRIES = 5          # rounds over the models when all are rate limited
BACKOFF_START = 10     # seconds; doubles each retry
# Fast fallback (seconds; env overrides)
FIRST_TOKEN_TIMEOUT = float(os.getenv("MWALIMU_FIRST_TOKEN_TIMEOUT") or 8)
COOLDOWN_S = float(os.getenv("MWALIMU_COOLDOWN_S") or 60)            # after a 429
DAILY_COOLDOWN_S = float(os.getenv("MWALIMU_DAILY_COOLDOWN_S") or 3 * 3600)  # daily quota used up
SLOW_COOLDOWN_S = float(os.getenv("MWALIMU_SLOW_COOLDOWN_S") or 300)  # no first token in time
ERROR_COOLDOWN_S = 600   # other errors (model removed, bad request...)
STREAM_IDLE_TIMEOUT = 90  # once streaming, max seconds between tokens
MAX_WAIT_S = 90           # longest wait when every model is cooling down
MIN_DENSE_SCORE = float(os.getenv("MWALIMU_MIN_SCORE") or 0.42)

NOT_IN_NOTES = (
    "Sorry, I could not find this in my KCSE Chemistry notes, so I won't guess. "
    "Please ask me a Form 1-4 Chemistry question.\n\n"
    "Samahani, sijapata jibu la swali hili kwenye notes zangu za Kemia ya KCSE, "
    "kwa hivyo sitabahatisha. Tafadhali niulize swali la Kemia (Kidato cha 1-4)."
)


# --- Retriever ---------------------------------------------------------------

class ChemistryRetriever(BaseRetriever):
    """Wraps search_chemistry.search. Set `form` whenever the student's form is known."""

    form: Optional[int] = None
    topic_id: Optional[str] = None
    kinds: Optional[List[str]] = None
    k: int = 5
    mode: Optional[str] = None  # None -> search_chemistry.DEFAULT_MODE (hybrid)

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        hits = search(query, form=self.form, topic_id=self.topic_id, kinds=self.kinds,
                      k=self.k, mode=self.mode)
        return [
            Document(
                page_content=h["text"],
                metadata={
                    "chunk_id": h["chunk_id"],
                    "heading_path": h["heading_path"],
                    "form": h["form_level"],
                    "kind": h["kind"],
                    "has_low_confidence_answer": h["has_low_confidence_answer"],
                    "topic_id": h["topic_id"],
                    "score": h["score"],
                    "dense_top_score": h["dense_top_score"],
                    "image_ids": (get_note(h["chunk_id"]) or {}).get("image_ids") or [],
                    # figures of this note that match a "show me the diagram" question
                    "matched_figures": h.get("matched_figures") or [],
                },
            )
            for h in hits
        ]


def format_docs(docs):
    if not docs:
        return "(no notes found)"
    parts = []
    for d in docs:
        m = d.metadata
        flag = ("\nNOTE: an answer in this note is marked LOW CONFIDENCE "
                "(may be incomplete or wrongly matched) - use it with caution."
                if m.get("has_low_confidence_answer") else "")
        figs = ("\nFigures with this note: " + ", ".join(f"[Figure {i}]" for i in m["image_ids"])
                if m.get("image_ids") else "")
        for i in m.get("matched_figures") or []:  # booklet caption only, never AI text
            cap = (get_figure(i) or {}).get("caption")
            figs += (f"\n[Figure {i}] matches the student's request for a figure"
                     + (f' (booklet caption: "{cap}")' if cap else "") + ".")
        parts.append(f"### [{m['heading_path']}] (Form {m['form']}, {m['kind']}){flag}{figs}\n"
                     f"{d.page_content.strip()}")
    return "\n\n".join(parts)


# --- Prompt ------------------------------------------------------------------

SYSTEM = """You are Mwalimu AI, a patient Kenyan chemistry teacher helping a Form {form} \
student prepare for KCSE (8-4-4 syllabus).

Rules:
1. Answer ONLY from the NOTES below. Do not add facts that are not in the notes.
2. If the notes do not contain the answer, say clearly that it is not in your \
chemistry notes (in the student's language) and do not guess. Questions that are \
not about chemistry are also not in the notes.
3. Explain step by step, simply, the way a good Kenyan teacher would; use familiar \
Kenyan examples only where they help and do not change the chemistry.
4. Reply in the student's language: English -> English; Kiswahili -> Kiswahili; \
Sheng or mixed English-Kiswahili -> simple mixed English-Kiswahili.
   Use standard KCSE Kiswahili chemistry terms; students may write Sheng or mixed \
language, and replying in the same register is fine; if unsure of a Kiswahili term, \
keep the English term.
5. Copy chemical formulas, equations, units and numbers exactly as in the notes.
6. Cite the notes you used as [heading path] after the sentences they support.
7. If a note is marked LOW CONFIDENCE, treat its answer with caution and say it \
should be checked with the teacher.
8. Some notes list figures (diagrams, set-ups, graphs) as [Figure img_...]. The student \
will see them. When one helps, refer to it with the same marker, e.g. "see [Figure \
img_000011]". You cannot see the figures: describe only what the note text says. \
If the student asks for a diagram and a figure "matches the student's request", \
point to that figure first.
9. Earlier messages of this conversation come before the student's new message. Use them \
only to understand follow-ups ("why?", "give an example", "eleza zaidi"); the facts \
still come only from the NOTES.

NOTES:
{context}"""

PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM),
                                           MessagesPlaceholder("history", optional=True),
                                           ("human", "{question}")])


# --- LLM providers -----------------------------------------------------------

# Free OpenRouter models tried in this order (override: OPENROUTER_MODELS="a,b,c" in
# .env; OPENROUTER_MODEL, if set, goes first). Chosen 2026-12-04 from the public
# /models list: general chat models with >= 200k context, not music/vision/tool-only
# or tiny ones. The router "openrouter/free" is the last resort.
DEFAULT_FREE_MODELS = [
    "particle-ai/particle-1:free",             # tested: grounded, good Kiswahili
    "google/gemma-4-31b-it:free",              # strong multilingual open model
    "nvidia/nemotron-3-ultra-550b-a55b:free",  # large general model
    "openrouter/free",                         # OpenRouter's free-model router
]
# Tried only after the Gemini models (override: OPENROUTER_AFTER_GEMINI="a,b").
# nemotron gave wrong Kiswahili terms in the 2026-12-04 eval ("kuchoma" for
# melting, "changamoto" for compound), so it moved behind Gemini.
OPENROUTER_AFTER_GEMINI = ["nvidia/nemotron-3-ultra-550b-a55b:free", "openrouter/free"]


def openrouter_models(key):
    """Configured model list, minus any that OpenRouter no longer lists."""
    wanted = [m.strip() for m in (os.getenv("OPENROUTER_MODELS") or "").split(",") if m.strip()]
    wanted = wanted or list(DEFAULT_FREE_MODELS)
    if os.getenv("OPENROUTER_MODEL"):
        wanted.insert(0, os.getenv("OPENROUTER_MODEL"))
    wanted = list(dict.fromkeys(wanted))
    try:
        from llm_classify_content import http_json
        listed = {m["id"] for m in http_json(OPENROUTER_API + "/models",
                                             {"Authorization": f"Bearer {key}"}).get("data", [])}
        available = [m for m in wanted if m in listed]
        return available or wanted
    except Exception:  # noqa: BLE001 - listing is only a filter
        return wanted


def _openrouter():
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        return None
    from langchain_openai import ChatOpenAI
    return [(f"openrouter:{model}",
             ChatOpenAI(model=model, base_url=OPENROUTER_API, api_key=key,
                        temperature=TEMPERATURE, max_retries=0, timeout=120,
                        default_headers={"X-Title": "Mwalimu AI tutor"}))
            for model in openrouter_models(key)]


# Gemini free-tier models tried in order (override: GEMINI_MODELS="a,b" in .env;
# GEMINI_MODEL, if set, goes first). Checked 2026-12-05 with one tiny call each:
# these answer on the free tier; gemini-omni-1.2-flash (the alphabetical "latest"
# the old picker chose) returns 429 at once, gemini-2.5-flash is retired (404).
DEFAULT_GEMINI_MODELS = ["gemini-3.5-flash", "gemini-flash-latest", "gemini-3.5-flash-lite"]


def gemini_models(key):
    wanted = [m.strip() for m in (os.getenv("GEMINI_MODELS") or "").split(",") if m.strip()]
    wanted = wanted or list(DEFAULT_GEMINI_MODELS)
    if os.getenv("GEMINI_MODEL"):
        wanted.insert(0, os.getenv("GEMINI_MODEL"))
    wanted = list(dict.fromkeys(wanted))
    try:
        from llm_classify_content import http_json
        listed = {m["name"].split("/", 1)[-1] for m in http_json(
            "https://generativelanguage.googleapis.com/v1beta/models?pageSize=200",
            {"x-goog-api-key": key}).get("models", [])}
        return [m for m in wanted if m in listed] or wanted
    except Exception:  # noqa: BLE001 - listing is only a filter
        return wanted


def _gemini():
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        return None
    from langchain_google_genai import ChatGoogleGenerativeAI
    # "low" thinking: first words in ~2.5 s instead of ~5 s (2026-12-07 test);
    # MWALIMU_GEMINI_REASONING=default keeps the model's own setting.
    level = os.getenv("MWALIMU_GEMINI_REASONING") or "low"
    effort = {} if level == "default" else {"reasoning_effort": level}
    return [(f"gemini:{model}",
             ChatGoogleGenerativeAI(model=model, google_api_key=key, timeout=120,
                                    temperature=TEMPERATURE, max_retries=0, **effort))
            for model in gemini_models(key)]


def get_llms():
    """[(name, chat_model)] in fallback order.

    Default (MWALIMU_PROVIDER_ORDER="gemini,openrouter"): Gemini models, then
    particle-1 -> gemma -> nemotron -> openrouter/free. With
    "openrouter,gemini" the old order is used (OpenRouter models listed in
    OPENROUTER_AFTER_GEMINI go after Gemini).
    """
    load_dotenv(BASE / ".env")
    llms = []
    for make in (_openrouter, _gemini):
        try:
            got = make()
        except ImportError as e:
            print(f"(skipping {make.__name__[1:]}: {e.name} not installed)", file=sys.stderr)
            continue
        except Exception as e:  # model listing failed
            print(f"(skipping {make.__name__[1:]}: {type(e).__name__})", file=sys.stderr)
            continue
        if got:
            llms.extend(got if isinstance(got, list) else [got])
    gemini = [x for x in llms if x[0].startswith("gemini:")]
    openrouter = [x for x in llms if x[0].startswith("openrouter:")]
    order = [p.strip() for p in (os.getenv("MWALIMU_PROVIDER_ORDER") or "gemini,openrouter").split(",")]
    if order and order[0] == "openrouter":
        late_ids = [m.strip() for m in (os.getenv("OPENROUTER_AFTER_GEMINI") or "").split(",")
                    if m.strip()] or OPENROUTER_AFTER_GEMINI
        late = {f"openrouter:{m}" for m in late_ids}
        llms = ([x for x in openrouter if x[0] not in late] + gemini
                + [x for x in openrouter if x[0] in late])
    else:
        llms = gemini + openrouter
    if not llms:
        raise SystemExit("No LLM available: set OPENROUTER_API_KEY or GEMINI_API_KEY in .env "
                         "and install langchain-openai / langchain-google-genai")
    return llms


def is_rate_limit(e):
    code = getattr(e, "status_code", None) or getattr(e, "code", None)
    text = str(e)
    return code == 429 or "429" in text or "RESOURCE_EXHAUSTED" in text or "rate limit" in text.lower()


# Models that just failed are skipped until their cool-down ends. Shared by all
# questions in this process (the API server, or the Streamlit app).
_cooling = {}
_cooling_lock = threading.Lock()


def is_daily_quota(e):
    text = str(e)
    return bool(re.search(r"per ?day|PerDay|daily|free-models-per-day", text, re.I))


def retry_after(e):
    """Seconds the provider asks us to wait (Gemini retryDelay), or None."""
    m = re.search(r"retry(?:_?delay|Delay| in)['\"]?\s*[:=]?\s*['\"]?(\d+(?:\.\d+)?)\s*s", str(e))
    return float(m.group(1)) if m else None


def cool_down(name, seconds, reason):
    with _cooling_lock:
        _cooling[name] = (time.time() + seconds, reason)


def cooling(name):
    """(seconds left, reason) if the model is cooling down, else None."""
    with _cooling_lock:
        until, reason = _cooling.get(name, (0, None))
    left = until - time.time()
    return (left, reason) if left > 0 else None


def chunk_text(chunk):
    """Text of a streamed chunk; Gemini may send a list of parts (thinking parts skipped)."""
    content = getattr(chunk, "content", chunk)
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) and p.get("type", "text") == "text"
                       else (p if isinstance(p, str) else "") for p in content)
    return content or ""


def stream_llm(llms, prompt_value, used):
    """Stream the answer from the first model that starts in time; yields text.

    Per model: wait at most FIRST_TOKEN_TIMEOUT s for the first token. A 429 /
    quota error or a timeout moves to the next model at once and puts the
    model in a cool-down, so the next questions skip it. Once tokens have
    started, that model finishes the answer. used gets "model", "ttft" (s to
    the first token of the whole answer) and "attempts" [{model, outcome, s}].
    """
    attempts = used.setdefault("attempts", [])
    start = time.perf_counter()
    errors = []
    for _ in range(MAX_TRIES):
        live = [(n, m) for n, m in llms if not cooling(n)]
        if not live:
            wait = min(cooling(n)[0] for n, _ in llms if cooling(n)) if any(
                cooling(n) for n, _ in llms) else 0
            if wait > MAX_WAIT_S:
                break
            print(f"(all models cooling down; waiting {wait:.0f}s)", file=sys.stderr)
            attempts.append({"model": "(all)", "outcome": f"wait {wait:.0f}s", "s": round(wait, 1)})
            time.sleep(max(wait, 1))
            continue
        for name, llm in live:
            if cooling(name):
                continue
            t0 = time.perf_counter()
            q, stop = queue.Queue(), threading.Event()

            def worker(llm=llm, q=q, stop=stop):
                try:
                    for chunk in llm.stream(prompt_value):
                        if stop.is_set():
                            return
                        q.put(("tok", chunk_text(chunk)))
                    q.put(("end", None))
                except Exception as e:  # noqa: BLE001 - provider SDKs raise many types
                    q.put(("err", e))

            threading.Thread(target=worker, daemon=True).start()
            kind, val = "timeout", None
            while True:
                left = FIRST_TOKEN_TIMEOUT - (time.perf_counter() - t0)
                if left <= 0:
                    break
                try:
                    kind, val = q.get(timeout=left)
                except queue.Empty:
                    kind = "timeout"
                    break
                if kind != "tok" or val:
                    break
            spent = round(time.perf_counter() - t0, 1)
            if kind == "timeout":
                stop.set()
                cool_down(name, SLOW_COOLDOWN_S, "slow")
                attempts.append({"model": name, "outcome": "no first token", "s": spent})
                print(f"({name}: no first token in {FIRST_TOKEN_TIMEOUT:.0f}s, trying the next model)",
                      file=sys.stderr)
                continue
            if kind == "err":
                if is_rate_limit(val):
                    daily = is_daily_quota(val)
                    secs = DAILY_COOLDOWN_S if daily else (retry_after(val) or COOLDOWN_S)
                    cool_down(name, secs, "daily quota" if daily else "rate limit")
                    outcome = "daily quota" if daily else "429"
                    quota = ", ".join(re.findall(r"quota(?:Id|Value|Metric)\W+([\w./:-]+)", str(val)))
                    print(f"({name}: {outcome}{' [' + quota + ']' if quota else ''}, cooling "
                          f"{secs:.0f}s, trying the next model)", file=sys.stderr)
                else:
                    cool_down(name, ERROR_COOLDOWN_S, type(val).__name__)
                    outcome = type(val).__name__
                    print(f"({name}: {outcome}: {str(val)[:200]}, trying the next model)",
                          file=sys.stderr)
                    errors.append(f"{name}: {outcome}")
                attempts.append({"model": name, "outcome": outcome, "s": spent, "detail": str(val)[:300]})
                continue
            if kind == "end":  # finished without any text
                attempts.append({"model": name, "outcome": "empty answer", "s": spent})
                errors.append(f"{name}: empty answer")
                continue
            used["model"] = name
            used["ttft"] = round(time.perf_counter() - start, 2)
            yield val
            while True:
                try:
                    kind, val = q.get(timeout=STREAM_IDLE_TIMEOUT)
                except queue.Empty:
                    kind, val = "err", TimeoutError("stream stalled")
                if kind == "tok":
                    if val:
                        yield val
                    continue
                if kind == "err":  # tokens already shown: finish with what we have
                    yield "\n\n(…the answer was cut off; please ask again.)"
                    errors.append(f"{name}: stopped mid-answer ({type(val).__name__})")
                break
            attempts.append({"model": name, "outcome": "ok", "s": round(time.perf_counter() - t0, 1),
                             "ttft": round(spent, 1)})
            used["total"] = round(time.perf_counter() - start, 2)
            return
    cooling_now = [f"{n}: {cooling(n)[1]}" for n, _ in llms if cooling(n)]
    raise RuntimeError("all LLM providers failed: " + "; ".join(errors + cooling_now))


def resilient_llm(llms, used):
    """Runnable: prompt -> AIMessage, via stream_llm (same fast fallback, not streamed)."""
    from langchain_core.messages import AIMessage
    return RunnableLambda(lambda prompt_value: AIMessage(
        content="".join(stream_llm(llms, prompt_value, used))))


# --- Chain -------------------------------------------------------------------

def top_score(docs):
    scores = [d.metadata.get("dense_top_score") for d in docs]
    scores = [x for x in scores if x is not None]
    return max(scores) if scores else None


def is_weak(docs, min_score=MIN_DENSE_SCORE):
    """True when nothing relevant was retrieved (no docs, or best cosine too low)."""
    if not docs:
        return True
    best = top_score(docs)
    return best is not None and best < min_score


def build_chain(retriever, llms, used, shortcut=True):
    """LCEL: {question, search_query, history, form} -> docs -> context -> prompt -> llm
    -> answer (+ docs). Retrieval uses search_query (the question, or for a
    follow-up the question joined to the previous one: chat_memory.py).

    With shortcut=True, weak retrieval returns NOT_IN_NOTES without an LLM call.
    """
    answer = (
        {"context": itemgetter("docs") | RunnableLambda(format_docs),
         "question": itemgetter("question"),
         "history": itemgetter("history"),
         "form": itemgetter("form")}
        | PROMPT
        | resilient_llm(llms, used)
        | StrOutputParser()
    )
    if shortcut:
        answer = RunnableBranch(
            (lambda x: is_weak(x["docs"]), RunnableLambda(lambda _: NOT_IN_NOTES)),
            answer)
    return (RunnablePassthrough.assign(docs=itemgetter("search_query") | retriever)
            .assign(answer=answer))


def ask(question, form=None, kinds=None, k=5, llms=None, topic_id=None,
        shortcut=True, dry_run=False, history=None):
    """Returns {"answer", "sources", "model", "docs", "seconds", "refused", "top_score",
    "figures" (ids the answer cites), "matched_figures" (ids matching a request
    for a diagram; shown first by the UI), "search_query" (what was searched)}.

    llms: from get_llms() (pass it in to reuse across questions).
    dry_run: retrieve only; answer is None and no LLM is called.
    history: earlier turns [{"role": "user"|"assistant", "content"}], oldest
    first; the last 4 turns go into the prompt, and a follow-up is searched
    together with the previous question.
    """
    load_dotenv(BASE / ".env")
    used = {}
    retriever = ChemistryRetriever(form=form, topic_id=topic_id, kinds=kinds, k=k)
    search_query = standalone_query(question, history)
    t = time.perf_counter()
    if dry_run:
        out = {"docs": retriever.invoke(search_query), "answer": None}
    else:
        chain = build_chain(retriever, get_llms() if llms is None else llms, used, shortcut)
        out = chain.invoke({"question": question, "search_query": search_query,
                            "history": recent_history(history), "form": form or "1-4"})
    sources = list(dict.fromkeys(d.metadata["heading_path"] for d in out["docs"]))
    refused = shortcut and is_weak(out["docs"])
    return {"answer": out["answer"], "sources": sources,
            "model": used.get("model") or ("none (not in notes)" if refused else None),
            "docs": out["docs"], "seconds": time.perf_counter() - t,
            "refused": refused, "top_score": top_score(out["docs"]),
            "figures": figures_in(out["answer"]),
            "matched_figures": [] if refused else matched_figures(out["docs"]),
            "search_query": search_query,
            "ttft": used.get("ttft"), "attempts": used.get("attempts") or []}


def ask_stream(question, form=None, kinds=None, k=5, llms=None, topic_id=None,
               shortcut=True, history=None):
    """Like ask(), but the answer is streamed: returns at once (after retrieval)
    with {"stream" (yields text), "docs", "refused", "top_score",
    "matched_figures", "search_query", "retrieval_s", "used"}. After the stream
    ends, used has "model", "ttft" and "attempts". Same retriever, prompt,
    "not in notes" shortcut and model order as ask().
    """
    load_dotenv(BASE / ".env")
    used = {}
    llms = get_llms() if llms is None else llms
    retriever = ChemistryRetriever(form=form, topic_id=topic_id, kinds=kinds, k=k)
    search_query = standalone_query(question, history)
    t = time.perf_counter()
    docs = retriever.invoke(search_query)
    retrieval_s = time.perf_counter() - t
    refused = shortcut and is_weak(docs)
    if refused:
        used["model"] = "none (not in notes)"
        stream = iter([NOT_IN_NOTES])
    else:
        prompt_value = PROMPT.invoke({"context": format_docs(docs), "question": question,
                                      "history": recent_history(history), "form": form or "1-4"})
        stream = stream_llm(llms, prompt_value, used)
    return {"stream": stream, "docs": docs, "refused": refused, "top_score": top_score(docs),
            "matched_figures": [] if refused else matched_figures(docs),
            "search_query": search_query, "retrieval_s": round(retrieval_s, 3), "used": used}


FIGURE_RE = re.compile(r"img_\d{6}")


def matched_figures(docs):
    """Figure ids that match a "show me the diagram" question, best note first."""
    return list(dict.fromkeys(i for d in docs for i in d.metadata.get("matched_figures") or []))


def figures_in(answer):
    """Figure ids the answer refers to, in order, without repeats."""
    return list(dict.fromkeys(FIGURE_RE.findall(answer or "")))


def main():
    parser = argparse.ArgumentParser(description="Ask the Mwalimu AI chemistry tutor")
    parser.add_argument("question")
    parser.add_argument("--form", type=int, choices=[1, 2, 3, 4])
    parser.add_argument("--kinds", help="comma list, e.g. teaching,question_answer")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--show-context", action="store_true")
    parser.add_argument("--dry-run", action="store_true",
                        help="retrieve and show the not-in-notes decision; no LLM call")
    parser.add_argument("--no-shortcut", action="store_true",
                        help="always call the LLM, even when retrieval is weak")
    args = parser.parse_args()

    kinds = [x.strip() for x in args.kinds.split(",")] if args.kinds else None
    result = ask(args.question, args.form, kinds, args.k, shortcut=not args.no_shortcut,
                 dry_run=args.dry_run, llms=[] if args.dry_run else None)
    if args.show_context:
        print("=== CONTEXT ===\n" + format_docs(result["docs"]) + "\n")
    print(f"Top dense score: {result['top_score']}  (threshold {MIN_DENSE_SCORE})"
          f"  -> {'NOT IN NOTES (no LLM call)' if result['refused'] else 'answer'}")
    if args.dry_run:
        print("(dry run: LLM not called)")
    else:
        print(result["answer"])
    print("\nSources:")
    for d in result["docs"]:
        m = d.metadata
        print(f"  - [{m['heading_path']}] {m['chunk_id']}"
              + (" (low-confidence answer)" if m["has_low_confidence_answer"] else ""))
    print(f"\nModel: {result['model']}  |  {result['seconds']:.1f} s")


if __name__ == "__main__":
    main()
