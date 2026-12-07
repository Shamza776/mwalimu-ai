"""Mwalimu AI Chemistry tutor: LangChain RAG over the Chemistry notes.

retriever (hybrid BGE-M3 + BM25, search_chemistry.py) -> notes formatted
under their heading paths -> grounded tutor prompt -> chat model -> text.

LLM providers (keys from .env, never printed):
    OpenRouter  OPENROUTER_API_KEY  free models DEFAULT_FREE_MODELS, in order
                                    (or OPENROUTER_MODELS="a,b,c" / OPENROUTER_MODEL)
    Gemini      GEMINI_API_KEY      DEFAULT_GEMINI_MODELS in order (or GEMINI_MODELS /
                                    GEMINI_MODEL)
OpenRouter models are tried first, Gemini last. A 429 (rate limit) moves to
the next model at once; only when all are limited does it wait and retry.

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
import re
import sys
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
MAX_TRIES = 5          # attempts per provider on HTTP 429
BACKOFF_START = 10     # seconds; doubles each retry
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
    return [(f"gemini:{model}",
             ChatGoogleGenerativeAI(model=model, google_api_key=key,
                                    temperature=TEMPERATURE, max_retries=0))
            for model in gemini_models(key)]


def get_llms():
    """[(name, chat_model)] in fallback order.

    Default: particle-1 -> gemma -> Gemini models -> nemotron -> openrouter/free
    (OpenRouter models listed in OPENROUTER_AFTER_GEMINI go after Gemini).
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
    late_ids = [m.strip() for m in (os.getenv("OPENROUTER_AFTER_GEMINI") or "").split(",")
                if m.strip()] or OPENROUTER_AFTER_GEMINI
    late = {f"openrouter:{m}" for m in late_ids}
    llms = ([x for x in llms if x[0].startswith("openrouter:") and x[0] not in late]
            + [x for x in llms if x[0].startswith("gemini:")]
            + [x for x in llms if x[0] in late])
    if not llms:
        raise SystemExit("No LLM available: set OPENROUTER_API_KEY or GEMINI_API_KEY in .env "
                         "and install langchain-openai / langchain-google-genai")
    return llms


def is_rate_limit(e):
    code = getattr(e, "status_code", None) or getattr(e, "code", None)
    text = str(e)
    return code == 429 or "429" in text or "RESOURCE_EXHAUSTED" in text or "rate limit" in text.lower()


def resilient_llm(llms, used):
    """Try the models in order; a 429 moves on to the next model at once.

    When every remaining model is rate limited, wait (10, 20, 40 s...) and go
    round again, up to MAX_TRIES rounds. A model that fails for another reason
    is dropped for this question. Only one model answers each question.
    """

    def call(prompt_value):
        errors, live = [], list(llms)
        for attempt in range(MAX_TRIES):
            limited = []
            for name, llm in live:
                try:
                    reply = llm.invoke(prompt_value)
                    used["model"] = name
                    return reply
                except Exception as e:  # noqa: BLE001 - provider SDKs raise many types
                    if is_rate_limit(e):
                        print(f"({name}: rate limited, trying the next model)", file=sys.stderr)
                        limited.append((name, llm))
                    else:
                        errors.append(f"{name}: {type(e).__name__}")
            live = limited
            if not live or attempt == MAX_TRIES - 1:
                break
            delay = BACKOFF_START * 2 ** attempt
            print(f"(all models rate limited; waiting {delay}s)", file=sys.stderr)
            time.sleep(delay)
        errors += [f"{name}: rate limited" for name, _ in live]
        raise RuntimeError("all LLM providers failed: " + "; ".join(errors))

    return RunnableLambda(call)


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
            "search_query": search_query}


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
