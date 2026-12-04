"""Mwalimu AI Chemistry tutor: LangChain RAG over the Chemistry notes.

retriever (hybrid BGE-M3 + BM25, search_chemistry.py) -> notes formatted
under their heading paths -> grounded tutor prompt -> chat model -> text.

LLM providers (keys from .env, never printed):
    OpenRouter  OPENROUTER_API_KEY  model OPENROUTER_MODEL, else a ":free" model
    Gemini      GEMINI_API_KEY      model GEMINI_MODEL, else a free "flash" model
Whichever key exists is used first; the other is the fallback. One LLM call
per question; HTTP 429 (rate limit) is retried with exponential backoff.

Usage:
    python scripts/rag_tutor.py "question" --form 3 [--kinds teaching,question_answer]
                                [-k 5] [--show-context]

Needs: langchain-core, langchain-openai and/or langchain-google-genai.
"""

import argparse
import os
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
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

sys.path.insert(0, str(Path(__file__).resolve().parent))
from search_chemistry import search  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
OPENROUTER_API = "https://openrouter.ai/api/v1"
TEMPERATURE = 0.2
MAX_TRIES = 5          # attempts per provider on HTTP 429
BACKOFF_START = 10     # seconds; doubles each retry


# --- Retriever ---------------------------------------------------------------

class ChemistryRetriever(BaseRetriever):
    """Wraps search_chemistry.search. Set `form` whenever the student's form is known."""

    form: Optional[int] = None
    kinds: Optional[List[str]] = None
    k: int = 5
    mode: Optional[str] = None  # None -> search_chemistry.DEFAULT_MODE (hybrid)

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        hits = search(query, form=self.form, kinds=self.kinds, k=self.k, mode=self.mode)
        return [
            Document(
                page_content=h["text"],
                metadata={
                    "chunk_id": h["chunk_id"],
                    "heading_path": h["heading_path"],
                    "form": h["form_level"],
                    "kind": h["kind"],
                    "has_low_confidence_answer": h["has_low_confidence_answer"],
                    "score": h["score"],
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
        parts.append(f"### [{m['heading_path']}] (Form {m['form']}, {m['kind']}){flag}\n"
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
5. Copy chemical formulas, equations, units and numbers exactly as in the notes.
6. Cite the notes you used as [heading path] after the sentences they support.
7. If a note is marked LOW CONFIDENCE, treat its answer with caution and say it \
should be checked with the teacher.

NOTES:
{context}"""

PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", "{question}")])


# --- LLM providers -----------------------------------------------------------

def _openrouter():
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        return None
    from langchain_openai import ChatOpenAI
    from llm_classify_content import OpenRouter
    model = os.getenv("OPENROUTER_MODEL")
    if not model:
        picker = OpenRouter(key)
        picker.health_check()  # lists models; does not use a chat request
        model = picker.model
    llm = ChatOpenAI(model=model, base_url=OPENROUTER_API, api_key=key,
                     temperature=TEMPERATURE, max_retries=0, timeout=120,
                     default_headers={"X-Title": "Mwalimu AI tutor"})
    return f"openrouter:{model}", llm


def _gemini():
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        return None
    from langchain_google_genai import ChatGoogleGenerativeAI
    from llm_classify_content import Gemini
    model = os.getenv("GEMINI_MODEL")
    if not model:
        picker = Gemini(key)
        picker.health_check()
        model = picker.model
    llm = ChatGoogleGenerativeAI(model=model, google_api_key=key,
                                 temperature=TEMPERATURE, max_retries=0)
    return f"gemini:{model}", llm


def get_llms():
    """[(name, chat_model)] for every provider whose key exists, OpenRouter first."""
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
            llms.append(got)
    if not llms:
        raise SystemExit("No LLM available: set OPENROUTER_API_KEY or GEMINI_API_KEY in .env "
                         "and install langchain-openai / langchain-google-genai")
    return llms


def is_rate_limit(e):
    code = getattr(e, "status_code", None) or getattr(e, "code", None)
    text = str(e)
    return code == 429 or "429" in text or "RESOURCE_EXHAUSTED" in text or "rate limit" in text.lower()


def resilient_llm(llms, used):
    """One call per question; back off on 429; on other errors, try the next provider."""

    def call(prompt_value):
        errors = []
        for name, llm in llms:
            for attempt in range(MAX_TRIES):
                try:
                    reply = llm.invoke(prompt_value)
                    used["model"] = name
                    return reply
                except Exception as e:  # noqa: BLE001 - provider SDKs raise many types
                    if is_rate_limit(e) and attempt < MAX_TRIES - 1:
                        delay = BACKOFF_START * 2 ** attempt
                        print(f"({name}: rate limited, retrying in {delay}s)", file=sys.stderr)
                        time.sleep(delay)
                        continue
                    errors.append(f"{name}: {type(e).__name__}")
                    break
        raise RuntimeError("all LLM providers failed: " + "; ".join(errors))

    return RunnableLambda(call)


# --- Chain -------------------------------------------------------------------

def build_chain(retriever, llms, used):
    """LCEL: {question, form} -> docs -> context -> prompt -> llm -> answer (+ docs)."""
    answer = (
        {"context": itemgetter("docs") | RunnableLambda(format_docs),
         "question": itemgetter("question"),
         "form": itemgetter("form")}
        | PROMPT
        | resilient_llm(llms, used)
        | StrOutputParser()
    )
    return (RunnablePassthrough.assign(docs=itemgetter("question") | retriever)
            .assign(answer=answer))


def ask(question, form=None, kinds=None, k=5, llms=None):
    """Returns {"answer", "sources", "model", "docs", "seconds"}."""
    load_dotenv(BASE / ".env")
    used = {}
    retriever = ChemistryRetriever(form=form, kinds=kinds, k=k)
    chain = build_chain(retriever, llms or get_llms(), used)
    t = time.perf_counter()
    out = chain.invoke({"question": question, "form": form or "1-4"})
    sources = list(dict.fromkeys(d.metadata["heading_path"] for d in out["docs"]))
    return {"answer": out["answer"], "sources": sources, "model": used.get("model"),
            "docs": out["docs"], "seconds": time.perf_counter() - t}


def main():
    parser = argparse.ArgumentParser(description="Ask the Mwalimu AI chemistry tutor")
    parser.add_argument("question")
    parser.add_argument("--form", type=int, choices=[1, 2, 3, 4])
    parser.add_argument("--kinds", help="comma list, e.g. teaching,question_answer")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--show-context", action="store_true")
    args = parser.parse_args()

    kinds = [x.strip() for x in args.kinds.split(",")] if args.kinds else None
    result = ask(args.question, args.form, kinds, args.k)
    if args.show_context:
        print("=== CONTEXT ===\n" + format_docs(result["docs"]) + "\n")
    print(result["answer"])
    print("\nSources:")
    for d in result["docs"]:
        m = d.metadata
        print(f"  - [{m['heading_path']}] {m['chunk_id']}"
              + (" (low-confidence answer)" if m["has_low_confidence_answer"] else ""))
    print(f"\nModel: {result['model']}  |  {result['seconds']:.1f} s")


if __name__ == "__main__":
    main()
