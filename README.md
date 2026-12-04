# Mwalimu AI

A KCSE (8-4-4) tutor for Kenyan secondary school students, answering in
English, Kiswahili or Sheng from the class notes. Chemistry (Forms 1-4) is
the first subject.

Pipeline: notes → chunks → BGE-M3 embeddings in ChromaDB + BM25 keyword
index → hybrid search → LangChain RAG tutor (OpenRouter or Gemini).

## Run the prototype

Setup (once): put `OPENROUTER_API_KEY` (and/or `GEMINI_API_KEY`) in `.env`,
install `requirements.txt` into `.venv`, then build the indexes:

```bash
.venv/bin/python scripts/build_chroma_index.py
.venv/bin/python scripts/keyword_index.py
```

Ask from the command line:

```bash
.venv/bin/python scripts/rag_tutor.py "Describe the fountain experiment for ammonia." --form 3
.venv/bin/python scripts/rag_tutor.py "Who won the 2022 World Cup?" --dry-run   # no LLM call
```

API (FastAPI):

```bash
.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/ask -H 'Content-Type: application/json' \
     -d '{"question": "State Boyle'"'"'s law.", "form": 3}'
```

Chat UI (Streamlit), on its own or in front of the API:

```bash
.venv/bin/streamlit run frontend/streamlit_app.py                                  # in-process
MWALIMU_API_URL=http://127.0.0.1:8000 .venv/bin/streamlit run frontend/streamlit_app.py  # via the API
```

Evaluation:

```bash
.venv/bin/python scripts/eval_chroma_retrieval.py      # retrieval: dense vs BM25 vs hybrid
.venv/bin/python scripts/eval_answers.py --limit 5     # answers: key-point coverage, refusals
```

Notes: the first question takes about a minute while BGE-M3 loads (about
2 GB of RAM once it is running). `data/` and `storage/` are not in git, so
a deployment needs the chunks file and the indexes copied over or rebuilt.
Free LLM tiers are rate-limited; the tutor waits and retries on HTTP 429.
Questions that the notes clearly do not cover get a fixed English +
Kiswahili reply without an LLM call (threshold `MWALIMU_MIN_SCORE`, default 0.42).
