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
Answers are streamed word by word. Models are tried Gemini first
(gemini-3.5-flash, gemini-flash-latest, gemini-3.5-flash-lite, with "low"
thinking), then the free OpenRouter models (particle-1, gemma, nemotron,
openrouter/free). A model that has not started answering within 8 s, or
returns 429 / quota, is skipped at once and cools down (60 s, 5 min for a
slow model, 3 h for a used-up daily quota), so the next questions skip it
too. Settings: `MWALIMU_PROVIDER_ORDER` (gemini,openrouter),
`MWALIMU_FIRST_TOKEN_TIMEOUT` (8), `MWALIMU_COOLDOWN_S`, `MWALIMU_SLOW_COOLDOWN_S`,
`MWALIMU_DAILY_COOLDOWN_S`, `MWALIMU_GEMINI_REASONING` (low). The API has
`POST /ask/stream` (NDJSON: meta, tokens, done) next to `POST /ask`.
Questions that the notes clearly do not cover get a fixed English +
Kiswahili reply without an LLM call (threshold `MWALIMU_MIN_SCORE`, default 0.42).

## Figures (diagrams, set-ups, graphs)

Run in this order after the notes are chunked and indexed:

```bash
.venv/bin/python scripts/extract_docx_images.py   # save/crop the booklet figures, link them to notes
.venv/bin/python scripts/describe_figures.py      # optional: free Gemini descriptions (resumable)
.venv/bin/python scripts/figure_captions.py       # captions + merge descriptions, flag blank crops
.venv/bin/python scripts/build_figure_index.py    # figure Chroma collection + figure BM25
.venv/bin/python scripts/eval_figure_search.py    # figure-seeking queries + main 80-query check
```

When a question asks for a picture ("show me the diagram…", "mchoro wa…",
"set up ya…"), search also uses the figure index and the app shows the
matching figure above the sources. AI descriptions are used for search only,
never given to the tutor. `MWALIMU_FIGURE_SEARCH=0` turns figure search off.

Every figure was checked by eye (`data/processed/chemistry/figure_review.jsonl`).
Figures whose drawing is missing from the booklet PDF but present as pictures
in the Word file are rebuilt from those pictures (`MEDIA_FIGURES`,
`--recrop`), and wrong links are corrected with `FIGURE_LINK_OVERRIDES`
(both in `extract_docx_images.py`). Figures reviewed as blank, clipped,
duplicate or not a figure are hidden: they are never shown, and only their
booklet caption is searched.

Hosting notes: see [DEPLOY_STREAMLIT.md](DEPLOY_STREAMLIT.md).

## Topic panel, chat memory, saved chats, quiz

- Picking a Form or topic shows a panel with the topic's subtopics and starter
  questions (booklet revision questions + English/Kiswahili templates, no LLM:
  `scripts/topic_guide.py`, `GET /guide`), plus "Explain this topic" and
  "Quiz me".
- Follow-ups ("why?", "give an example", "eleza zaidi") work: the last 4
  turns go into the prompt, and a follow-up is searched together with the
  previous question (rule-based, `scripts/chat_memory.py`), so the
  "not in notes" check uses the combined question. `POST /ask` takes an
  optional `history`.
- Chats are saved without accounts in `storage/chats.sqlite`
  (`scripts/chat_store.py`), under an anonymous browser id kept in the URL
  (`?sid=`) and a cookie. The sidebar has New chat, past chats and delete.
- "Quiz me" / typing "quiz" or "nipime": 5 multiple-choice questions from the
  topic's notes, written by the free LLM chain as JSON and validated
  (`scripts/quiz.py`, `POST /quiz`), cached per topic and language. Marking
  is done against the answer key, with no LLM.
