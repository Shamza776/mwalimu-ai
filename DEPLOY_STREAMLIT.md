# Deploying to Streamlit Community Cloud (checklist, not done yet)

Measured on 2026-12-05 on the development laptop. Nothing has been deployed.

## How the app runs there

Streamlit Cloud runs one process: `frontend/streamlit_app.py` with
`MWALIMU_API_URL` unset, so the tutor runs in-process (no FastAPI). Retrieval
(BGE-M3, Chroma, BM25, figure index) runs on the app's CPU; the answer comes
from the remote LLMs (OpenRouter, then Gemini).

## Memory (limit about 2.7 GB)

In-process path (tutor + note index + figure index), fp32 BGE-M3:

| stage | RSS |
|---|---|
| import rag_tutor | 61 MB |
| BGE-M3 loaded | 822 MB |
| first query (weights paged in, Chroma + BM25 + figure index loaded) | 2.06 GB |
| after 120+ queries (both evals) | 2.15 GB, peak 2.22 GB |

Streamlit itself adds roughly 100-200 MB, so the app should fit, with about
0.3-0.4 GB to spare. Query encoding takes about 250 ms (median, 4 threads).

int8 dynamic quantization of BGE-M3's Linear layers (query side only) was
measured and **not adopted**:
- RSS went up, not down (peak 2.48 GB vs 2.22 GB): the quantized weights are
  new memory, and the fp32 word-embedding table (about 1 GB, not a Linear
  layer) stays.
- Retrieval moved: same-form R@5 0.975 -> 0.950 (sw 1.00 -> 0.95, sheng
  1.00 -> 0.93), all-forms R@10 0.975 -> 0.925. R@1 went up a little, and the
  lowest top dense score shifted from 0.423 to 0.438, so the 0.42 threshold
  would need re-checking.
- It is about twice as fast (encode about 120 ms vs 250 ms).
So there is no `MWALIMU_INT8` switch; the default encoder is unchanged.

## Files the app needs at runtime

All are gitignored (`data/`, `storage/`), so they are **not** in the repo that
Streamlit Cloud clones. About 44 MB in total:

| path | size |
|---|---|
| `storage/chroma/` (notes + figures collections) | 23.4 MB |
| `storage/keyword/chemistry_bm25.json` | 4.3 MB |
| `storage/keyword/chemistry_figures_bm25.json` | 0.7 MB |
| `data/processed/chemistry/chemistry_chunks.jsonl` | 3.4 MB |
| `data/processed/chemistry/images.jsonl` | 0.4 MB |
| `data/processed/chemistry/images/` (239 PNGs) | 12.1 MB |

The raw booklet, eval sets, reports and other processed files are not needed.
A decision is still open: how these files reach the app (for example a
private download at startup, or a separate deploy branch or repo). They are
never pushed from this repo's `master`.

## Saved chats and quiz cache

Chats (New chat, past chats) and generated quizzes are stored in SQLite at
`storage/chats.sqlite`, keyed by an anonymous browser id (no sign-in). The
Streamlit Cloud disk is ephemeral: the file is lost whenever the app restarts
or redeploys (and after it sleeps), so saved chats and cached quizzes can
reset there. Quizzes are then generated again on first use (one free LLM
call each).

## Model download

BGE-M3 (`BAAI/bge-m3`) is not in the repo. On first start the app downloads
it from Hugging Face: `pytorch_model.bin` 2.27 GB plus tokenizer files, about
2.3 GB. `HF_HUB_OFFLINE` must not be set on Streamlit Cloud. Cold starts
(after the app sleeps) download it again.

## Secrets

Set these in the app's Secrets (TOML) on Streamlit Cloud, not in the repo:

```toml
OPENROUTER_API_KEY = "..."
GEMINI_API_KEY = "..."
```

Top-level secrets are also exported as environment variables, and the tutor
reads keys with `os.getenv`, so no code change is needed. The `.env` file is
only used locally.

## Python and packages

- Python 3.10 (development uses 3.10.12); choose it under Advanced settings.
- `requirements.txt` pins the CPU build of torch through the PyTorch CPU index
  (`--extra-index-url`), which keeps the install small.

## Private repo

The GitHub repo is private. Streamlit Community Cloud can deploy from a private
repo once the GitHub account grants it access to private repos. The deployed
app's own sharing setting (public link or invited viewers) is separate. For a
portfolio link the app has to be public.
