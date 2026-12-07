# Deploying to Streamlit Community Cloud

Measured on 2026-12-05 on the development laptop. The app is deployed from
the `deploy` branch (master's code + the runtime data); see "Step by step".

## Step by step (share.streamlit.io)

1. Go to https://share.streamlit.io and sign in with GitHub (the account that
   owns `Shamza776/mwalimu-ai`). If asked, allow Streamlit to access private
   repositories.
2. Click **Create app** → **Deploy a public app from GitHub** (or "Yup, I have
   an app").
3. Fill in:
   - Repository: `Shamza776/mwalimu-ai`
   - Branch: `deploy`
   - Main file path: `frontend/streamlit_app.py`
   - App URL: pick a name, e.g. `mwalimu-ai`
4. Click **Advanced settings**:
   - Python version: **3.11** (Streamlit Cloud offers 3.11 and newer; 3.12 and 3.13 also resolve)
   - Secrets: paste (with your own keys between the quotes):

     ```toml
     OPENROUTER_API_KEY = ""
     GEMINI_API_KEY = ""
     ```
5. Click **Deploy**. The first start installs the packages and downloads the
   BGE-M3 model (2.3 GB), so it takes several minutes. When the page shows
   "Mwalimu AI · KCSE Chemistry", ask a question to test.
6. To share it: the app's **Share** button; make it public for a portfolio link.

### Updating the deployed app later

After changing code (or rebuilding the notes/indexes) and committing on master:

```bash
scripts/update_deploy_branch.sh
```

It merges master into `deploy`, refreshes the runtime data files, checks that
no key, booklet or chat file is included, commits and pushes. Streamlit Cloud
redeploys automatically when `deploy` changes.

## How the app runs there

Streamlit Cloud runs one process: `frontend/streamlit_app.py` with
`MWALIMU_API_URL` unset, so the tutor runs in-process (no FastAPI). Retrieval
(BGE-M3, Chroma, BM25, figure index) runs on the app's CPU; the answer comes
from the remote LLMs (Gemini first, then OpenRouter), streamed word by word.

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
They reach the app through the `deploy` branch only
(`scripts/update_deploy_branch.sh`); they are never pushed to `master`.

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
2.3 GB. `search_chemistry.py` only switches to offline mode when the model is
already cached, so do not set `HF_HUB_OFFLINE` in the app's settings. Cold
starts (after the app sleeps) download it again.

## Secrets

Set these in the app's Secrets (TOML) on Streamlit Cloud, not in the repo:

```toml
OPENROUTER_API_KEY = "..."
GEMINI_API_KEY = "..."
```

The app copies top-level secrets into environment variables at start
(`secrets_to_env()` in `frontend/streamlit_app.py`), where the tutor reads them. The `.env` file is
only used locally.

## Python and packages

- Python 3.11 on Streamlit Cloud (it offers 3.11 and newer); development uses
  3.10.12. Checked 2026-12-07: every pin in `requirements.txt` resolves with its
  dependencies to Linux x86_64 wheels for Python 3.11, 3.12 and 3.13 (pip dry run, 148
  packages, torch 2.14.1+cpu, no GPU packages); no pin had to change. Choose
  the version under Advanced settings; if the app was deployed with another
  version, delete and redeploy it to change the Python version.
  Streamlit Cloud does not read `runtime.txt`, so there is none.
- `requirements.txt` pins the CPU build of torch through the PyTorch CPU index
  (`--extra-index-url`), which keeps the install small.

## Private repo

The GitHub repo is private. Streamlit Community Cloud can deploy from a private
repo once the GitHub account grants it access to private repos. The deployed
app's own sharing setting (public link or invited viewers) is separate. For a
portfolio link the app has to be public.
