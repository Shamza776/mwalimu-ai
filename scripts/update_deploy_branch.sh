#!/usr/bin/env bash
# Refresh the `deploy` branch for Streamlit Community Cloud: master's code plus
# only the runtime data the in-process app needs (master never contains data/
# or storage/). Run from anywhere in the repo, after master is committed:
#
#     scripts/update_deploy_branch.sh          # update + commit + push deploy
#     scripts/update_deploy_branch.sh --no-push
#
# Runtime data copied (force-added; master's .gitignore is not changed):
#   storage/chroma/                              notes + figures vector index
#   storage/keyword/chemistry_bm25.json          note keyword index
#   storage/keyword/chemistry_figures_bm25.json  figure keyword index
#   data/processed/chemistry/chemistry_chunks.jsonl
#   data/processed/chemistry/images.jsonl
#   data/processed/chemistry/images/img_*.png    only figures that can be shown
# Never copied: the booklet DOCX/PDF, raw/intermediate files, eval sets,
# embeddings, storage/chats.sqlite, .env.
set -euo pipefail
PUSH=1
[ "${1:-}" = "--no-push" ] && PUSH=0

ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$ROOT"
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "Commit your changes on master first." >&2; exit 1
fi
PY="$ROOT/.venv/bin/python"
WT="$(mktemp -d "${TMPDIR:-/tmp}/mwalimu-deploy.XXXXXX")"
cleanup() { git -C "$ROOT" worktree remove --force "$WT" 2>/dev/null || true; }
trap cleanup EXIT

if git show-ref --verify --quiet refs/heads/deploy; then
  git worktree add -q "$WT" deploy
  git -C "$WT" merge -q --no-edit master
else
  git worktree add -q -b deploy "$WT" master
fi

# Fresh copies of the runtime data (rsync --delete only inside the worktree).
mkdir -p "$WT/storage/keyword" "$WT/data/processed/chemistry/images"
rsync -a --delete "$ROOT/storage/chroma/" "$WT/storage/chroma/"
cp "$ROOT/storage/keyword/chemistry_bm25.json" "$ROOT/storage/keyword/chemistry_figures_bm25.json" \
   "$WT/storage/keyword/"
cp "$ROOT/data/processed/chemistry/chemistry_chunks.jsonl" \
   "$ROOT/data/processed/chemistry/images.jsonl" "$WT/data/processed/chemistry/"
"$PY" - "$ROOT" "$WT" <<'EOF'
import json, shutil, sys
from pathlib import Path
root, wt = Path(sys.argv[1]), Path(sys.argv[2])
src = root / "data/processed/chemistry"
dst = wt / "data/processed/chemistry/images"
shown = {r["image_id"] for r in map(json.loads, (src / "images.jsonl").open(encoding="utf-8"))
         if r.get("ok") and not r.get("hidden") and not r.get("likely_blank")}
for f in dst.glob("img_*.png"):
    if f.stem not in shown:
        f.unlink()  # a figure that is now hidden (only inside the deploy worktree)
for i in sorted(shown):
    shutil.copy2(src / "images" / f"{i}.png", dst / f"{i}.png")
print(f"{len(shown)} figures")
EOF

cd "$WT"
git add -A
git add -f storage/chroma storage/keyword/chemistry_bm25.json storage/keyword/chemistry_figures_bm25.json \
  data/processed/chemistry/chemistry_chunks.jsonl data/processed/chemistry/images.jsonl \
  data/processed/chemistry/images
# Safety: no secrets, no booklet sources, no chats.
if git ls-files | grep -Eiq '\.env$|chats\.sqlite|\.docx$|\.pdf$|data/raw/'; then
  echo "Refusing: a secret, booklet or chat file is staged." >&2; exit 1
fi
if git grep -Eq 'sk-or-v1-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{30,}' -- . ; then
  echo "Refusing: something that looks like an API key is in the branch." >&2; exit 1
fi
if git diff --cached --quiet; then
  echo "deploy is already up to date."
else
  git commit -q -m "Deploy: runtime data from master $(git -C "$ROOT" rev-parse --short master)"
  echo "Committed: $(git log --oneline -1)"
fi
du -sh --exclude=.git . | sed 's/^/Branch size (files): /'
if [ "$PUSH" = 1 ]; then
  for i in 1 2 3 4; do git push -q -u origin deploy && break || sleep $((i * 5)); done
  echo "Pushed origin/deploy."
fi
