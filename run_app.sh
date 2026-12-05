#!/usr/bin/env bash
# Start / stop / check the Mwalimu AI prototype (API on :8000, UI on :8501).
#   ./run_app.sh start | stop | status
# Logs: logs/api.log, logs/ui.log. UI: http://localhost:8501
set -u
cd "$(dirname "$0")"
mkdir -p logs
export HF_HUB_OFFLINE=1

case "${1:-status}" in
  start)
    setsid nohup .venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000 \
      > logs/api.log 2>&1 < /dev/null &
    MWALIMU_API_URL=http://127.0.0.1:8000 setsid nohup .venv/bin/streamlit run \
      frontend/streamlit_app.py --server.address localhost --server.port 8501 \
      --server.headless true --browser.gatherUsageStats false \
      > logs/ui.log 2>&1 < /dev/null &
    echo "Starting... the API needs about a minute to load. Open http://localhost:8501"
    ;;
  stop)
    pkill -f "[u]vicorn backend.main:app" && echo "API stopped"
    pkill -f "[s]treamlit run frontend/streamlit_app.py" && echo "UI stopped"
    ;;
  status)
    echo -n "API: "; curl -s -m 3 http://127.0.0.1:8000/health >/dev/null && echo up || echo down
    echo -n "UI:  "; curl -s -m 3 http://localhost:8501/_stcore/health | grep -q ok && echo up || echo down
    ;;
  *) echo "usage: $0 start|stop|status"; exit 1 ;;
esac
