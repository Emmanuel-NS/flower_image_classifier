#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
source .venv/bin/activate 2>/dev/null || true
uvicorn api.main:app --host 0.0.0.0 --port 8000 &
API_PID=$!
export API_URL=http://localhost:8000
streamlit run ui/app.py --server.port 8501 &
UI_PID=$!
trap "kill $API_PID $UI_PID 2>/dev/null" EXIT
wait
