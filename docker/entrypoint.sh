#!/bin/sh
set -e
PORT="${PORT:-8000}"
SERVICE="${SERVICE:-api}"

if [ "$SERVICE" = "ui" ]; then
  exec streamlit run ui/app.py \
    --server.port="$PORT" \
    --server.address=0.0.0.0 \
    --server.headless=true \
    --browser.gatherUsageStats=false \
    --server.enableCORS=false \
    --server.enableXsrfProtection=false
else
  exec uvicorn api.main:app --host 0.0.0.0 --port "$PORT"
fi
