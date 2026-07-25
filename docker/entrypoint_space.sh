#!/bin/sh
set -e

# Internal API for the Streamlit UI
export API_URL="${API_URL:-http://127.0.0.1:8000}"
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-2}"

# Hugging Face Spaces sets PORT (usually 7860)
PORT="${PORT:-7860}"

echo "Starting FastAPI on :8000 ..."
uvicorn api.main:app --host 127.0.0.1 --port 8000 &
API_PID=$!

# Wait until API is healthy (or continue after timeout)
i=0
until curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; do
  i=$((i + 1))
  if [ "$i" -gt 60 ]; then
    echo "API health check timed out; continuing anyway"
    break
  fi
  sleep 2
done

echo "Starting Streamlit on :$PORT ..."
exec streamlit run ui/app.py \
  --server.port="$PORT" \
  --server.address=0.0.0.0 \
  --server.headless=true \
  --browser.gatherUsageStats=false \
  --server.enableCORS=false \
  --server.enableXsrfProtection=false
