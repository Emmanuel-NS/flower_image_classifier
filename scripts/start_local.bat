@echo off
REM Start API + Streamlit UI (activate venv first if needed)
start "flower-api" cmd /k "cd /d %~dp0 && .venv\Scripts\python -m uvicorn api.main:app --host 0.0.0.0 --port 8000"
timeout /t 5 /nobreak >nul
set API_URL=http://localhost:8000
start "flower-ui" cmd /k "cd /d %~dp0 && set API_URL=http://localhost:8000 && .venv\Scripts\streamlit run ui\app.py --server.port 8501"
echo API: http://localhost:8000/docs
echo UI:  http://localhost:8501
