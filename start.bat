@echo off
REM Starts the FL-NIDS backend (FastAPI, port 8000) and frontend (Vite, port 5173) in two windows.
cd /d "%~dp0"
if exist backend\.venv\Scripts\activate.bat (
  start "FL-NIDS backend" cmd /k "cd backend && call .venv\Scripts\activate.bat && uvicorn app:app --reload --port 8000"
) else (
  start "FL-NIDS backend" cmd /k "cd backend && python -m uvicorn app:app --reload --port 8000"
)
start "FL-NIDS frontend" cmd /k "npm run dev"
timeout /t 6 >nul
start http://localhost:5173
