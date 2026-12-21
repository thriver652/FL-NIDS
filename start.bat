@echo off
REM FL-NIDS one-click start: installs missing packages, then starts the backend (port 8000)
REM and the frontend (port 5173) in two windows and opens the browser.
cd /d "%~dp0"
title FL-NIDS launcher

set PY=python
if exist "%~dp0backend\.venv\Scripts\python.exe" set PY=%~dp0backend\.venv\Scripts\python.exe
%PY% --version >nul 2>nul || (echo Python was not found. Install Python 3.10+ and try again. & pause & exit /b 1)

%PY% -c "import fastapi, uvicorn, multipart, torch, sklearn, pandas" >nul 2>nul
if errorlevel 1 (
  echo Installing backend packages - first run only, this can take several minutes...
  %PY% -m pip install --default-timeout=300 --retries 10 -r backend\requirements.txt
  if errorlevel 1 (echo. & echo Package install failed. Check your internet connection and run start.bat again. & pause & exit /b 1)
)

if not exist node_modules (
  echo Installing frontend packages...
  call npm install || (echo npm install failed. & pause & exit /b 1)
)

start "FL-NIDS backend" /D "%~dp0backend" cmd /k %PY% -m uvicorn app:app --reload --port 8000
start "FL-NIDS frontend" /D "%~dp0" cmd /k npm run dev
echo Waiting for the servers to start...
timeout /t 8 >nul
start http://localhost:5173
