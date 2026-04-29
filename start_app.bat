@echo off
echo ===================================================
echo Starting BehaviorGuard (Backend and Frontend)
echo ===================================================

cd /d "%~dp0"

echo [1] Starting Backend Server...
start "BehaviorGuard Backend" cmd /k "cd behaviourguard\backend && pip install -r requirements.txt && python main.py"

echo [2] Starting Frontend Development Server...
start "BehaviorGuard Frontend" cmd /k "cd behaviourguard\frontend && npm install && npm run dev"

echo.
echo Servers are starting in separate windows.
echo - Backend will be available at: http://localhost:8000
echo - Frontend will be available at: http://localhost:5173
echo.
pause
