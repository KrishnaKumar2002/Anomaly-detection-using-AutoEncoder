@echo off
echo Starting all services locally...

REM Start Redis (if available) - uncomment if Redis is installed
REM start "Redis" redis-server

REM Start Python ML Service
cd python-service
call venv\Scripts\activate.bat
start "Python Service" uvicorn app:app --host 0.0.0.0 --port 8000 --reload

REM Start Node.js Backend
cd ..\backend
start "Backend" npm run dev

REM Start React Frontend
cd ..\frontend
start "Frontend" npm run dev

cd ..
echo All services started.
echo Frontend: http://localhost:5173
echo Backend: http://localhost:3001
echo Python service: http://localhost:8000
echo Press any key to stop all services...
pause >nul

REM Kill processes (simple way)
taskkill /IM node.exe /F >nul 2>&1
taskkill /IM python.exe /F >nul 2>&1
taskkill /IM uvicorn.exe /F >nul 2>&1