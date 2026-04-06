@echo off
echo Setting up local development environment...

REM Create virtual environment for Python service
cd python-service
if not exist venv (
    python -m venv venv
)
call venv\Scripts\activate.bat
pip install --upgrade pip
pip install -r requirements.txt
echo Python service dependencies installed.

REM Install Node.js dependencies for backend
cd ..\backend
if not exist node_modules (
    npm install
)
echo Backend dependencies installed.

REM Install Node.js dependencies for frontend
cd ..\frontend
if not exist node_modules (
    npm install
)
echo Frontend dependencies installed.

cd ..
echo Setup complete. Run 'run_local.bat' to start all services.