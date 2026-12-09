@echo off
rem MetriGuard AI - build the web client if needed, then start the server.
setlocal
cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
  echo Python environment not found. Create it first:
  echo   python -m venv venv ^&^& venv\Scripts\pip install -r requirements.txt
  exit /b 1
)

if not exist "web\dist\index.html" (
  echo Building the web client...
  pushd web
  if not exist node_modules call npm install || goto :fail
  call npm run build || goto :fail
  popd
)

echo Starting MetriGuard on http://127.0.0.1:8000
"venv\Scripts\python.exe" -m metriguard.api --port 8000 %*
exit /b %errorlevel%

:fail
popd
echo Web client build failed.
exit /b 1
