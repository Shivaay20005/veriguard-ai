@echo off
setlocal
rem This file lives in scripts\; the project root is its parent.
cd /d "%~dp0.."
title VeriGuard AI - backend

if not exist "logs" mkdir "logs"
set "LOG=logs\server-last.log"

set "PY=python"
where python >nul 2>&1 || set "PY=py -3"

echo ============================================================
echo  VeriGuard AI - backend
echo  http://127.0.0.1:8000
echo.
echo  Leave this window open. Ctrl+C stops the server.
echo  Crash log: %CD%\%LOG%
echo ============================================================
echo.

:loop
echo ==== start %DATE% %TIME% ==== >> "%LOG%"
"%PY%" -X utf8 -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --log-level warning >> "%LOG%" 2>&1
set "CODE=%ERRORLEVEL%"
echo ==== exit %CODE% %DATE% %TIME% ==== >> "%LOG%"

echo.
echo Server exited with code %CODE%. Restarting in 3 seconds.
echo Press Ctrl+C to stop for good.
echo.
timeout /t 3 /nobreak >nul
goto loop
