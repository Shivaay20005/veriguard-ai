@echo off
setlocal
rem This file lives in scripts\; the project root is its parent.
cd /d "%~dp0.."
if not exist "logs" mkdir "logs"
set "LOG=logs\verify-last.log"

set "PY=python"
where python >nul 2>&1 || set "PY=py -3"

echo ============================================================
echo  VeriGuard verification sweep
echo  1 offline contract  2 live API contract
echo  3 docs audit        4 live docs audit
echo ============================================================
echo.

echo start %DATE% %TIME% >  "%LOG%"
echo python: %PY%          >> "%LOG%"
echo ----                  >> "%LOG%"

echo [1/4] verify.py (offline)...
echo ==== verify.py (offline) ==== >> "%LOG%"
"%PY%" -X utf8 verify.py >> "%LOG%" 2>&1
echo EXIT=%ERRORLEVEL% >> "%LOG%"

echo [2/4] verify.py --api...
echo ==== verify.py (api) ==== >> "%LOG%"
"%PY%" -X utf8 verify.py --api http://127.0.0.1:8000 >> "%LOG%" 2>&1
echo EXIT=%ERRORLEVEL% >> "%LOG%"

echo [3/4] audit_docs (offline)...
echo ==== audit_docs ==== >> "%LOG%"
"%PY%" -X utf8 -m tools.audit_docs >> "%LOG%" 2>&1
echo EXIT=%ERRORLEVEL% >> "%LOG%"

echo [4/4] audit_docs --api...
echo ==== audit_docs (api) ==== >> "%LOG%"
"%PY%" -X utf8 -m tools.audit_docs --api http://127.0.0.1:8000 >> "%LOG%" 2>&1
echo EXIT=%ERRORLEVEL% >> "%LOG%"

echo.
echo ------------------------------------------------------------
echo  Done. Full transcript of all four runs:
echo    %CD%\%LOG%
echo ------------------------------------------------------------
echo.
pause
