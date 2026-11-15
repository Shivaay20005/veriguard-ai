@echo off
rem cmd-friendly wrapper: run this from Command Prompt, no PowerShell syntax needed.
rem   scripts\run.cmd              start on 8000
rem   scripts\run.cmd -Port 8010   different port
setlocal
cd /d "%~dp0.."
where powershell >nul 2>&1 || (
    echo [veriguard] powershell.exe not found on PATH.
    echo             Use scripts\start-server.cmd instead.
    exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" %*
exit /b %ERRORLEVEL%
