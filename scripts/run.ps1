<#
    VeriGuard AI — one-command launcher
    ------------------------------------
    Installs missing dependencies, trains the models if they are absent,
    then serves the dashboard + API on http://127.0.0.1:8000

    Usage (from the project root, or from anywhere):
        .\scripts\run.ps1                 # start (trains on first run)
        .\scripts\run.ps1 -Retrain        # force a fresh training run
        .\scripts\run.ps1 -Port 9000      # different port
#>
param(
    [int]$Port = 8000,
    [switch]$Retrain
)

$ErrorActionPreference = "Stop"
# Step one level up: this file lives in scripts\, the project root is its parent.
Set-Location -Path (Split-Path -Parent $PSScriptRoot)

# Probe imports without letting a native-command stderr record abort the script.
function Test-Dependencies {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        python -c "import fastapi, sklearn, pypdf, multipart" 2>$null | Out-Null
        return ($LASTEXITCODE -eq 0)
    } finally {
        $ErrorActionPreference = $previous
    }
}

# A real connect attempt is the only reliable "is this port taken" test here:
# netstat -ano omits the LISTENING row for this socket on this machine, so a
# text match silently reports the port as free and uvicorn dies on WSAEADDRINUSE.
function Test-PortOpen {
    param([int]$Port)
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $wait = $client.BeginConnect('127.0.0.1', $Port, $null, $null)
        if (-not $wait.AsyncWaitHandle.WaitOne(500)) { return $false }
        $client.EndConnect($wait)
        return $client.Connected
    } catch {
        return $false
    } finally {
        $client.Close()
    }
}

Write-Host "[veriguard] checking dependencies..." -ForegroundColor Cyan
if (-not (Test-Dependencies)) {
    Write-Host "[veriguard] installing requirements..." -ForegroundColor Yellow
    python -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { Write-Host "[veriguard] pip install failed" -ForegroundColor Red; exit 1 }
}

if ($Retrain -or -not (Test-Path "models\evaluation_report.json")) {
    Write-Host "[veriguard] training models (first run downloads ~120 MB of real corpora)..." -ForegroundColor Cyan
    python src/train.py
    if ($LASTEXITCODE -ne 0) { Write-Host "[veriguard] training failed" -ForegroundColor Red; exit 1 }
} else {
    Write-Host "[veriguard] trained models found, skipping training." -ForegroundColor Green
}

Write-Host ""
if (Test-PortOpen $Port) {
    Write-Host "[veriguard] something is already listening on port $Port." -ForegroundColor Yellow
    Write-Host "            Open http://127.0.0.1:$Port - if the dashboard loads, you are done." -ForegroundColor Yellow
    Write-Host "            To replace it, list the python processes:" -ForegroundColor DarkGray
    Write-Host "                Get-Process python | Select-Object Id, Path" -ForegroundColor DarkGray
    Write-Host "                taskkill /PID <pid> /F" -ForegroundColor DarkGray
    Write-Host "            Or use another port:   .\scripts\run.ps1 -Port 8010" -ForegroundColor DarkGray
    exit 1
}

Write-Host "  VeriGuard AI  ->  http://127.0.0.1:$Port" -ForegroundColor Green
Write-Host "  API docs      ->  http://127.0.0.1:$Port/docs" -ForegroundColor DarkGray
Write-Host ""

python -m uvicorn backend.main:app --host 127.0.0.1 --port $Port
exit $LASTEXITCODE
