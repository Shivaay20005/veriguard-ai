<#
    VeriGuard AI - share this machine's server on a public link (VPN-safe).

    Starts the FastAPI app on 127.0.0.1 and forwards it with Serveo over SSH
    port 443. Port 443 is the only outbound path the VPN does not block, so
    this works with the VPN left on. The printed
    https://<id>.serveousercontent.com link works for anyone until this
    window is closed. Free Serveo shows a one-click browser warning page.

    Usage:
        .\scripts\share-live.ps1              # port 8000
        .\scripts\share-live.ps1 -Port 8010   # another port
#>
param(
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location -Path $root

function Test-PortOpen {
    param([int]$Port)
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $wait = $client.BeginConnect('127.0.0.1', $Port, $null, $null)
        if (-not $wait.AsyncWaitHandle.WaitOne(400)) { return $false }
        $client.EndConnect($wait)
        return $client.Connected
    } catch {
        return $false
    } finally {
        $client.Close()
    }
}

$logDir = Join-Path $root "logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$serverOut = Join-Path $logDir "share-server.out.log"
$serverErr = Join-Path $logDir "share-server.err.log"
$tunnelOut = Join-Path $logDir "share-tunnel.out.log"
$tunnelErr = Join-Path $logDir "share-tunnel.err.log"

# Reuse a VeriGuard server that is already listening, instead of failing on a
# busy port. Anything else on the port is still refused.
$reuseServer = $false
if (Test-PortOpen $Port) {
    try {
        $health = Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 4
        if ($health.ready) { $reuseServer = $true }
    } catch { }
    if (-not $reuseServer) {
        throw "Port $Port is used by something that is not a ready VeriGuard server. Stop it, or run: .\scripts\share-live.ps1 -Port 8010"
    }
}

Remove-Item $tunnelOut, $tunnelErr -ErrorAction SilentlyContinue
if (-not $reuseServer) { Remove-Item $serverOut, $serverErr -ErrorAction SilentlyContinue }

if ($reuseServer) {
    Write-Host "[veriguard] reusing the server already on http://127.0.0.1:$Port" -ForegroundColor Green
    $server = $null
} else {
    Write-Host "[veriguard] starting server on http://127.0.0.1:$Port ..." -ForegroundColor Cyan
    $server = Start-Process -FilePath "python" `
        -ArgumentList "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "$Port" `
        -RedirectStandardOutput $serverOut -RedirectStandardError $serverErr `
        -PassThru -WindowStyle Hidden

    $ready = $false
    for ($i = 0; $i -lt 90; $i++) {
        Start-Sleep -Milliseconds 1000
        if ($server.HasExited) {
            Get-Content $serverErr -Tail 30 -ErrorAction SilentlyContinue
            throw "server exited before it was ready (see logs\share-server.err.log)"
        }
        try {
            $health = Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 3
            if ($health.ready) { $ready = $true; break }
        } catch { }
    }
    if (-not $ready) { throw "server did not become ready in 90s (see logs\share-server.err.log)" }
    Write-Host "[veriguard] models loaded." -ForegroundColor Green
}

Write-Host "[veriguard] opening public tunnel on 443..." -ForegroundColor Cyan
$tunnel = Start-Process -FilePath "ssh" `
    -ArgumentList "-p", "443", "-o", "StrictHostKeyChecking=accept-new", "-o", "UserKnownHostsFile=NUL",
                  "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30", "-o", "ExitOnForwardFailure=yes",
                  "-T", "-R", "80:localhost:$Port", "serveo.net" `
    -RedirectStandardOutput $tunnelOut -RedirectStandardError $tunnelErr `
    -PassThru -WindowStyle Hidden

$url = $null
for ($i = 0; $i -lt 60; $i++) {
    Start-Sleep -Milliseconds 1000
    if (Test-Path $tunnelOut) {
        $match = Select-String -Path $tunnelOut -Pattern "https://[A-Za-z0-9._-]+\.serveousercontent\.com" -AllMatches -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if ($match) { $url = $match.Matches[0].Value; break }
    }
    if ($tunnel.HasExited) {
        Get-Content $tunnelErr -Tail 20 -ErrorAction SilentlyContinue
        throw "tunnel exited before it was ready (see logs\share-tunnel.err.log)"
    }
}
if (-not $url) {
    Get-Content $tunnelOut -Tail 10 -ErrorAction SilentlyContinue
    throw "no tunnel URL in 60s (see logs\share-tunnel.out.log)"
}

$url | Set-Content -Path (Join-Path $logDir "share-link.txt") -Encoding ascii

Write-Host ""
Write-Host "  Share this link with anyone:" -ForegroundColor Cyan
Write-Host "  $url" -ForegroundColor Green
Write-Host ""
Write-Host "  First visit shows Serveo's free-tunnel warning: click Continue." -ForegroundColor DarkGray
Write-Host "  API docs: $url/docs" -ForegroundColor DarkGray
Write-Host "  Local:    http://127.0.0.1:$Port" -ForegroundColor DarkGray
Write-Host "  Link is also saved to logs\share-link.txt" -ForegroundColor DarkGray
Write-Host ""
Write-Host "  Keep this window open. Ctrl+C stops sharing." -ForegroundColor Yellow
Write-Host "  Stale processes if Ctrl+C leaves them: taskkill /PID $($tunnel.Id) $(if ($server) { "/PID $($server.Id)" }) /F" -ForegroundColor DarkGray

try {
    while ($true) {
        Start-Sleep -Seconds 3
        if ($server -and $server.HasExited) { throw "server stopped unexpectedly (see logs\share-server.err.log)" }
        if ($tunnel.HasExited) { throw "tunnel stopped unexpectedly (see logs\share-tunnel.err.log)" }
    }
} finally {
    foreach ($proc in @($tunnel, $server)) {
        if ($proc -and -not $proc.HasExited) { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue }
    }
}
