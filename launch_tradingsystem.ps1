# ============================================================
#  TRADING SYSTEM - EASY LAUNCH SCRIPT
#  Run: powershell -ExecutionPolicy Bypass -File launch_tradingsystem.ps1
# ============================================================

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$pythonExe = Join-Path $scriptDir ".venv\Scripts\python.exe"
$appScript  = Join-Path $scriptDir "app.py"
$appUrl     = "http://127.0.0.1:5000"

Write-Host ""
Write-Host "============================================" -ForegroundColor Cyan
Write-Host "   TRADING SYSTEM  --  Starting Server" -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan
Write-Host ""

if (-Not (Test-Path $pythonExe)) {
    Write-Host "[ERROR] .venv not found. Create it first:" -ForegroundColor Red
    Write-Host "  1. python -m venv .venv" -ForegroundColor Yellow
    Write-Host "  2. .venv\Scripts\pip.exe install -r requirements.txt" -ForegroundColor Yellow
    Pause
    exit 1
}

$existing = Get-NetTCPConnection -LocalPort 5000 -State Listen -ErrorAction SilentlyContinue |
            Select-Object -ExpandProperty OwningProcess -Unique
if ($existing) {
    Write-Host "[INFO]  Stopping previous server on port 5000..." -ForegroundColor Yellow
    $existing | ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue }
    Start-Sleep -Milliseconds 600
}

Write-Host "[INFO]  Launching app.py ..." -ForegroundColor Green
$proc = Start-Process -FilePath $pythonExe -ArgumentList $appScript -WorkingDirectory $scriptDir -PassThru

Write-Host "[INFO]  Waiting for server (up to 30 s)..." -ForegroundColor Green
$ready    = $false
$deadline = (Get-Date).AddSeconds(30)
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Milliseconds 700
    if (Get-NetTCPConnection -LocalPort 5000 -State Listen -ErrorAction SilentlyContinue) {
        $ready = $true
        break
    }
}

if ($ready) {
    Write-Host "[OK]    Server ready at $appUrl" -ForegroundColor Green
    Write-Host "[INFO]  Opening browser ..." -ForegroundColor Cyan
    Start-Process $appUrl
    Write-Host ""
    Write-Host "  Server is running in the background." -ForegroundColor DarkGray
    Write-Host "  Close this window to stop." -ForegroundColor DarkGray
    Write-Host ""
} else {
    Write-Host "[ERROR] Server did not start within 30 seconds." -ForegroundColor Red
    Write-Host "        Check Python output for errors." -ForegroundColor Yellow
    Pause
    exit 1
}
