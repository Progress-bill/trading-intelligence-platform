param(
    [int]$Port = 5000,
    [int]$StartupTimeoutSeconds = 45,
    [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $scriptDir

$pythonExe = Join-Path $scriptDir ".venv\Scripts\python.exe"
$appScript = Join-Path $scriptDir "app.py"
$appScriptName = "app.py"
$appUrl = "http://127.0.0.1:$Port"
$backtrackUrl = "$appUrl/backtrack"

Write-Host ""
Write-Host "============================================" -ForegroundColor Cyan
Write-Host "   TRADING SYSTEM EXE - Local Launcher" -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan
Write-Host ""

if (-not (Test-Path -LiteralPath $pythonExe)) {
    Write-Host "[ERROR] Python virtual environment not found: .venv\\Scripts\\python.exe" -ForegroundColor Red
    Write-Host "        Create it and install requirements first." -ForegroundColor Yellow
    exit 1
}

if (-not (Test-Path -LiteralPath $appScript)) {
    Write-Host "[ERROR] app.py not found in project folder." -ForegroundColor Red
    exit 1
}

$existingProcessIds = @()
try {
    $existingProcessIds = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction Stop |
        Select-Object -ExpandProperty OwningProcess -Unique
} catch {
    $existingProcessIds = @()
}

if ($existingProcessIds.Count -gt 0) {
    Write-Host "[INFO] Stopping existing process(es) on port $Port..." -ForegroundColor Yellow
    foreach ($pidValue in $existingProcessIds) {
        Stop-Process -Id $pidValue -Force -ErrorAction SilentlyContinue
    }
    Start-Sleep -Milliseconds 700
}

Write-Host "[INFO] Launching backend: app.py" -ForegroundColor Green
$stdoutLog = Join-Path $scriptDir "trading_system_backend_stdout.log"
$stderrLog = Join-Path $scriptDir "trading_system_backend_stderr.log"

if (Test-Path -LiteralPath $stdoutLog) {
    Remove-Item -LiteralPath $stdoutLog -Force -ErrorAction SilentlyContinue
}
if (Test-Path -LiteralPath $stderrLog) {
    Remove-Item -LiteralPath $stderrLog -Force -ErrorAction SilentlyContinue
}

$process = Start-Process `
    -FilePath $pythonExe `
    -ArgumentList @($appScriptName) `
    -WorkingDirectory $scriptDir `
    -PassThru `
    -RedirectStandardOutput $stdoutLog `
    -RedirectStandardError $stderrLog

Write-Host "[INFO] Waiting for localhost health checks..." -ForegroundColor Green
$deadline = (Get-Date).AddSeconds($StartupTimeoutSeconds)
$homeReady = $false
$backtrackReady = $false

while ((Get-Date) -lt $deadline) {
    Start-Sleep -Milliseconds 800

    if (-not $homeReady) {
        try {
            $homeResponse = Invoke-WebRequest -Uri $appUrl -UseBasicParsing -TimeoutSec 4
            if ($homeResponse.StatusCode -eq 200) {
                $homeReady = $true
            }
        } catch {
        }
    }

    if ($homeReady -and -not $backtrackReady) {
        try {
            $backtrack = Invoke-WebRequest -Uri $backtrackUrl -UseBasicParsing -TimeoutSec 4
            if ($backtrack.StatusCode -eq 200) {
                $backtrackReady = $true
            }
        } catch {
        }
    }

    if ($homeReady -and $backtrackReady) {
        break
    }
}

if (-not ($homeReady -and $backtrackReady)) {
    Write-Host "[ERROR] Trading system failed health checks within $StartupTimeoutSeconds seconds." -ForegroundColor Red
    if (Test-Path -LiteralPath $stderrLog) {
        $tail = Get-Content -LiteralPath $stderrLog -Tail 12 -ErrorAction SilentlyContinue
        if ($tail) {
            Write-Host "[INFO] Backend stderr tail:" -ForegroundColor Yellow
            $tail | ForEach-Object { Write-Host "  $_" -ForegroundColor Yellow }
        }
    }
    if (Get-Process -Id $process.Id -ErrorAction SilentlyContinue) {
        Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
    }
    exit 1
}

Write-Host "[OK] Backend and frontend are running." -ForegroundColor Green
Write-Host "[OK] URL: $appUrl" -ForegroundColor Green

if (-not $NoBrowser) {
    Write-Host "[INFO] Opening frontend in browser..." -ForegroundColor Cyan
    Start-Process $appUrl
}

Write-Host ""
Write-Host "Process ID: $($process.Id)" -ForegroundColor DarkGray
Write-Host "To stop later: Stop-Process -Id $($process.Id)" -ForegroundColor DarkGray
Write-Host ""
