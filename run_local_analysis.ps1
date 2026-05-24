param(
    [Parameter(Mandatory = $false)]
    [string]$ImagePath,

    [Parameter(Mandatory = $false)]
    [switch]$NoPlugin
)

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $scriptDir

if (-not $ImagePath) {
    $ImagePath = Read-Host "Enter screenshot path"
}

$pythonExe = Join-Path $scriptDir ".venv\Scripts\python.exe"
if (-not (Test-Path $pythonExe)) {
    $pythonExe = "python"
}

if ($NoPlugin) {
    & $pythonExe "local_analyze.py" "$ImagePath" --no-plugin
}
else {
    & $pythonExe "local_analyze.py" "$ImagePath"
}
