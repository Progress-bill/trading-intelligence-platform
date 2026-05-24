$root = 'c:\Users\Murau\Desktop\progress_project\trading system'
$output = Join-Path $root 'trading_system_everything_code_bundle.txt'
$includePatterns = @(
  '*.py','*.html','*.css','*.js','*.json','*.csv','*.md','*.txt',
  '*.ps1','*.yml','*.yaml','*.toml','*.ini','*.cfg'
)

$files = Get-ChildItem -Path $root -Recurse -File -Include $includePatterns |
  Where-Object {
    $_.FullName -notlike '*\.venv\*' -and
    $_.FullName -notlike '*\__pycache__\*' -and
    $_.FullName -notlike '*\.vscode\*' -and
    $_.Name -ne 'trading_system_full_code_bundle.txt' -and
    $_.Name -ne 'trading_system_everything_code_bundle.txt' -and
    $_.Name -ne 'export_everything_bundle.ps1'
  } |
  Sort-Object FullName

Set-Content -Path $output -Value "TRADING SYSTEM EVERYTHING CODE BUNDLE`r`nGenerated: $(Get-Date -Format s)`r`n" -Encoding UTF8

foreach ($file in $files) {
  $relativePath = $file.FullName.Substring($root.Length + 1)
  Add-Content -Path $output -Value ("`r`n" + ('=' * 120))
  Add-Content -Path $output -Value ("FILE: " + $relativePath)
  Add-Content -Path $output -Value (('=' * 120))
  Add-Content -Path $output -Value ([IO.File]::ReadAllText($file.FullName))
  Add-Content -Path $output -Value "`r`n"
}

Write-Output "Export complete"
Write-Output ("Output: " + $output)
Write-Output ("Files exported: " + $files.Count)
