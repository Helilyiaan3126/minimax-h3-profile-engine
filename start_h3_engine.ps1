$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$py = if ($env:H3_PYTHON -and (Test-Path $env:H3_PYTHON)) { $env:H3_PYTHON } else { 'python' }
& $py (Join-Path $root 'src\server.py')
