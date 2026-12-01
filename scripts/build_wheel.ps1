# Build the pure-Python wheel (py3-none-any) into dist/
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$py = if (Test-Path ".venv\Scripts\python.exe") { ".venv\Scripts\python.exe" } else { "python" }
& $py -m build --wheel --outdir dist .
Get-ChildItem dist\schemaforge-*-py3-none-any.whl | Select-Object Name, Length
