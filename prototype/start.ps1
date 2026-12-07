$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $coursePython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
    if (-not (Test-Path -LiteralPath $coursePython)) { $coursePython = 'python' }
    & $coursePython app.py @args
    if ($LASTEXITCODE -ne 0) { throw 'Application could not start. Follow README.txt to install dependencies.' }
} finally { Pop-Location }
