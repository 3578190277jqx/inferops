[CmdletBinding()]
param(
    [string]$OllamaUrl = 'http://127.0.0.1:11434'
)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$work = Join-Path (Split-Path -Parent (Split-Path -Parent $project)) 'work'
$python = Join-Path $project '.venv\Scripts\python.exe'
. (Join-Path $PSScriptRoot 'Use-InferOpsStorage.ps1')

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'Project Python environment is missing. Run uv sync --locked from the project folder.'
}

Push-Location -LiteralPath $project
try {
    Invoke-WithInferOpsStorage -WorkDirectory $work -Action {
        & $python -B -X utf8 -m manual_tests.run_demo --ollama-url $OllamaUrl
        if ($LASTEXITCODE -ne 0) {
            throw "InferOps demo failed (exit $LASTEXITCODE)."
        }
    }
}
finally {
    Pop-Location
}
