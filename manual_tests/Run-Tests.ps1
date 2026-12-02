[CmdletBinding()]
param(
    [ValidateSet('unit', 'retrieval', 'incident', 'evidence', 'evidence-chat', 'all')]
    [string]$Mode = 'incident',
    [string]$OllamaUrl = 'http://127.0.0.1:11438'
)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$work = Join-Path (Split-Path -Parent (Split-Path -Parent $project)) 'work'
. (Join-Path $PSScriptRoot 'Use-InferOpsStorage.ps1')
$python = Join-Path $project '.venv\Scripts\python.exe'

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'Project Python environment is missing. Run uv sync --locked from the project folder.'
}

Push-Location -LiteralPath $project
try {
    Invoke-WithInferOpsStorage -WorkDirectory $work -Action {
        if ($Mode -in 'unit', 'all') {
            & $python -B -X utf8 -m pytest -q -p no:cacheprovider
            if ($LASTEXITCODE -ne 0) {
                throw "Automated tests failed (exit $LASTEXITCODE)."
            }
        }

        if ($Mode -in 'evidence', 'evidence-chat') {
            $options = @('--ollama-url', $OllamaUrl)
            if ($Mode -eq 'evidence-chat') {
                $options += '--interactive'
            }
            & $python -B -X utf8 -m manual_tests.check_evidence_qa @options
        }
        elseif ($Mode -ne 'unit') {
            & $python -B -X utf8 -m manual_tests.check_local --mode $Mode --ollama-url $OllamaUrl
        }
        if ($Mode -ne 'unit' -and $LASTEXITCODE -ne 0) {
            throw "Local test failed (exit $LASTEXITCODE)."
        }
    }
}
finally {
    Pop-Location
}
