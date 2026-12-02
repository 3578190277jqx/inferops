[CmdletBinding()]
param(
    [ValidateRange(0, 2147483647)]
    [int]$Case = 0,
    [switch]$EvidenceOnly,
    [string]$OllamaUrl = 'http://127.0.0.1:11434',
    [ValidateSet('3', '5')]
    [int]$TopK = 5
)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$work = Join-Path (Split-Path -Parent (Split-Path -Parent $project)) 'work'
. (Join-Path $PSScriptRoot 'Use-InferOpsStorage.ps1')
$python = Join-Path $work 'inferops-rerank-venv\Scripts\python.exe'
$model = Join-Path $work 'bge-reranker-v2-m3-953dc6f'

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'The isolated rerank Python environment is missing.'
}
if (-not (Test-Path -LiteralPath (Join-Path $model 'model.safetensors') -PathType Leaf)) {
    throw 'The local BGE reranker model is missing.'
}

$options = @('--model', $model, '--ollama-url', $OllamaUrl, '--top-k', "$TopK")
if ($Case -gt 0) {
    $options += @('--case', "$Case")
}
if ($EvidenceOnly) {
    $options += '--evidence-only'
}
Push-Location -LiteralPath $project
try {
    Invoke-WithInferOpsStorage -WorkDirectory $work -Action {
        & $python -B -X utf8 -m manual_tests.check_rerank @options
        if ($LASTEXITCODE -ne 0) {
            throw "Rerank experiment failed (exit $LASTEXITCODE)."
        }
    }
}
finally {
    Pop-Location
}
