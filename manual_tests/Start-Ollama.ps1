[CmdletBinding()]
param(
    [ValidateRange(1, 65535)]
    [int]$Port = 11438,
    [string]$Program = 'E:\Ollama\Program\ollama.exe',
    [string]$Models = 'E:\Ollama\Models\models'
)

$ErrorActionPreference = 'Stop'

try {
    $existing = Invoke-RestMethod "http://127.0.0.1:$Port/api/version" -TimeoutSec 2
    if ($existing.version) {
        Write-Host "Ollama $($existing.version) is already listening on 127.0.0.1:$Port."
        return
    }
}
catch {
    Write-Verbose "No Ollama version response on port $Port."
}

if (-not (Test-Path -LiteralPath $Program -PathType Leaf)) {
    throw "Ollama executable not found: $Program"
}
if (-not (Test-Path -LiteralPath $Models -PathType Container)) {
    throw "Ollama model directory not found: $Models"
}

$previous = @{ Host = $env:OLLAMA_HOST; Models = $env:OLLAMA_MODELS; NoCloud = $env:OLLAMA_NO_CLOUD }
try {
    $env:OLLAMA_HOST = "127.0.0.1:$Port"
    $env:OLLAMA_MODELS = $Models
    $env:OLLAMA_NO_CLOUD = '1'
    & $Program serve
    if ($LASTEXITCODE -ne 0) {
        throw "Ollama exited with code $LASTEXITCODE."
    }
}
finally {
    $env:OLLAMA_HOST = $previous.Host
    $env:OLLAMA_MODELS = $previous.Models
    $env:OLLAMA_NO_CLOUD = $previous.NoCloud
}
