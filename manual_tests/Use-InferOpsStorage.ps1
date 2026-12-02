function Invoke-WithInferOpsStorage {
    param(
        [Parameter(Mandatory)]
        [string]$WorkDirectory,
        [Parameter(Mandatory)]
        [scriptblock]$Action
    )

    $root = Join-Path $WorkDirectory 'inferops-runtime'
    $temporary = Join-Path $root 'temp'
    $huggingFace = Join-Path $root 'huggingface'
    $paths = @{
        TEMP = $temporary
        TMP = $temporary
        HF_HOME = $huggingFace
        HF_HUB_CACHE = Join-Path $huggingFace 'hub'
        TORCH_HOME = Join-Path $root 'torch'
        SENTENCE_TRANSFORMERS_HOME = Join-Path $root 'sentence-transformers'
    }

    foreach ($path in $paths.Values | Sort-Object -Unique) {
        New-Item -ItemType Directory -Path $path -Force -ErrorAction Stop | Out-Null
    }

    $previous = @{}
    foreach ($name in $paths.Keys) {
        $previous[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
    }
    try {
        foreach ($name in $paths.Keys) {
            [Environment]::SetEnvironmentVariable($name, $paths[$name], 'Process')
        }
        & $Action
    }
    finally {
        foreach ($name in $previous.Keys) {
            if ($null -eq $previous[$name]) {
                Remove-Item -LiteralPath "Env:$name" -ErrorAction SilentlyContinue
            }
            else {
                [Environment]::SetEnvironmentVariable($name, $previous[$name], 'Process')
            }
        }
    }
}
