# Upload release/hf/upload/ to a private Hugging Face repo, then download the GGUF back and check its sha256.
# Log in first: .\.venv\Scripts\hf auth login
param([string]$REPO = 'Pranav-fscty/stripped-binary-name-recovery-0.5b')

$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..\..')
$gguf = 'namerec-large_full-q8_0.gguf'
$sha256 = '1e1efab4ebf77a094109f866ef38fa985baa7816ec4c41a86d6bc5c98227903a'

# Windows PowerShell does not stop on a failing .exe by itself.
function Invoke-Hf {
    & .\.venv\Scripts\hf @args
    if ($LASTEXITCODE -ne 0) { throw "hf $($args -join ' ') failed (exit $LASTEXITCODE)" }
}

Invoke-Hf repos create $REPO --private --exist-ok

# --private is ignored when the repo already exists, so check before sending anything.
$info = Invoke-Hf models info $REPO --expand private --format json | Out-String | ConvertFrom-Json
if ($info.private -ne $true) { throw "$REPO is not private; nothing was uploaded" }

Invoke-Hf upload $REPO release\hf\upload .

$tmp = Join-Path $env:TEMP "hf-check-$([guid]::NewGuid())"
try {
    Invoke-Hf download $REPO $gguf --local-dir $tmp
    $got = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $tmp $gguf)).Hash
} finally {
    if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
}
if ($got -ne $sha256) { throw "FAIL: downloaded $gguf has sha256 $got, expected $sha256" }
Write-Host "PASS: $gguf downloaded from $REPO matches $sha256"
