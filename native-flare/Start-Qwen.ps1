[CmdletBinding()]
param([switch]$GatewayOnly)
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    if (-not $GatewayOnly) {
        python -B serve.py start
        if ($LASTEXITCODE) {throw 'Remote service startup failed'}
    }
    $existing = Get-NetTCPConnection -LocalPort 8079 -State Listen -ErrorAction SilentlyContinue
    if ($existing) {
        $entry = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8079/' -TimeoutSec 3
        if ($entry.Headers['X-Mesh-Gateway'] -ne 'rtx5090-host-qwen4-mtp') {throw 'Another service owns port 8079'}
    } else {
        if (Get-NetTCPConnection -LocalPort 18079 -State Listen -ErrorAction SilentlyContinue) { throw 'Local tunnel port 18079 is occupied' }
        New-Item -ItemType Directory -Force -Path logs | Out-Null
        $proc = Start-Process -FilePath (Get-Command node.exe).Source -ArgumentList 'gateway.mjs' -WorkingDirectory $PSScriptRoot -RedirectStandardOutput "$PSScriptRoot/logs/gateway.out" -RedirectStandardError "$PSScriptRoot/logs/gateway.err" -WindowStyle Hidden -PassThru
        $proc.Id | Set-Content -Encoding ascii -LiteralPath logs/gateway.pid
        Start-Sleep -Seconds 2
        if ($proc.HasExited) {throw 'Local gateway failed. See logs/gateway.err'}
    }
    Write-Output 'Local chat http://127.0.0.1:8079/'
    Write-Output 'OpenAI-compatible base URL http://127.0.0.1:8079/v1'
} finally {Pop-Location}
