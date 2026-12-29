[CmdletBinding()]
param()
$ErrorActionPreference='Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    if (Test-Path -LiteralPath logs/gateway.pid) {
        $gatewayPid=[int](Get-Content -LiteralPath logs/gateway.pid -Raw)
        $app=Get-CimInstance Win32_Process -Filter "ProcessId = $gatewayPid"
        if ($app) {
            if ($app.Name -ne 'node.exe' -or $app.CommandLine -notmatch 'gateway\.mjs') {throw 'PID belongs to a different process'}
            $forwards=Get-CimInstance Win32_Process -Filter "ParentProcessId = $gatewayPid AND Name = 'ssh.exe'" | Where-Object { $_.CommandLine -match '127\.0\.0\.1:18079:127\.0\.0\.1:18079' }
            Stop-Process -Id $gatewayPid
            foreach ($proc in $forwards) {Stop-Process -Id $proc.ProcessId -ErrorAction SilentlyContinue}
        }
        Remove-Item -LiteralPath logs/gateway.pid
    }
    python -B serve.py stop
    if ($LASTEXITCODE) {throw 'Check service state on rtx5090-host'}
} finally {Pop-Location}
