param([ValidateSet('status','start','tunnel','stop')][string]$Action='status')
$ErrorActionPreference = 'Stop'
$forward = '127.0.0.1:8033:127.0.0.1:8033'
$pidFile = Join-Path $PSScriptRoot 'api-tunnel.pid'
$logFile = Join-Path $PSScriptRoot 'api-tunnel.log'
function Get-DraftTunnel {
    if (Test-Path -LiteralPath $pidFile) {
        $tunnelId = [int](Get-Content -LiteralPath $pidFile -Raw)
        $proc = Get-CimInstance Win32_Process -Filter "ProcessId=$tunnelId"
        if ($proc -and $proc.Name -eq 'ssh.exe' -and $proc.CommandLine.Contains($forward) -and $proc.CommandLine.Contains('spark-0')) {
            return $proc
        }
    }
}
function Start-DraftTunnel {
    if (Get-DraftTunnel) { return }
    if (Get-NetTCPConnection -LocalPort 8033 -State Listen -ErrorAction SilentlyContinue) {
        throw 'Port 8033 is already in use by a different listener.'
    }
    $tunnel = Start-Process -FilePath (Get-Command ssh.exe).Source -ArgumentList @(
        '-N','-T','-o','BatchMode=yes','-o','ExitOnForwardFailure=yes',
        '-o','ServerAliveInterval=20','-o','ServerAliveCountMax=3','-L',$forward,'spark-0'
    ) -PassThru -WindowStyle Hidden -RedirectStandardError $logFile
    $tunnel.Id | Set-Content -Encoding ascii -LiteralPath $pidFile
    Start-Sleep -Seconds 1
    if ($tunnel.HasExited) { throw (Get-Content -LiteralPath $logFile -Raw) }
}
if ($Action -eq 'stop') {
    python -B (Join-Path $PSScriptRoot 'api_manage.py') stop
    if ($LASTEXITCODE -ne 0) { throw 'Shutdown did not complete.' }
    $owned = Get-DraftTunnel
    if ($owned) { Stop-Process -Id $owned.ProcessId }
    return
}
if ($Action -in @('start','tunnel')) {
    Start-DraftTunnel
}
if ($Action -eq 'start') {
    python -B (Join-Path $PSScriptRoot 'api_manage.py') start
    if ($LASTEXITCODE -ne 0) { throw 'Model startup did not complete.' }
}
Invoke-RestMethod -Uri 'http://127.0.0.1:8033/health' -TimeoutSec 5 | ConvertTo-Json -Depth 5
