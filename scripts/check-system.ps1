<#
.SYNOPSIS
    Read-only health check dashboard for Driver Guardian (Podman, Oracle, FastAPI, ADB, Device).
#>
param(
    [int]$BackendPort = 8000,
    [int]$DeviceReversePort = 8001,
    [string]$DeviceSerial = ""
)

$ErrorActionPreference = "Continue"
Write-Host "=== DRIVER GUARDIAN - SYSTEM HEALTH CHECK ===" -ForegroundColor Cyan

# 1. Podman & Oracle
if (Get-Command podman -ErrorAction SilentlyContinue) {
    $ora = podman inspect --format "{{.State.Status}} {{if .State.Health}}{{.State.Health.Status}}{{end}}" oracle-free-lite 2>$null
    Write-Host ("[Oracle]   {0}" -f $(if ($ora) { $ora } else { "NOT RUNNING / UNREACHABLE" })) -ForegroundColor $(if ($ora -match "healthy") { "Green" } else { "Yellow" })
} else {
    Write-Host "[Oracle]   podman CLI not installed" -ForegroundColor Yellow
}

# 2. FastAPI /health & /health/database
try {
    $h = Invoke-RestMethod -Uri "http://127.0.0.1:$BackendPort/health" -Method Get -TimeoutSec 3
    Write-Host "[FastAPI]  /health -> 200 OK ($($h.service))" -ForegroundColor Green
} catch {
    Write-Host "[FastAPI]  /health -> UNREACHABLE on 127.0.0.1:$BackendPort" -ForegroundColor Red
}

try {
    $db = Invoke-RestMethod -Uri "http://127.0.0.1:$BackendPort/health/database" -Method Get -TimeoutSec 5
    Write-Host "[Database] /health/database -> 200 OK ($($db.database_user)@$($db.container_name))" -ForegroundColor Green
} catch {
    Write-Host "[Database] /health/database -> FAIL / 503" -ForegroundColor Red
}

# 3. ADB & Device
$adb = Join-Path $env:LOCALAPPDATA "Android\Sdk\platform-tools\adb.exe"
if (-not (Test-Path $adb)) { $adb = (Get-Command adb -ErrorAction SilentlyContinue).Source }
if ($adb -and (Test-Path $adb)) {
    $devLines = (& $adb devices -l | Select-Object -Skip 1) | Where-Object { $_ -match "\sdevice\s" }
    if ($devLines) {
        $devLines | ForEach-Object { Write-Host "[Device]   $_" -ForegroundColor Green }
        $serial = if ($DeviceSerial) { $DeviceSerial } else { (($devLines | Select-Object -First 1) -split "\s+")[0] }
        $rev = (& $adb -s $serial reverse --list) -join "; "
        Write-Host ("[Reverse]  {0}" -f $(if ($rev) { $rev } else { "(none)" })) -ForegroundColor $(if ($rev -match "$DeviceReversePort") { "Green" } else { "Yellow" })
        $phoneDb = & $adb -s $serial shell "curl -s http://127.0.0.1:$DeviceReversePort/health/database 2>/dev/null"
        Write-Host ("[Phone]    http://127.0.0.1:$DeviceReversePort/health/database -> $phoneDb") -ForegroundColor $(if ($phoneDb -match '"status":"ok"') { "Green" } else { "Yellow" })
    } else {
        Write-Host "[Device]   No physical Android device connected" -ForegroundColor Yellow
    }
} else {
    Write-Host "[ADB]      adb.exe not found" -ForegroundColor Red
}
