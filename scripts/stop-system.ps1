<#
.SYNOPSIS
    Safely stops only the Driver Guardian FastAPI process started by start-system.ps1
    and cleans up ADB reverse mappings. Optionally stops Oracle when -IncludeOracle is explicitly passed.
#>
param(
    [switch]$IncludeOracle,
    [string]$DeviceSerial = ""
)

$ErrorActionPreference = "Continue"
$PidFile = Join-Path $PSScriptRoot ".runtime_pids.json"

Write-Host "=== DRIVER GUARDIAN - SYSTEM STOP ===" -ForegroundColor Cyan

# 1. Stop ONLY the FastAPI process started by start-system.ps1
if (Test-Path $PidFile) {
    $meta = Get-Content $PidFile -Raw | ConvertFrom-Json
    $targetPid = $meta.fastapi_pid
    if ($targetPid) {
        $proc = Get-Process -Id $targetPid -ErrorAction SilentlyContinue
        if ($proc) {
            Stop-Process -Id $targetPid -Force -ErrorAction SilentlyContinue
            Write-Host "[FastAPI] Stopped script-managed uvicorn PID=$targetPid" -ForegroundColor Green
        } else {
            Write-Host "[FastAPI] Recorded PID=$targetPid is already exited."
        }
    }
    Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
} else {
    Write-Host "[FastAPI] No script-managed PID file found; leaving unrelated processes untouched." -ForegroundColor Yellow
}

# 2. Remove ADB reverse rule if device is connected
$adb = Join-Path $env:LOCALAPPDATA "Android\Sdk\platform-tools\adb.exe"
if (-not (Test-Path $adb)) { $adb = (Get-Command adb -ErrorAction SilentlyContinue).Source }
if ($adb -and (Test-Path $adb)) {
    $devLines = (& $adb devices | Select-Object -Skip 1) | Where-Object { $_ -match "\tdevice$" }
    $serial = if ($DeviceSerial) { $DeviceSerial } else { ($devLines | ForEach-Object { ($_ -split "\t")[0] } | Select-Object -First 1) }
    if ($serial) {
        & $adb -s $serial reverse --remove-all 2>$null
        Write-Host "[ADB] Cleared reverse mappings on $serial" -ForegroundColor Green
    }
}

# 3. Stop Oracle ONLY if explicitly requested
if ($IncludeOracle) {
    if (Get-Command podman -ErrorAction SilentlyContinue) {
        Write-Host "[Oracle] Stopping oracle-free-lite container..."
        podman stop oracle-free-lite | Out-Null
        Write-Host "[Oracle] Stopped oracle-free-lite." -ForegroundColor Green
    }
} else {
    Write-Host "[Oracle] Left running (pass -IncludeOracle to stop oracle-free-lite)." -ForegroundColor Yellow
}

Write-Host "=== STOP COMPLETE ===" -ForegroundColor Cyan
