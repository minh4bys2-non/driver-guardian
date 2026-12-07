<#
.SYNOPSIS
    One-Click startup for Driver Guardian (Oracle FREEPDB1 + FastAPI + ADB Reverse 8001->8000).
.DESCRIPTION
    Starts Podman/Oracle if needed, verifies .env and Python venv, starts FastAPI without duplicates,
    verifies /health and /health/database, detects connected Android device, binds adb reverse 8001->8000,
    and verifies end-to-end phone-to-backend connectivity. Never hardcodes passwords or JWT secrets.
#>
param(
    [string]$EnvFile = "",
    [string]$PythonExe = "",
    [string]$DeviceSerial = "",
    [int]$BackendPort = 8000,
    [int]$DeviceReversePort = 8001,
    [int]$StartupTimeoutSec = 90
)

$ErrorActionPreference = "Continue"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$BackendDir = Join-Path $RepoRoot "system\backend"
$PidFile = Join-Path $PSScriptRoot ".runtime_pids.json"

function Find-Adb {
    $candidates = @()
    if ($env:ANDROID_HOME) { $candidates += Join-Path $env:ANDROID_HOME "platform-tools\adb.exe" }
    if ($env:ANDROID_SDK_ROOT) { $candidates += Join-Path $env:ANDROID_SDK_ROOT "platform-tools\adb.exe" }
    $candidates += Join-Path $env:LOCALAPPDATA "Android\Sdk\platform-tools\adb.exe"
    $cmd = Get-Command adb -ErrorAction SilentlyContinue
    if ($cmd) { $candidates += $cmd.Source }
    return ($candidates | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1)
}

function Find-Python {
    param([string]$Override)
    if ($Override -and (Test-Path $Override)) { return $Override }
    $candidates = @(
        (Join-Path $BackendDir ".venv\Scripts\python.exe"),
        (Join-Path (Split-Path $RepoRoot -Parent) "driver-guardian-onnx-recovered-worktree\system\backend\.venv\Scripts\python.exe")
    )
    $found = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
    if ($found) { return $found }
    $sysPy = Get-Command python -ErrorAction SilentlyContinue
    if ($sysPy) { return $sysPy.Source }
    return $null
}

function Find-EnvFile {
    param([string]$Override)
    if ($Override -and (Test-Path $Override)) { return $Override }
    $candidates = @(
        (Join-Path $BackendDir ".env"),
        (Join-Path (Split-Path $RepoRoot -Parent) "driver-guardian-onnx-recovered-worktree\system\backend\.env")
    )
    return ($candidates | Where-Object { Test-Path $_ } | Select-Object -First 1)
}

Write-Host "=== DRIVER GUARDIAN - ONE-CLICK SYSTEM STARTUP ===" -ForegroundColor Cyan

# 1. Android SDK / ADB
$adb = Find-Adb
if (-not $adb) {
    Write-Warning "[ADB] adb.exe not found. Set ANDROID_HOME or install Android SDK Platform-Tools."
} else {
    Write-Host "[ADB] Found: $adb" -ForegroundColor Green
}

# 2. Podman Machine & Oracle Free container
$oracleOk = $false
if (Get-Command podman -ErrorAction SilentlyContinue) {
    $mList = podman machine list --format "{{.Name}} {{.Running}}" 2>&1
    if ($mList -notmatch "true") {
        Write-Host "[Podman] Starting podman machine..."
        podman machine start | Out-Null
    }
    $oraStatus = podman inspect --format "{{.State.Status}}" oracle-free-lite 2>$null
    if ($oraStatus -ne "running") {
        Write-Host "[Oracle] Starting container oracle-free-lite..."
        podman start oracle-free-lite | Out-Null
    }
    $deadline = (Get-Date).AddSeconds($StartupTimeoutSec)
    while ((Get-Date) -lt $deadline) {
        $health = podman inspect --format "{{.State.Status}} {{if .State.Health}}{{.State.Health.Status}}{{end}}" oracle-free-lite 2>$null
        if ($health -match "healthy") {
            $oracleOk = $true
            break
        }
        Start-Sleep -Seconds 2
    }
    if ($oracleOk) {
        Write-Host "[Oracle] oracle-free-lite is RUNNING & HEALTHY" -ForegroundColor Green
    } else {
        Write-Warning "[Oracle] oracle-free-lite did not report healthy within ${StartupTimeoutSec}s."
    }
} else {
    Write-Warning "[Podman] podman CLI not found; assuming external Oracle DB on configured DB_HOST."
}

# 3. Check .env & Python environment
$resolvedEnv = Find-EnvFile -Override $EnvFile
if (-not $resolvedEnv) {
    Write-Error "[Config] Missing backend .env file. Create system\backend\.env (see docs\DEPLOYMENT_GUIDE.md)."
    exit 1
}
Write-Host "[Config] Using .env: $resolvedEnv (secrets hidden)" -ForegroundColor Green

$resolvedPy = Find-Python -Override $PythonExe
if (-not $resolvedPy) {
    Write-Error "[Python] Python interpreter not found."
    exit 1
}
Write-Host "[Python] Using: $resolvedPy" -ForegroundColor Green

# 4. Start FastAPI only if port is not already serving /health
$alreadyRunning = $false
try {
    $hCheck = Invoke-RestMethod -Uri "http://127.0.0.1:$BackendPort/health" -Method Get -TimeoutSec 2
    if ($hCheck.status -eq "ok") {
        $alreadyRunning = $true
        Write-Host "[FastAPI] Already running on http://127.0.0.1:$BackendPort (no duplicate started)" -ForegroundColor Yellow
    }
} catch {}

$startedPid = $null
if (-not $alreadyRunning) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $resolvedPy
    $psi.Arguments = "-m uvicorn app.main:app --host 127.0.0.1 --port $BackendPort"
    $psi.WorkingDirectory = $BackendDir
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    Get-Content $resolvedEnv | ForEach-Object {
        if ($_ -match "^([^#=]+)=(.*)$") {
            $psi.EnvironmentVariables[$Matches[1].Trim()] = $Matches[2].Trim()
        }
    }
    $proc = [System.Diagnostics.Process]::Start($psi)
    $startedPid = $proc.Id
    Write-Host "[FastAPI] Launched uvicorn PID=$startedPid on 127.0.0.1:$BackendPort"
    @{
        fastapi_pid = $startedPid
        backend_port = $BackendPort
        device_reverse_port = $DeviceReversePort
        started_at = (Get-Date).ToString("o")
    } | ConvertTo-Json | Out-File -FilePath $PidFile -Encoding utf8
}

# 5. Verify /health and /health/database
$healthOk = $false; $dbOk = $false
$deadline = (Get-Date).AddSeconds(30)
while ((Get-Date) -lt $deadline) {
    try {
        $h = Invoke-RestMethod -Uri "http://127.0.0.1:$BackendPort/health" -Method Get -TimeoutSec 3
        if ($h.status -eq "ok") { $healthOk = $true }
        $db = Invoke-RestMethod -Uri "http://127.0.0.1:$BackendPort/health/database" -Method Get -TimeoutSec 5
        if ($db.status -eq "ok") { $dbOk = $true; break }
    } catch {
        Start-Sleep -Seconds 2
    }
}
Write-Host ("[FastAPI] /health = {0} | /health/database = {1}" -f $(if ($healthOk) { "200 OK" } else { "FAIL" }), $(if ($dbOk) { "200 OK" } else { "FAIL" })) -ForegroundColor $(if ($healthOk -and $dbOk) { "Green" } else { "Red" })

# 6. Detect physical Android device & bind ADB reverse 8001 -> 8000
if ($adb) {
    $devLines = (& $adb devices | Select-Object -Skip 1) | Where-Object { $_ -match "\tdevice$" }
    $serial = if ($DeviceSerial) { $DeviceSerial } else { ($devLines | ForEach-Object { ($_ -split "\t")[0] } | Select-Object -First 1) }
    if ($serial) {
        Write-Host "[Device] Connected: $serial" -ForegroundColor Green
        & $adb -s $serial reverse "tcp:$DeviceReversePort" "tcp:$BackendPort" | Out-Null
        if ($LASTEXITCODE -eq 0) {
            Write-Host "[ADB Reverse] Bound tcp:$DeviceReversePort -> tcp:$BackendPort on $serial" -ForegroundColor Green
            $phoneRes = & $adb -s $serial shell "curl -s http://127.0.0.1:$DeviceReversePort/health/database 2>/dev/null"
            if ($phoneRes -match '"status":"ok"') {
                Write-Host "[Phone->Backend] Verified 200 OK from device: $phoneRes" -ForegroundColor Green
            } else {
                Write-Warning "[Phone->Backend] Could not verify curl from device (output: $phoneRes)"
            }
        } else {
            Write-Warning "[ADB Reverse] Failed to bind tcp:$DeviceReversePort -> tcp:$BackendPort"
        }
    } else {
        Write-Warning "[Device] No Android device connected via USB."
    }
}

Write-Host "=== STARTUP COMPLETE ===" -ForegroundColor Cyan
