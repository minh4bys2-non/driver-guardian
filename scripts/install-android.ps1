<#
.SYNOPSIS
    Builds (optional) and installs Driver Guardian Debug APK configured for USB reverse port 8001 onto a connected Android device.
#>
param(
    [switch]$Build,
    [switch]$Launch,
    [string]$DeviceSerial = "",
    [int]$DeviceReversePort = 8001,
    [int]$BackendPort = 8000
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$AndroidDir = Join-Path $RepoRoot "system\android"
$ApkPath = Join-Path $AndroidDir "app\build\outputs\apk\debug\app-debug.apk"

$adb = Join-Path $env:LOCALAPPDATA "Android\Sdk\platform-tools\adb.exe"
if (-not (Test-Path $adb)) { $adb = (Get-Command adb -ErrorAction SilentlyContinue).Source }
if (-not $adb -or -not (Test-Path $adb)) {
    throw "adb.exe not found. Set ANDROID_HOME or install Android SDK Platform-Tools."
}

if ($Build -or -not (Test-Path $ApkPath)) {
    Write-Host "[Build] Assembling Debug APK for http://127.0.0.1:$DeviceReversePort/..." -ForegroundColor Cyan
    $env:ANDROID_HOME = Split-Path (Split-Path $adb -Parent) -Parent
    Push-Location $AndroidDir
    try {
        & .\gradlew.bat assembleDebug "-PDRIVER_GUARDIAN_API_BASE_URL=http://127.0.0.1:$DeviceReversePort/" --no-daemon
        if ($LASTEXITCODE -ne 0) { throw "Gradle assembleDebug failed with exit code $LASTEXITCODE" }
    } finally {
        Pop-Location
    }
}

$devLines = (& $adb devices | Select-Object -Skip 1) | Where-Object { $_ -match "\tdevice$" }
$serial = if ($DeviceSerial) { $DeviceSerial } else { ($devLines | ForEach-Object { ($_ -split "\t")[0] } | Select-Object -First 1) }
if (-not $serial) {
    throw "No Android device connected via USB."
}

$hash = (Get-FileHash $ApkPath -Algorithm SHA256).Hash
Write-Host "[Install] Installing $ApkPath (SHA-256: $hash) onto $serial..." -ForegroundColor Cyan
& $adb -s $serial reverse "tcp:$DeviceReversePort" "tcp:$BackendPort" | Out-Null
& $adb -s $serial install -r -g $ApkPath
if ($LASTEXITCODE -ne 0) { throw "adb install failed with exit code $LASTEXITCODE" }
Write-Host "[Install] Success on $serial" -ForegroundColor Green

if ($Launch) {
    & $adb -s $serial shell am force-stop com.example.driverguardian
    Start-Sleep -Milliseconds 500
    & $adb -s $serial shell am start -W -n com.example.driverguardian/.MainActivity
}
