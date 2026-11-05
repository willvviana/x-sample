# Rebuild the X-Sample development environment from the lockfiles. Safe to rerun; needs no
# administrator rights. It never installs system tools (it prints how) and never downloads a
# model: models come from a verified local backup/folder, or later via restore-models.ps1.
#
# Usage: powershell -ExecutionPolicy Bypass -File scripts\setup-windows.ps1
#          [-Offline] [-ModelsBackup <file.xsbackup>] [-ModelsDir <folder>]
#          [-SkipUi] [-SkipSmoke] [-Gpu auto|require|off] [-Start]
#   -Offline       install only from the local uv/npm caches (no network)
#   -ModelsBackup  restore models (and model sources) from a verified backup archive
#   -ModelsDir     install models from a folder with <id>\<file> or flat files
param(
    [switch]$Offline,
    [string]$ModelsBackup = "",
    [string]$ModelsDir = "",
    [switch]$SkipUi,
    [switch]$SkipSmoke,
    [ValidateSet("auto", "require", "off")][string]$Gpu = "auto",
    [switch]$Start
)
. (Join-Path $PSScriptRoot "_common.ps1")
$started = Get-Date
New-Item -ItemType Directory -Force -Path $script:Reports | Out-Null

Write-Step "1-2. Prerequisites"
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "verify-environment.ps1") -PrereqOnly
if ($LASTEXITCODE -ne 0) { throw "Prerequisites are missing; install them as listed above and rerun." }

Write-Step "3. Python 3.12 (uv-managed, user scope)"
$found = Get-NativeOutput "uv" @("python", "find", "3.12")
if (-not $found) {
    if ($Offline) { throw "Python 3.12 is not installed and -Offline was given." }
    Invoke-Native "uv" @("python", "install", "3.12") "uv python install"
} else { Write-Ok "Python 3.12: $found" }

Write-Step "4. Engine dependencies (uv sync --locked)"
$syncArgs = @("sync", "--locked", "--project", $script:Engine)
if ($Offline) { $syncArgs += "--offline" }
Invoke-Native "uv" $syncArgs "uv sync"
Write-Ok "engine environment matches engine/uv.lock"

if (-not $SkipUi) {
    Write-Step "5. UI dependencies (npm ci) and build"
    Push-Location $script:Ui
    try {
        $lockHash = (Get-FileHash "package-lock.json" -Algorithm SHA256).Hash
        $marker = Join-Path $script:Ui "node_modules\.xsample-lock-sha256"
        if ((Test-Path $marker) -and ((Get-Content $marker -Raw).Trim() -eq $lockHash)) {
            Write-Ok "node_modules already matches package-lock.json"
        } else {
            $ciArgs = @("ci", "--no-audit", "--no-fund")
            if ($Offline) { $ciArgs += "--offline" }
            Invoke-Native "npm" $ciArgs "npm ci"
            Set-Content -Path $marker -Value $lockHash -Encoding ascii
        }
        Invoke-Native "npm" @("run", "build") "npm run build"
        Write-Ok "UI built (ui/dist)"
    } finally { Pop-Location }
}

Write-Step "6. Local folders"
$data = $(if ($env:XSAMPLE_DATA_DIR) { $env:XSAMPLE_DATA_DIR } else { Join-Path $env:LOCALAPPDATA "X-Sample" })
$projects = $(if ($env:XSAMPLE_PROJECTS_DIR) { $env:XSAMPLE_PROJECTS_DIR } else { Join-Path ([Environment]::GetFolderPath("MyDocuments")) "X-Sample Projects" })
foreach ($dir in @($data, (Join-Path $data "models"), $projects)) {
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    Write-Ok $dir
}
if ($projects -match "OneDrive") { Write-Warn2 "projects folder is inside OneDrive; set XSAMPLE_PROJECTS_DIR to a local folder" }

Write-Step "7. Models"
if ($ModelsBackup) {
    $code = Invoke-XSample @("backup", "restore", $ModelsBackup, "--only", "models,model-sources")
    if ($code -ne 0) { throw "model restore from backup failed" }
}
if ($ModelsDir) {
    $code = Invoke-XSample @("models", "install", $ModelsDir)
    if ($code -ne 0) { throw "model install from folder failed" }
}
$code = Invoke-XSample @("models", "status")
if ($code -ne 0) { throw "an installed model does not match its pin" }
Write-Host "  Missing models are optional (DSP fallback). Restore them with scripts\restore-models.ps1."

Write-Step "8. Environment check and backend detection"
$code = Invoke-XSample @("doctor", "--report", (Join-Path $script:Reports "doctor.json"))
if ($code -ne 0) { throw "xsample doctor reported failures" }

if (-not $SkipSmoke) {
    Write-Step "9-10. Smoke test (throwaway engine, CPU probe, GPU probe when present)"
    $smokeArgs = @("smoke", "--gpu", $Gpu, "--with-models", "--report", (Join-Path $script:Reports "smoke.json"))
    $code = Invoke-XSample $smokeArgs
    if ($code -ne 0) { throw "smoke test failed (engine/test-reports/smoke.json)" }
}

Write-Step "Done in $([int]((Get-Date) - $started).TotalSeconds) s"
if ($Start) {
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "start.ps1")
}
