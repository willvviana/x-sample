# Smoke checks, and with -Full the complete test gate. Results: engine\test-reports\.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\run-smoke-tests.ps1
#          [-Gpu auto|require|off] [-NoModels] [-Full] [-ExpectGpu "<adapter name>"]
#          [-ReportsDir <folder>]   (default engine\test-reports; tests use a temporary folder)
#   -Full       also pytest, -m gpu (when a GPU is detected), ruff, mypy, npm run check, e2e
#   -ExpectGpu  adapter the GPU tests must verify (default: XSAMPLE_EXPECT_GPU, else the
#               detected AMD/NVIDIA/Intel adapter); the reference profile is "RX 5700 XT"
param(
    [ValidateSet("auto", "require", "off")][string]$Gpu = "auto",
    [switch]$NoModels,
    [switch]$Full,
    [string]$ExpectGpu = "",
    [string]$ReportsDir = ""
)
. (Join-Path $PSScriptRoot "_common.ps1")
if ($ReportsDir) { $script:Reports = $ReportsDir }
New-Item -ItemType Directory -Force -Path $script:Reports | Out-Null
$summary = [ordered]@{ started = (Get-Date).ToString("o"); repo = (Get-RepoState); steps = [ordered]@{} }
$failed = $false

function Step([string]$Name, [scriptblock]$Body) {
    Write-Step $Name
    $t = Get-Date
    # Only an integer 0 is a pass: a body that returns nothing or something else is a failure.
    $code = @(& $Body) | Select-Object -Last 1
    $ok = ($code -is [int]) -and ($code -eq 0)
    $summary.steps[$Name] = [ordered]@{ ok = $ok; exit = $code; blocked = ($code -eq 126); seconds = [int]((Get-Date) - $t).TotalSeconds }
    if ($ok) { Write-Ok $Name } else { Write-Fail "$Name (exit $code$(if ($code -eq 126) { ', launcher blocked by Application Control' }))"; $script:failed = $true }
}

$smoke = @("smoke", "--gpu", $Gpu, "--report", (Join-Path $script:Reports "smoke.json"))
if (-not $NoModels) { $smoke += "--with-models" }
Step "smoke" { Invoke-XSample $smoke }

if ($Full) {
    # Tools run through `xsample gate run` (engine/src/xsample/maintenance/gate.py): it prefers
    # `python -m <tool>` (Application Control has intermittently blocked generated launchers
    # such as pytest.exe and mypy.exe, os error 4551), runs the tool exactly once, passes its
    # exit code through, and reports a blocked launcher as exit 126 instead of hiding it.
    # Options such as --cwd must come before the tool name.
    #
    # pytest must start in engine\: from the repository root it finds no config, so the
    # default marker filter is lost and the opt-in `hardware` tests would record from the
    # real microphone and loopback devices. The explicit -m guards against that as well.
    function Invoke-Pytest([string]$Marker) {
        return (Invoke-XSample @("gate", "run", "--cwd", $script:Engine, "pytest", "--", "-q", "-p", "no:cacheprovider", "-m", $Marker))
    }
    Step "pytest" { Invoke-Pytest "not gpu and not hardware" }
    if (-not $ExpectGpu) { $ExpectGpu = $env:XSAMPLE_EXPECT_GPU }
    if (-not $ExpectGpu) {
        $hw = Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match "AMD|Radeon|NVIDIA|Intel\(R\) Arc" } | Select-Object -First 1
        if ($hw) { $ExpectGpu = ($hw.Name -replace '^(AMD|NVIDIA|Intel\(R\))\s+', '').Trim() }
    }
    if ($Gpu -ne "off" -and $ExpectGpu) {
        $env:XSAMPLE_EXPECT_GPU = $ExpectGpu
        Write-Host "  GPU tests expect adapter: $ExpectGpu"
        Step "pytest -m gpu" { Invoke-Pytest "gpu and not hardware" }
    } else {
        $summary.steps["pytest -m gpu"] = [ordered]@{ ok = $null; skipped = "no GPU expected or detected" }
    }
    # ruff has no `python -m` form; the gate uses its launcher (the packaged binary, never
    # blocked so far). A one-off "Failed to find builtin module mypy_extensions" under
    # `python -m mypy` on 2026-11-04 could not be reproduced; it is reported as a failure
    # (exit 2), not retried another way.
    $engineArgs = @("gate", "run", "--cwd", $script:Engine)
    Step "ruff check" { Invoke-XSample ($engineArgs + @("ruff", "--", "check", ".")) }
    Step "ruff format" { Invoke-XSample ($engineArgs + @("ruff", "--", "format", "--check", ".")) }
    Step "mypy" { Invoke-XSample ($engineArgs + @("mypy")) }
    Push-Location $script:Ui
    try {
        Step "npm run check" { & npm run check | Out-Host; $LASTEXITCODE }
        Step "npm run test:e2e" { & npm run test:e2e | Out-Host; $LASTEXITCODE }
    } finally { Pop-Location }
}

$summary.finished = (Get-Date).ToString("o")
$summary.ok = -not $failed
$summary | ConvertTo-Json -Depth 6 | Out-File -FilePath (Join-Path $script:Reports "smoke-summary.json") -Encoding utf8
Write-Step ($(if ($failed) { "FAILED" } else { "PASSED" }))
if ($failed) { exit 1 }
exit 0
