# Smoke checks, and with -Full the complete test gate. Results: engine\test-reports\.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\run-smoke-tests.ps1
#          [-Gpu auto|require|off] [-NoModels] [-Full] [-ExpectGpu "<adapter name>"]
#   -Full       also pytest, -m gpu (when a GPU is detected), ruff, mypy, npm run check, e2e
#   -ExpectGpu  adapter the GPU tests must verify (default: XSAMPLE_EXPECT_GPU, else the
#               detected AMD/NVIDIA/Intel adapter); the reference profile is "RX 5700 XT"
param(
    [ValidateSet("auto", "require", "off")][string]$Gpu = "auto",
    [switch]$NoModels,
    [switch]$Full,
    [string]$ExpectGpu = ""
)
. (Join-Path $PSScriptRoot "_common.ps1")
New-Item -ItemType Directory -Force -Path $script:Reports | Out-Null
$summary = [ordered]@{ started = (Get-Date).ToString("o"); repo = (Get-RepoState); steps = [ordered]@{} }
$failed = $false

function Step([string]$Name, [scriptblock]$Body) {
    Write-Step $Name
    $t = Get-Date
    $code = & $Body
    $ok = ($code -eq 0)
    $summary.steps[$Name] = [ordered]@{ ok = $ok; exit = $code; seconds = [int]((Get-Date) - $t).TotalSeconds }
    if ($ok) { Write-Ok $Name } else { Write-Fail "$Name (exit $code)"; $script:failed = $true }
}

$smoke = @("smoke", "--gpu", $Gpu, "--report", (Join-Path $script:Reports "smoke.json"))
if (-not $NoModels) { $smoke += "--with-models" }
Step "smoke" { Invoke-XSample $smoke }

if ($Full) {
    # pytest must start in engine\: from the repository root it finds no config, so the
    # default marker filter is lost and the opt-in `hardware` tests would record from the
    # real microphone and loopback devices. The explicit -m guards against that as well.
    function Invoke-Pytest([string]$Marker) {
        Push-Location $script:Engine
        try { & uv run --no-sync python -m pytest -q -p no:cacheprovider -m $Marker | Out-Host; return $LASTEXITCODE } finally { Pop-Location }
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
    Push-Location $script:Engine
    try {
        # ruff and mypy have no working `python -m` form here (ruff has no __main__, mypy
        # cannot find its stubs), so they use their launchers. pytest uses `python -m` because
        # Application Control has blocked its launcher in a fresh venv.
        Step "ruff check" { & uv run --no-sync ruff check . | Out-Host; $LASTEXITCODE }
        Step "ruff format" { & uv run --no-sync ruff format --check . | Out-Host; $LASTEXITCODE }
        Step "mypy" { & uv run --no-sync mypy | Out-Host; $LASTEXITCODE }
    } finally { Pop-Location }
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
