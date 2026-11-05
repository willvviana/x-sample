# Shared helpers for the X-Sample setup and migration scripts (dot-sourced, not run directly).
# Windows PowerShell 5.1 compatible; ASCII only (5.1 reads BOM-less scripts as ANSI).

$ErrorActionPreference = "Stop"
$script:Root = Split-Path -Parent $PSScriptRoot
$script:Engine = Join-Path $script:Root "engine"
$script:Ui = Join-Path $script:Root "ui"
$script:Reports = Join-Path $script:Engine "test-reports"

function Write-Step([string]$Text) { Write-Host ""; Write-Host "== $Text" -ForegroundColor Cyan }
function Write-Ok([string]$Text) { Write-Host "  [ok]   $Text" -ForegroundColor Green }
function Write-Warn2([string]$Text) { Write-Host "  [warn] $Text" -ForegroundColor Yellow }
function Write-Fail([string]$Text) { Write-Host "  [FAIL] $Text" -ForegroundColor Red }

function Get-ToolPath([string]$Name) {
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -eq $cmd) { return $null }
    return $cmd.Source
}

function Get-NativeOutput {
    # Output of a native command, ignoring its stderr. In Windows PowerShell 5.1, redirecting
    # native stderr under ErrorActionPreference=Stop turns any stderr line into an error.
    param([string]$File, [string[]]$Arguments)
    $old = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try { return (& $File @Arguments 2>$null) } finally { $ErrorActionPreference = $old }
}

function Invoke-Native {
    # Runs a native command with an argument array; throws on a non-zero exit code.
    param([string]$File, [string[]]$Arguments, [string]$What)
    & $File @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$What failed (exit code $LASTEXITCODE)" }
}

function Invoke-XSample {
    # The engine CLI through the locked virtual environment, without re-syncing it.
    # `python -m` avoids the generated xsample.exe, which Application Control may block.
    param([string[]]$Arguments)
    # Output goes to the host so the function returns only the exit code; use --report files
    # for machine-readable results.
    & uv run --project $script:Engine --no-sync python -m xsample.cli @Arguments | Out-Host
    return $LASTEXITCODE
}

function Get-RepoState {
    $state = [ordered]@{ commit = $null; branch = $null; dirty = $null; checkpoint = $null }
    if ($null -eq (Get-ToolPath "git")) { return $state }
    Push-Location $script:Root
    try {
        $state.commit = Get-NativeOutput "git" @("rev-parse", "HEAD")
        $state.branch = Get-NativeOutput "git" @("rev-parse", "--abbrev-ref", "HEAD")
        $state.dirty = @(Get-NativeOutput "git" @("status", "--porcelain")).Count
    } finally { Pop-Location }
    $checkpoints = Join-Path $script:Root "docs\CHECKPOINTS.md"
    if (Test-Path $checkpoints) {
        $line = Get-Content $checkpoints | Where-Object { $_ -match '^\|\s*\d{4}-\d{2}-\d{2}' } | Select-Object -Last 1
        if ($line -and $line -match '\b([0-9a-f]{7,40})\b') { $state.checkpoint = $Matches[1] }
    }
    return $state
}

function Get-AssistantDir {
    # Claude Code keeps per-project transcripts under ~/.claude/projects/<path with separators
    # replaced by '-'>. Private: only included in backups when asked for explicitly.
    $slug = ($script:Root -replace '[:\\/]', '-')
    return Join-Path $env:USERPROFILE (".claude\projects\" + $slug)
}
