# Back up private local state (never Git): projects, models, model sources, and optionally
# evaluation datasets, test reports and assistant transcripts. Close projects in X-Sample first.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\backup-state.ps1 -Output <file.xsbackup>
#          [-Include projects,models,model-sources,assistant-config,eval-datasets,test-reports,assistant]
#          [-SkipRegenerable] [-Overwrite]
param(
    [Parameter(Mandatory = $true)][string]$Output,
    [string]$Include = "projects,models,model-sources,assistant-config",
    [switch]$SkipRegenerable,
    [switch]$Overwrite
)
. (Join-Path $PSScriptRoot "_common.ps1")
$repo = Get-RepoState
$cmd = @("backup", "create", $Output, "--include", $Include, "--report", ($Output + ".report.json"))
if ($repo.commit) { $cmd += @("--git-commit", $repo.commit) }
if ($SkipRegenerable) { $cmd += "--skip-regenerable" }
if ($Overwrite) { $cmd += "--overwrite" }
if ($Include -match "test-reports") { $cmd += @("--test-reports-dir", $script:Reports) }
if ($Include -match "(^|,)assistant($|,)") {
    $assistant = Get-AssistantDir
    Write-Warn2 "including private assistant transcripts from $assistant (they may quote project details)"
    $cmd += @("--assistant-dir", $assistant)
}
Write-Step "Creating $Output"
$code = Invoke-XSample $cmd
if ($code -ne 0) { exit $code }
Write-Step "Verifying $Output"
$code = Invoke-XSample @("backup", "verify", $Output)
if ($code -eq 0) { Write-Ok "Copy the archive and its .sha256 file to a second drive, then verify that copy too." }
exit $code
