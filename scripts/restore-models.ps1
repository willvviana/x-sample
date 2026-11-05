# Restore approved models. Every path verifies against the pinned SHA-256 before installing.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\restore-models.ps1 <mode>
#   -VerifyOnly                         hash installed models against the manifest and pins
#   -FromBackup <file.xsbackup>         offline: models and model sources from a backup
#   -FromDir <folder>                   offline: verified files from a folder
#   -Upstream -Ids a,b [-Yes]           download the approved upstream sources for these models
#             [-AllowBuildDownloads]    ...and rebuild them in an isolated temporary venv
#                                       (downloads the pinned build packages: needs approval)
param(
    [switch]$VerifyOnly,
    [string]$FromBackup = "",
    [string]$FromDir = "",
    [switch]$Upstream,
    [string[]]$Ids = @(),
    [switch]$Yes,
    [switch]$AllowBuildDownloads
)
. (Join-Path $PSScriptRoot "_common.ps1")

$modes = @($VerifyOnly.IsPresent, [bool]$FromBackup, [bool]$FromDir, $Upstream.IsPresent) | Where-Object { $_ }
if (@($modes).Count -ne 1) { throw "Choose exactly one of -VerifyOnly, -FromBackup, -FromDir, -Upstream." }

if ($FromBackup) {
    Write-Step "Restoring models from $FromBackup"
    $code = Invoke-XSample @("backup", "restore", $FromBackup, "--only", "models,model-sources")
    if ($code -ne 0) { exit $code }
}
elseif ($FromDir) {
    Write-Step "Installing models from $FromDir"
    $code = Invoke-XSample @("models", "install", $FromDir)
    if ($code -ne 0) { exit $code }
}
elseif ($Upstream) {
    if ($Ids.Count -eq 0) { throw "Name the models with -Ids; nothing is downloaded by default." }
    $idList = ($Ids -join ",")
    Write-Step "Fetching approved upstream sources for $idList"
    $fetch = @("models", "fetch", "--ids", $idList)
    if ($Yes) { $fetch += "--yes" }
    $code = Invoke-XSample $fetch
    if ($code -ne 0) { exit $code }
    Write-Step "Rebuilding $idList"
    $rebuild = @("models", "rebuild", "--ids", $idList)
    if ($AllowBuildDownloads) { $rebuild += "--allow-build-downloads" }
    $code = Invoke-XSample $rebuild
    if ($code -eq 2) { Write-Warn2 "Rebuild only planned: rerun with -AllowBuildDownloads once approved." }
    if ($code -ne 0) { exit $code }
}

Write-Step "Model status"
$code = Invoke-XSample @("models", "status")
exit $code
