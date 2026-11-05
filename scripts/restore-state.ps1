# Restore a backup made by backup-state.ps1. Verifies the archive first; never overwrites a
# differing copy unless -Replace (which keeps it as <name>.pre-restore-<time>).
# Usage: powershell -ExecutionPolicy Bypass -File scripts\restore-state.ps1 -Archive <file.xsbackup>
#          [-Only projects,models,...] [-Replace] [-RestoreAssistant]
param(
    [Parameter(Mandatory = $true)][string]$Archive,
    [string]$Only = "",
    [switch]$Replace,
    [switch]$RestoreAssistant
)
. (Join-Path $PSScriptRoot "_common.ps1")
Write-Step "Verifying $Archive"
$code = Invoke-XSample @("backup", "verify", $Archive)
if ($code -ne 0) { exit $code }
$cmd = @("backup", "restore", $Archive, "--report", ($Archive + ".restore-report.json"))
if ($Only) { $cmd += @("--only", $Only) }
if ($Replace) { $cmd += "--replace" }
if ($RestoreAssistant) { $cmd += @("--assistant-dir", (Get-AssistantDir)) }
Write-Step "Restoring"
$code = Invoke-XSample $cmd
if ($code -ne 0) { exit $code }
Write-Step "Model status after restore"
exit (Invoke-XSample @("models", "status"))
