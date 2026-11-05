# Level-B migration rehearsal (docs/MIGRATION.md section 7): writes a Windows Sandbox
# configuration (.wsb) that runs scripts\migration-acceptance.ps1 in a clean, disposable
# Windows with networking disabled. Runs on the host and needs no administrator rights.
# It changes no system settings and does not enable Windows Sandbox: if the feature is
# missing, it says so and stops after writing the files.
#
# The sandbox sees, read-only: this repository (as the clone source), the installed tools
# (Git, uv, Node.js, FFmpeg), the uv / npm / Playwright caches, and the inputs copied
# into <Out>\in. It writes only to <Out>\out. Nothing is downloaded, by the host or by the
# sandbox.
#
# Usage: powershell -ExecutionPolicy Bypass -File scripts\sandbox\new-sandbox-config.ps1 -Out <empty dir>
#          [-StateBackup <file.xsbackup>] [-OverlayPatch <file.patch>] [-Branch <name>]
#          [-ExpectCommit <sha>] [-Gpu auto|require|off] [-NoVGpu] [-MemoryMB 8192] [-SkipFullTests]
# Then: open <Out>\x-sample-acceptance.wsb (double-click). Results: <Out>\out\.
param(
    [Parameter(Mandatory = $true)][string]$Out,
    [string]$StateBackup = "",
    [string]$OverlayPatch = "",
    [string]$Branch = "",
    [string]$ExpectCommit = "",
    [ValidateSet("auto", "require", "off")][string]$Gpu = "auto",
    [switch]$NoVGpu,
    [ValidateRange(4096, 65536)][int]$MemoryMB = 8192,
    [switch]$SkipFullTests
)
. (Join-Path (Split-Path $PSScriptRoot -Parent) "_common.ps1")

if ((Test-Path $Out) -and @(Get-ChildItem -Force $Out).Count -gt 0) { throw "$Out must be empty or absent." }
New-Item -ItemType Directory -Force -Path (Join-Path $Out "in"), (Join-Path $Out "out") | Out-Null
$Out = (Resolve-Path $Out).Path
$inDir = Join-Path $Out "in"

function Get-ToolDir([string]$Name, [int]$Up) {
    $path = Get-ToolPath $Name
    if ($null -eq $path) { throw "$Name is not on PATH; install it first (docs/DEVELOPMENT.md)." }
    $dir = Split-Path ((Get-Item $path).FullName) -Parent
    for ($i = 0; $i -lt $Up; $i++) { $dir = Split-Path $dir -Parent }
    return $dir
}

Write-Step "Tools and caches (mapped read-only)"
$maps = New-Object System.Collections.Generic.List[object]
function Add-Map([string]$HostFolder, [string]$SandboxFolder, [bool]$ReadOnly, [bool]$Optional = $false) {
    if (-not (Test-Path $HostFolder)) {
        if ($Optional) { Write-Warn2 "not found, skipped: $HostFolder"; return }
        throw "Required folder not found: $HostFolder"
    }
    $maps.Add([ordered]@{ host = (Resolve-Path $HostFolder).Path; sandbox = $SandboxFolder; readOnly = $ReadOnly })
    Write-Ok "$SandboxFolder <- $HostFolder$(if ($ReadOnly) { ' (read-only)' } else { '' })"
}
Add-Map $script:Root "C:\kit\repo" $true
Add-Map (Get-ToolDir "git" 1) "C:\kit\tools\git" $true          # ...\Git\cmd\git.exe -> ...\Git
Add-Map (Get-ToolDir "uv" 0) "C:\kit\tools\uv" $true
Add-Map (Get-ToolDir "node" 0) "C:\kit\tools\node" $true
Add-Map (Get-ToolDir "ffmpeg" 0) "C:\kit\tools\ffmpeg" $true
Add-Map ((Get-NativeOutput "uv" @("cache", "dir")) | Select-Object -First 1) "C:\kit\cache\uv" $true
Add-Map ((Get-NativeOutput "uv" @("python", "dir")) | Select-Object -First 1) "C:\kit\cache\uv-python" $true
Add-Map ((Get-NativeOutput "npm" @("config", "get", "cache")) | Select-Object -First 1) "C:\kit\cache\npm" $true
$pw = if ($env:PLAYWRIGHT_BROWSERS_PATH) { $env:PLAYWRIGHT_BROWSERS_PATH } else { Join-Path $env:LOCALAPPDATA "ms-playwright" }
Add-Map $pw "C:\kit\cache\ms-playwright" $true $true
Add-Map $inDir "C:\kit\in" $true
Add-Map (Join-Path $Out "out") "C:\kit\out" $false

Write-Step "Inputs"
Copy-Item (Join-Path $PSScriptRoot "bootstrap.ps1") $inDir
$config = [ordered]@{
    branch = $Branch; expectCommit = $ExpectCommit; gpu = $Gpu; skipFullTests = [bool]$SkipFullTests
    overlayPatch = ""; stateBackup = ""; created = (Get-Date).ToString("s")
}
if ($OverlayPatch) {
    Copy-Item $OverlayPatch (Join-Path $inDir "planned.patch")
    $config.overlayPatch = "planned.patch"
    Write-Ok "overlay patch: $OverlayPatch"
}
if ($StateBackup) {
    $sidecar = "$StateBackup.sha256"
    if (-not (Test-Path $sidecar)) { throw "Missing checksum file $sidecar (create backups with scripts\backup-state.ps1)." }
    $name = Split-Path $StateBackup -Leaf
    Copy-Item $StateBackup (Join-Path $inDir $name)
    Copy-Item $sidecar (Join-Path $inDir "$name.sha256")
    $config.stateBackup = $name
    Write-Ok "state backup: $StateBackup (private data: it stays on this machine, inside the sandbox)"
}
$config | ConvertTo-Json | Set-Content -Encoding ascii (Join-Path $inDir "sandbox-config.json")

Write-Step "Sandbox configuration"
function Esc([string]$s) { return [System.Security.SecurityElement]::Escape($s) }
$sb = New-Object System.Text.StringBuilder
[void]$sb.AppendLine("<Configuration>")
[void]$sb.AppendLine("  <Networking>Disable</Networking>")
[void]$sb.AppendLine("  <vGPU>$(if ($NoVGpu) { 'Disable' } else { 'Enable' })</vGPU>")
[void]$sb.AppendLine("  <MemoryInMB>$MemoryMB</MemoryInMB>")
[void]$sb.AppendLine("  <AudioInput>Disable</AudioInput>")
[void]$sb.AppendLine("  <VideoInput>Disable</VideoInput>")
[void]$sb.AppendLine("  <ClipboardRedirection>Disable</ClipboardRedirection>")
[void]$sb.AppendLine("  <PrinterRedirection>Disable</PrinterRedirection>")
[void]$sb.AppendLine("  <MappedFolders>")
foreach ($m in $maps) {
    [void]$sb.AppendLine("    <MappedFolder>")
    [void]$sb.AppendLine("      <HostFolder>$(Esc $m.host)</HostFolder>")
    [void]$sb.AppendLine("      <SandboxFolder>$(Esc $m.sandbox)</SandboxFolder>")
    [void]$sb.AppendLine("      <ReadOnly>$($m.readOnly.ToString().ToLowerInvariant())</ReadOnly>")
    [void]$sb.AppendLine("    </MappedFolder>")
}
[void]$sb.AppendLine("  </MappedFolders>")
[void]$sb.AppendLine("  <LogonCommand>")
[void]$sb.AppendLine("    <Command>powershell.exe -NoProfile -ExecutionPolicy Bypass -File C:\kit\in\bootstrap.ps1</Command>")
[void]$sb.AppendLine("  </LogonCommand>")
[void]$sb.AppendLine("</Configuration>")
$wsb = Join-Path $Out "x-sample-acceptance.wsb"
# The .wsb is XML; UTF-8 keeps non-ASCII host paths intact.
[System.IO.File]::WriteAllText($wsb, $sb.ToString(), (New-Object System.Text.UTF8Encoding($false)))
Write-Ok "wrote $wsb"

$exe = Join-Path $env:windir "System32\WindowsSandbox.exe"
if (Test-Path $exe) {
    Write-Ok "Windows Sandbox is available. Open $wsb to run; results appear in $(Join-Path $Out 'out')."
} else {
    Write-Warn2 "Windows Sandbox is not enabled on this machine. Enabling it changes system settings"
    Write-Warn2 "(administrator, restart) and needs the owner's approval. When approved, an administrator runs:"
    Write-Warn2 "  Enable-WindowsOptionalFeature -Online -FeatureName Containers-DisposableClientVM -All"
    Write-Warn2 "Hardware virtualization must also be enabled in the firmware."
}
