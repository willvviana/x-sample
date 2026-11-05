# Read-only check of the prerequisites and the current environment. Changes nothing.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\verify-environment.ps1 [-PrereqOnly] [-Report <file>]
#   -PrereqOnly  only the system tools (works before setup, without the Python environment)
param(
    [switch]$PrereqOnly,
    [string]$Report = ""
)
. (Join-Path $PSScriptRoot "_common.ps1")

$results = New-Object System.Collections.Generic.List[object]
function Add-Result([string]$Id, [string]$Status, [string]$Detail) {
    $results.Add([ordered]@{ id = $Id; status = $Status; detail = $Detail })
    switch ($Status) {
        "ok" { Write-Ok "${Id}: $Detail" }
        "warn" { Write-Warn2 "${Id}: $Detail" }
        "fail" { Write-Fail "${Id}: $Detail" }
        default { Write-Host "  [info] ${Id}: $Detail" }
    }
}

Write-Step "System"
$os = Get-CimInstance Win32_OperatingSystem
Add-Result "windows" ($(if ([int]$os.BuildNumber -ge 19045) { "ok" } else { "warn" })) "$($os.Caption) build $($os.BuildNumber)"
Add-Result "powershell" "info" $PSVersionTable.PSVersion.ToString()
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
Add-Result "elevation" "info" ($(if ($admin) { "running elevated (not required)" } else { "not elevated (fine: setup needs no admin rights)" }))
foreach ($gpu in Get-CimInstance Win32_VideoController) {
    Add-Result "gpu" "info" "$($gpu.Name), driver $($gpu.DriverVersion)"
}
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
Add-Result "cpu" "info" "$($cpu.Name.Trim()), $($cpu.NumberOfLogicalProcessors) threads"
Add-Result "ram" "info" ("{0:N1} GiB" -f ($os.TotalVisibleMemorySize / 1MB))

Write-Step "Tools (documented prerequisites: docs/DEVELOPMENT.md)"
$required = @(
    @{ name = "git"; args = @("--version"); hint = "winget install --id Git.Git -e" },
    @{ name = "uv"; args = @("--version"); hint = "winget install --id astral-sh.uv -e   (or the user-level installer from astral.sh)" },
    @{ name = "node"; args = @("--version"); hint = "winget install --id OpenJS.NodeJS.LTS -e   (Node 24 tested, 22+ required)" },
    @{ name = "npm"; args = @("--version"); hint = "installed with Node.js" },
    @{ name = "ffmpeg"; args = @("-hide_banner", "-version"); hint = "winget install --id Gyan.FFmpeg -e   (full build; 9.0.2 tested)" },
    @{ name = "ffprobe"; args = @("-hide_banner", "-version"); hint = "installed with FFmpeg" }
)
foreach ($tool in $required) {
    $path = Get-ToolPath $tool.name
    if ($null -eq $path) {
        Add-Result "tool.$($tool.name)" "fail" "not found on PATH. Install: $($tool.hint)"
        continue
    }
    $version = (Get-NativeOutput $path $tool.args | Select-Object -First 1)
    Add-Result "tool.$($tool.name)" "ok" "$version ($path)"
}
$nodePath = Get-ToolPath "node"
if ($nodePath) {
    $major = [int]((& $nodePath --version) -replace '^v(\d+).*', '$1')
    if ($major -lt 22) { Add-Result "tool.node.version" "fail" "Node $major is older than 22" }
}

Write-Step "Repository"
$repo = Get-RepoState
Add-Result "git.commit" "info" "$($repo.branch) @ $($repo.commit)"
Add-Result "git.dirty" ($(if ($repo.dirty -eq 0) { "ok" } else { "warn" })) "$($repo.dirty) changed or untracked files"
if ($repo.checkpoint) {
    $match = $repo.commit -and $repo.commit.StartsWith($repo.checkpoint)
    Add-Result "git.checkpoint" ($(if ($match) { "ok" } else { "warn" })) "last approved checkpoint $($repo.checkpoint) (docs/CHECKPOINTS.md)"
} else {
    Add-Result "git.checkpoint" "info" "no checkpoint recorded in docs/CHECKPOINTS.md"
}
$venv = Join-Path $script:Engine ".venv\Scripts\python.exe"
Add-Result "engine.venv" ($(if (Test-Path $venv) { "ok" } else { "info" })) ($(if (Test-Path $venv) { "present" } else { "not created yet (run setup-windows.ps1)" }))
$nm = Join-Path $script:Ui "node_modules"
Add-Result "ui.node_modules" ($(if (Test-Path $nm) { "ok" } else { "info" })) ($(if (Test-Path $nm) { "present" } else { "not installed yet" }))
Add-Result "env.XSAMPLE_DATA_DIR" "info" ($(if ($env:XSAMPLE_DATA_DIR) { $env:XSAMPLE_DATA_DIR } else { "(default %LOCALAPPDATA%\X-Sample)" }))
Add-Result "env.XSAMPLE_PROJECTS_DIR" "info" ($(if ($env:XSAMPLE_PROJECTS_DIR) { $env:XSAMPLE_PROJECTS_DIR } else { "(default ~\Documents\X-Sample Projects)" }))
Add-Result "env.XSAMPLE_EXPECT_GPU" "info" ($(if ($env:XSAMPLE_EXPECT_GPU) { $env:XSAMPLE_EXPECT_GPU } else { "(not set; GPU tests default to 'RX 5700 XT')" }))

$engineChecks = $null
if (-not $PrereqOnly -and (Test-Path $venv)) {
    Write-Step "Engine environment (xsample doctor)"
    $tmp = [IO.Path]::GetTempFileName()
    try {
        $code = Invoke-XSample @("doctor", "--report", $tmp)
        $engineChecks = Get-Content $tmp -Raw | ConvertFrom-Json
        foreach ($c in $engineChecks.checks) { $results.Add([ordered]@{ id = "engine.$($c.id)"; status = $c.status; detail = $c.detail }) }
    } finally { Remove-Item $tmp -ErrorAction SilentlyContinue }
}

$failed = @($results | Where-Object { $_.status -eq "fail" }).Count
Write-Step "Summary"
Write-Host "  $failed failed, $(@($results | Where-Object { $_.status -eq 'warn' }).Count) warnings"
if ($Report) {
    $dir = Split-Path -Parent $Report
    if ($dir -and -not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir | Out-Null }
    [ordered]@{ ok = ($failed -eq 0); generated = (Get-Date).ToString("o"); repo = $repo; checks = $results } |
        ConvertTo-Json -Depth 6 | Out-File -FilePath $Report -Encoding utf8
}
if ($failed -gt 0) { exit 1 }
exit 0
