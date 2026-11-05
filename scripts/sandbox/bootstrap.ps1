# Runs inside Windows Sandbox (LogonCommand of the .wsb written by new-sandbox-config.ps1).
# Copies the read-only caches to the sandbox disk, puts the mapped tools on PATH, clones the
# mapped repository and runs scripts\migration-acceptance.ps1 offline. Results and a
# transcript go to C:\kit\out (the only writable mapping). The sandbox has no network, and
# everything it writes is discarded when it closes. Self-contained: ASCII, PowerShell 5.1.
$ErrorActionPreference = "Stop"
$out = "C:\kit\out"
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
Start-Transcript -Path (Join-Path $out "sandbox-$stamp.log") | Out-Null
$exit = 1
try {
    $cfg = Get-Content "C:\kit\in\sandbox-config.json" -Raw | ConvertFrom-Json
    $work = "C:\work"
    New-Item -ItemType Directory -Force -Path $work | Out-Null

    Write-Host "== Caches (copied: uv and npm write to their caches)"
    $copies = [ordered]@{
        "C:\kit\cache\uv" = "$work\uv-cache"
        "C:\kit\cache\uv-python" = "$work\uv-python"
        "C:\kit\cache\npm" = "$work\npm-cache"
        "C:\kit\cache\ms-playwright" = "$work\ms-playwright"
    }
    foreach ($src in $copies.Keys) {
        if (-not (Test-Path $src)) { Write-Host "  (absent) $src"; continue }
        # robocopy exit codes below 8 mean success.
        & robocopy $src $copies[$src] /E /NFL /NDL /NJH /NP /R:1 /W:1 | Out-Null
        if ($LASTEXITCODE -ge 8) { throw "robocopy $src failed ($LASTEXITCODE)" }
        Write-Host "  $src -> $($copies[$src])"
    }
    $env:UV_CACHE_DIR = "$work\uv-cache"
    $env:UV_PYTHON_INSTALL_DIR = "$work\uv-python"
    $env:npm_config_cache = "$work\npm-cache"
    $env:PLAYWRIGHT_BROWSERS_PATH = "$work\ms-playwright"
    $env:PATH = "C:\kit\tools\git\cmd;C:\kit\tools\uv;C:\kit\tools\node;C:\kit\tools\ffmpeg;" + $env:PATH
    # The mapped repository belongs to a host account; Git refuses it without this. The
    # setting lives in the sandbox profile and disappears with it.
    & git config --global --add safe.directory "*"
    & git config --global core.autocrlf true

    Write-Host "== Tools"
    foreach ($t in "git", "uv", "node", "npm", "ffmpeg") {
        $c = Get-Command $t -ErrorAction SilentlyContinue
        Write-Host ("  {0,-7} {1}" -f $t, $(if ($c) { $c.Source } else { "MISSING" }))
    }
    $gpus = Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name }
    Write-Host "  GPUs: $($gpus -join '; ')"

    $script = "C:\kit\repo\scripts\migration-acceptance.ps1"
    $target = "$work\mig"
    $args2 = @("-Target", $target, "-Source", "C:\kit\repo", "-Offline", "-Gpu", $cfg.gpu)
    if ($cfg.branch) { $args2 += @("-Branch", $cfg.branch) }
    if ($cfg.expectCommit) { $args2 += @("-ExpectCommit", $cfg.expectCommit) }
    if ($cfg.overlayPatch) { $args2 += @("-OverlayPatch", (Join-Path "C:\kit\in" $cfg.overlayPatch)) }
    if ($cfg.stateBackup) { $args2 += @("-StateBackup", (Join-Path "C:\kit\in" $cfg.stateBackup)) }
    if ($cfg.skipFullTests) { $args2 += "-SkipFullTests" }
    Write-Host "== migration-acceptance.ps1 $($args2 -join ' ')"
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $script @args2
    $exit = $LASTEXITCODE

    $report = Join-Path $target "migration-acceptance.json"
    if (Test-Path $report) {
        $json = Get-Content $report -Raw | ConvertFrom-Json
        $json | Add-Member -NotePropertyName level -NotePropertyValue "B (Windows Sandbox, no network)" -Force
        $json | Add-Member -NotePropertyName sandbox_gpus -NotePropertyValue @($gpus) -Force
        $json | ConvertTo-Json -Depth 8 | Set-Content -Encoding utf8 (Join-Path $out "migration-acceptance-$stamp.json")
    } else {
        Write-Host "No report was written."
    }
    $smoke = Join-Path $target "x-sample\engine\test-reports"
    if (Test-Path $smoke) { Copy-Item -Recurse $smoke (Join-Path $out "test-reports-$stamp") }
} catch {
    Write-Host "Sandbox run failed: $_"
} finally {
    Set-Content -Encoding ascii (Join-Path $out "exit-code-$stamp.txt") "$exit"
    Stop-Transcript | Out-Null
}
Write-Host ""
Write-Host "Done (exit $exit). Results are in the host folder mapped to C:\kit\out. Close the sandbox to discard it."
