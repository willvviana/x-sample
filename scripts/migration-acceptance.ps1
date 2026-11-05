# Migration acceptance test (docs/MIGRATION.md section 7): clean clone -> setup -> restore ->
# launch -> CPU/GPU -> audio -> project restore -> tests -> continuity -> privacy.
# Results: <Target>\migration-acceptance.json. Nothing outside <Target> is modified, except
# that the shared uv/npm caches are read (and, without -Offline, filled).
#
# Usage: powershell -ExecutionPolicy Bypass -File scripts\migration-acceptance.ps1 -Target <empty dir>
#          [-Source <repo path or URL>] [-Branch <name>] [-ExpectCommit <sha>]
#          [-OverlayPatch <file.patch>] [-StateBackup <file.xsbackup>] [-Offline] [-IsolatedCaches]
#          [-Gpu auto|require|off] [-SkipFullTests]
#   -OverlayPatch        rehearsal before committing: a binary patch of the planned commits
#                        (e.g. `git diff --cached --binary` from a temporary index), applied
#                        with `git apply --index` so additions, deletions and untracking count
#   -IsolatedCaches      private uv/npm caches under <Target> (downloads every package again)
param(
    [Parameter(Mandatory = $true)][string]$Target,
    [string]$Source = "",
    [string]$Branch = "",
    [string]$ExpectCommit = "",
    [string]$OverlayPatch = "",
    [string]$StateBackup = "",
    [switch]$Offline,
    [switch]$IsolatedCaches,
    [ValidateSet("auto", "require", "off")][string]$Gpu = "auto",
    [switch]$SkipFullTests
)
. (Join-Path $PSScriptRoot "_common.ps1")
if ($Offline -and $IsolatedCaches) { throw "-Offline and -IsolatedCaches exclude each other (empty caches need downloads)." }
if (-not $Source) { $Source = $script:Root }
if ((Test-Path $Target) -and @(Get-ChildItem -Force $Target).Count -gt 0) { throw "$Target must be empty or absent." }
New-Item -ItemType Directory -Force -Path $Target | Out-Null
$Target = (Resolve-Path $Target).Path
$clone = Join-Path $Target "x-sample"
$results = New-Object System.Collections.Generic.List[object]
function Record([string]$Id, [string]$Status, [string]$Detail) {
    $results.Add([ordered]@{ id = $Id; status = $Status; detail = $Detail; at = (Get-Date).ToString("s") })
    switch ($Status) { "pass" { Write-Ok "${Id}: $Detail" } "fail" { Write-Fail "${Id}: $Detail" } default { Write-Warn2 "${Id} ($Status): $Detail" } }
}
function Run-Ps([string]$Script, [string[]]$Arguments) {
    & powershell -NoProfile -ExecutionPolicy Bypass -File $Script @Arguments | Out-Host
    return $LASTEXITCODE
}
function Clone-XSample([string[]]$Arguments) {
    & uv run --project (Join-Path $clone "engine") --no-sync python -m xsample.cli @Arguments | Out-Host
    return $LASTEXITCODE
}

# Isolation: everything the app writes goes under $Target.
$saved = @{}
$isolate = [ordered]@{
    XSAMPLE_DATA_DIR = (Join-Path $Target "data")
    XSAMPLE_PROJECTS_DIR = (Join-Path $Target "projects")
}
if ($IsolatedCaches) {
    $isolate["UV_CACHE_DIR"] = (Join-Path $Target "uv-cache")
    $isolate["npm_config_cache"] = (Join-Path $Target "npm-cache")
    $isolate["PLAYWRIGHT_BROWSERS_PATH"] = (Join-Path $Target "ms-playwright")
}
foreach ($k in $isolate.Keys) { $saved[$k] = [Environment]::GetEnvironmentVariable($k, "Process"); [Environment]::SetEnvironmentVariable($k, $isolate[$k], "Process") }
$started = Get-Date
try {
    Write-Step "M1 clean clone"
    $cloneArgs = @("clone", "--no-hardlinks")
    if ($Branch) { $cloneArgs += @("--branch", $Branch) }
    Invoke-Native "git" ($cloneArgs + @($Source, $clone)) "git clone"
    $head = (Get-NativeOutput "git" @("-C", $clone, "rev-parse", "HEAD"))
    if ($OverlayPatch) {
        Invoke-Native "git" @("-C", $clone, "apply", "--index", "--binary", "--whitespace=nowarn", (Resolve-Path $OverlayPatch).Path) "git apply"
        # Rewrite every file from the index so a patched .gitattributes (line endings) applies
        # to the whole tree, as it would in a clone of the committed state. checkout-index
        # skips files whose stat data is unchanged, so the fresh work tree (nothing built in it
        # yet) is emptied first.
        Get-ChildItem -Force $clone | Where-Object { $_.Name -ne ".git" } | Remove-Item -Recurse -Force -Confirm:$false
        Invoke-Native "git" @("-C", $clone, "checkout-index", "--force", "--all") "git checkout-index"
        # The contents now equal the index, but Git keeps flagging entries added under the old
        # attributes as modified; re-adding them changes no blob and clears that.
        Invoke-Native "git" @("-C", $clone, "add", "-u") "git add -u"
        $staged = @(Get-NativeOutput "git" @("-C", $clone, "diff", "--cached", "--name-only")).Count
        Record "M1.clone" "pass" "cloned $head + planned commits from the patch ($staged files; rehearsal, not yet committed)"
    } else {
        $status = @(Get-NativeOutput "git" @("-C", $clone, "status", "--porcelain")).Count
        Record "M1.clone" ($(if ($status -eq 0) { "pass" } else { "fail" })) "cloned $head, $status changed files"
    }

    Write-Step "M2 setup from documented prerequisites (twice: idempotency)"
    $setup = Join-Path $clone "scripts\setup-windows.ps1"
    $setupArgs = @("-SkipSmoke")
    if ($Offline) { $setupArgs += "-Offline" }
    if ($StateBackup) { $setupArgs += @("-ModelsBackup", $StateBackup) }
    $t = Get-Date
    $code = Run-Ps $setup $setupArgs
    Record "M2.setup" ($(if ($code -eq 0) { "pass" } else { "fail" })) "exit $code in $([int]((Get-Date) - $t).TotalSeconds) s"
    $t = Get-Date
    $code = Run-Ps $setup $setupArgs
    Record "M2.rerun" ($(if ($code -eq 0) { "pass" } else { "fail" })) "second run exit $code in $([int]((Get-Date) - $t).TotalSeconds) s"

    Write-Step "M3 models: verified restore, tamper rejection"
    if ($StateBackup) {
        $tmp = Join-Path $Target "models-status.json"
        $code = Clone-XSample @("models", "status", "--require-all", "--report", $tmp)
        Record "M3.models" ($(if ($code -eq 0) { "pass" } else { "fail" })) "all manifest models restored and hash-verified (exit $code)"
        $installed = Get-ChildItem (Join-Path $isolate.XSAMPLE_DATA_DIR "models") -Recurse -Filter *.onnx | Select-Object -First 1
        if ($installed) {
            $bad = Join-Path $Target "tampered\$($installed.Directory.Name)"
            New-Item -ItemType Directory -Force -Path $bad | Out-Null
            $bytes = [IO.File]::ReadAllBytes($installed.FullName); $bytes[1000] = $bytes[1000] -bxor 0xFF
            [IO.File]::WriteAllBytes((Join-Path $bad $installed.Name), $bytes)
            $code = Clone-XSample @("models", "install", (Split-Path -Parent $bad), "--data-dir", (Join-Path $Target "tamper-data"))
            Record "M3.tamper" ($(if ($code -eq 1) { "pass" } else { "fail" })) "tampered $($installed.Name) rejected (exit $code, want 1)"
        }
    } else { Record "M3.models" "skip" "no -StateBackup given" }

    Write-Step "M4-M7 launch, CPU fallback, GPU, audio (smoke)"
    $smokeNoModels = Join-Path $Target "smoke-cpu.json"
    $code = Clone-XSample @("smoke", "--gpu", "off", "--report", $smokeNoModels)
    Record "M5.cpu_fallback" ($(if ($code -eq 0) { "pass" } else { "fail" })) "no models, GPU off: DSP analysis end to end (exit $code)"
    $smokeFull = Join-Path $Target "smoke-gpu.json"
    $code = Clone-XSample @("smoke", "--gpu", $Gpu, "--with-models", "--report", $smokeFull)
    $smoke = Get-Content $smokeFull -Raw | ConvertFrom-Json
    $csp = $smoke.checks | Where-Object { $_.id -eq "ui.csp" }
    Record "M4.launch" ($(if ($code -eq 0 -and $csp.status -eq "pass") { "pass" } else { "fail" })) "engine + built UI served with CSP: $($csp.status)"
    $dml = $smoke.checks | Where-Object { $_.id -eq "probe.directml" }
    $gpuStatus = $(if ($dml.status -eq "pass") { "pass" } elseif ($dml.status -eq "skip") { "skip" } else { "fail" })
    Record "M6.gpu" $gpuStatus "strict DirectML probe: $($dml.detail)"
    Record "M7.audio" ($(if ($code -eq 0) { "pass" } else { "fail" })) "generated non-ASCII-named FLAC imported, analysed, corrected, exported (exit $code)"

    Write-Step "M8 project restore"
    if ($StateBackup) {
        $code = Clone-XSample @("backup", "restore", $StateBackup, "--only", "projects", "--report", (Join-Path $Target "restore-projects.json"))
        $rep = Get-Content (Join-Path $Target "restore-projects.json") -Raw | ConvertFrom-Json
        $n = @($rep.units).Count
        Record "M8.projects" ($(if ($code -eq 0 -and $n -gt 0) { "pass" } elseif ($n -eq 0) { "skip" } else { "fail" })) "$n project(s), restore exit $code"
        $code = Clone-XSample @("backup", "restore", $StateBackup, "--only", "projects")
        Record "M8.idempotent" ($(if ($code -eq 0) { "pass" } else { "fail" })) "second restore leaves everything unchanged (exit $code)"
    } else { Record "M8.projects" "skip" "no -StateBackup given" }

    Write-Step "M9 tests"
    if ($SkipFullTests) { Record "M9.tests" "skip" "-SkipFullTests" } else {
        $code = Run-Ps (Join-Path $clone "scripts\run-smoke-tests.ps1") @("-Full", "-Gpu", $Gpu)
        Record "M9.tests" ($(if ($code -eq 0) { "pass" } else { "fail" })) "pytest, -m gpu, ruff, mypy, npm run check, e2e (exit $code; see clone engine\test-reports\smoke-summary.json)"
    }

    Write-Step "M10 continuity"
    $now = Get-NativeOutput "git" @("-C", $clone, "rev-parse", "HEAD")
    if ($ExpectCommit) {
        Record "M10.commit" ($(if ($now.StartsWith($ExpectCommit)) { "pass" } else { "fail" })) "HEAD $now, expected $ExpectCommit"
    } else { Record "M10.commit" "skip" "HEAD $now (no -ExpectCommit given)" }

    Write-Step "M11 privacy"
    $tracked = Get-NativeOutput "git" @("-C", $clone, "ls-files")
    $media = @($tracked | Where-Object { $_ -match '\.(wav|flac|mp3|ogg|m4a|aac|opus|aif|aiff|onnx|pt|pth|ckpt|h5|safetensors|gguf|xsbackup)$' -and $_ -notmatch '^engine/tests/fixtures/audio/' })
    $secrets = @($tracked | Where-Object { $_ -match '(^|/)\.env($|\.)|\.pem$|\.key$|\.pfx$' })
    $assistant = @($tracked | Where-Object { $_ -match '^(CLAUDE\.md|AGENTS\.md|\.mcp\.json|\.claude/|\.codex/)' })
    $paths = @(Get-NativeOutput "git" @("-C", $clone, "grep", "-I", "-l", "-E", "C:[\\/]+Users[\\/]+[A-Za-z]", "--", "."))
    $detail = "media/model files: $($media.Count); secret-like: $($secrets.Count); assistant config: $($assistant.Count); files with user paths: $($paths.Count)"
    $clean = ($media.Count + $secrets.Count + $assistant.Count + $paths.Count) -eq 0
    Record "M11.privacy" ($(if ($clean) { "pass" } else { "fail" })) ($detail + $(if (-not $clean) { " -> " + (($media + $secrets + $assistant + $paths) -join ", ") } else { "" }))
}
catch {
    Record "aborted" "fail" $_.Exception.Message
}
finally {
    foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k], "Process") }
    $failed = @($results | Where-Object { $_.status -eq "fail" }).Count
    $report = [ordered]@{
        ok = ($failed -eq 0); started = $started.ToString("o"); finished = (Get-Date).ToString("o")
        level = $(if ($IsolatedCaches) { "A (isolated caches)" } elseif ($Offline) { "A (offline, shared package caches)" } else { "A (shared package caches)" })
        machine = $env:COMPUTERNAME; source = $Source; overlay_patch = $OverlayPatch
        state_backup = $StateBackup; results = $results
    }
    $report | ConvertTo-Json -Depth 6 | Out-File -FilePath (Join-Path $Target "migration-acceptance.json") -Encoding utf8
    Write-Step ("{0}: {1} failed, {2} skipped -> {3}" -f $(if ($failed -eq 0) { "PASSED" } else { "FAILED" }), $failed, @($results | Where-Object { $_.status -eq "skip" }).Count, (Join-Path $Target "migration-acceptance.json"))
}
if ($failed -gt 0) { exit 1 }
exit 0
