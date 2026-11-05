# Start X-Sample: build the UI if needed, run the engine, open the browser.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\start.ps1 [-Port 8765] [-NoBrowser]
param(
    [int]$Port = 8765,
    [switch]$NoBrowser
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

if (-not (Test-Path "$root\ui\dist\index.html")) {
    Write-Host "Building UI..."
    Push-Location "$root\ui"
    try {
        npm run build
        if ($LASTEXITCODE -ne 0) { throw "UI build failed" }
    } finally {
        Pop-Location
    }
}

# `python -m` instead of the generated xsample.exe launcher: Windows Application Control can
# block freshly generated unsigned launchers in a new virtual environment.
$serveArgs = @("run", "--project", "$root\engine", "python", "-m", "xsample.cli", "serve", "--port", $Port)
if (-not $NoBrowser) { $serveArgs += "--open" }
uv @serveArgs
