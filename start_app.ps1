# One-click start of the AI image detector website: runs the model server in this window and opens the
# website in your browser as soon as it is ready.
# Run: double-click start_app.bat, or: powershell -ExecutionPolicy Bypass -File start_app.ps1
# Keep the window open while you use the website; close it (or press Ctrl+C) to stop the server.
Set-Location $PSScriptRoot
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }  # no .venv: the python on PATH
$port = if ($env:PORT) { $env:PORT } else { "8000" }
$site = "http://127.0.0.1:$port/"
$Host.UI.RawUI.WindowTitle = "AI Image Detector - close this window to stop"

function Test-Url($url) {
    try { Invoke-WebRequest $url -UseBasicParsing -TimeoutSec 2 | Out-Null; return $true } catch { return $false }
}

Write-Host "AI Image Detector" -ForegroundColor Cyan
if (Test-Url "${site}health") {
    Write-Host "Already running: opening $site"
    Start-Process $site
    exit 0
}
# a fresh copy of the project has no trained model yet: download it once (about 500 MB, checked by SHA-256)
& $py -m src.weights get --if-none
if ($LASTEXITCODE -ne 0) {
    Write-Host "No trained model to run. See 'Get the trained model' in README.md." -ForegroundColor Red
    Read-Host "Press Enter to close"
    exit 1
}
Write-Host "Loading the models (about 15-30 seconds); the website opens by itself when they are ready."
Write-Host "Website: $site   (keep this window open; close it to stop)" -ForegroundColor Green
Write-Host ""

# a helper waits for the server's /health, then opens the browser once (gives up after 3 minutes)
Start-Job -ArgumentList $site -ScriptBlock {
    param($u)
    for ($i = 0; $i -lt 180; $i++) {
        try { Invoke-WebRequest "${u}health" -UseBasicParsing -TimeoutSec 2 | Out-Null; Start-Process $u; return } catch { Start-Sleep 1 }
    }
} | Out-Null

# the server runs in this window: closing the window stops it. 127.0.0.1 = reachable from this computer only.
& $py -m uvicorn api.main:app --host 127.0.0.1 --port $port
Write-Host ""
Write-Host "The server stopped." -ForegroundColor Yellow
Read-Host "Press Enter to close"
