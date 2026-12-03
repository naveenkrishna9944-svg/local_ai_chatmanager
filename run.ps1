<#
 One command to run everything on Windows:

     powershell -ExecutionPolicy Bypass -File .\run.ps1

 Options:  -Model gemma3n:e2b   which Ollama model tag to use
           -App                 start the standalone Desktop App (no browser)
           -Ui                  start the friendly Web UI and open your browser
           -Api                 start the HTTP API (also serves the Web UI at /)
           -Fresh               ignore the saved conversation
 It: finds Python 3.10+, creates .venv, installs packages, checks Ollama,
 pulls the model if missing, then starts the assistant.
#>
param(
    [string]$Model = "gemma3n:e2b",
    [Alias("Desktop")]
    [switch]$App,
    [switch]$Ui,
    [switch]$Api,
    [switch]$Fresh
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Fail($msg) { Write-Host "ERROR: $msg" -ForegroundColor Red; exit 1 }

# 1. Python 3.10+ -------------------------------------------------------------
$pyExe = $null; $pyArgs = @()
if (Get-Command py -ErrorAction SilentlyContinue) { $pyExe = "py"; $pyArgs = @("-3") }
elseif (Get-Command python -ErrorAction SilentlyContinue) { $pyExe = "python" }
if (-not $pyExe) { Fail "Python not found. Install Python 3.10+ from python.org (tick 'Add to PATH'), then rerun." }
& $pyExe @pyArgs -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)"
if ($LASTEXITCODE -ne 0) { Fail "Python 3.10 or newer is required." }

# 2. Virtual environment + packages ------------------------------------------------
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating virtual environment..."
    & $pyExe @pyArgs -m venv .venv
    if ($LASTEXITCODE -ne 0) { Fail "Could not create .venv" }
}
$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$req = if ($Api -or $Ui) { "requirements-api.txt" } else { "requirements.txt" }
Write-Host "Installing packages ($req)..."
& $venvPy -m pip install -q -r $req
if ($LASTEXITCODE -ne 0) { Fail "pip install failed" }

# 3. Ollama ---------------------------------------------------------------------------
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    Fail "Ollama not found. Install it with:  winget install Ollama.Ollama   (then open a NEW PowerShell window and rerun)"
}
function Test-Ollama { try { & ollama list *> $null; return ($LASTEXITCODE -eq 0) } catch { return $false } }
if (-not (Test-Ollama)) {
    Write-Host "Starting Ollama..."
    Start-Process ollama -ArgumentList "serve" -WindowStyle Hidden
    for ($i = 0; $i -lt 20 -and -not (Test-Ollama); $i++) { Start-Sleep -Seconds 1 }
    if (-not (Test-Ollama)) { Fail "Ollama did not start. Open the Ollama app from the Start menu and rerun." }
}

# 4. Model ------------------------------------------------------------------------------
$installed = (& ollama list) -join "`n"
if ($installed -notmatch [regex]::Escape($Model)) {
    Write-Host "Downloading model $Model (one-time, several GB)..."
    & ollama pull $Model
    if ($LASTEXITCODE -ne 0) { Fail "Could not pull $Model" }
}

# 5. Go ---------------------------------------------------------------------------------
$env:GEMMA_MODEL = $Model
$extra = @(); if ($Fresh) { $extra += "--fresh" }
if ($App) {
    & $venvPy -m assistant.desktop --model $Model @extra
} elseif ($Ui) {
    & $venvPy -m assistant.ui --model $Model @extra
} elseif ($Api) {
    Write-Host "API & Web UI on http://127.0.0.1:8000  (docs at /docs)"
    & $venvPy -m assistant.api --model $Model @extra
} else {
    & $venvPy -m assistant.chat --model $Model @extra
}
