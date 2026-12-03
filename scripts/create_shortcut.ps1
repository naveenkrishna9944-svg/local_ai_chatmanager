<#
 Creates a standalone Windows shortcut ("Gemma Notes.lnk") that launches the
 desktop app directly with pythonw.exe (no Command Prompt window).

 Usage:
   powershell -ExecutionPolicy Bypass -File .\scripts\create_shortcut.ps1
   powershell -ExecutionPolicy Bypass -File .\scripts\create_shortcut.ps1 -Desktop -StartMenu
#>
param(
    [switch]$Desktop,
    [switch]$StartMenu,
    [switch]$ParentFolder
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$pyw = Join-Path $root ".venv\Scripts\pythonw.exe"
if (-not (Test-Path $pyw)) {
    Write-Error "Virtual environment not found at $pyw. Run .\run.ps1 -App once first."
}

$wsh = New-Object -ComObject WScript.Shell
function New-GemmaShortcut([string]$Path) {
    $dir = Split-Path -Parent $Path
    if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
    $sc = $wsh.CreateShortcut($Path)
    $sc.TargetPath = $pyw
    $sc.Arguments = "-m assistant.desktop"
    $sc.WorkingDirectory = $root
    $sc.Description = "Gemma Notes Assistant (Local AI + MCP Notes)"
    $sc.WindowStyle = 1
    $sc.Save()
    Write-Host "Created shortcut: $Path"
}

New-GemmaShortcut (Join-Path $root "Gemma Notes.lnk")

if ($ParentFolder) {
    $parent = Split-Path -Parent $root
    New-GemmaShortcut (Join-Path $parent "Gemma Notes.lnk")
}
if ($Desktop) {
    $desk = [Environment]::GetFolderPath("Desktop")
    New-GemmaShortcut (Join-Path $desk "Gemma Notes.lnk")
}
if ($StartMenu) {
    $sm = Join-Path ([Environment]::GetFolderPath("Programs")) "Gemma Notes.lnk"
    New-GemmaShortcut $sm
}
