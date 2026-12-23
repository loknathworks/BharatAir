# Build the Bharat AI Windows desktop executable (PyInstaller, onedir).
#
# Usage (from the project root):
#   .\build_exe.ps1            # build dist\BharatAI\BharatAI.exe
#   .\build_exe.ps1 -Zip       # also create dist\BharatAI-Windows-x64.zip
#   .\build_exe.ps1 -NoClean   # reuse previous build cache (faster)
#
# Requirements: the project .venv must exist (run .\run_app.ps1 once first).

param(
    [switch]$Zip,
    [switch]$NoClean
)

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "No .venv found. Run .\run_app.ps1 once first to create the environment."
}

$uv = Get-Command uv -ErrorAction SilentlyContinue

# Install/refresh PyInstaller if it is missing.
& $python -c "import PyInstaller" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installing PyInstaller (build dependency)..." -ForegroundColor Yellow
    if ($uv) {
        & $uv pip install --python $python -r requirements-build.txt
    } else {
        & $python -m pip install -r requirements-build.txt
    }
    if ($LASTEXITCODE -ne 0) { throw "Could not install PyInstaller." }
}

$distDir = Join-Path $PSScriptRoot "dist"
$workDir = Join-Path $env:TEMP "BharatAI-build"
if (-not $workDir) { $workDir = Join-Path $PSScriptRoot "build" }

$pyiArgs = @("-m", "PyInstaller", "--noconfirm", "--distpath", $distDir, "--workpath", $workDir, "BharatAI.spec")
if (-not $NoClean) { $pyiArgs = @("-m", "PyInstaller", "--noconfirm", "--clean", "--distpath", $distDir, "--workpath", $workDir, "BharatAI.spec") }

Write-Host "Building BharatAI.exe (this takes a few minutes)..." -ForegroundColor Cyan
& $python @pyiArgs
if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed." }

$appDir = Join-Path $distDir "BharatAI"
$exePath = Join-Path $appDir "BharatAI.exe"
if (-not (Test-Path $exePath)) { throw "Build finished but $exePath was not found." }

# The editable .streamlit folder lives next to the exe so the user can drop in
# secrets.toml without touching the bundled _internal folder.
$streamlitDir = Join-Path $appDir ".streamlit"
New-Item -ItemType Directory -Force -Path $streamlitDir | Out-Null
Copy-Item -Path (Join-Path $PSScriptRoot ".streamlit\config.toml") -Destination $streamlitDir -Force
if (Test-Path (Join-Path $PSScriptRoot ".streamlit\secrets.toml.example")) {
    Copy-Item -Path (Join-Path $PSScriptRoot ".streamlit\secrets.toml.example") -Destination $streamlitDir -Force
}
if (Test-Path (Join-Path $PSScriptRoot ".streamlit\secrets.toml")) {
    Copy-Item -Path (Join-Path $PSScriptRoot ".streamlit\secrets.toml") -Destination $streamlitDir -Force
}

$howTo = @'
BHARAT AI - DESKTOP EDITION
================================

HOW TO RUN
----------
1. Double-click BharatAI.exe in this folder.
2. A black console window opens and your browser loads http://127.0.0.1:8501
   (same as http://localhost:8501; if the browser does not open, type the
   address shown on the "Starting at:" line into your browser).
3. Keep the console window open while you use the app.
4. To close the app, go to the console window and press Ctrl+C, or just close it.

You can copy this whole folder anywhere (Desktop, USB drive, another laptop
with 64-bit Windows 10/11). Keep BharatAI.exe and the _internal folder together.

IMPORTANT
---------
- Keep the .streamlit folder next to BharatAI.exe: it sets the dark theme.
- Live data, forecasts and the AI assistant need an internet connection.
- The trained model is already included - no Python or setup is needed.

OPTIONAL: ENABLE THE LIVE DEEPSEEK ASSISTANT
-------------------------------------------
1. Open the .streamlit folder next to BharatAI.exe.
2. Make a copy of secrets.toml.example and rename it to secrets.toml.
3. Open secrets.toml in Notepad (or VS Code) and paste your DeepSeek API key:
       DEEPSEEK_API_KEY = "your-key-here"
4. Save the file in UTF-8 encoding (the default in Notepad and VS Code) and
   restart BharatAI.exe. The AI Assistant page will show "DeepSeek connected".
Without a key, the assistant still works using its built-in FAQ answers.

TROUBLESHOOTING
---------------
- If Windows SmartScreen shows "Windows protected your PC", click
  "More info" -> "Run anyway" (the exe is unsigned because it was built locally).
- If port 8501 is busy, the app automatically uses the next free port;
  read the "Starting at:" line in the console window.
- If the app fails to start, open BharatAI_error.log in this folder for details.
'@
Set-Content -Path (Join-Path $appDir "HOW_TO_RUN.txt") -Value $howTo -Encoding UTF8

Write-Host "Built: $exePath" -ForegroundColor Green

if ($Zip) {
    $zipPath = Join-Path $distDir "BharatAI-Windows-x64.zip"
    if (Test-Path $zipPath) { Remove-Item $zipPath -Force }
    Compress-Archive -Path $appDir -DestinationPath $zipPath -CompressionLevel Optimal
    Write-Host "Zipped: $zipPath" -ForegroundColor Green
}
