# Bharat AI - one-command local launcher for Windows PowerShell.
#
# Usage (from the project root):
#   .\run_app.ps1
#
# If PowerShell blocks local scripts, run:
#   powershell -ExecutionPolicy Bypass -File .\run_app.ps1
#
# The script is safe to re-run: it only creates the virtual environment,
# installs requirements, or trains the model when they are missing.

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$streamlit = Join-Path $PSScriptRoot ".venv\Scripts\streamlit.exe"
$model = Join-Path $PSScriptRoot "models\saved_model\aqi_model.joblib"
$uv = Get-Command uv -ErrorAction SilentlyContinue

if (-not (Test-Path $python)) {
    Write-Host "No .venv found. Creating a Python 3.12 virtual environment..." -ForegroundColor Yellow
    if ($uv) {
        & uv venv --python 3.12 .venv
    } else {
        & python -m venv .venv
    }
}

if (-not (Test-Path $streamlit)) {
    Write-Host "Installing packages from requirements.txt..." -ForegroundColor Yellow
    if ($uv) {
        & uv pip install --python $python -r requirements.txt
    } else {
        & $python -m pip install --upgrade pip
        & $python -m pip install -r requirements.txt
    }
}

if (-not (Test-Path $model)) {
    Write-Host "No trained model found. Training one now (downloads live Open-Meteo data)..." -ForegroundColor Yellow
    & $python -m src.train_model --download
}

Write-Host "Starting Bharat AI at http://localhost:8501 (press Ctrl+C to stop)..." -ForegroundColor Green
& $python -m streamlit run app.py
