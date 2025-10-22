# PowerShell script to create a virtual environment and install dependencies from requirements.txt
param(
    [string]$venvPath = "./.venv"
)

Write-Host "Creating virtual environment at $venvPath..."
python -m venv $venvPath

$activate = Join-Path $venvPath "Scripts/Activate.ps1"
if (Test-Path $activate) {
    Write-Host "Activating virtual environment..."
    & $activate
} else {
    Write-Host "Activate script not found. To activate manually: .\$venvPath\Scripts\Activate.ps1"
}

Write-Host "Upgrading pip and installing requirements.txt..."
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

Write-Host "Done. To activate the venv later: .\$venvPath\Scripts\Activate.ps1"