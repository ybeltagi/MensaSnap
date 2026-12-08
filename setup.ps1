param([switch]$Start)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

try {
    $pythonPath = Join-Path $PSScriptRoot '.venv-lite/Scripts/python.exe'
    if (-not (Test-Path -LiteralPath $pythonPath)) {
        Write-Host 'Creating a small local Python environment...'
        $existingPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
        if (Test-Path -LiteralPath $existingPython) {
            & $existingPython -m venv .venv-lite
        } elseif (Get-Command py -ErrorAction SilentlyContinue) {
            $availableVersions = (& py --list | Out-String)
            $chosenVersion = @('3.11', '3.12', '3.13') | Where-Object { $availableVersions -match [regex]::Escape($_) } | Select-Object -First 1
            if (-not $chosenVersion) { throw 'Install Python 3.11, 3.12 or 3.13 (64-bit), then try again.' }
            & py "-$chosenVersion" -m venv .venv-lite
        } else {
            & python -m venv .venv-lite
        }
        if ($LASTEXITCODE -ne 0) { throw 'Install Python 3.11 (64-bit) from python.org, then try again.' }
    }
    & $pythonPath -c 'import sys; sys.exit(0 if (3, 11) <= sys.version_info[:2] <= (3, 13) and sys.maxsize > 2**32 else 1)'
    if ($LASTEXITCODE -ne 0) { throw 'Use Python 3.11, 3.12 or 3.13 (64-bit) for this project.' }

    $requirementsHash = (Get-FileHash -LiteralPath 'requirements.txt' -Algorithm SHA256).Hash
    $markerPath = Join-Path $PSScriptRoot '.venv-lite/.requirements.sha256'
    $installedHash = if (Test-Path -LiteralPath $markerPath) { (Get-Content -LiteralPath $markerPath -Raw).Trim() } else { '' }
    if ($installedHash -ne $requirementsHash) {
        Write-Host 'Installing the app (first setup needs internet)...'
        & $pythonPath -m pip install --disable-pip-version-check -r requirements.txt
        if ($LASTEXITCODE -ne 0) { throw 'Package installation failed. Check your internet connection and try again.' }
        Set-Content -LiteralPath $markerPath -Value $requirementsHash -Encoding ascii
    }
    & $pythonPath -m services.model_files --download
    if ($LASTEXITCODE -ne 0) { throw 'The Vietnamese OCR models could not be prepared.' }
    Write-Host 'MensaSnap is ready. Future starts work offline.'
    if ($Start) {
        Write-Host 'Open http://127.0.0.1:8502 in your browser. Keep this window open while using the app.'
        & $pythonPath run_app.py
        if ($LASTEXITCODE -ne 0) { throw 'The app could not start. If MensaSnap is already running, open http://127.0.0.1:8502.' }
    }
} catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
}
