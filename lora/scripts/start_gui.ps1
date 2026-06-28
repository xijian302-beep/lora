$ErrorActionPreference = "Stop"

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $repoRoot

Write-Host "Starting LoraOneRoad GUI..."
Write-Host "Project root: $repoRoot"

try {
    python -c "import lora_one_road" | Out-Null
} catch {
    Write-Host ""
    Write-Host "Could not import lora_one_road with the current Python."
    Write-Host "Try installing the project first:"
    Write-Host "  cd `"$repoRoot`""
    Write-Host "  python -m pip install -e ."
    Write-Host ""
    Read-Host "Press Enter to close"
    exit 1
}

try {
    python -m lora_one_road.cli gui
} catch {
    Write-Host ""
    Write-Host "LoraOneRoad GUI failed to start:"
    Write-Host $_
    Write-Host ""
    Read-Host "Press Enter to close"
    exit 1
}
