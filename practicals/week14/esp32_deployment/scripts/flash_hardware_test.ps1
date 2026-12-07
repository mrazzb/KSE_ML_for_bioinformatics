param(
    [string]$Port = "COM3",
    [switch]$Flash,
    [switch]$NoClean,
    [switch]$Monitor
)

$ErrorActionPreference = 'Stop'
$projectPath = Join-Path $PSScriptRoot '..\firmware\esp32_hardware_test'

if (-not (Get-Command idf.py -ErrorAction SilentlyContinue)) {
    throw "idf.py was not found. Open an ESP-IDF PowerShell terminal or source the ESP-IDF export script first."
}

Push-Location $projectPath
try {
    if (-not $NoClean) {
        idf.py set-target esp32s3
    }
    idf.py build

    if ($Flash) {
        Write-Host "Put the board in download mode: hold BOOT, tap EN/RST, then release BOOT." -ForegroundColor Yellow
        Read-Host "Press Enter when the board is ready"
        idf.py -p $Port flash
    }

    if ($Monitor) {
        idf.py -p $Port monitor
    }
} finally {
    Pop-Location
}
