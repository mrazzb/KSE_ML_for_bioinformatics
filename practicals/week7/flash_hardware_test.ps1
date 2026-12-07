param(
    [string]$Port = "COM3",
    [switch]$Flash,
    [switch]$NoClean
)

$ErrorActionPreference = 'Stop'
$idfPath = 'D:\esp\v6.1.1\esp-idf'
$projectPath = Join-Path $PSScriptRoot 'esp32_hardware_test'
$pythonEnv = 'C:\Users\user\.espressif\python_env\idf6.1_py3.11_env\Scripts'
$env:IDF_PATH = $idfPath
$env:Path = "$pythonEnv;D:\Espressif\tools\python;D:\Espressif\tools\idf-exe;" + $env:Path

Push-Location $projectPath
try {
    . "$idfPath\export.ps1"
    if (-not $NoClean) {
        idf.py set-target esp32s3
    }
    idf.py build

    if ($Flash) {
        Write-Host "Put the board in download mode: hold BOOT, tap EN/RST, then release BOOT." -ForegroundColor Yellow
        Read-Host "Press Enter when the board is ready"
        $python = Join-Path $pythonEnv 'python.exe'
        Push-Location (Join-Path $projectPath 'build')
        try {
            & $python -m esptool --chip esp32s3 -p $Port -b 460800 `
                --before=no-reset --after=hard-reset write-flash '@flash_args'
        } finally {
            Pop-Location
        }
    }
} finally {
    Pop-Location
}
