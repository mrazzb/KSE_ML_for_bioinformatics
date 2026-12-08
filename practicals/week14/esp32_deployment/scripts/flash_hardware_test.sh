#!/usr/bin/env bash

set -euo pipefail

usage() {
    cat <<'EOF'
Build, flash, and optionally monitor the Week 14 ESP32-S3 firmware.

Usage:
  flash_hardware_test.sh [options]

Options:
  -p, --port PORT  Serial port, such as /dev/ttyACM0 or /dev/cu.usbmodem1101.
                    If omitted, idf.py will try to detect the board.
      --flash       Flash after a successful build.
      --monitor     Open the serial monitor after building/flashing.
      --no-clean    Do not run "idf.py set-target esp32s3" before building.
  -h, --help        Show this help.
EOF
}

port=""
do_flash=false
do_monitor=false
no_clean=false

while [ "$#" -gt 0 ]; do
    case "$1" in
        -p|--port)
            if [ "$#" -lt 2 ]; then
                echo "error: $1 requires a serial port" >&2
                exit 2
            fi
            port=$2
            shift 2
            ;;
        --flash)
            do_flash=true
            shift
            ;;
        --monitor)
            do_monitor=true
            shift
            ;;
        --no-clean)
            no_clean=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if ! command -v idf.py >/dev/null 2>&1; then
    echo "error: idf.py was not found." >&2
    echo "Open an ESP-IDF terminal or source your ESP-IDF export.sh first." >&2
    exit 1
fi

script_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project_dir=$(CDPATH= cd -- "$script_dir/../firmware/esp32_hardware_test" && pwd)
cd "$project_dir"

if [ "$no_clean" = false ]; then
    idf.py set-target esp32s3
fi

idf.py build

run_with_optional_port() {
    if [ -n "$port" ]; then
        idf.py -p "$port" "$@"
    else
        idf.py "$@"
    fi
}

if [ "$do_flash" = true ]; then
    echo "Put the board in download mode if auto-reset fails: hold BOOT, tap EN/RST, release BOOT."
    if [ -t 0 ]; then
        read -r -p "Press Enter when the board is ready... "
    fi
    run_with_optional_port flash
fi

if [ "$do_monitor" = true ]; then
    run_with_optional_port monitor
fi
