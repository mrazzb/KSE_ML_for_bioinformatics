"""Capture JPEG frames from the ESP32 button-capture firmware.

The firmware writes a binary packet to the serial port:
    ESP32IMG + uint32 jpeg_length + uint16 width + uint16 height + JPEG bytes

Do not use ``idf.py monitor`` while capturing because the JPEG payload is binary.
"""

from __future__ import annotations

import argparse
import struct
import time
from datetime import datetime
from pathlib import Path

import serial


MAGIC = b"ESP32IMG"
RGB_MAGIC = b"ESP32RGB"
HEADER = struct.Struct("<IHH")


def read_exact(port: serial.Serial, size: int) -> bytes:
    data = bytearray()
    while len(data) < size:
        chunk = port.read(size - len(data))
        if not chunk:
            raise TimeoutError(f"Timed out while reading {size} bytes")
        data.extend(chunk)
    return bytes(data)


def find_magic(port: serial.Serial) -> bytes:
    window = bytearray()
    while True:
        byte = port.read(1)
        if not byte:
            raise TimeoutError("Timed out waiting for ESP32IMG packet")
        window.extend(byte)
        if len(window) > len(MAGIC):
            del window[:-len(MAGIC)]
        if bytes(window) == MAGIC:
            return MAGIC
        if bytes(window) == RGB_MAGIC:
            return RGB_MAGIC


def rgb565_to_bmp(payload: bytes, width: int, height: int, path: Path) -> None:
    """Write RGB565 pixels as a 24-bit BMP without third-party packages."""
    row_bytes = width * 3
    padded_row_bytes = (row_bytes + 3) & ~3
    image_size = padded_row_bytes * height
    file_size = 54 + image_size
    header = bytearray()
    header.extend(b"BM")
    header.extend(struct.pack("<IHHI", file_size, 0, 0, 54))
    header.extend(struct.pack("<IIIHHIIIIII", 40, width, height, 1, 24, 0,
                              image_size, 0, 0, 0, 0))

    pixels = bytearray()
    # Positive BMP height stores rows bottom-to-top.
    for y in range(height - 1, -1, -1):
        row = bytearray()
        for x in range(width):
            offset = (y * width + x) * 2
            value = payload[offset] | (payload[offset + 1] << 8)
            red = ((value >> 11) & 0x1F) * 255 // 31
            green = ((value >> 5) & 0x3F) * 255 // 63
            blue = (value & 0x1F) * 255 // 31
            row.extend((blue, green, red))
        row.extend(b"\x00" * (padded_row_bytes - row_bytes))
        pixels.extend(row)
    path.write_bytes(bytes(header) + bytes(pixels))


def capture_one(port: serial.Serial, output_dir: Path, index: int) -> Path:
    magic = find_magic(port)
    jpeg_length, width, height = HEADER.unpack(read_exact(port, HEADER.size))
    max_length = 2_000_000 if magic == MAGIC else width * height * 2
    if not 100 <= jpeg_length <= max_length:
        raise ValueError(f"Unreasonable frame length: {jpeg_length}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    payload = read_exact(port, jpeg_length)

    if magic == RGB_MAGIC:
        expected = width * height * 2
        if jpeg_length != expected:
            raise ValueError(f"RGB565 length {jpeg_length} does not match {width}x{height}")
        path = output_dir / f"dish_{timestamp}_{index:03d}.bmp"
        rgb565_to_bmp(payload, width, height, path)
        print(f"Saved {path} ({width}x{height}, RGB565 -> BMP)", flush=True)
        return path

    jpeg = payload
    if not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9"):
        raw_path = output_dir / f"dish_{timestamp}_{index:03d}_raw.bin"
        raw_path.write_bytes(jpeg)
        print(
            "Invalid JPEG packet saved for diagnosis: "
            f"{raw_path} (length={jpeg_length}, "
            f"head={jpeg[:16].hex()}, tail={jpeg[-16:].hex()})",
            flush=True,
        )
        raise ValueError("Received payload is not a complete JPEG")

    path = output_dir / f"dish_{timestamp}_{index:03d}.jpg"
    path.write_bytes(jpeg)
    print(f"Saved {path} ({width}x{height}, {len(jpeg):,} bytes)", flush=True)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", required=True, help="Serial port, e.g. COM3 or /dev/ttyACM0")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("captured_dishes"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    print(f"Opening {args.port} at {args.baud}. Press GPIO21 for each capture.", flush=True)
    with serial.Serial(args.port, args.baud, timeout=1.0) as port:
        # Let the board finish booting after opening the port. Do not reset it here.
        time.sleep(0.5)
        for index in range(1, args.count + 1):
            while True:
                try:
                    capture_one(port, args.output, index)
                    break
                except (TimeoutError, ValueError) as exc:
                    print(f"Waiting for a valid capture: {exc}", flush=True)


if __name__ == "__main__":
    main()
