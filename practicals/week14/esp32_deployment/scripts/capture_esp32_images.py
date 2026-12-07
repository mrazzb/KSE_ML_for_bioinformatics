"""Download JPEG snapshots sent by the week14 ESP32 capture firmware."""

from __future__ import annotations

import argparse
import struct
import time
from datetime import datetime
from pathlib import Path

MAGIC = b"ESP32IMG"
HEADER = struct.Struct("<8sIHH")
MAX_JPEG_BYTES = 2_000_000


def choose_port(requested: str | None) -> str:
    from serial.tools import list_ports

    if requested:
        return requested
    ports = [port.device for port in list_ports.comports()]
    if len(ports) == 1:
        return ports[0]
    if not ports:
        raise SystemExit("No serial ports found. Connect the ESP32 and try again.")
    raise SystemExit("More than one serial port found; pass --port explicitly: " + ", ".join(ports))


def extract_frames(buffer: bytearray):
    while True:
        start = buffer.find(MAGIC)
        if start < 0:
            del buffer[:-len(MAGIC) + 1]
            return
        if start:
            del buffer[:start]
        if len(buffer) < HEADER.size:
            return

        magic, length, width, height = HEADER.unpack(buffer[:HEADER.size])
        if magic != MAGIC or not 0 < length <= MAX_JPEG_BYTES:
            del buffer[:len(MAGIC)]
            continue
        packet_size = HEADER.size + length
        if len(buffer) < packet_size:
            return

        jpeg = bytes(buffer[HEADER.size:packet_size])
        del buffer[:packet_size]
        yield jpeg, width, height


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", help="Serial port, e.g. COM7, /dev/ttyACM0, or /dev/cu.usbmodemXXXX")
    parser.add_argument("--output", type=Path, default=Path("captured_dishes"))
    parser.add_argument("--count", type=int, default=1, help="Number of button-triggered frames to save")
    parser.add_argument("--timeout", type=float, default=120.0, help="Seconds to wait for each frame")
    parser.add_argument("--baud", type=int, default=115200)
    args = parser.parse_args()

    if args.count < 1:
        raise SystemExit("--count must be positive")
    try:
        import serial
    except ImportError as error:
        raise SystemExit(
            "pyserial is required. Install it with: python -m pip install pyserial"
        ) from error

    port = choose_port(args.port)
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"Opening {port}")
    print(f"Images will be saved to {args.output.resolve()}")
    print("Press the GPIO21 button on the board after the firmware reports READY.")

    buffer = bytearray()
    saved = 0
    deadline = time.monotonic() + args.timeout
    with serial.Serial(port, args.baud, timeout=0.2) as connection:
        while saved < args.count:
            chunk = connection.read(4096)
            if chunk:
                buffer.extend(chunk)
                for jpeg, width, height in extract_frames(buffer):
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                    path = args.output / f"dish_{timestamp}_{saved + 1:03d}.jpg"
                    path.write_bytes(jpeg)
                    saved += 1
                    print(f"Saved {path} ({width}x{height}, {len(jpeg)} bytes; {saved}/{args.count})")
                    deadline = time.monotonic() + args.timeout
                    if saved >= args.count:
                        break
            if time.monotonic() > deadline:
                raise SystemExit("Timed out waiting for a capture. Press the button and try again.")

    print("Capture complete. Copy these JPEGs into CVAT or your labeling workflow.")


if __name__ == "__main__":
    main()
