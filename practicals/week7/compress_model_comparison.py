#!/usr/bin/env python3
"""Export the three nano colony detectors for ESP32/TFLite Micro.

Run this script on Linux after installing the export dependencies.  It calls
``export_yolo11n_esp32.py`` once per checkpoint and creates separate folders
containing FP16 and strict full-INT8 TFLite files, C headers, and metadata.

The INT8 export is the intended board candidate.  FP16 is produced for a
desktop-size comparison; TFLite Micro support for FP16 models depends on the
operators available in the firmware.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


MODELS = {
    "YOLO11n": Path("model_comparison/YOLO11n/weights/best.pt"),
    "YOLOv8n": Path("model_comparison/YOLOv8n/weights/best.pt"),
    "YOLO26n": Path("model_comparison/YOLO26n/weights/best.pt"),
}


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=["all", *MODELS],
        default="all",
        help="Checkpoint to export; default: all three nano models.",
    )
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument(
        "--mode",
        choices=("both", "fp16", "int8"),
        default="both",
        help="Export FP16, INT8, or both. Use int8 for the ESP32 candidate.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=script_dir / "detection/colonies_annotation/ultralytics_ready/colonies.yaml",
        help="Dataset YAML with relative train/val paths for calibration.",
    )
    parser.add_argument("--representative-limit", type=int, default=128)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=script_dir / "model_comparison",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue exporting other models if one model fails.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    exporter = script_dir / "export_yolo11n_esp32.py"

    if not exporter.exists():
        raise FileNotFoundError(f"Exporter not found: {exporter}")
    if not args.data.exists():
        raise FileNotFoundError(
            f"Calibration YAML not found: {args.data}\n"
            "Copy the detection dataset to Linux or pass --data with a Linux path."
        )

    selected = MODELS if args.model == "all" else {args.model: MODELS[args.model]}
    failures: list[tuple[str, int]] = []

    for name, relative_checkpoint in selected.items():
        checkpoint = script_dir / relative_checkpoint
        if not checkpoint.exists():
            message = f"Checkpoint not found for {name}: {checkpoint}"
            print(message, file=sys.stderr)
            failures.append((name, 1))
            if not args.continue_on_error:
                raise FileNotFoundError(message)
            continue

        output_dir = args.output_root / f"compressed_{name}_{args.imgsz}"
        command = [
            sys.executable,
            str(exporter),
            "--model",
            str(checkpoint),
            "--data",
            str(args.data),
            "--imgsz",
            str(args.imgsz),
            "--representative-limit",
            str(args.representative_limit),
            "--mode",
            args.mode,
            "--output-dir",
            str(output_dir),
        ]

        print("\n" + "=" * 80)
        print(f"Exporting {name}")
        print(" ".join(f'"{part}"' if " " in part else part for part in command))
        print("=" * 80)
        result = subprocess.run(command, cwd=script_dir)
        if result.returncode != 0:
            failures.append((name, result.returncode))
            if not args.continue_on_error:
                raise SystemExit(result.returncode)

    print("\nExport run complete.")
    if failures:
        print("Failures:")
        for name, code in failures:
            print(f"  {name}: exit code {code}")
        raise SystemExit(1)

    print("Inspect each best_compression_summary.json before flashing.")


if __name__ == "__main__":
    main()
