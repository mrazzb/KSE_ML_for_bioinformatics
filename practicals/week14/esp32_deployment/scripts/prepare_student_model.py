"""Convert and optionally install a student's YOLO checkpoint for the board.

The board contract is fixed at 224 x 224 with strict split INT8 outputs. This
wrapper delegates conversion to export_yolo11n_esp32.py and can install the
matching files under the canonical names used by the firmware.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
EXPORTER = PACKAGE_ROOT / "scripts" / "export_yolo11n_esp32.py"
MODEL_DIR = PACKAGE_ROOT / "models"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Student YOLO .pt checkpoint")
    parser.add_argument("--data", type=Path, required=True, help="Dataset YAML used for calibration")
    parser.add_argument("--output-dir", type=Path, default=PACKAGE_ROOT / "student_output")
    parser.add_argument("--representative-limit", type=int, default=128)
    parser.add_argument(
        "--mode", choices=("int8", "both"), default="int8",
        help="Generate the board INT8 model, or INT8 plus an FP16 comparison model",
    )
    parser.add_argument(
        "--install", action="store_true",
        help="Install the generated INT8 files under the canonical firmware filenames",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = args.model.expanduser().resolve()
    data = args.data.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not model.exists():
        raise FileNotFoundError(model)
    if not data.exists():
        raise FileNotFoundError(data)

    command = [
        sys.executable, str(EXPORTER),
        "--model", str(model), "--data", str(data),
        "--imgsz", "224", "--mode", args.mode, "--int8-output", "split",
        "--representative-limit", str(args.representative_limit),
        "--output-dir", str(output_dir),
    ]
    print("Running:", " ".join(command))
    subprocess.run(command, cwd=PACKAGE_ROOT, check=True)

    stem = model.stem
    generated_model = output_dir / f"{stem}_int8_split_224.tflite"
    generated_header = output_dir / f"{stem}_int8_split_224_model.h"
    generated_metadata = output_dir / f"{stem}_int8_split_224_metadata.json"
    for path in (generated_model, generated_header, generated_metadata):
        if not path.exists():
            raise FileNotFoundError(f"Expected conversion output was not created: {path}")

    metadata = json.loads(generated_metadata.read_text(encoding="utf-8"))
    report = metadata["tensor_report"]
    if report["input_types"] != ["<class 'numpy.int8'>"] or report["output_count"] != 2:
        raise RuntimeError("Generated model does not satisfy the split INT8 board contract")

    print("Generated board candidate:")
    print(f"  model:  {generated_model} ({generated_model.stat().st_size / 1024**2:.2f} MiB)")
    print(f"  header: {generated_header} ({generated_header.stat().st_size / 1024**2:.2f} MiB)")

    if args.install:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        installed_model = MODEL_DIR / "best_int8_split_224.tflite"
        installed_header = MODEL_DIR / "best_int8_split_224_model.h"
        installed_metadata = MODEL_DIR / "best_int8_split_224_metadata.json"
        shutil.copy2(generated_model, installed_model)
        shutil.copy2(generated_header, installed_header)
        shutil.copy2(generated_metadata, installed_metadata)
        print("Installed for the firmware. Rebuild before flashing:")
        print(f"  {installed_model}")
        print(f"  {installed_header}")
    else:
        print("Nothing was installed. Re-run with --install after reviewing the metadata.")


if __name__ == "__main__":
    main()
