"""Run the split-INT8 artifact through an RGB565-like board pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import tensorflow as tf
from PIL import Image


DEPLOYMENT_SCRIPTS = Path(__file__).resolve().parents[2] / "esp32_deployment" / "scripts"
sys.path.insert(0, str(DEPLOYMENT_SCRIPTS))
import diagnose_esp32_pipeline as board  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    return parser.parse_args()


def rgb_to_rgb565_like_camera(image: Image.Image) -> np.ndarray:
    array = np.asarray(image.convert("RGB").resize((320, 240)), dtype=np.uint8)
    red = (array[..., 0].astype(np.uint16) >> 3) << 11
    green = (array[..., 1].astype(np.uint16) >> 2) << 5
    blue = array[..., 2].astype(np.uint16) >> 3
    return board.rgb565_to_rgb(red | green | blue)


def main() -> None:
    args = parse_args()
    interpreter = tf.lite.Interpreter(model_path=str(args.model), num_threads=4)
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()
    image_paths = sorted(
        path for path in args.images.rglob("*")
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )
    if not image_paths:
        raise FileNotFoundError(f"No images found below {args.images}")

    print(f"Testing {len(image_paths)} images with {args.model.name}")
    counts = []
    for image_path in image_paths:
        rgb_frame = rgb_to_rgb565_like_camera(Image.open(image_path))
        model_input, _ = board.board_preprocess(rgb_frame, input_detail)
        interpreter.set_tensor(input_detail["index"], model_input)
        interpreter.invoke()
        raw_outputs = [interpreter.get_tensor(detail["index"]) for detail in output_details]
        detections = board.decode_like_board(raw_outputs, output_details)
        counts.append(len(detections))
        print(f"{image_path.name}: detections={len(detections)}")
    print(f"Detection counts: {counts}")
    print(f"Images with at least one detection: {sum(count > 0 for count in counts)}/{len(counts)}")


if __name__ == "__main__":
    main()
