"""Compare fine-tuned YOLO outputs before and after TFLite conversion.

This diagnostic uses the same RGB565-like, centered-crop input as the ESP32
firmware. It is intended to answer three separate questions:

1. Does the PyTorch checkpoint score the images?
2. Does the exported SavedModel/float TFLite graph preserve those scores?
3. Does strict INT8 conversion collapse or otherwise change the score output?

Run this on the machine containing TensorFlow, Ultralytics, and the export
artifacts. It does not modify any model files.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from ultralytics import YOLO

DEPLOYMENT = Path(__file__).resolve().parents[2] / "esp32_deployment"
DEFAULT_IMAGES = Path(__file__).resolve().parents[1] / "calibration" / "images"
DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[1] / "models" / "best.pt"
DEFAULT_SAVED_MODEL = Path(__file__).resolve().parents[1] / "exports" / "_export_source_best_saved_model"
DEFAULT_FLOAT32 = (
    Path(__file__).resolve().parents[1]
    / "exports"
    / "_export_source_best_saved_model"
    / "_export_source_best_float32.tflite"
)
DEFAULT_INT8 = Path(__file__).resolve().parents[1] / "exports" / "best_int8_split_224.tflite"

MODEL_SIZE = 224
FRAME_SIZE = (320, 240)


def board_rgb_float(path: Path) -> np.ndarray:
    image = Image.open(path).convert("RGB").resize(FRAME_SIZE, Image.Resampling.BILINEAR)
    rgb = np.asarray(image, dtype=np.uint8)
    red = (rgb[..., 0].astype(np.uint16) >> 3) << 11
    green = (rgb[..., 1].astype(np.uint16) >> 2) << 5
    blue = rgb[..., 2].astype(np.uint16) >> 3
    rgb565 = red | green | blue
    red_f = ((rgb565 >> 11) & 0x1F).astype(np.float32) / 31.0
    green_f = ((rgb565 >> 5) & 0x3F).astype(np.float32) / 63.0
    blue_f = (rgb565 & 0x1F).astype(np.float32) / 31.0
    frame = np.stack([red_f, green_f, blue_f], axis=-1)
    top = (FRAME_SIZE[1] - FRAME_SIZE[0]) // 2
    left = (FRAME_SIZE[0] - FRAME_SIZE[1]) // 2
    crop = frame[top:top + FRAME_SIZE[0], left:left + FRAME_SIZE[1]]
    return np.asarray(Image.fromarray((crop * 255).astype(np.uint8)).resize(
        (MODEL_SIZE, MODEL_SIZE), Image.Resampling.NEAREST), dtype=np.float32) / 255.0


def letterbox_float(path: Path) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    width, height = image.size
    scale = min(MODEL_SIZE / width, MODEL_SIZE / height)
    resized = image.resize((max(1, round(width * scale)), max(1, round(height * scale))), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (MODEL_SIZE, MODEL_SIZE), (114, 114, 114))
    canvas.paste(resized, ((MODEL_SIZE - resized.width) // 2, (MODEL_SIZE - resized.height) // 2))
    return np.asarray(canvas, dtype=np.float32) / 255.0


def invoke_tflite(path: Path, image: np.ndarray) -> tuple[list[np.ndarray], list[dict]]:
    interpreter = tf.lite.Interpreter(model_path=str(path), num_threads=4)
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    input_value = image[None]
    if input_detail["dtype"] == np.int8:
        scale, zero = input_detail["quantization"]
        values = np.rint(input_value / scale + zero)
        input_value = np.clip(values, -128, 127).astype(np.int8)
    elif input_detail["dtype"] == np.uint8:
        scale, zero = input_detail["quantization"]
        values = np.rint(input_value / scale + zero)
        input_value = np.clip(values, 0, 255).astype(np.uint8)
    interpreter.set_tensor(input_detail["index"], input_value)
    interpreter.invoke()
    outputs = [interpreter.get_tensor(detail["index"]) for detail in interpreter.get_output_details()]
    return outputs, interpreter.get_output_details()


def print_tflite_output(path: Path, image: np.ndarray) -> None:
    outputs, details = invoke_tflite(path, image)
    print(f"\nTFLite: {path.name}")
    for index, (output, detail) in enumerate(zip(outputs, details)):
        scale, zero = detail["quantization"]
        decoded = (output.astype(np.float32) - zero) * scale if scale else output.astype(np.float32)
        print(
            f"  output[{index}] shape={output.shape} dtype={output.dtype} "
            f"quant=({scale:.8g}, {zero}) raw_minmax=({output.min()}, {output.max()}) "
            f"decoded_minmax=({decoded.min():.6g}, {decoded.max():.6g})"
        )
        if output.ndim == 3 and output.shape[1] == 1:
            print(f"  score max before any /255={decoded.max():.6g}; after /255={decoded.max() / 255:.6g}")


def print_saved_model_output(path: Path, image: np.ndarray) -> None:
    loaded = tf.saved_model.load(str(path))
    signature = loaded.signatures.get("serving_default") or next(iter(loaded.signatures.values()))
    input_name = next(iter(signature.structured_input_signature[1]))
    result = signature(**{input_name: tf.constant(image[None], dtype=tf.float32)})
    print(f"\nSavedModel: {path}")
    for name, tensor in result.items():
        values = tensor.numpy()
        print(
            f"  {name}: shape={values.shape} dtype={values.dtype} "
            f"minmax=({values.min():.6g}, {values.max():.6g})"
        )
        if values.ndim == 3 and values.shape[1] == 5:
            print(f"  raw score channel max={values[:, 4:5, :].max():.6g}")


def print_pytorch_output(path: Path, image_path: Path) -> None:
    model = YOLO(str(path))
    original = Image.open(image_path).convert("RGB")
    width, height = original.size
    crop_size = min(width, height)
    crop = original.crop(((width - crop_size) // 2, (height - crop_size) // 2,
                          (width + crop_size) // 2, (height + crop_size) // 2))
    result = model.predict(source=crop, imgsz=MODEL_SIZE, conf=0.001, verbose=False, device="cpu")[0]
    confidences = result.boxes.conf.detach().cpu().numpy() if result.boxes is not None else np.array([])
    print(f"  PyTorch centered crop: detections={len(confidences)} max_conf={confidences.max() if len(confidences) else 0:.6g}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--saved-model", type=Path, default=DEFAULT_SAVED_MODEL)
    parser.add_argument("--float32", type=Path, default=DEFAULT_FLOAT32)
    parser.add_argument("--int8", type=Path, default=DEFAULT_INT8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    images = sorted(path for path in args.images.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    if not images:
        raise FileNotFoundError(f"No images found in {args.images}")
    for image_path in images:
        print(f"\n=== {image_path.name} ===")
        image = board_rgb_float(image_path)
        print(f"Board-like input: min={image.min():.6g} max={image.max():.6g} mean={image.mean():.6g}")
        print_pytorch_output(args.checkpoint, image_path)
        print_saved_model_output(args.saved_model, image)
        print_tflite_output(args.float32, image)
        print_tflite_output(args.int8, image)
        print("  INT8 with exporter-style letterbox preprocessing:")
        print_tflite_output(args.int8, letterbox_float(image_path))


if __name__ == "__main__":
    main()
