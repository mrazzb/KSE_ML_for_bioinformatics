"""Reproduce the ESP32 board-side preprocessing and postprocessing locally.

This script intentionally mirrors main/main.cpp:
  RGB565 -> RGB floats -> centered square crop -> INT8 quantization
  split INT8 TFLite inference -> score decoding -> box decoding -> NMS

It saves an overlay on the embedded 320x240 test frame and prints the same
top-score diagnostics as the firmware.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf


ROOT = Path(__file__).resolve().parent
PACKAGE_ROOT = ROOT.parent
HEADER_PATH = PACKAGE_ROOT / "firmware" / "esp32_hardware_test" / "main" / "test_image_rgb565.h"
MODEL_PATH = PACKAGE_ROOT / "models" / "best_int8_split_224.tflite"
OUTPUT_PATH = PACKAGE_ROOT / "diagnostics" / "esp32_pipeline_overlay.png"

MODEL_SIZE = 224
FRAME_WIDTH = 320
FRAME_HEIGHT = 240
CONFIDENCE_THRESHOLD = 0.10
IOU_THRESHOLD = 0.45
MAX_CANDIDATES = 64


def load_embedded_rgb565(path: Path) -> np.ndarray:
    text = path.read_text(encoding="utf-8")
    values = re.findall(r"0x([0-9a-fA-F]{1,4})", text)
    expected = FRAME_WIDTH * FRAME_HEIGHT
    if len(values) != expected:
        raise ValueError(f"Expected {expected} RGB565 values, found {len(values)}")
    return np.asarray([int(value, 16) for value in values], dtype=np.uint16).reshape(
        FRAME_HEIGHT, FRAME_WIDTH
    )


def rgb565_to_rgb(frame: np.ndarray) -> np.ndarray:
    # Keep the arithmetic in float32, matching the C++ float operations.
    red = ((frame >> 11) & 0x1F).astype(np.float32) / np.float32(31.0)
    green = ((frame >> 5) & 0x3F).astype(np.float32) / np.float32(63.0)
    blue = (frame & 0x1F).astype(np.float32) / np.float32(31.0)
    return np.stack([red, green, blue], axis=-1)


def board_preprocess(rgb_frame: np.ndarray, input_detail: dict) -> tuple[np.ndarray, np.ndarray]:
    crop_size = min(FRAME_WIDTH, FRAME_HEIGHT)
    crop_left = (FRAME_WIDTH - crop_size) // 2
    crop_top = (FRAME_HEIGHT - crop_size) // 2
    scale = np.float32(MODEL_SIZE / crop_size)

    model_input = np.empty((1, MODEL_SIZE, MODEL_SIZE, 3), dtype=np.float32)
    for y in range(MODEL_SIZE):
        for x in range(MODEL_SIZE):
            source_x = crop_left + min(crop_size - 1, int(np.float32(x) / scale))
            source_y = crop_top + min(crop_size - 1, int(np.float32(y) / scale))
            model_input[0, y, x] = rgb_frame[source_y, source_x]

    scale_q, zero_point = input_detail["quantization"]
    scale_q = np.float32(scale_q)
    zero_point = np.float32(zero_point)
    if input_detail["dtype"] == np.int8:
        # Match C++ std::round rather than NumPy's bankers-rounding behavior.
        values = model_input / scale_q + zero_point
        quantized = np.where(values >= 0, np.floor(values + 0.5), np.ceil(values - 0.5))
        quantized = np.clip(quantized, -128, 127).astype(np.int8)
    elif input_detail["dtype"] == np.uint8:
        values = model_input / scale_q + zero_point
        quantized = np.where(values >= 0, np.floor(values + 0.5), np.ceil(values - 0.5))
        quantized = np.clip(quantized, 0, 255).astype(np.uint8)
    else:
        quantized = model_input.astype(input_detail["dtype"])

    return quantized, model_input[0]


def dequantize(values: np.ndarray, detail: dict) -> np.ndarray:
    scale, zero_point = detail["quantization"]
    if scale == 0:
        return values.astype(np.float32)
    return (values.astype(np.float32) - zero_point) * scale


def iou(first: np.ndarray, second: np.ndarray) -> float:
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    area_b = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    return intersection / max(area_a + area_b - intersection, 1e-6)


def decode_like_board(raw_outputs: list[np.ndarray], output_details: list[dict]):
    # Match the board's output(0)=boxes and output(1)=scores convention.
    boxes_raw, scores_raw = raw_outputs
    boxes = dequantize(boxes_raw, output_details[0])[0]
    scores = dequantize(scores_raw, output_details[1])[0, 0] / 255.0

    print("Output shapes:", boxes_raw.shape, scores_raw.shape)
    print("Box quantization:", output_details[0]["quantization"])
    print("Score quantization:", output_details[1]["quantization"], "factor=255")
    print("Top scores before threshold and NMS:")
    top_indices = np.argsort(scores)[::-1][:10]
    raw_scores = scores_raw[0, 0]
    for rank, index in enumerate(top_indices, start=1):
        print(
            f"  rank={rank:2d} index={index:4d} "
            f"raw={int(raw_scores[index]):4d} decoded={scores[index]:.6f}"
        )

    candidate_indices = np.flatnonzero(scores >= CONFIDENCE_THRESHOLD)
    print(f"Candidates above {CONFIDENCE_THRESHOLD:.2f}: {len(candidate_indices)}")

    candidates: list[np.ndarray] = []
    candidate_scores: list[float] = []
    for index in candidate_indices:
        cx, cy, width, height = boxes[:, index]
        coordinate_scale = 1.0 / MODEL_SIZE if max(abs(cx), abs(cy), abs(width), abs(height)) > 2.0 else 1.0
        box = np.array(
            [
                np.clip((cx - width / 2.0) * coordinate_scale, 0.0, 1.0),
                np.clip((cy - height / 2.0) * coordinate_scale, 0.0, 1.0),
                np.clip((cx + width / 2.0) * coordinate_scale, 0.0, 1.0),
                np.clip((cy + height / 2.0) * coordinate_scale, 0.0, 1.0),
            ],
            dtype=np.float32,
        )
        if len(candidates) < MAX_CANDIDATES:
            candidates.append(box)
            candidate_scores.append(float(scores[index]))
        else:
            weakest = int(np.argmin(candidate_scores))
            if scores[index] > candidate_scores[weakest]:
                candidates[weakest] = box
                candidate_scores[weakest] = float(scores[index])

    # Same greedy score-sorted NMS as the firmware.
    order = np.argsort(candidate_scores)[::-1].tolist()
    selected: list[tuple[np.ndarray, float]] = []
    while order:
        best = order.pop(0)
        selected.append((candidates[best], candidate_scores[best]))
        order = [
            index for index in order
            if iou(candidates[best], candidates[index]) <= IOU_THRESHOLD
        ]

    for number, (box, score) in enumerate(selected, start=1):
        print(f"Detection {number}: score={score:.6f} box_model={box.tolist()}")
    return selected


def print_input_diagnostics(input_data: np.ndarray) -> None:
    values = input_data.reshape(-1)
    fnv1a = 2166136261
    for byte in input_data.tobytes():
        fnv1a ^= byte
        fnv1a = (fnv1a * 16777619) & 0xFFFFFFFF
    print(
        "Input INT8 bytes="
        f"{values.size} sum={int(values.astype(np.int64).sum())} "
        f"min={int(values.min())} max={int(values.max())} "
        f"fnv1a=0x{fnv1a:08X} first={values[:6].tolist()}"
    )


def main() -> None:
    rgb565 = load_embedded_rgb565(HEADER_PATH)
    rgb_frame = rgb565_to_rgb(rgb565)

    interpreter = tf.lite.Interpreter(model_path=str(MODEL_PATH))
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()
    input_data, model_rgb = board_preprocess(rgb_frame, input_detail)
    print_input_diagnostics(input_data)
    interpreter.set_tensor(input_detail["index"], input_data)
    interpreter.invoke()
    raw_outputs = [interpreter.get_tensor(detail["index"]) for detail in output_details]
    detections = decode_like_board(raw_outputs, output_details)

    # Draw boxes in the original 320x240 frame coordinates. The board model
    # sees the centered 240x240 crop, so restore the 40-pixel horizontal offset.
    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].imshow(rgb_frame)
    axes[0].set_title("Embedded RGB565 frame")
    axes[1].imshow(rgb_frame)
    axes[1].set_title("ESP32 pipeline: decoded boxes")
    for number, (box, score) in enumerate(detections, start=1):
        x1, y1, x2, y2 = box
        x1 *= FRAME_HEIGHT
        x2 *= FRAME_HEIGHT
        y1 *= FRAME_HEIGHT
        y2 *= FRAME_HEIGHT
        x1 += (FRAME_WIDTH - FRAME_HEIGHT) / 2
        x2 += (FRAME_WIDTH - FRAME_HEIGHT) / 2
        for axis in axes[1:]:
            axis.plot([x1, x2, x2, x1, x1], [y1, y1, y2, y2, y1], "r-", linewidth=2)
            axis.text(x1, max(2, y1 - 3), f"{number}: {score:.2f}", color="yellow", fontsize=9)
    for axis in axes:
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(OUTPUT_PATH, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("Saved overlay:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
