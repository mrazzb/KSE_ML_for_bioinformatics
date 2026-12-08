#!/usr/bin/env python3
"""Create ESP32-S3-compatible FP16 and full-INT8 LiteRT/TFLite artifacts.

The earlier ``quantize=8`` LiteRT export can produce a hybrid graph: INT8
weights with float activations. TFLite Micro rejects such hybrid Conv2D nodes.
This script instead exports an Ultralytics SavedModel and converts it through
TensorFlow Lite:

* FP16: smaller weights, normally float32 input/output;
* full INT8: representative calibration data, INT8 input/output, and only
  TFLite built-in INT8 operators;
* split INT8 detection output: boxes and class scores are exported as separate
  tensors, so the confidence channel does not share a coarse quantization scale
  with pixel-space box coordinates.

The script does not use SELECT_TF_OPS, because Flex operators are not a safe
assumption for TFLite Micro. If strict full-INT8 conversion fails, it reports
the unsupported graph instead of silently producing another hybrid model.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path
from types import MethodType

# Export is CPU-only. This must be set before importing TensorFlow; the
# Ultralytics device="cpu" option controls PyTorch but not TensorFlow.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import torch
import tensorflow as tf
import yaml
from PIL import Image
from ultralytics import YOLO


SCRIPT_DIR = Path(__file__).resolve().parent
# The installed script lives in <package>/scripts.
PACKAGE_DIR = SCRIPT_DIR.parent
MODEL_SIZE = 224
SCORE_OUTPUT_SCALE = 255.0


def configure_tensorflow_cpu() -> None:
    """Prevent TensorFlow from opening an incompatible CUDA session."""
    try:
        tf.config.set_visible_devices([], "GPU")
    except RuntimeError as error:
        raise RuntimeError(
            "TensorFlow was already initialized with GPU support. Restart the "
            "notebook/Positron kernel or run this script from a terminal."
        ) from error


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=PACKAGE_DIR / "models/best.pt")
    parser.add_argument(
        "--data",
        type=Path,
        default=PACKAGE_DIR / "calibration/colonies.yaml",
        help=(
            "Image-location YAML used only for INT8 range calibration. Labels "
            "and accuracy validation are not used."
        ),
    )
    parser.add_argument("--imgsz", type=int, default=MODEL_SIZE)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--representative-limit", type=int, default=128)
    parser.add_argument(
        "--mode",
        choices=("both", "fp16", "int8"),
        default="both",
        help="Which compressed artifact to produce.",
    )
    parser.add_argument(
        "--int8-output",
        choices=("split", "single"),
        default="split",
        help=(
            "INT8 detection-output layout. 'split' keeps boxes and scores in "
            "separate tensors and is recommended for ESP32; 'single' preserves "
            "the legacy [boxes, score] tensor."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PACKAGE_DIR / "exports",
    )
    parser.add_argument(
        "--update-board-header",
        action="store_true",
        help="Copy the generated INT8 header to week7/<model>_int8[_split]_224_model.h.",
    )
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path.expanduser().resolve()


def write_c_header(binary_path: Path, header_path: Path, symbol: str) -> None:
    data = binary_path.read_bytes()
    lines = [
        "#pragma once",
        "#include <cstddef>",
        "#include <cstdint>",
        "",
        f"alignas(16) const unsigned char {symbol}[] = {{",
    ]
    for start in range(0, len(data), 16):
        values = ", ".join(f"0x{value:02x}" for value in data[start:start + 16])
        lines.append(f"    {values},")
    lines.extend([
        "};",
        f"constexpr std::size_t {symbol}_len = sizeof({symbol});",
        "",
    ])
    header_path.write_text("\n".join(lines), encoding="utf-8")


def make_local_calibration_yaml(source_yaml: Path, output_dir: Path) -> tuple[Path, dict]:
    """Replace a Windows absolute dataset path with this machine's path."""
    config = yaml.safe_load(source_yaml.read_text(encoding="utf-8"))
    config["path"] = str(source_yaml.parent.resolve())
    local_yaml = output_dir / "calibration_local.yaml"
    local_yaml.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return local_yaml, config


def calibration_images(config: dict, yaml_path: Path, fraction: float, limit: int) -> list[Path]:
    root = Path(config.get("path", yaml_path.parent)).expanduser().resolve()
    split = config.get("val", config.get("train"))
    split_path = Path(split)
    if not split_path.is_absolute():
        split_path = root / split_path
    images = sorted(
        path for path in split_path.rglob("*")
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )
    if not images:
        raise FileNotFoundError(f"No calibration images found below {split_path}")
    count = max(1, min(len(images), int(np.ceil(len(images) * fraction)), limit))
    return images[:count]


def letterbox(image: Image.Image, image_size: int) -> np.ndarray:
    image = image.convert("RGB")
    width, height = image.size
    scale = min(image_size / width, image_size / height)
    resized = image.resize(
        (max(1, round(width * scale)), max(1, round(height * scale))),
        Image.Resampling.BILINEAR,
    )
    canvas = Image.new("RGB", (image_size, image_size), (114, 114, 114))
    canvas.paste(resized, ((image_size - resized.width) // 2, (image_size - resized.height) // 2))
    return np.asarray(canvas, dtype=np.float32) / 255.0


def saved_model_input_spec(saved_model_dir: Path) -> tuple[tuple[int, ...], bool]:
    loaded = tf.saved_model.load(str(saved_model_dir))
    signature = loaded.signatures.get("serving_default")
    if signature is None:
        signature = next(iter(loaded.signatures.values()))
    specs = signature.structured_input_signature[1]
    spec = next(iter(specs.values()))
    shape = tuple(1 if dimension is None else int(dimension) for dimension in spec.shape)
    nchw = len(shape) == 4 and shape[1] == 3
    return shape, nchw


def split_detection_saved_model(saved_model_dir: Path, output_dir: Path) -> Path:
    """Create a SavedModel with separate box and score outputs.

    The export-time YOLO head scales the score channel by 255 before the
    original ``[boxes, scores]`` concatenation. This is important: splitting
    an already-exported ``[boxes, scores]`` tensor is too late, because TFLite
    may quantize that shared tensor using the larger box range first. The
    wrapper below only separates the already-scaled channels for the firmware.
    """
    loaded = tf.saved_model.load(str(saved_model_dir))
    signature = loaded.signatures.get("serving_default")
    if signature is None:
        signature = next(iter(loaded.signatures.values()))

    input_specs = signature.structured_input_signature[1]
    if len(input_specs) != 1:
        raise ValueError(f"Expected one model input, found: {list(input_specs)}")
    input_name, input_spec = next(iter(input_specs.items()))

    class SplitDetectionModule(tf.Module):
        def __init__(self) -> None:
            super().__init__()
            # The signature captures the source model's variables. Register
            # the loaded model as a child so those resources remain tracked
            # when this wrapper is saved.
            self._model = loaded
            self._signature = signature

        @tf.function(input_signature=[input_spec])
        def serve(self, images):
            result = self._signature(**{input_name: images})
            raw = next(iter(result.values()))
            if raw.shape.rank != 3:
                raise ValueError(f"Expected rank-3 YOLO output, found {raw.shape}")

            if raw.shape[1] == 5:
                boxes = raw[:, 0:4, :]
                scores = raw[:, 4:5, :]
            elif raw.shape[2] == 5:
                boxes = raw[:, :, 0:4]
                scores = raw[:, :, 4:5]
            else:
                raise ValueError(f"Expected five YOLO channels, found {raw.shape}")
            return {"boxes": tf.identity(boxes), "scores_x255": tf.identity(scores)}

    split_dir = output_dir / "split_saved_model"
    module = SplitDetectionModule()
    tf.saved_model.save(module, str(split_dir), signatures={"serving_default": module.serve})
    return split_dir


def scale_scores_before_export(model: YOLO) -> None:
    """Scale YOLO scores before the detection head concatenates them.

    The standard Ultralytics export returns one tensor containing box values
    (roughly 0..300) and confidence values (0..1). A single INT8 activation
    scale then gives the confidence channel very poor resolution. Patching the
    inference method makes the concatenated export tensor contain box values
    and score values multiplied by 255, so both parts survive quantization.
    """

    try:
        from ultralytics.nn.modules.head import Detect
    except ImportError as error:  # pragma: no cover - depends on Ultralytics version
        raise RuntimeError("Could not import the Ultralytics Detect head") from error

    def scaled_inference(self, x) -> torch.Tensor:
        """Run the version-native decoder and scale scores before final concat."""
        if isinstance(x, dict):
            # Ultralytics >=8.4: the head prepares separate box/score tensors.
            # Keep its native box decoder and modify only the score range.
            decoded_boxes = self._get_decode_boxes(x)
            scaled_scores = x["scores"].sigmoid() * SCORE_OUTPUT_SCALE
            return torch.cat((decoded_boxes, scaled_scores), 1)

        # Ultralytics 8.3.x: _inference receives a list of feature maps and
        # performs the preparation and decoding inline. This mirrors that
        # implementation, changing only the score tensor in the final concat.
        from ultralytics.utils.tal import make_anchors

        shape = x[0].shape  # BCHW
        x_cat = torch.cat([xi.view(shape[0], self.no, -1) for xi in x], 2)
        if self.format != "imx" and (self.dynamic or self.shape != shape):
            self.anchors, self.strides = (
                value.transpose(0, 1) for value in make_anchors(x, self.stride, 0.5)
            )
            self.shape = shape

        if self.export and self.format in {"saved_model", "pb", "tflite", "edgetpu", "tfjs"}:
            # Avoid TF FlexSplitV, matching the native exporter.
            box = x_cat[:, : self.reg_max * 4]
            scores = x_cat[:, self.reg_max * 4 :]
        else:
            box, scores = x_cat.split((self.reg_max * 4, self.nc), 1)

        if self.export and self.format in {"tflite", "edgetpu"}:
            grid_h, grid_w = shape[2], shape[3]
            grid_size = torch.tensor(
                [grid_w, grid_h, grid_w, grid_h], device=box.device
            ).reshape(1, 4, 1)
            norm = self.strides / (self.stride[0] * grid_size)
            decoded_boxes = self.decode_bboxes(
                self.dfl(box) * norm,
                self.anchors.unsqueeze(0) * norm[:, :2],
            )
        elif self.export and self.format == "imx":
            decoded_boxes = self.decode_bboxes(
                self.dfl(box) * self.strides,
                self.anchors.unsqueeze(0) * self.strides,
                xywh=False,
            )
            return (
                decoded_boxes.transpose(1, 2),
                (scores.sigmoid() * SCORE_OUTPUT_SCALE).permute(0, 2, 1),
            )
        else:
            decoded_boxes = self.decode_bboxes(
                self.dfl(box), self.anchors.unsqueeze(0)
            ) * self.strides

        scaled_scores = scores.sigmoid() * SCORE_OUTPUT_SCALE
        return torch.cat((decoded_boxes, scaled_scores), 1)

    patched = 0
    for module in model.model.modules():
        if isinstance(module, Detect):
            if module.end2end:
                raise RuntimeError("This exporter expects the non-end2end YOLO detection head")
            module._inference = MethodType(scaled_inference, module)
            patched += 1
    if patched != 1:
        raise RuntimeError(f"Expected one Ultralytics Detect head, patched {patched}")
    print("Patched YOLO Detect head: score channel is scaled by 255 before concatenation")


def representative_dataset(saved_model_dir: Path, image_paths: list[Path]):
    shape, nchw = saved_model_input_spec(saved_model_dir)
    image_size = shape[-1] if nchw else shape[1]

    def generator():
        for image_path in image_paths:
            array = letterbox(Image.open(image_path), image_size)
            if nchw:
                array = array.transpose(2, 0, 1)
            yield [array[None].astype(np.float32)]

    return generator


def convert_saved_model(saved_model_dir: Path, mode: str, image_paths: list[Path]) -> bytes:
    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    if mode == "fp16":
        converter.target_spec.supported_types = [tf.float16]
    elif mode == "int8":
        converter.representative_dataset = representative_dataset(saved_model_dir, image_paths)
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
    else:
        raise ValueError(f"Unknown conversion mode: {mode}")

    return converter.convert()


def inspect_tflite(path: Path) -> dict:
    interpreter = tf.lite.Interpreter(model_path=str(path), num_threads=4)
    interpreter.allocate_tensors()
    inputs = interpreter.get_input_details()
    outputs = interpreter.get_output_details()
    all_details = interpreter.get_tensor_details()
    dtype_counts = Counter(str(detail["dtype"]) for detail in all_details)
    input_types = sorted({str(detail["dtype"]) for detail in inputs})
    output_types = sorted({str(detail["dtype"]) for detail in outputs})
    report = {
        "input_shapes": [list(map(int, detail["shape"])) for detail in inputs],
        "output_shapes": [list(map(int, detail["shape"])) for detail in outputs],
        "input_types": input_types,
        "output_types": output_types,
        "input_quantization": [
            {"scale": float(detail["quantization"][0]), "zero_point": int(detail["quantization"][1])}
            for detail in inputs
        ],
        "output_quantization": [
            {"scale": float(detail["quantization"][0]), "zero_point": int(detail["quantization"][1])}
            for detail in outputs
        ],
        "output_count": len(outputs),
        "all_tensor_types": dict(dtype_counts),
        "input_output_are_int8": input_types == ["<class 'numpy.int8'>"]
        and output_types == ["<class 'numpy.int8'>"],
    }
    print(f"\n{path.name}: {path.stat().st_size / 1024**2:.3f} MiB")
    print("  inputs:", report["input_shapes"], input_types)
    print("  outputs:", report["output_shapes"], output_types)
    print("  output quantization:", report["output_quantization"])
    print("  tensor types:", report["all_tensor_types"])
    print("  strict INT8 input/output:", report["input_output_are_int8"])
    return report


def validate_int8_score_output(path: Path, report: dict) -> None:
    """Reject an INT8 artifact whose score tensor cannot represent confidence."""
    if report["output_count"] < 2:
        raise RuntimeError(
            "The INT8 model has one combined output tensor. Use --int8-output split "
            "so confidence is quantized independently from box coordinates."
        )

    score_outputs = [
        (shape, quantization)
        for shape, quantization in zip(report["output_shapes"], report["output_quantization"])
        if len(shape) == 3 and (shape[1] == 1 or shape[2] == 1)
    ]
    if len(score_outputs) != 1:
        raise RuntimeError(f"Could not identify one score output in {report['output_shapes']}")

    score_scale = score_outputs[0][1]["scale"]
    effective_score_scale = score_scale / SCORE_OUTPUT_SCALE
    if not 0 < effective_score_scale <= 0.05:
        raise RuntimeError(
            f"Effective score output scale is {effective_score_scale:.6g}; confidence resolution is too coarse. "
            "Use the split-output INT8 export with representative calibration data."
        )
    print(
        "  score output validation: PASS "
        f"(tensor_scale={score_scale:.6g}, effective_scale={effective_score_scale:.6g})"
    )


def validate_int8_runtime_scores(path: Path, saved_model_dir: Path, image_paths: list[Path]) -> float:
    """Run representative inputs and reject a score tensor collapsed to zero."""
    interpreter = tf.lite.Interpreter(model_path=str(path), num_threads=4)
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()
    score_index = next(
        index for index, detail in enumerate(output_details)
        if len(detail["shape"]) == 3 and (detail["shape"][1] == 1 or detail["shape"][2] == 1)
    )
    maxima: list[float] = []
    for batch in representative_dataset(saved_model_dir, image_paths)():
        input_value = batch[0]
        input_scale, input_zero = input_detail["quantization"]
        if input_detail["dtype"] == np.int8:
            input_value = np.clip(
                np.rint(input_value / input_scale + input_zero), -128, 127
            ).astype(np.int8)
        elif input_detail["dtype"] == np.uint8:
            input_value = np.clip(
                np.rint(input_value / input_scale + input_zero), 0, 255
            ).astype(np.uint8)
        interpreter.set_tensor(input_detail["index"], input_value)
        interpreter.invoke()
        detail = output_details[score_index]
        output = interpreter.get_tensor(detail["index"])
        scale, zero = detail["quantization"]
        decoded = (output.astype(np.float32) - zero) * scale
        maxima.append(float(decoded.max()))

    maximum = max(maxima, default=0.0)
    if maximum <= 0.5:
        raise RuntimeError(
            "Runtime score validation failed: the INT8 score output is collapsed "
            f"(maximum decoded score_x255={maximum:.6g}). The confidence channel "
            "must be scaled before YOLO concatenates it with box coordinates."
        )
    print(f"  runtime score validation: PASS (maximum decoded score_x255={maximum:.6g})")
    return maximum


def export_one(model: YOLO, saved_model_dir: Path, mode: str, args: argparse.Namespace,
               image_paths: list[Path], output_dir: Path, split_saved_model_dir: Path | None = None) -> dict:
    split_output = mode == "int8" and args.int8_output == "split"
    suffix = f"{mode}{'_split' if split_output else ''}_{args.imgsz}"
    conversion_dir = split_saved_model_dir if split_output else saved_model_dir
    model_bytes = convert_saved_model(conversion_dir, mode, image_paths)
    model_path = output_dir / f"{args.model.stem}_{suffix}.tflite"
    model_path.write_bytes(model_bytes)

    symbol = "g_yolo11n_int8_tflite" if mode == "int8" else "g_yolo11n_fp16_tflite"
    header_path = output_dir / f"{args.model.stem}_{suffix}_model.h"
    write_c_header(model_path, header_path, symbol)
    tensor_report = inspect_tflite(model_path)
    runtime_score_max = None
    if mode == "int8":
        validate_int8_score_output(model_path, tensor_report)
        runtime_score_max = validate_int8_runtime_scores(model_path, conversion_dir, image_paths)

    metadata = {
        "source_checkpoint": str(args.model),
        "calibration_images": len(image_paths),
        "imgsz": args.imgsz,
        "conversion": mode,
        "output_layout": "split_boxes_scores" if split_output else "single_combined_tensor",
        "score_output_scale_factor": SCORE_OUTPUT_SCALE if split_output else 1.0,
        "nms_in_model": False,
        "classes": model.names,
        "tflite_path": str(model_path),
        "tflite_size_bytes": model_path.stat().st_size,
        "header_path": str(header_path),
        "header_size_bytes": header_path.stat().st_size,
        "tensor_report": tensor_report,
        "runtime_score_max_x255": runtime_score_max,
    }
    metadata_path = output_dir / f"{args.model.stem}_{suffix}_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if mode == "int8" and args.update_board_header:
        board_header = SCRIPT_DIR / f"{args.model.stem}_{suffix}_model.h"
        shutil.copy2(header_path, board_header)
        print(f"  board header updated: {board_header}")

    return metadata


def main() -> None:
    configure_tensorflow_cpu()
    args = parse_args()
    model_path = resolve_path(args.model)
    data_path = resolve_path(args.data)
    output_dir = resolve_path(args.output_dir)
    modes = ("fp16", "int8") if args.mode == "both" else (args.mode,)

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if "int8" in modes and not data_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")
    if not 0 < args.fraction <= 1:
        raise ValueError("--fraction must be in (0, 1].")
    if args.representative_limit < 1:
        raise ValueError("--representative-limit must be positive.")

    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = []
    if "int8" in modes:
        local_yaml, config = make_local_calibration_yaml(data_path, output_dir)
        image_paths = calibration_images(config, local_yaml, args.fraction, args.representative_limit)
    print(f"Model: {model_path}")
    if "int8" in modes:
        print(f"INT8 calibration images (no validation): {len(image_paths)}")
    else:
        print("Calibration dataset: not needed for FP16")
    print(f"Output directory: {output_dir}")

    # Ultralytics writes ONNX/SavedModel intermediates beside the checkpoint,
    # regardless of --output-dir. Stage a copy in the writable output folder
    # so the source models directory can remain read-only.
    staged_model_path = output_dir / f"_export_source_{model_path.name}"
    shutil.copy2(model_path, staged_model_path)
    model = YOLO(str(staged_model_path))
    print("Classes:", model.names)
    scale_scores_before_export(model)
    print("Exporting SavedModel with NMS outside the graph...")
    saved_model = model.export(
        format="saved_model",
        imgsz=args.imgsz,
        nms=False,
        device="cpu",
    )
    saved_model_dir = Path(saved_model).resolve()
    print("SavedModel:", saved_model_dir)

    split_saved_model_dir = None
    if "int8" in modes and args.int8_output == "split":
        print("Preparing split detection outputs for INT8 confidence resolution...")
        split_saved_model_dir = split_detection_saved_model(saved_model_dir, output_dir)
        print("Split SavedModel:", split_saved_model_dir)

    reports = []
    failures = []
    for mode in modes:
        print(f"\nConverting {mode}...")
        try:
            reports.append(
                export_one(
                    model,
                    saved_model_dir,
                    mode,
                    args,
                    image_paths,
                    output_dir,
                    split_saved_model_dir=split_saved_model_dir,
                )
            )
        except Exception as error:  # keep the successful comparison artifact
            failures.append({"mode": mode, "error": repr(error)})
            print(f"{mode} conversion failed: {error}")

    summary_path = output_dir / f"{args.model.stem}_compression_summary.json"
    summary_path.write_text(
        json.dumps({"successful": reports, "failures": failures}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSummary: {summary_path}")

    if failures:
        print("One or more conversions failed. Do not flash a failed or hybrid artifact.")
        sys.exit(1)


if __name__ == "__main__":
    main()
