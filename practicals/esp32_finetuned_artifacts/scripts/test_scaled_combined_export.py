"""Test scaling the score channel before a single combined INT8 output.

The original split wrapper scaled the score after slicing the YOLO output. The
TFLite converter quantized the shared five-channel tensor first, so the small
score values were already lost. This experiment tests whether scaling the
score channel in the output expression preserves it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorflow as tf

from investigate_finetuned_export import board_rgb_float

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "exports" / "_export_source_best_saved_model"
OUT_DIR = ROOT / "exports" / "diagnostics_scaled_combined"
IMAGE_DIR = ROOT / "calibration" / "images"


def main() -> None:
    loaded = tf.saved_model.load(str(SOURCE))
    signature = loaded.signatures.get("serving_default") or next(iter(loaded.signatures.values()))
    input_name = next(iter(signature.structured_input_signature[1]))

    class ScaledOutput(tf.Module):
        def __init__(self):
            super().__init__()
            self._loaded = loaded
            self._signature = signature

        @tf.function(input_signature=list(signature.structured_input_signature[1].values()))
        def serve(self, images):
            result = self._signature(**{input_name: images})
            raw = next(iter(result.values()))
            factors = tf.constant([1.0, 1.0, 1.0, 1.0, 255.0], dtype=tf.float32)[None, :, None]
            return {"detections_scaled": tf.identity(raw * factors)}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    module = ScaledOutput()
    scaled_dir = OUT_DIR / "saved_model"
    tf.saved_model.save(module, str(scaled_dir), signatures={"serving_default": module.serve})

    images = sorted(IMAGE_DIR.glob("*.jpg"))

    def representative():
        for path in images:
            yield [board_rgb_float(path)[None].astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_saved_model(str(scaled_dir))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    model_path = OUT_DIR / "scaled_combined_int8.tflite"
    model_path.write_bytes(converter.convert())

    interpreter = tf.lite.Interpreter(model_path=str(model_path), num_threads=4)
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    print("model:", model_path)
    print("input:", input_detail["shape"], input_detail["dtype"], input_detail["quantization"])
    print("output:", output_detail["shape"], output_detail["dtype"], output_detail["quantization"])

    for path in images:
        image = board_rgb_float(path)
        scale, zero = input_detail["quantization"]
        value = np.clip(np.rint(image[None] / scale + zero), -128, 127).astype(np.int8)
        interpreter.set_tensor(input_detail["index"], value)
        interpreter.invoke()
        output = interpreter.get_tensor(output_detail["index"])
        out_scale, out_zero = output_detail["quantization"]
        decoded = (output.astype(np.float32) - out_zero) * out_scale
        print(path.name, "raw score min/max", output[:, 4, :].min(), output[:, 4, :].max(),
              "decoded score max", decoded[:, 4, :].max(),
              "confidence max", decoded[:, 4, :].max() / 255.0)


if __name__ == "__main__":
    main()
