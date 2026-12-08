# Fine-tuned YOLO11n ESP32 test package

This package contains the YOLO11n colony detector fine-tuned for 15 epochs on
the six newly labelled plate images from the Week 14 dataset.

## Contents

```text
esp32_finetuned_artifacts/
├── models/best.pt                 # fine-tuned FP32 PyTorch checkpoint
├── exports/                       # generated FP16 and strict INT8 artifacts
├── calibration/                   # small portable calibration set
│   ├── colonies.yaml
│   └── images/
└── scripts/export_yolo11n_esp32.py
```

The source checkpoint is a YOLO11n nano model with approximately 2.6 million
parameters. The six calibration images are included so the conversion can be
recreated without relying on an absolute Windows path.

Generated exports are intentionally kept out of Git. An earlier INT8 export
produced zero usable confidence values on the board even though the PyTorch
checkpoint and float export worked. Use the corrected exporter below to
generate a fresh INT8 model and its matching C header locally.

## Export on Linux

The strict INT8 conversion should be performed on Linux. Create or activate the
ESP32 export environment and install the requirements used by the deployment
package:

```bash
python3 -m venv .venv-esp32-export
source .venv-esp32-export/bin/activate
python -m pip install -r ../esp32_deployment/requirements-esp32-export.txt
```

From this directory, run:

```bash
python scripts/export_yolo11n_esp32.py \
  --model models/best.pt \
  --data calibration/colonies.yaml \
  --imgsz 224 \
  --mode both \
  --int8-output split \
  --representative-limit 6 \
  --output-dir exports
```

The corrected exporter scales the confidence channel by 255 *inside the
Ultralytics detection head, before box coordinates and confidence are joined*.
This is necessary because quantizing a shared `[x, y, w, h, score]` tensor can
otherwise use the much larger box-coordinate range and collapse 0--1 scores to
a constant. The exporter now also runs a representative-input runtime check
and fails if the decoded INT8 confidence channel is collapsed.

Expected outputs are:

```text
exports/best_fp16_224.tflite
exports/best_int8_split_224.tflite
exports/best_int8_split_224_model.h
exports/best_*_metadata.json
exports/best_compression_summary.json
```

The INT8 model is the candidate for the ESP32. It must have INT8 input and two
INT8 outputs: separate box and confidence tensors. Do not flash an artifact if
the conversion summary reports a hybrid graph or a failed validation.

The board expects the matching generated header. Never mix a header from the
old canonical model, the first failed fine-tuned export, or another image size
with the new `.tflite` model.

## Local checks before flashing

First compare the exported model with the desktop checkpoint on the six images.
Check that the confidence output is non-zero and that the decoded boxes are
sensible.

Only after those checks should the matching header be copied into the ESP32
firmware project and the board be rebuilt and flashed.

For a reusable diagnostic, run:

```bash
python scripts/investigate_finetuned_export.py \
  --checkpoint models/best.pt \
  --saved-model exports/_export_source_best_saved_model \
  --float32 exports/_export_source_best_saved_model/_export_source_best_float32.tflite \
  --int8 exports/best_int8_split_224.tflite \
  --images calibration/images
```

For a shorter INT8-only check, run:

```bash
python scripts/evaluate_tflite_calibration.py \
  --model exports/best_int8_split_224.tflite \
  --images calibration/images
```

The reports should show non-constant decoded confidence values. A zero-colony
result alone is not enough to diagnose the model: also inspect the raw score
range and compare the pre/post-compression predictions.

## Root cause of the failed first export

The fine-tuned checkpoint was not empty or intrinsically incompatible. Its
PyTorch and float SavedModel outputs contained detections. The failed export
first concatenated box coordinates and 0--1 confidence values, then attempted
to rescale only the already-sliced score output. TensorFlow Lite had already
chosen a shared quantization scale dominated by box coordinates, so the score
channel had lost its information before that later multiplication. The board
therefore decoded every score as zero and reported no colonies. The corrected
exporter changes the graph before quantization, then splits the outputs for the
firmware.

## Important limitation

The six-image evaluation is a small adaptation check, not a reliable estimate
of generalization. Keep the original checkpoint and record the pre/post
compression metrics, model size, input resolution, inference time, and colony
count changes on the board.
