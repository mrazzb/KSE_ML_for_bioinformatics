# ESP32 preflight report

## Candidate checked

```text
exports/best_int8_split_224.tflite
exports/best_int8_split_224_model.h
```

The model structure is compatible with the firmware contract:

- input: `[1, 224, 224, 3]`, INT8;
- boxes: `[1, 4, 1029]`, INT8;
- confidence: `[1, 1, 1029]`, INT8;
- one class: `colony`.

## Historical failure

The original candidate was tested through the same centered-crop, RGB565-like,
quantized-input pipeline used by the board. Its confidence output was `-128`
for every candidate on all six calibration images, which decoded to zero
confidence and therefore zero detections.

The source PyTorch checkpoint still produces detections on all six images, so
the failure is in the compressed export or its quantized output, not in the
fine-tuned checkpoint itself.

That original candidate was not installed as the default firmware model. The
previous working model remains in `esp32_deployment/models/`.

## Corrected exporter status

The exporter now scales confidence inside the detection head before boxes and
scores are joined, creates separate INT8 box and score outputs, and rejects a
conversion when a representative inference has a collapsed score channel.

The latest local conversion completed with:

```text
input:      [1, 224, 224, 3], INT8
boxes:      [1, 4, 1029], INT8
confidence: [1, 1, 1029], INT8
runtime score maximum (x255 domain): 106.90
```

Generated TFLite, SavedModel, ONNX, C-header, and report files are local build
artifacts and are not committed. Regenerate them with
`scripts/export_yolo11n_esp32.py`, inspect the runtime report, and flash only
the C header produced by the same successful conversion.
