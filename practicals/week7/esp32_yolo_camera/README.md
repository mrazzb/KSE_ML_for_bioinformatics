# ESP32-S3 OV2640 YOLO camera test

This is a first hardware test for the Week 7 colony detector on an ESP32-S3-N16R8
with an OV2640 camera.

The project uses the pin mapping supplied for the board:

| Signal | GPIO |
|---|---:|
| XCLK | 15 |
| SIOD/SCCB SDA | 4 |
| SIOC/SCCB SCL | 5 |
| PCLK | 13 |
| D0 | 11 |
| D1 | 9 |
| D2 | 8 |
| D3 | 10 |
| D4 | 12 |
| D5 | 18 |
| D6 | 17 |
| D7 | 16 |
| VSYNC | 6 |
| HREF | 7 |
| PWDN | not connected (`-1`) |
| RESET | not connected (`-1`) |

The application captures one QVGA RGB565 frame, letterboxes it to 224×224,
runs `best_int8_224.tflite`, and prints detections and inference time over the
serial monitor. It does not save the image yet; this first test isolates camera
capture and model invocation.

The generated model header is included from the parent Week 7 directory:

```text
week7/
├── best_int8_224_model.h
└── esp32_yolo_camera/
```

Keep this project in that location, or copy the header into `main/` and update
the include in `main/main.cpp`.


## Prepare and compare model variants

Before building the firmware, run the exporter on Linux x86-64:

```bash
cd ../
python export_yolo11n_esp32.py --mode both --update-board-header
```

The exporter creates FP16 and strict full-INT8 artifacts. Inspect
`esp32_compression_artifacts/best_int8_224_metadata.json` and require:

```json
"input_output_are_int8": true
```

The practical compression notebook can then compare both files on the validation
images. For the first board test, use the strict INT8 header copied to
`week7/best_int8_224_model.h`. The firmware now supports both float32 and INT8
input/output tensors, but the INT8 artifact is the preferred target for
TFLite Micro.

After replacing the header, rebuild from this directory:

```bash
idf.py fullclean
idf.py build
idf.py --port /dev/ttyUSB0 flash monitor
```

## Build and flash

Use an ESP-IDF environment with `idf.py` available. From this directory:

```bash
cd kse-github/practicals/week7/esp32_yolo_camera
idf.py set-target esp32s3
idf.py menuconfig
```

In `menuconfig`, verify:

- 16 MB flash;
- octal PSRAM enabled;
- PSRAM speed appropriate for the board;
- camera PSRAM/DMA support enabled if available.

Then build and flash. Replace the serial port with the one assigned to the
board:

```bash
idf.py build
idf.py --port COM7 flash monitor
```

On Linux, the port is usually `/dev/ttyUSB0` or `/dev/ttyACM0`.

## Expected serial output

The first successful run should contain messages similar to:

```text
Camera initialized: OV2640, RGB565, QVGA
Snapshot captured: 320x240, ... bytes
Input bytes=... type=...
Output bytes=... type=...
Inference time: ... ms
reported detections: ...
```

If `AllocateTensors` fails, the first parameter to change is
`kTensorArenaSize` in `main/main.cpp`. If the camera fails to initialize,
check the ribbon orientation, 3.3 V power, ground, and the pin mapping before
changing model code.

The first build uses `AllOpsResolver`, which is convenient for diagnosis but
larger than necessary. After the model runs, the resolver can be reduced to the
operators actually present in the FlatBuffer to save firmware space.
