# Week 14: ESP32 model deployment bundle

This folder contains the reproducible deployment package for the colony-counting
YOLO model on an ESP32-S3 N16R8 board.

The recommended board artifact is the strict full-INT8 model with separate box
and confidence outputs:

```text
models/best_int8_split_224.tflite
models/best_int8_split_224_model.h
```

The matching header is already included by the firmware. Do not replace it with
the older combined-output INT8 model: its box and confidence values share one
quantization scale and can lose low-confidence detections.

## Contents

```text
esp32_deployment/
├── models/
│   ├── best_int8_split_224.tflite       # recommended board model, about 2.9 MiB
│   ├── best_int8_split_224_model.h     # C header used by the firmware
│   ├── best_int8_split_224_metadata.json
│   ├── best_fp16_224.tflite             # optional desktop comparison model
│   └── best_fp16_224_metadata.json
├── firmware/esp32_hardware_test/       # ESP-IDF project
├── scripts/
│   ├── export_yolo11n_esp32.py         # Linux conversion script
│   ├── diagnose_esp32_pipeline.py      # local board-pipeline check
│   ├── prepare_student_model.py        # convert/install a student model
│   ├── flash_hardware_test.ps1         # Windows build/flash helper
│   └── flash_hardware_test.sh          # macOS/Linux build/flash helper
├── student_input/                       # local checkpoint/YAML, not committed
└── diagnostics/                         # generated local overlays
```

The ESP-IDF `build/`, `managed_components/`, and machine-specific `sdkconfig`
files are intentionally not included. ESP-IDF recreates them on the target
computer.

## Hardware

The tested setup is an ESP32-S3 with 16 MB flash and 8 MB octal PSRAM, an OV2640
camera, an SSD1306 I2C OLED, and a push button. USB can remain the only power
source.

```text
Camera: XCLK=15, SIOD=4, SIOC=5, PCLK=13
        D0..D7 = 11, 9, 8, 10, 12, 18, 17, 16
        VSYNC=6, HREF=7
        PWDN/RESET not connected

Button: GPIO21 --- push button --- GND
OLED:   GND --- GND, VCC --- 3V3, SDA --- GPIO1, SCL --- GPIO2
```

The firmware enables the internal button pull-up. Use 3.3 V for the OLED.

## 1. Validate the included model locally

On Linux, create a small environment for the exporter and local diagnostic:

```bash
python3 -m venv .venv-esp32-export
source .venv-esp32-export/bin/activate
python -m pip install -r requirements-esp32-export.txt
```

Then run from this directory on Windows, macOS, or Linux:

```bash
python scripts/diagnose_esp32_pipeline.py
```

The diagnostic reproduces the board pipeline using the embedded RGB565 test
image: centered square crop, INT8 input quantization with clipping, TFLite
inference, split-output decoding, and greedy NMS. It prints the input checksum,
quantization values, top scores, and detections, then writes:

```text
diagnostics/esp32_pipeline_overlay.png
```

The expected model tensors are:

```text
input:       [1, 224, 224, 3]  INT8
boxes:       [1, 4, 1029]      INT8
scores_x255: [1, 1, 1029]      INT8
```

The firmware divides the dequantized score tensor by 255 because the exporter
multiplies scores by 255 before INT8 conversion.

## 2. Build and flash the firmware

### Install and activate ESP-IDF

Install ESP-IDF and open an ESP-IDF terminal so that `idf.py` is available.
The project was tested with ESP-IDF 6.1.1; its managed components require
ESP-IDF 5.1 or newer. Version 6.1.1 is recommended for a reproducible build.
Keep both the ESP-IDF and project paths free of spaces.

On macOS and Linux, either open a terminal from ESP-IDF Installation Manager,
or activate a traditional ESP-IDF checkout in the current shell:

```bash
. "$HOME/esp/esp-idf/export.sh"
idf.py --version
```

The project declares `esp32-camera` and `esp-tflite-micro` in
`firmware/esp32_hardware_test/main/idf_component.yml`. The first build may
download managed components and therefore requires internet access.

### Find the serial port

Connect the board with a data-capable USB cable, then list likely ports.

Linux:

```bash
ls /dev/ttyACM* /dev/ttyUSB* 2>/dev/null
```

macOS:

```bash
ls /dev/cu.usbmodem* /dev/cu.usbserial* 2>/dev/null
```

Typical ports are `/dev/ttyACM0` or `/dev/ttyUSB0` on Linux and
`/dev/cu.usbmodem1101` or `/dev/cu.usbserial-1401` on macOS. You may omit the
port and let `idf.py` try automatic detection when only one board is connected.

### Windows PowerShell

From `esp32_deployment`, build and flash with:

```powershell
.\scripts\flash_hardware_test.ps1 -Port COM7 -Flash
```

Replace `COM7` with the actual serial port. The script builds the project and
then calls `idf.py flash`.

### macOS and Linux

Make the helper executable once, then build, flash, and monitor:

```bash
chmod +x scripts/flash_hardware_test.sh
./scripts/flash_hardware_test.sh \
  --port /dev/ttyACM0 \
  --flash \
  --monitor
```

On macOS, replace the port with the detected `/dev/cu.*` value:

```bash
./scripts/flash_hardware_test.sh \
  --port /dev/cu.usbmodem1101 \
  --flash \
  --monitor
```

Use `./scripts/flash_hardware_test.sh` for a build only. Add `--no-clean` to
skip `idf.py set-target esp32s3` on subsequent builds.

If the board does not enter download mode automatically:

1. Hold **BOOT**.
2. Press and release **EN/RST**.
3. Release **BOOT**.
4. Run the command again.

To build manually on macOS or Linux:

```bash
cd firmware/esp32_hardware_test
idf.py set-target esp32s3
idf.py build
idf.py -p /dev/ttyACM0 flash
idf.py -p /dev/ttyACM0 monitor
```

Use the detected `/dev/cu.*` port on macOS. To build manually on Windows:

```powershell
Push-Location .\firmware\esp32_hardware_test
idf.py set-target esp32s3
idf.py build
idf.py -p COM7 flash
idf.py -p COM7 monitor
Pop-Location
```

Exit the serial monitor with `Ctrl+]`.

## 3. Test the board

At startup, the serial log should report successful initialization of the
button, OLED, camera, and model. The OLED should show `BOARD READY`.

If the last lines are `Model ready` followed by
`RESULT button=PASS oled=PASS camera=PASS model=PASS`, startup is complete. The
firmware is waiting for a button press; it is not stuck. The serial monitor is
expected to remain open until you exit it with `Ctrl+]`.

Press the button once to capture a frame and run inference. The result remains
on the OLED until the next button press. The serial log reports the inference
time, decoded scores, and colony count.

For repeatable embedded-image testing, temporarily change this constant in
`firmware/esp32_hardware_test/main/main.cpp`:

```cpp
constexpr bool kUseEmbeddedTestImage = true;
```

Rebuild and flash after changing it. Set it back to `false` for live camera
operation.

## 4. Recreate the compressed artifacts on Linux

The Ultralytics LiteRT export path used here was run on Linux. Copy a new YOLO
checkpoint and a dataset YAML with representative calibration images to the
Linux machine, then run:

```bash
python scripts/export_yolo11n_esp32.py \
  --model best.pt \
  --data colonies.yaml \
  --imgsz 224 \
  --mode both \
  --int8-output split \
  --representative-limit 128 \
  --output-dir models
```

Before flashing a regenerated model, verify that the metadata reports INT8
input and two INT8 outputs. Copy the matching `*_int8_split_224_model.h` into
`models/` and rebuild the firmware. Never mix a header from one conversion with
a `.tflite` file from another conversion.

## 5. Student model workflow

Students can replace the included detector while keeping the firmware contract
fixed. Their model must be a YOLO detector for the same one-class task, and the
conversion must use 224 x 224 input with split INT8 outputs.

First generate and inspect a candidate without changing the included model:

```bash
python scripts/prepare_student_model.py \
  --model student_input/my_colony_model.pt \
  --data student_input/colonies.yaml \
  --mode both
```

The wrapper validates INT8 input and two INT8 outputs. After reviewing the
metadata and running the local diagnostic, install the matching model/header:

```bash
python scripts/prepare_student_model.py \
  --model student_input/my_colony_model.pt \
  --data student_input/colonies.yaml \
  --mode int8 \
  --install
```

`--install` replaces the canonical files in `models/`:

```text
models/best_int8_split_224.tflite
models/best_int8_split_224_model.h
models/best_int8_split_224_metadata.json
```

The firmware already includes the header from this directory, so no C++ change
is needed. Rebuild and flash after installation:

macOS/Linux:

```bash
./scripts/flash_hardware_test.sh --port /dev/ttyACM0 --flash
```

Windows PowerShell:

```powershell
.\scripts\flash_hardware_test.ps1 -Port COM7 -Flash
```

Students should report original and compressed model size, input size,
calibration images, validation metrics, inference time, and changes in
detection count. A candidate must be checked locally before flashing.

## Important implementation details

- The model input is 224 x 224 pixels.
- The camera provides RGB565 QVGA frames at 320 x 240.
- The firmware uses a centered 240 x 240 crop, then nearest-neighbour resize.
- Input values are clipped to `[-128, 127]` before conversion to `int8_t`.
  Without this clipping, bright pixels wrap around and detection quality can
  collapse.
- The confidence threshold is 0.10 and NMS IoU threshold is 0.45.
- ESP-NN is enabled in `sdkconfig.defaults` for practical inference speed.
- The model tensor arena is allocated in octal PSRAM.

## Troubleshooting

### `idf.py` is not found

Open an ESP-IDF terminal. On Windows, source the ESP-IDF `export.ps1` script if
needed. On macOS/Linux with a traditional checkout, run:

```bash
. "$HOME/esp/esp-idf/export.sh"
```

### Permission denied opening the serial port on Linux

Add your user to the distribution's serial-port group (commonly `dialout`),
then log out and back in:

```bash
sudo usermod -aG dialout "$USER"
```

Do not run the entire ESP-IDF build as root.

### `No serial data received`

Close other serial monitors, verify the selected COM or `/dev/*` port, use a
data-capable USB cable, and repeat the BOOT/EN download-mode sequence.

### `AllocateTensors()` fails

Check that the firmware includes the matching split INT8 header and that the
model has only supported INT8 operators. Rebuild after deleting the local
`build/` directory if a stale model header was used.

### Very few or zero detections

Run the local diagnostic first. Then check input clipping, camera framing,
illumination, focus, and plate position. The model was trained on colony images
and will not be invariant to large changes in the camera domain.
