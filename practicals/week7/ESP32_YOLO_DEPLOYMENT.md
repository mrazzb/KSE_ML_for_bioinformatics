# YOLO colony detector on ESP32-S3

This document records the complete workflow used to convert the trained YOLO
colony detector, validate it, build the ESP-IDF firmware, flash the board, and
run inference from the OV2640 camera.

The tested hardware is an ESP32-S3 N16R8 board with 16 MB flash and 8 MB octal
PSRAM.

## 1. Final working configuration

The board uses:

- YOLO checkpoint: `best.pt`
- input size: `224 x 224`
- model format: strict full-INT8 TFLite
- output layout: separate `boxes` and `scores_x255` tensors
- inference runtime: TFLite Micro with ESP-NN enabled
- camera input: RGB565, QVGA (`320 x 240`)
- camera preprocessing: centered square crop, then nearest-neighbour resize to `224 x 224`
- confidence threshold: `0.10`
- NMS IoU threshold: `0.45`
- live mode: capture a fresh camera frame after the button is pressed

The intended model artifact is:

```text
esp32_compression_artifacts/best_int8_split_224.tflite
esp32_compression_artifacts/best_int8_split_224_model.h
```

Do not substitute the older `best_int8_224.tflite` combined-output model unless
the firmware decoder is changed as well. The split model preserves confidence
resolution independently from box-coordinate resolution.

## 2. Repository layout

Relevant files are located under `practicals/week7`:

```text
week7/
├── best.pt
├── detection/colonies_annotation/ultralytics_ready/colonies.yaml
├── export_yolo11n_esp32.py
├── esp32_compression_artifacts/
│   ├── best_int8_split_224.tflite
│   └── best_int8_split_224_model.h
└── esp32_hardware_test/
    ├── main/main.cpp
    ├── main/test_image_rgb565.h
    ├── sdkconfig.defaults
    ├── partitions.csv
    └── CMakeLists.txt
```

The firmware includes the model header from:

```cpp
#include "../../esp32_compression_artifacts/best_int8_split_224_model.h"
```

If the model filename changes, update this include and rebuild.

## 3. Convert the YOLO checkpoint on Linux

The conversion should be performed on Linux because the Ultralytics LiteRT
export path is not supported natively on Windows in this setup.

Copy these items to the Linux machine:

- `best.pt`
- `export_yolo11n_esp32.py`
- `detection/colonies_annotation/ultralytics_ready/colonies.yaml`
- the image folders referenced by the YAML file

Create a dedicated Python environment:

```bash
python3.11 -m venv .venv-esp32-export
source .venv-esp32-export/bin/activate
python -m pip install --upgrade pip
python -m pip install \
  "numpy>=2.0" \
  "Pillow>=10" \
  "PyYAML>=6" \
  "tensorflow>=2.21" \
  "ultralytics>=8.4.182"
```

Run the recommended conversion:

```bash
python export_yolo11n_esp32.py \
  --model best.pt \
  --data detection/colonies_annotation/ultralytics_ready/colonies.yaml \
  --imgsz 224 \
  --mode both \
  --int8-output split \
  --representative-limit 128 \
  --output-dir esp32_compression_artifacts
```

This creates:

- an FP16 TFLite model for desktop comparison;
- a strict full-INT8 TFLite model;
- a C header containing the INT8 model bytes;
- JSON metadata and a conversion summary;
- a split SavedModel used internally during INT8 conversion.

The exporter performs an internal validation. The INT8 artifact must have:

- INT8 input;
- INT8 outputs;
- no unsupported hybrid operators;
- separate box and score outputs;
- a sufficiently fine effective score quantization scale.

Do not flash an artifact if the conversion summary reports a failure.

## 4. Validate the model before flashing

Check the generated files:

```bash
ls -lh esp32_compression_artifacts/
cat esp32_compression_artifacts/best_int8_split_224_metadata.json
```

The expected split output shapes are approximately:

```text
boxes:      [1, 4, 1029]
scores_x255:[1, 1, 1029]
```

The score tensor is multiplied by `255` before conversion. The firmware
decodes it as:

```text
score = dequantized_score_tensor / 255
```

The local board-pipeline reproduction script is:

```text
esp32_hardware_test/diagnose_esp32_pipeline.py
```

Run it from the `esp32_hardware_test` directory on a machine with TensorFlow,
NumPy, Pillow, and Matplotlib:

```bash
python diagnose_esp32_pipeline.py
```

It reads the embedded RGB565 test frame, applies the board preprocessing,
executes the TFLite model, applies the board decoder and NMS, prints the top
scores, and saves:

```text
diagnostics/esp32_pipeline_overlay.png
```

For the corrected artifact and the embedded `frame_107.png` test image, the
board produced 22 detections in the successful validation run.

## 5. Important INT8 input-preprocessing fix

The input tensor is INT8 with a zero point of `-128`. A channel value can
therefore produce a rounded quantized value above `127` for a bright pixel.

This is incorrect:

```cpp
static_cast<int8_t>(rounded_value)
```

because values above `127` can wrap around into negative values. That corrupted
bright pixels and caused the board to produce only three detections even though
desktop inference produced many more.

The firmware must clip before converting to `int8_t`:

```cpp
const int rounded = static_cast<int>(
    std::round(channel / scale + zero_point));
return static_cast<int8_t>(std::clamp(rounded, -128, 127));
```

This code is already present in `esp32_hardware_test/main/main.cpp`. Do not
remove the clipping.

With the corrected preprocessing, the embedded-test input checksum is:

```text
bytes=150528
sum=-8174069
min=-112
max=127
fnv1a=0xE89BA2AE
first=[-103,-99,-103,-103,-103,-103]
```

The firmware contains temporary input and score diagnostics. They are useful
when validating a new conversion. They can be removed later for a quieter
production build.

## 6. Board wiring

### OV2640 camera

```text
XCLK  = GPIO15
SIOD  = GPIO4
SIOC  = GPIO5
PCLK  = GPIO13
VSYNC = GPIO6
HREF  = GPIO7
D0    = GPIO11
D1    = GPIO9
D2    = GPIO8
D3    = GPIO10
D4    = GPIO12
D5    = GPIO18
D6    = GPIO17
D7    = GPIO16
PWDN  = not connected
RESET = not connected
```

### Button

The button is wired between GPIO21 and GND. The firmware enables the internal
pull-up, so no external resistor is required:

```text
GPIO21 ── button ── GND
```

### OLED

The SSD1306 I2C OLED is wired as:

```text
OLED GND ── GND
OLED VCC ── 3V3
OLED SCL ── GPIO2
OLED SDA ── GPIO1
```

USB can remain the power source for the ESP32 board. The OLED should use 3.3 V,
not 5 V.

## 7. ESP-IDF project configuration

The project is:

```text
practicals/week7/esp32_hardware_test
```

The project uses:

- ESP-IDF 6.1.1;
- `esp32-camera`;
- `esp-tflite-micro`;
- ESP-NN;
- octal PSRAM;
- a custom 12 MB factory application partition.

The persistent configuration is in:

```text
esp32_hardware_test/sdkconfig.defaults
esp32_hardware_test/partitions.csv
esp32_hardware_test/main/idf_component.yml
```

The relevant performance settings are:

```ini
CONFIG_SPIRAM_MODE_OCT=y
CONFIG_SPIRAM_SPEED_80M=y
CONFIG_ESP_TFLITE_MICRO_USE_ESP_NN=y
CONFIG_NN_OPTIMIZED=y
CONFIG_NN_OPTIMIZATIONS=1
```

The temporary no-ESP-NN test was useful for diagnosis, but it made inference
take several minutes. Keep ESP-NN enabled for normal use.

## 8. Windows build environment

The tested installation used:

```text
ESP-IDF:             D:\esp\v6.1.1\esp-idf
IDF tools:           D:\Espressif
Python environment:  C:\Users\user\.espressif\python_env\idf6.1_py3.11_env
Serial port:         COM3
```

If the paths differ, replace them in the commands below.

Build the firmware from PowerShell by invoking `cmd` with the ESP-IDF
environment variables:

```powershell
cmd /d /c "set IDF_PATH=D:\esp\v6.1.1\esp-idf&& set IDF_TOOLS_PATH=D:\Espressif&& set IDF_PYTHON_ENV_PATH=C:\Users\user\.espressif\python_env\idf6.1_py3.11_env&& set ESP_IDF_VERSION=6.1&& set PATH=C:\Users\user\.espressif\python_env\idf6.1_py3.11_env\Scripts;D:\Espressif\tools\cmake\4.0.3\bin;D:\Espressif\tools\ninja\1.12.1;D:\Espressif\tools\xtensa-esp-elf\esp-15.2.0_20251204\xtensa-esp-elf\bin;D:\Espressif\tools\esp-clang\esp-21.1.3_20260408\esp-clang\bin;D:\Espressif\tools\ccache\4.12.1;%PATH%&& python D:\esp\v6.1.1\esp-idf\tools\idf.py build"
```

The command must be run with the working directory set to:

```text
practicals/week7/esp32_hardware_test
```

The build should finish with a message similar to:

```text
Project build complete.
```

## 9. Choose embedded test mode or live-camera mode

In `esp32_hardware_test/main/main.cpp`:

```cpp
constexpr bool kUseEmbeddedTestImage = false;
```

Use:

- `false` for normal operation with the OV2640 camera;
- `true` for repeatable testing with the embedded `frame_107.png` image.

After changing this value, rebuild the project.

## 10. Put the board into flashing mode

Before flashing:

1. Hold the **BOOT** button.
2. Press and release **RESET/EN**.
3. Release **BOOT**.

The board should now accept the serial upload on `COM3`.

## 11. Flash the firmware

From the firmware project directory, run:

```powershell
cmd /d /c "set IDF_TOOLS_PATH=D:\Espressif&& set IDF_PYTHON_ENV_PATH=C:\Users\user\.espressif\python_env\idf6.1_py3.11_env&& set PATH=C:\Users\user\.espressif\python_env\idf6.1_py3.11_env\Scripts;D:\Espressif\tools\xtensa-esp-elf\esp-15.2.0_20251204\xtensa-esp-elf\bin;D:\Espressif\tools\cmake\4.0.3\bin;%PATH%&& python -m esptool --chip esp32s3 -p COM3 -b 460800 --before no-reset --after hard-reset write-flash --flash-mode dio --flash-freq 80m --flash-size 16MB 0x0 build\bootloader\bootloader.bin 0x8000 build\partition_table\partition-table.bin 0x10000 build\esp32_hardware_test.bin"
```

Successful flashing ends with:

```text
Hash of data verified.
Hard resetting via RTS pin...
```

If the command reports `No serial data received`, repeat the BOOT/RESET
sequence and try again.

## 12. Monitor the board

Start the serial monitor with:

```powershell
cmd /d /c "set IDF_PATH=D:\esp\v6.1.1\esp-idf&& set IDF_TOOLS_PATH=D:\Espressif&& set IDF_PYTHON_ENV_PATH=C:\Users\user\.espressif\python_env\idf6.1_py3.11_env&& set ESP_IDF_VERSION=6.1&& set PATH=C:\Users\user\.espressif\python_env\idf6.1_py3.11_env\Scripts;D:\Espressif\tools\cmake\4.0.3\bin;D:\Espressif\tools\ninja\1.12.1;D:\Espressif\tools\xtensa-esp-elf\esp-15.2.0_20251204\xtensa-esp-elf\bin;D:\Espressif\tools\esp-clang\esp-21.1.3_20260408\esp-clang\bin;D:\Espressif\tools\ccache\4.12.1;%PATH%&& python D:\esp\v6.1.1\esp-idf\tools\idf.py -p COM3 monitor"
```

The startup log should include:

```text
Button GPIO21 configured: PASS
I2C device found at 0x3C
Detected OV2640 camera
Camera initialized: OV2640, RGB565, QVGA
Model ready: input=150528 bytes ... outputs=2
RESULT button=PASS oled=PASS camera=PASS model=PASS
```

Press the button once. In live mode, the log should first show:

```text
Snapshot captured: 320x240
```

It then prints the score diagnostics, detection scores, and inference time. The
OLED keeps the final count visible until the button is pressed again.

Exit the monitor with `Ctrl+]`.

## 13. Reproducibility checklist

Before flashing a new model, verify:

- [ ] The checkpoint is the intended YOLO model.
- [ ] The model was exported at `224 x 224`.
- [ ] The INT8 export uses `--int8-output split`.
- [ ] The representative calibration images are available and representative.
- [ ] The conversion summary reports no failures.
- [ ] The model has INT8 input and INT8 outputs.
- [ ] The firmware includes `best_int8_split_224_model.h` from the same export.
- [ ] Input values are clipped to `[-128, 127]` before conversion to `int8_t`.
- [ ] `CONFIG_ESP_TFLITE_MICRO_USE_ESP_NN=y` is enabled for normal speed.
- [ ] `kUseEmbeddedTestImage` is set intentionally.
- [ ] The board passes button, OLED, camera, and model startup checks.
- [ ] The embedded-image diagnostic is successful before testing live camera images.

## 14. Troubleshooting summary

### `Failed to connect to ESP32-S3: No serial data received`

Put the board into bootloader mode using BOOT + RESET/EN, then rerun the flash
command.

### `AllocateTensors()` fails at `CONV_2D`

The model is probably hybrid rather than strict full-INT8. Re-run the exporter
with `--mode int8 --int8-output split` and verify that all input/output types
are INT8.

### The board reports zero or very few detections

Check the INT8 input clipping code first. Without clipping, bright pixels can
wrap from values above `127` to negative values. Then run the embedded test
image and compare the input checksum with the expected value in section 5.

### Inference takes several minutes

ESP-NN is disabled. Check `sdkconfig` and `sdkconfig.defaults` for:

```ini
CONFIG_ESP_TFLITE_MICRO_USE_ESP_NN=y
CONFIG_NN_OPTIMIZED=y
CONFIG_NN_OPTIMIZATIONS=1
```

### The camera initializes but detections are poor

Check camera framing, lighting, focus, and the difference between the training
images and the live camera domain. The board uses a centered square crop from
the QVGA frame; the training and calibration pipeline should use a compatible
geometry.
