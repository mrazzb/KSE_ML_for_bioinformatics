# ESP32 board-camera capture

This folder contains a small capture-only firmware for the ESP32-S3 board used in Practical 7. It takes a QVGA JPEG snapshot when the external button is pressed and a Python script saves the snapshot on the computer.

The capture firmware uses the existing board wiring:

| Component | Connection |
|---|---|
| OV2640 camera | XCLK 15, SIOD 4, SIOC 5, PCLK 13, VSYNC 6, HREF 7, D0--D7 = 11, 9, 8, 10, 12, 18, 17, 16 |
| Push button | GPIO21 to GND; the firmware enables the internal pull-up |
| USB | Power and serial data |

## 1. Flash the capture firmware

Close any serial monitor first, because only one program can use the board's serial port at a time.

Linux/macOS:

```bash
cd /path/to/esp32_deployment/firmware/esp32_capture
idf.py set-target esp32s3
idf.py build
idf.py -p /dev/ttyACM0 flash
```

Use `/dev/cu.usbmodemXXXX` on macOS. On Windows, replace the port with a value such as `COM7`.

The capture firmware is separate from the colony-counting firmware. It does not run YOLO; it only sends JPEG snapshots to the host computer.

## 2. Download button-triggered images

Install the only host-side dependency:

```bash
python -m pip install pyserial
```

From the `esp32_deployment` directory, collect 20 images:

```bash
python scripts/capture_esp32_images.py \
  --port /dev/ttyACM0 \
  --count 20 \
  --output captured_dishes
```

Windows PowerShell:

```powershell
python scripts/capture_esp32_images.py `
  --port COM7 `
  --count 20 `
  --output captured_dishes
```

The script waits for the board's binary capture packet, ignores startup log messages, and saves files such as:

```text
captured_dishes/dish_20261208_143015_123_001.jpg
```

Press the GPIO21 button once for each image. Keep the camera distance, dish position, lighting, and focus varied enough to represent realistic use, but record which physical dish produced each image.

## 3. Label and use the images

Import the JPEG folder into CVAT or another annotation tool. For object detection, draw one bounding box per colony and export YOLO-format labels. Keep images from the same physical dish in the same split; do not put different views of one dish into both training and test sets.

After labeling, combine the new images with the original training data and retrain or fine-tune the model. Keep a separate evaluation set from the new dishes to measure whether board-like images improve performance.

The `captured_dishes/` folder is ignored by Git because these images can become large. Back them up separately if they are needed for the project.

## 4. Restore colony inference

After image collection, reflash the normal inference firmware. For the current repository, the known working project is `practicals/week7/esp32_hardware_test`; use the corresponding project from your deployment package if you have a newer version. The capture firmware will remain on the board until it is replaced.
