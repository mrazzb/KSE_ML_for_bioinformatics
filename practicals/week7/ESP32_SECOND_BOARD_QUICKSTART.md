# Flash the colony counter onto another ESP32-S3

This is the shortest reproducible procedure for demonstrating the working
colony counter on another ESP32-S3 N16R8 board.

The tested setup is:

- ESP32-S3 board with 16 MB flash and 8 MB octal PSRAM;
- OV2640 camera;
- SSD1306 I2C OLED;
- push button between GPIO21 and GND;
- USB used as the power source and serial connection;
- strict full-INT8 YOLO model at 224 x 224 pixels.

The firmware captures a new camera frame when the button is pressed, counts
the detected colonies, and keeps the result on the OLED until the next button
press.

## 1. Copy the small deployment bundle

The model header is intentionally kept outside the GitHub copy because it is
large. On the computer used for the second board, create this layout:

```text
week7/
├── esp32_hardware_test/
│   ├── CMakeLists.txt
│   ├── dependencies.lock
│   ├── main/
│   ├── partitions.csv
│   └── sdkconfig.defaults
└── esp32_compression_artifacts/
    └── best_int8_split_224_model.h
```

Copy these items from the working computer:

1. the complete `esp32_hardware_test` folder;
2. `esp32_compression_artifacts/best_int8_split_224_model.h`;
3. `flash_hardware_test.ps1`, if using the supplied Windows helper script.

The model header must remain at the path shown above. The firmware includes it
from `main/main.cpp` using a relative path.

Do not copy an old `build`, `managed_components`, `sdkconfig`, or
`sdkconfig.old` directory. ESP-IDF will recreate the machine-specific files.

## 2. Install or activate ESP-IDF

If ESP-IDF is already installed on the computer, open an ESP-IDF PowerShell
terminal. The tested version was ESP-IDF 6.1.1.

For the supplied script, update these two paths at the top of
`flash_hardware_test.ps1` if they differ on the new computer:

```powershell
$idfPath = 'D:\esp\v6.1.1\esp-idf'
$pythonEnv = 'C:\Users\user\.espressif\python_env\idf6.1_py3.11_env\Scripts'
```

A normal ESP-IDF installation also works. The important check is:

```powershell
idf.py --version
python --version
```

The project dependencies are declared in `main/idf_component.yml`. During the
first build, ESP-IDF Component Manager may download `esp32-camera` and
`esp-tflite-micro`.

## 3. Connect the board and find its serial port

Use a data-capable USB cable. On Windows, list serial ports with:

```powershell
Get-CimInstance Win32_SerialPort |
    Format-Table DeviceID, Description
```

Record the port, for example `COM7`. Close any serial monitor before flashing,
because it can lock the port.

## 4. Flash the firmware

From the `week7` directory, run:

```powershell
.\flash_hardware_test.ps1 -Port COM7 -Flash
```

Replace `COM7` with the actual port. The script will:

1. activate ESP-IDF;
2. select the `esp32s3` target;
3. resolve project components;
4. build the firmware;
5. wait for download mode;
6. flash and reset the board.

If automatic download mode does not work:

1. hold the **BOOT** button;
2. briefly press and release **EN/RST**;
3. release **BOOT**;
4. press Enter in the PowerShell prompt.

For a completely fresh build, use:

```powershell
Push-Location .\esp32_hardware_test
idf.py fullclean
idf.py set-target esp32s3
idf.py build
idf.py -p COM7 flash
Pop-Location
```

## 5. Open the serial monitor

After flashing, start the monitor:

```powershell
Push-Location .\esp32_hardware_test
idf.py -p COM7 monitor
Pop-Location
```

The exact numbers can differ, but the startup log should contain messages
similar to:

```text
Button GPIO21 configured: PASS
Camera initialized: OV2640, RGB565, QVGA
Model ready: ...
RESULT button=PASS oled=PASS camera=PASS model=PASS
```

The OLED should display:

```text
BOARD READY
PRESS BUTTON
COLONY COUNTER
```

## 6. Demonstrate inference

1. Place a well-lit plate in front of the camera.
2. Keep the camera and plate reasonably stable.
3. Press and release the button once.
4. Wait while the OLED shows `RUNNING MODEL`.
5. Read the result from the OLED:

```text
INFERENCE DONE
COUNT: N
PRESS AGAIN
```

The serial monitor should also report:

```text
Snapshot captured: 320x240
Inference complete: N colonies, ... ms
```

The count remains visible. Press the button again to capture a new frame and
replace the result.

## 7. Wiring reference

### Camera

```text
XCLK  = GPIO15       SIOD  = GPIO4       SIOC  = GPIO5
PCLK  = GPIO13       VSYNC = GPIO6       HREF  = GPIO7
D0    = GPIO11       D1    = GPIO9       D2    = GPIO8
D3    = GPIO10       D4    = GPIO12      D5    = GPIO18
D6    = GPIO17       D7    = GPIO16
PWDN  = not connected                 RESET = not connected
```

### Button and OLED

```text
GPIO21 --- push button --- GND

OLED GND --- GND
OLED VCC --- 3V3
OLED SDA --- GPIO1
OLED SCL --- GPIO2
```

The firmware enables the button's internal pull-up, so no external resistor is
needed. Use 3.3 V for the OLED. USB can remain the only power source.

## 8. Troubleshooting

### `Failed to connect` or no serial port

- use a data USB cable;
- close the serial monitor;
- check the correct COM port;
- repeat the BOOT/EN download-mode sequence;
- try another USB port or cable.

### `Model ready` fails or `AllocateTensors failed`

- check that `best_int8_split_224_model.h` exists in
  `esp32_compression_artifacts`;
- make sure it is the split INT8 model, not the older combined-output model;
- run `idf.py fullclean` and rebuild.

### OLED is not detected

- check SDA/SCL are not swapped;
- check common GND and 3.3 V power;
- the firmware scans addresses `0x3C` and `0x3D`;
- inspect the serial log for the detected I2C address.

### Camera initialization fails

- disconnect and reseat the camera ribbon cable;
- verify the camera pin mapping above;
- check that the camera receives stable 3.3 V power;
- avoid pressing the button during startup.

### The result is unexpectedly low

The model was trained for colony images and is sensitive to illumination,
focus, plate position, and background. First test with a plate similar to the
training images. The firmware currently uses a confidence threshold of `0.10`
and an NMS IoU threshold of `0.45`.

Do not replace the INT8 input clipping in `main/main.cpp`; the clipping is
required to prevent bright pixels from wrapping around during quantization.

## 9. Optional Linux commands

On Linux, after sourcing ESP-IDF:

```bash
cd week7/esp32_hardware_test
idf.py set-target esp32s3
idf.py build
idf.py -p /dev/ttyACM0 flash monitor
```

Replace `/dev/ttyACM0` with the port reported by `dmesg` or
`ls /dev/ttyUSB* /dev/ttyACM*`.
