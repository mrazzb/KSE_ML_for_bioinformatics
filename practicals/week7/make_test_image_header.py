"""Convert a test image into a 320x240 RGB565 C header for ESP32 testing."""

from pathlib import Path
import argparse

from PIL import Image, ImageOps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    width, height = 320, 240
    image = Image.open(args.source).convert("RGB")
    # Emulate a 4:3 camera frame containing a square source image. The
    # firmware center-crops the camera frame back to a square before resizing
    # it for the model, so this preserves the original test-image geometry.
    image = ImageOps.contain(image, (height, height), method=Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, height), (0, 0, 0))
    canvas.paste(image, ((width - image.width) // 2, 0))

    values = []
    for red, green, blue in canvas.getdata():
        values.append(((red >> 3) << 11) | ((green >> 2) << 5) | (blue >> 3))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("#pragma once\n#include <cstdint>\n\n")
        handle.write("constexpr int kEmbeddedTestImageWidth = 320;\n")
        handle.write("constexpr int kEmbeddedTestImageHeight = 240;\n")
        handle.write("static const uint16_t g_embedded_test_image_rgb565[320 * 240] = {\n")
        for start in range(0, len(values), 16):
            handle.write("    " + ", ".join(f"0x{value:04X}" for value in values[start:start + 16]) + ",\n")
        handle.write("};\n")

    print(f"Wrote {args.output} from {args.source}: {width}x{height} RGB565")


if __name__ == "__main__":
    main()
