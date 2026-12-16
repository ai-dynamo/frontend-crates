"""Pixel goldens for tests/nemotron_shortcut.rs.

Run on x86-64 with transformers >= 5.22, torch and opencv-python, from a
directory holding the checkpoint's remote code (image_processing_nemotron4.py):

    python generate.py <remote-code-dir> <out-dir>

Each case is a synthetic RGB image, byte i = ((i + seed) * 2654435761 >> 20) & 255,
run through the torchvision image processor. The encoded cases load as vLLM
loads them, with the EXIF orientation applied: rgba_20x30.png runs the
processor's own compositing onto white, and exif6_40x24.jpg is rotated. Outputs are SHA-256 digests of the
little-endian float32 pixel values.
"""

import hashlib
import io
import json
import sys

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, sys.argv[1])
from image_processing_nemotron4 import Nemotron4ImageProcessor  # noqa: E402


def synthetic(h, w, seed, channels=3):
    i = np.arange(h * w * channels, dtype=np.uint64)
    return (((i + seed) * 2654435761 >> 20) & 255).astype(np.uint8).reshape(h, w, channels)


def run(processor, image, longest_edge):
    out = processor(images=[image], size={"longest_edge": longest_edge}, return_tensors="pt")
    pixels = out["pixel_values"][0].contiguous().numpy().astype("<f4")
    return {
        "shape": list(pixels.shape),
        "sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
        "first": [float(v) for v in pixels.reshape(-1)[:4]],
    }


processor = Nemotron4ImageProcessor()
cases = []
# (height, width, longest_edge, seed): every cv2 INTER_AREA path.
for h, w, edge, seed in [
    (60, 100, 2048, 1),  # both sides grow: bilinear with area weights
    (112, 224, 112, 2),  # both sides shrink by 2: block means
    (97, 150, 112, 3),  # both sides shrink, not by whole factors: area weights
    (20, 300, 112, 4),  # one side grows, one shrinks
]:
    rgb = synthetic(h, w, seed)
    cases.append({"height": h, "width": w, "longest_edge": edge, "seed": seed,
                  **run(processor, Image.fromarray(rgb, "RGB"), edge)})

rgba = synthetic(20, 30, 5, channels=4)
png = io.BytesIO()
Image.fromarray(rgba, "RGBA").save(png, format="PNG")
jpeg = io.BytesIO()
exif = Image.Exif()
exif[0x0112] = 6  # Orientation: rotate 90 CW to display
Image.fromarray(synthetic(24, 40, 6), "RGB").save(jpeg, format="JPEG", quality=90, exif=exif)
for name, data in [("rgba_20x30.png", png), ("exif6_40x24.jpg", jpeg)]:
    with open(f"{sys.argv[2]}/{name}", "wb") as f:
        f.write(data.getvalue())
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(data.getvalue())))
    cases.append({"file": name, "longest_edge": 2048, **run(processor, image, 2048)})
with open(f"{sys.argv[2]}/cases.json", "w") as f:
    json.dump({"cases": cases}, f, indent=1)
