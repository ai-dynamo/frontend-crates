# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Phi-3.5-Vision (`phi3_v`): one case per decode form at the shipped 4 crops,
sizes that transpose, upscale, downscale or resize to a thin strip, a two-image
prompt, Phi-3-Vision's 16 crops, and the inputs both sides refuse. The baseline
is the checkpoint's remote-code `Phi3VProcessor`, which `frameworks/hf.py`
cannot load, so `ADAPTERS` runs it."""

import io
from pathlib import Path

import transformers
from PIL import Image
from transformers.image_utils import load_image

from frameworks import reason, sha256, spans

FILE = "phi-3.5-vision.json"
TARGET = "hf"
ID_MAP = {}
# Each image is one run of its tag `-k` and its `[num_crops + 1, 3, 336, 336]` crops.
FIELDS = (
    "offsets",
    "image_sizes",
    "feature_shapes",
    "feature_sha256",
    "mrope_sha256",
    "mrope_delta",
)

FORMATS = [
    "rgb_96x80.png",
    "rgb_333x251.jpg",
    "rgb_444_120x90.jpg",
    "progressive_200x150.jpg",
    "cmyk_80x64.jpg",
    "exif_orientation6_64x48.jpg",
    "gray_64x64.png",
    "rgba_80x60.png",
    "palette_transparency_70x50.png",
    "gray16_40x30.png",
    "animated_48x40.gif",
    "lossy_90x70.webp",
    "lossless_alpha_60x40.webp",
    "transparent_56x56.gif",
    "rgba_raw_exif6_56x48.png",
    "rgb_50x40.bmp",
    "rgba_bitfields_56x56.bmp",
    "tiny_10x10.png",
    "large_800x600.jpg",
    "aspect_201_4020x20.png",
    "gray_alpha_noise_84x60.png",
]
# One pixel, tall images (transposed), a downscale, and thin strips.
SIZES = [
    "one_1x1.png",
    "rgb_3x5.png",
    "rgb_2048x1536.png",
    "tall_10x1100.png",
    "thin_640x3.png",
    "tall_2x1000.png",
]
MULTI = ("two images", ["rgb_96x80.png", "tall_10x1100.png"])
# Phi-3-Vision ships the same image processor with 16 crops.
CROPS_16 = ["rgb_333x251.jpg", "large_800x600.jpg", "rgb_2048x1536.png"]
# A truncated file, bytes that are no image, and a strip that resizes to 0 rows.
REJECTED = ["truncated_96x80.png", "garbage.bin", "thin_3080x1.png"]
CRATE = {
    "gray16_40x30.png": {
        "known_gap": "Dynamo rejects 16-bit samples, which PIL's convert('RGB') clips"
    },
    **{name: {"rust_error": "InvalidInput"} for name in REJECTED},
}
SOURCE = "the checkpoint's remote-code Phi3VProcessor(text, images=load_image(bytes))"


def prompt(images):
    """The chat template's prompt with one `<|image_k|>` line per image."""
    tags = "".join(f"<|image_{k}|>\n" for k in range(1, images + 1))
    return f"<|user|>\n{tags}Describe.<|end|>\n<|assistant|>\n"


def processor(model_dir, num_crops):
    processor = transformers.AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    processor.image_processor.num_crops = num_crops
    return processor


def collapse(ids):
    """The prompt before expansion: each image's run of `-k` as one `-k`."""
    out = []
    for id_ in ids:
        if not (id_ < 0 and out and out[-1] == id_):
            out.append(id_)
    return out


def cases(model_dir):
    shipped = transformers.AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    image_processor = shipped.image_processor
    blank = Image.new("RGB", (336, 336))

    def case(name, images, num_crops=image_processor.num_crops):
        ids = shipped(prompt(len(images)), [blank] * len(images))["input_ids"][0].tolist()
        return {
            "name": name,
            "images": images,
            "num_crops": num_crops,
            "spec": {
                "family": "phi3_v",
                "image_token_id": shipped.tokenizer.convert_tokens_to_ids("<|image|>"),
                "num_crops": num_crops,
                "image_mean": list(image_processor.image_mean),
                "image_std": list(image_processor.image_std),
            },
            "input_ids": collapse(ids),
        }

    for name in FORMATS:
        yield case(name, [name])
    for name in SIZES:
        yield case(name, [name])
    yield case(*MULTI)
    for name in CROPS_16:
        yield case(f"{name} 16 crops", [name], num_crops=16)
    for name in REJECTED:
        yield case(name, [name])


def request(case):
    """The case as a framework runs it: the crop budget and the prompt text."""
    return {
        "backend": "pil",
        "image_kwargs": {"num_crops": case["num_crops"]},
        "text": prompt(len(case["images"])),
    }


def run_hf(request, args):
    processors, cases = {}, {}
    for case in request["cases"]:
        num_crops = case["image_kwargs"]["num_crops"]
        if num_crops not in processors:
            processors[num_crops] = processor(request["model_dir"], num_crops)
        data = [(Path(request["images_dir"]) / name).read_bytes() for name in case["images"]]
        try:
            images = [load_image(Image.open(io.BytesIO(image))) for image in data]
            out = processors[num_crops](case["text"], images, return_tensors="pt")
        except Exception as error:  # noqa: BLE001 -- the refusal is the recorded result
            cases[case["name"]] = {"rejects": reason(error)}
            continue
        ids = out["input_ids"][0].tolist()
        assert collapse(ids) == case["input_ids"], case["name"]
        pixel_values = out["pixel_values"].float().numpy()
        features = [pixel_values[i] for i in range(len(images))]
        cases[case["name"]] = {
            "output": {
                "input_ids": ids,
                "offsets": [spans(ids, -k)[0] for k in range(1, len(images) + 1)],
                "image_sizes": out["image_sizes"].tolist(),
                "feature_shapes": [list(feature.shape) for feature in features],
                "feature_sha256": [sha256(feature, "<f4") for feature in features],
                "mrope_sha256": None,
                "mrope_delta": None,
            }
        }
    return {
        "version": transformers.__version__,
        "source": SOURCE,
        "processor": "Phi3VProcessor",
        "backend": "Phi3VImageProcessor",
        "decode": "transformers.image_utils.load_image",
        "omits": [],
        "cases": cases,
    }


ADAPTERS = {"hf": run_hf}
