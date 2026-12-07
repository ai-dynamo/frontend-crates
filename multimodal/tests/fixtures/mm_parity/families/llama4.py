# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Llama 4 (`llama4`): one case per decode form at the shipped 16 tiles,
sizes from one pixel to thin strips, a two-image prompt, the request knobs
`max_patches` and `resize_to_max_canvas`, and the inputs both sides refuse.
The processor's features are bfloat16 and it returns no per-image grid, so
`ADAPTERS` splits the batch by each image's `<|patch|>` runs."""

import io
from pathlib import Path

import torch
import transformers
from PIL import Image
from transformers.image_utils import load_image

from frameworks import pillow_jpeg_decoder, reason, sha256

FILE = "llama-4-scout.json"
TARGET = "hf"
ID_MAP = {}
# Each tile and the global tile are one run of `<|patch|>`.
FIELDS = (
    "item_offsets",
    "feature_shapes",
    "feature_dtypes",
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
# Upscales into one tile, a size on the tile grid, downscales into many tiles,
# and strips that keep one side at a few pixels.
SIZES = [
    "one_1x1.png",
    "rgb_3x5.png",
    "rgb_300x200.png",
    "on_tile_512x512.png",
    "rgb_2048x1536.png",
    "wide_300x24.png",
    "tall_10x1100.png",
    "thin_640x3.png",
    "tall_2x1000.png",
    "thin_3080x1.png",
]
MULTI = ("two images", ["rgb_96x80.png", "tall_10x1100.png"])
KNOBS = [
    ("rgb_2048x1536.png max_patches 4", "rgb_2048x1536.png", {"max_patches": 4}),
    ("large_800x600.jpg max_patches 4", "large_800x600.jpg", {"max_patches": 4}),
    ("rgb_333x251.jpg max canvas", "rgb_333x251.jpg", {"resize_to_max_canvas": True}),
    ("rgb_96x80.png max canvas", "rgb_96x80.png", {"resize_to_max_canvas": True}),
]
REJECTED = ["truncated_96x80.png", "garbage.bin"]
CRATE = {
    **{name: {"rust_error": "InvalidInput"} for name in REJECTED},
}
SOURCE = "Llama4Processor(text, images=load_image(bytes)), the prompt without added special tokens"


def prompt(images):
    """The chat template's prompt with one `<|image|>` per image."""
    return (
        "<|begin_of_text|><|header_start|>user<|header_end|>\n\n"
        + "<|image|>" * images
        + "Describe.<|eot|><|header_start|>assistant<|header_end|>\n\n"
    )


def cases(model_dir):
    processor = transformers.AutoProcessor.from_pretrained(model_dir)
    tokenizer, image_processor = processor.tokenizer, processor.image_processor
    ids = {
        key: tokenizer.convert_tokens_to_ids(token)
        for key, token in [
            ("image_start_id", "<|image_start|>"),
            ("image_end_id", "<|image_end|>"),
            ("image_id", "<|image|>"),
            ("patch_id", "<|patch|>"),
            ("tile_x_separator_id", "<|tile_x_separator|>"),
            ("tile_y_separator_id", "<|tile_y_separator|>"),
        ]
    }
    tile = image_processor.size["height"]

    def case(name, images, kwargs=None):
        kwargs = kwargs or {}
        return {
            "name": name,
            "images": images,
            "image_kwargs": kwargs,
            "spec": {
                "family": "llama4",
                **ids,
                "tile_size": tile,
                "max_patches": kwargs.get("max_patches", image_processor.max_patches),
                "resize_to_max_canvas": kwargs.get(
                    "resize_to_max_canvas", image_processor.resize_to_max_canvas
                ),
                "tokens_per_tile": (tile // processor.patch_size) ** 2
                // processor.downsample_ratio,
                "image_mean": list(image_processor.image_mean),
                "image_std": list(image_processor.image_std),
            },
            "input_ids": tokenizer.encode(prompt(len(images)), add_special_tokens=False),
        }

    for name in FORMATS:
        yield case(name, [name])
    for name in SIZES:
        yield case(name, [name])
    yield case(*MULTI)
    for name, image, kwargs in KNOBS:
        yield case(name, [image], kwargs)
    for name in REJECTED:
        yield case(name, [name])


def request(case):
    """The case as a framework runs it: the request knobs and the prompt text."""
    return {
        "backend": "torchvision",
        "image_kwargs": case["image_kwargs"],
        "text": prompt(len(case["images"])),
    }


def run_hf(request, args):
    processor = transformers.AutoProcessor.from_pretrained(request["model_dir"])
    start, patch = (
        processor.tokenizer.convert_tokens_to_ids(t) for t in ("<|image_start|>", "<|patch|>")
    )
    cases = {}
    for case in request["cases"]:
        data = [(Path(request["images_dir"]) / name).read_bytes() for name in case["images"]]
        try:
            images = [load_image(Image.open(io.BytesIO(image))) for image in data]
            out = processor(
                text=[case["text"]],
                images=images,
                images_kwargs=case["image_kwargs"],
                text_kwargs={"add_special_tokens": False},
                return_tensors="pt",
            )
        except Exception as error:  # noqa: BLE001 -- the refusal is the recorded result
            cases[case["name"]] = {"rejects": reason(error)}
            continue
        ids = out["input_ids"][0].tolist()
        items = []
        for i, id_ in enumerate(ids):
            if id_ == start:
                items.append([])
            elif id_ == patch:
                if items[-1] and items[-1][-1][1] == i - 1:
                    items[-1][-1][1] = i
                else:
                    items[-1].append([i, i])
        bits = out["pixel_values"].view(torch.int16).numpy().view("<u2")
        features, first = [], 0
        for spans in items:
            features.append(bits[first : first + len(spans)])
            first += len(spans)
        assert first == len(bits), case["name"]
        cases[case["name"]] = {
            "output": {
                "input_ids": ids,
                "item_offsets": items,
                "feature_shapes": [list(feature.shape) for feature in features],
                "feature_dtypes": ["bfloat16"] * len(features),
                "feature_sha256": [sha256(feature, "<u2") for feature in features],
                "mrope_sha256": None,
                "mrope_delta": None,
            }
        }
    return {
        "version": transformers.__version__,
        "source": SOURCE,
        "processor": type(processor).__name__,
        "backend": type(processor.image_processor).__name__,
        "decode": "transformers.image_utils.load_image",
        "omits": [],
        "jpeg_decoder": pillow_jpeg_decoder(),
        "cases": cases,
    }


ADAPTERS = {"hf": run_hf}
