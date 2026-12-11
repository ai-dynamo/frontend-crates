# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 (`inkling2`, `inkling2_loop`): one case per decode form, sizes on
and off the 40-pixel grid, a non-square `size` override with and without an EXIF
orientation, two images, and two refusals. The crate plans token counts only, so the table records the
expanded ids and offsets (`replay: metadata`)."""

import json

from frameworks import hf

FILE = "inkling-2-mini.json"
TARGET = "hf"
ID_MAP = {}
FIELDS = ("offsets",)
REPLAY = "metadata"
CONTENT_IMAGE = 200005
REFUSED = {"rust_error": "InvalidInput"}
CRATE = {
    "truncated_96x80.png": REFUSED,
    "two placeholders, one image": REFUSED,
}

FORMATS = [
    "rgb_96x80.png",
    "rgb_333x251.jpg",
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
]
# Less than one patch; whole patches; sizes off the 40-pixel grid; thin and tall
# strips; the largest corpus image.
SIZES = [
    "one_1x1.png",
    "tiny_10x10.png",
    "rgb_40x40.png",
    "rgb_100x76.png",
    "large_800x600.jpg",
    "tall_10x1100.png",
    "wide_300x24.png",
    "thin_3080x1.png",
    "aspect_201_4020x20.png",
    "rgb_2048x1536.png",
]
# Rows and columns take different patch sides, so a swap changes the count.
OVERRIDE = {"size": {"height": 20, "width": 80}}


def cases(model_dir):
    processor = hf.processor(model_dir, "torchvision")
    text = processor.tokenizer.encode("Describe.", add_special_tokens=False)

    def case(name, images, placeholders=None, image_kwargs=None, spec=None):
        """The chat template's `<|content_image|><|unused_200054|>` per image, then the text."""
        block = [CONTENT_IMAGE, processor.image_token_id]
        return {
            "name": name,
            "images": images,
            "image_kwargs": image_kwargs or {},
            "spec": spec or {},
            "input_ids": block * (placeholders or len(images)) + text,
        }

    for name in FORMATS + SIZES:
        yield case(name, [name])
    yield case(
        "size override 20x80",
        ["rgb_333x251.jpg"],
        image_kwargs=OVERRIDE,
        spec={"patch_height": 20, "patch_width": 80},
    )
    # A turn by 90 degrees keeps the count of a square patch, but not of this one.
    yield case(
        "exif_orientation6_64x48.jpg, size override 20x80",
        ["exif_orientation6_64x48.jpg"],
        image_kwargs=OVERRIDE,
        spec={"patch_height": 20, "patch_width": 80},
    )
    yield case("two images", ["rgb_96x80.png", "rgb_333x251.jpg"])
    yield case("truncated_96x80.png", ["truncated_96x80.png"])
    yield case("two placeholders, one image", ["rgb_96x80.png"], placeholders=2)


def request(case):
    return {"backend": "torchvision", "image_kwargs": case["image_kwargs"]}


def spec_shared(model_dir):
    """What `Inkling2Processor` runs with, which the crate's spec resolver must
    give (`tests/inkling2_planning.rs`)."""
    processor = hf.processor(model_dir, "torchvision")
    size = processor.image_processor.size
    return {
        "family": "inkling2",
        "image_token_id": processor.image_token_id,
        "patch_height": size.height,
        "patch_width": size.width,
    }


def files(model_dir):
    """The files the crate's spec resolver reads: `config.json` cut to
    `model_type` and the two widths that `validate_architecture` compares,
    `processor_config.json`, and `tokenizer.json` cut to the
    added image token, which its vocabulary holds so that the tokenizers
    library loads it at its id."""
    config = json.loads((model_dir / "config.json").read_text())
    processor = json.loads((model_dir / "processor_config.json").read_text())
    tokenizer = json.loads((model_dir / "tokenizer.json").read_text())
    image = [token for token in tokenizer["added_tokens"] if token["content"] == processor["image_token"]]
    checkpoint = {
        "config.json": {
            "model_type": config["model_type"],
            "text_config": {"hidden_size": config["text_config"]["hidden_size"]},
            "vision_config": {"text_hidden_size": config["vision_config"]["text_hidden_size"]},
        },
        "processor_config.json": processor,
        "tokenizer.json": {
            "added_tokens": image,
            "model": {"type": "BPE", "vocab": {token["content"]: token["id"] for token in image}, "merges": []},
        },
    }
    return {"../inkling2/checkpoint.json": json.dumps(checkpoint, indent=2) + "\n"}
