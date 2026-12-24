# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3 (`minimax_m3_vl`): one case per decode form, sizes around the
`min_pixels` and `max_pixels` bounds of `smart_resize`, `max_pixels` overrides,
two images, and four refusals. The crate plans token counts only, so the table
records the expanded ids and offsets (`replay: metadata`).

The baseline is the checkpoint's remote code. SGLang loads transformers' own
`MiniMaxM3VLProcessor`, which transformers 5.11 does not have. The `sglang` column
needs a visible CUDA device (README.md, "Regenerate")."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import transformers

from frameworks import hf, reason
from frameworks import sglang as sglang_framework

FILE = "minimax-m3.json"
TARGET = "hf"
ID_MAP = {}
FIELDS = ("offsets",)
REPLAY = "metadata"
REFUSED = {"rust_error": "InvalidInput"}
CRATE = {
    "truncated_96x80.png": REFUSED,
    "aspect_201_4020x20.png": REFUSED,
    "two placeholders, one image": REFUSED,
    "max_pixels 3136, wide_300x24.png": REFUSED,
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
# Below min_pixels (the ceil branch), at it, between the bounds on and off the
# 28-pixel grid, above max_pixels (the floor branch), thin strips, and an
# aspect ratio above 200.
SIZES = [
    "one_1x1.png",
    "tiny_10x10.png",
    "rgb_40x40.png",
    "rgb_56x56.png",
    "rgb_100x76.png",
    "rgb_300x200.png",
    "on_tile_512x512.png",
    "large_800x600.jpg",
    "rgb_2048x1536.png",
    "tall_10x1100.png",
    "wide_300x24.png",
    "aspect_201_4020x20.png",
]
# rgb_300x200.png rounds to 196x308 = 60368 pixels: the bound keeps it, one less
# floors it. 200704 = 448 * 448, and 1003520 is transformers' native default.
OVERRIDES = [
    ("rgb_300x200.png", 60368),
    ("rgb_300x200.png", 60367),
    ("large_800x600.jpg", 200704),
    ("rgb_2048x1536.png", 1003520),
    ("wide_300x24.png", 3136),
]


def processor(model_dir):
    return transformers.AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)


def cases(model_dir):
    tokenizer = processor(model_dir).tokenizer
    image = tokenizer.convert_tokens_to_ids("]<]image[>[")
    text = tokenizer.encode("Describe.", add_special_tokens=False)

    def case(name, images, placeholders=None, max_pixels=None):
        """The chat template's `]<]image[>[` per image, then the text."""
        override = {} if max_pixels is None else {"max_pixels": max_pixels}
        return {
            "name": name,
            "images": images,
            "image_kwargs": override,
            "spec": override,
            "input_ids": [image] * (placeholders or len(images)) + text,
        }

    for name in FORMATS + SIZES:
        yield case(name, [name])
    for name, max_pixels in OVERRIDES:
        yield case(f"max_pixels {max_pixels}, {name}", [name], max_pixels=max_pixels)
    yield case("two images", ["rgb_96x80.png", "large_800x600.jpg"])
    yield case("truncated_96x80.png", ["truncated_96x80.png"])
    yield case("two placeholders, one image", ["rgb_96x80.png"], placeholders=2)


def request(case):
    return {"backend": "torchvision", "image_kwargs": case["image_kwargs"]}


def spec_shared(model_dir):
    """What `MiniMaxVLProcessor` runs with, which the crate's spec resolver must
    give (`tests/model_dir_resolution.rs`)."""
    loaded = processor(model_dir)
    image = loaded.image_processor
    return {
        "family": "minimax_m3",
        "image_token_id": loaded.image_token_id,
        "image_start_token_id": loaded.vision_start_token_id,
        "image_end_token_id": loaded.vision_end_token_id,
        "patch_size": image.patch_size,
        "merge_size": image.merge_size,
        "max_pixels": image.max_pixels,
    }


def run_hf(request, args):
    """`frameworks/hf.py` with the remote code, which `AutoProcessor` loads only
    with `trust_remote_code`."""
    loaded, cases = processor(request["model_dir"]), {}
    for case in request["cases"]:
        prompt = loaded.tokenizer.decode(case["input_ids"])
        assert loaded.tokenizer.encode(prompt, add_special_tokens=False) == case["input_ids"]
        data = [(Path(request["images_dir"]) / name).read_bytes() for name in case["images"]]
        try:
            out = hf.process(loaded, case, prompt, data)
        except Exception as error:  # noqa: BLE001 -- the refusal is the recorded result
            cases[case["name"]] = {"rejects": reason(error)}
            continue
        cases[case["name"]] = {"output": hf.record(loaded, None, out)}
    return {
        "version": transformers.__version__,
        "source": "AutoProcessor(trust_remote_code=True)(text, images=load_image(bytes))",
        "processor": type(loaded).__name__,
        "backend": loaded.image_processor.backend,
        "omits": [],
        "cases": cases,
    }


class SglangPath(sglang_framework.SglangPath):
    """SGLang's MiniMax-M3 processor takes `audio_data` as a required argument. It
    casts the features to the dtype of a full server config; the table records
    offsets only, so the features stay float32."""

    def __init__(self, model_dir, backend, overrides):
        super().__init__(model_dir, backend, overrides)
        self.processor.feature_dtype = torch.float32

    def process(self, input_ids, images):
        return asyncio.run(
            self.processor.process_mm_data_async(
                image_data=images,
                audio_data=None,
                input_text=input_ids,
                request_obj=SimpleNamespace(
                    video_data=None, audio_data=None, rid="parity", mm_content_hashes=None
                ),
            )
        )


def run_sglang(request, args):
    return sglang_framework.run(request, args, SglangPath)


# The remote-code processor, which the hf module of frameworks/ cannot run.
ADAPTERS = {"hf": run_hf, "sglang": run_sglang}


def files(model_dir):
    """The files the crate's spec resolver reads: `config.json` cut to the keys it
    checks, `preprocessor_config.json`, and `tokenizer.json` cut to the three image
    tokens, which its vocabulary holds at the ids that the checkpoint's tokenizer loads."""
    config = json.loads((model_dir / "config.json").read_text())
    tokenizer = json.loads((model_dir / "tokenizer.json").read_text())
    names = ("]<]image[>[", "]<]start of image[>[", "]<]end of image[>[")
    ids = processor(model_dir).tokenizer.convert_tokens_to_ids(list(names))
    image = [token for token in tokenizer["added_tokens"] if token["content"] in names]
    checkpoint = {
        "config.json": {
            key: config[key]
            for key in ("model_type", "auto_map", "image_token_index", "img_token_compression_config")
        }
        | {
            "vision_config": {
                key: config["vision_config"][key]
                for key in ("patch_size", "img_token_compression_config")
            }
        },
        "preprocessor_config.json": json.loads((model_dir / "preprocessor_config.json").read_text()),
        "tokenizer.json": {
            "added_tokens": image,
            "model": {"type": "BPE", "vocab": dict(zip(names, ids)), "merges": []},
        },
    }
    return {"../minimax_m3/checkpoint.json": json.dumps(checkpoint, indent=2) + "\n"}
