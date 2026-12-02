# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inkling-Small (`inkling_mm_model`): one case per decode form, the sizes
around the 2048-pixel cap, two images, and two refusals."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import transformers

from frameworks import hf, reason, sha256, spans
from frameworks import sglang as sglang_framework

FILE = "inkling-small.json"
TARGET = "sglang"
TARGET_REASON = (
    "SGLang's InklingImageProcessor scales the long edge by 2, up to 2048 pixels, with "
    "PIL Lanczos and sends bfloat16 patches; HF's default keeps the decoded size and "
    "sends float32. SGLang also keeps the stored EXIF orientation, which HF's load_image "
    "applies."
)
# SGLang's renderer writes its IMAGE_TOKEN_ID, -101, where HF's processor
# reads <|unused_200054|>.
PLACEHOLDER = -101
ID_MAP = {PLACEHOLDER: 200054}
CONTENT_IMAGE = 200005
FIELDS = ("offsets", "feature_shapes", "feature_dtypes", "feature_sha256")
FIELDS += ("mrope_sha256", "mrope_delta")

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
]
# Doubled whole; doubled to 2048 by the cap (a tall 10x1100 gives 19x2048);
# at the cap; above it, kept (4020x20 and 3080x1).
SIZES = [
    "one_1x1.png",
    "tiny_10x10.png",
    "large_800x600.jpg",
    "tall_10x1100.png",
    "rgb_2048x1536.png",
    "aspect_201_4020x20.png",
    "thin_3080x1.png",
]
REFUSED = {"rust_error": "InvalidInput"}
CRATE = {
    "gray16_40x30.png": {
        "known_gap": "Dynamo rejects 16-bit samples, which PIL's convert('RGB') clips"
    },
    "truncated_96x80.png": REFUSED,
    "two placeholders, one image": REFUSED,
}


def cases(model_dir):
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir)
    text = tokenizer.encode("Describe.", add_special_tokens=False)

    def case(name, images, placeholders=None):
        """One `<|content_image|>` and placeholder per image before the text."""
        block = [CONTENT_IMAGE, PLACEHOLDER]
        return {
            "name": name,
            "images": images,
            "spec": {},
            "input_ids": block * (placeholders or len(images)) + text,
        }

    for name in FORMATS + SIZES:
        yield case(name, [name])
    yield case("two images", ["rgb_96x80.png", "rgb_333x251.jpg"])
    yield case("truncated_96x80.png", ["truncated_96x80.png"])
    yield case("two placeholders, one image", ["rgb_96x80.png"], placeholders=2)


def request(case):
    return {"backend": "torchvision", "image_kwargs": {}}


def spec_shared(model_dir):
    """What SGLang's Python processor runs with, which the crate's spec
    resolver must give (`tests/inkling_planning.rs`)."""
    from sglang.srt.multimodal.inkling.image_processing import IMAGE_MEAN, IMAGE_STD

    path = SglangPath(model_dir, "torchvision", None)
    image_processor = path.processor.inkling_processor.image_processor
    spec = {
        "family": "inkling",
        "image_token_id": path.processor.IMAGE_TOKEN_ID,
        "patch_size": image_processor.patch_size,
        "rescale_image_frac": image_processor.rescale_image_frac,
        "rescale_image_max_upscaled_long_edge": (
            image_processor.rescale_image_max_upscaled_long_edge
        ),
        "image_mean": [float(x) for x in IMAGE_MEAN],
        "image_std": [float(x) for x in IMAGE_STD],
    }
    path.close()
    return spec


def files(model_dir):
    """`config.json`, cut to the fields the crate's spec resolver reads; the
    resolver reads no other file. The empty `processor_config.json` is synthetic:
    it stands in for the second argument of `spec_from_hf_configs`."""
    config = json.loads((model_dir / "config.json").read_text())
    keys = ("model_type", "vision_config", "image_token_id")
    cut = {key: config[key] for key in keys if key in config}
    checkpoint = {"config.json": cut, "processor_config.json": {}}
    return {"../inkling/checkpoint.json": json.dumps(checkpoint, indent=2) + "\n"}


def run_hf(request, args):
    """`frameworks/hf.py` without the grid: transformers' `InklingProcessor` gives
    every image's patches in one `pixel_values`, one placeholder per patch."""
    processor = hf.processor(request["model_dir"], "torchvision")
    tokenizer, cases = processor.tokenizer, {}
    for case in request["cases"]:
        prompt = tokenizer.decode(case["input_ids"])
        assert tokenizer.encode(prompt, add_special_tokens=False) == case["input_ids"], case["name"]
        data = [(Path(request["images_dir"]) / name).read_bytes() for name in case["images"]]
        try:
            out = hf.process(processor, case, prompt, data)
        except Exception as error:  # noqa: BLE001 -- the refusal is the recorded result
            cases[case["name"]] = {"rejects": reason(error)}
            continue
        ids = out["input_ids"][0].tolist()
        offsets = spans(ids, processor.image_token_id)
        features = out["pixel_values"].split([end - start + 1 for start, end in offsets])
        cases[case["name"]] = {
            "output": {
                "input_ids": ids,
                "offsets": offsets,
                "feature_shapes": [list(feature.shape) for feature in features],
                "feature_dtypes": [str(f.dtype).removeprefix("torch.") for f in features],
                "feature_sha256": [sha256(feature.numpy(), "<f4") for feature in features],
                "mrope_sha256": None,
                "mrope_delta": None,
            }
        }
    return {
        "version": transformers.__version__,
        "source": "AutoProcessor(text, images=load_image(bytes))",
        "processor": type(processor).__name__,
        "backend": processor.image_processor.backend,
        "omits": [],
        "cases": cases,
    }


class SglangPath(sglang_framework.SglangPath):
    """`InklingMultimodalProcessor` with its default sglang-mm image kernel: it
    reads the prompt ids from the request and sends bfloat16 patches."""

    def process(self, input_ids, images):
        image = ID_MAP[PLACEHOLDER]
        ids = [self.processor.IMAGE_TOKEN_ID if id_ == image else id_ for id_ in input_ids]
        return asyncio.run(
            self.processor.process_mm_data_async(
                image_data=images,
                input_text="",
                request_obj=SimpleNamespace(input_ids=ids, rid="parity"),
            )
        )

    def record(self, output):
        features = [item.feature.contiguous() for item in output.mm_items]
        return {
            "input_ids": [int(id_) for id_ in output.input_ids],
            "offsets": [list(item.offsets[0]) for item in output.mm_items],
            "feature_shapes": [list(feature.shape) for feature in features],
            "feature_dtypes": [str(f.dtype).removeprefix("torch.") for f in features],
            "feature_sha256": [
                sha256(f.view(torch.int16).numpy().view(np.uint16), "<u2") for f in features
            ],
            "mrope_sha256": None,
            "mrope_delta": None,
        }


def run_sglang(request, args):
    return sglang_framework.run(request, args, SglangPath)


ADAPTERS = {"hf": run_hf, "sglang": run_sglang}
