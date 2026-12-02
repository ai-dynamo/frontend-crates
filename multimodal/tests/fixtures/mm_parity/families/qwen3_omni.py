# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen3-Omni (`qwen3_omni_moe`), images only: one case per decode form at the
shipped pixel bounds, a downscale and an upscale by the case's bounds, and two
images. Its spec is `qwen_vl`'s, with the token ids of `thinker_config`. The
baseline's M-RoPE is the thinker's `get_rope_index` on a model without
weights, so `hf` runs through `run_hf`. Run generate.py with `--frameworks hf`."""

from pathlib import Path

import torch
import transformers
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeThinkerForConditionalGeneration,
)

from frameworks import hf, reason, sha256

FILE = "qwen3-omni.json"
TARGET = "hf"
ID_MAP = {}
CRATE = {
    "exif_orientation6_64x48.jpg": {
        "known_gap": "Dynamo's Qwen-VL decode is decode_rgb, which keeps the stored orientation, "
        "as SGLang does; transformers' load_image and vLLM apply the EXIF orientation"
    },
    "bmp16_565_50x40.bmp": {
        "known_gap": "Dynamo's decode rounds the 5-bit and 6-bit fields; Pillow truncates them"
    },
    "animated_lossless_blend_48x40.webp": {
        "known_gap": "Dynamo's decode blends a first frame that asks for it; libwebp does not"
    },
}

FORMATS = [
    "rgb_96x80.png",
    "rgb_333x251.jpg",
    "large_800x600.jpg",
    "rgba_80x60.png",
    "palette_transparency_70x50.png",
    "exif_orientation6_64x48.jpg",
    "tall_10x1100.png",
    "wide_300x24.png",
    "gray_64x64.png",
    "lossy_90x70.webp",
    "bmp16_565_50x40.bmp",
    "animated_lossless_blend_48x40.webp",
]
BOUNDS = [
    ("tight bounds", "large_800x600.jpg", {"max_pixels": 50176}),
    ("upscale", "rgb_40x40.png", {"min_pixels": 12544}),
]


def cases(model_dir):
    """The chat template's `<|vision_start|><|image_pad|><|vision_end|>` per
    image, then the text."""
    config = transformers.AutoConfig.from_pretrained(model_dir).thinker_config
    processor = hf.processor(model_dir, "torchvision")
    shipped = spec(processor.image_processor, config)
    block = [config.vision_start_token_id, config.image_token_id, config.vision_end_token_id]
    text = processor.tokenizer.encode("Describe.", add_special_tokens=False)

    def case(name, images, bounds=None):
        return {
            "name": name,
            "images": images,
            "pixel_overrides": bounds,
            "spec": {**shipped, **(bounds or {})},
            "input_ids": block * len(images) + text,
        }

    for name in FORMATS:
        yield case(name, [name])
    for name, image, bounds in BOUNDS:
        yield case(name, [image], bounds)
    yield case("two images", ["rgb_96x80.png", "rgb_333x251.jpg"])


def spec(image_processor, config):
    """The spec `spec_from_hf_configs` resolves for this processor."""
    assert type(image_processor).__name__ == "Qwen2VLImageProcessor"
    assert image_processor.resample == 3 and image_processor.rescale_factor == 1 / 255
    return {
        "family": "qwen_vl",
        "image_token_id": config.image_token_id,
        "resample": "aten_u8",
        "patch_size": image_processor.patch_size,
        "merge_size": image_processor.merge_size,
        "temporal_patch_size": image_processor.temporal_patch_size,
        "min_pixels": image_processor.size.shortest_edge,
        "max_pixels": image_processor.size.longest_edge,
        "image_mean": [float(x) for x in image_processor.image_mean],
        "image_std": [float(x) for x in image_processor.image_std],
    }


def request(case):
    """The torchvision backend, with the case's pixel bounds as HF's `size`."""
    spec = case["spec"]
    size = {"shortest_edge": spec["min_pixels"], "longest_edge": spec["max_pixels"]}
    kwargs = {"size": size} if case["pixel_overrides"] else {}
    return {"backend": "torchvision", "image_kwargs": kwargs}


def run_hf(request, args):
    """frameworks/hf.py with the thinker's M-RoPE: hf.py has only Qwen2-VL's
    `get_rope_index`, and `Qwen3OmniMoeProcessor` has no `image_token_id`."""
    model_dir = request["model_dir"]
    config = transformers.AutoConfig.from_pretrained(model_dir).thinker_config
    with torch.device("meta"):
        thinker = Qwen3OmniMoeThinkerForConditionalGeneration(config)
    processor = hf.processor(model_dir, "torchvision")
    processor.image_token_id = config.image_token_id
    cases = {}
    for case in request["cases"]:
        assert case["backend"] == "torchvision", case["name"]
        prompt = processor.tokenizer.decode(case["input_ids"])
        assert processor.tokenizer.encode(prompt, add_special_tokens=False) == case["input_ids"]
        data = [(Path(request["images_dir"]) / name).read_bytes() for name in case["images"]]
        try:
            out = hf.process(processor, case, prompt, data)
        except Exception as error:  # noqa: BLE001 -- the refusal is the recorded result
            cases[case["name"]] = {"rejects": reason(error)}
            continue
        output = hf.record(processor, None, out)
        ids = out["input_ids"]
        positions, delta = thinker.get_rope_index(
            ids, image_grid_thw=out["image_grid_thw"], attention_mask=torch.ones_like(ids)
        )
        output["mrope_sha256"] = sha256(positions[:, 0, :], "<i8")
        output["mrope_delta"] = int(delta.reshape(-1)[0])
        cases[case["name"]] = {"output": output}
    return {
        "version": transformers.__version__,
        "source": "AutoProcessor(text, images=load_image(bytes)), and the get_rope_index of "
        "Qwen3OmniMoeThinkerForConditionalGeneration on the meta device",
        "processor": type(processor).__name__,
        "backend": processor.image_processor.backend,
        "omits": [],
        "cases": cases,
    }


# Columns whose module in frameworks/ cannot run this checkpoint: hf.py's M-RoPE.
ADAPTERS = {"hf": run_hf}
