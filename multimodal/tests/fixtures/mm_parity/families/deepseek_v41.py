# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 (`deepseek_v41`): one case per decode form, sizes around the
minimum-pixel upscale and the token budget, extreme aspect ratios, two images,
each vision-config branch and a placeholder mismatch. The baseline is the
checkpoint's own `inference/image_processor.py`; transformers has no class for it."""

import asyncio
import copy
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import transformers

from frameworks import reason, sha256
from frameworks import sglang as sglang_framework

FILE = "deepseek-v4.1-flash.json"
TARGET = "hf"
ID_MAP = {}
# SGLang's model kwargs per image, and the bfloat16 features.
FIELDS = ("offsets", "n_vit_h", "n_vit_w", "feature_shapes", "feature_dtypes", "feature_sha256")
FIELDS += ("mrope_sha256", "mrope_delta")
CRATE = {
    "gray16_40x30.png": {
        "rust_error": "InvalidInput",
        "known_gap": "Dynamo rejects 16-bit samples, which PIL's convert('RGB') clips",
    },
    "truncated_96x80.png": {"rust_error": "InvalidInput"},
    "two placeholders one image": {"rust_error": "InvalidInput"},
}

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
    "truncated_96x80.png",
]
# Below one patch, odd sides, above the token budget, and extreme aspect ratios.
SIZES = [
    "one_1x1.png",
    "rgb_3x5.png",
    "tiny_10x10.png",
    "large_800x600.jpg",
    "rgb_2048x1536.png",
    "aspect_201_4020x20.png",
    "thin_3080x1.png",
    "wide_300x24.png",
    "tall_2x1000.png",
    "tall_10x1100.png",
]
# Vision-config overrides: no upscale (an exact canvas needs no resize), the
# stretch branch of a width cap, and a budget that shrinks the canvas.
VARIANTS = {
    "no minimum": ({"vision_min_pixels": 0}, ["rgb_56x56.png", "rgb_333x251.jpg"]),
    "width cap": (
        {"vision_max_wh_ratio": 2.0},
        ["wide_300x24.png", "aspect_201_4020x20.png", "rgb_333x251.jpg"],
    ),
    "budget 64": (
        {"vision_max_n_token": 64},
        ["large_800x600.jpg", "tall_10x1100.png", "thin_3080x1.png"],
    ),
}
VISION = (
    "vision_patch_size",
    "vision_downsample_ratio",
    "vision_min_pixels",
    "vision_max_n_token",
    "vision_max_wh_ratio",
)


def tokenizer(model_dir):
    return transformers.PreTrainedTokenizerFast(tokenizer_file=str(model_dir / "tokenizer.json"))


def reference_args(model_dir, overrides):
    """The reference's `args`: `inference/config.json`, as its generate.py reads it."""
    config = json.loads((model_dir / "inference/config.json").read_text())
    args = {key: config[key] for key in ("image_token_id", *VISION)}
    args.update(overrides or {}, vision_enabled=config["vision_n_layers"] > 0)
    return SimpleNamespace(**args)


def cases(model_dir):
    base = reference_args(model_dir, None)
    text = tokenizer(model_dir).encode("Describe.", add_special_tokens=False)

    def case(name, images, overrides=None, placeholders=None):
        spec = {"family": "deepseek_v41", "image_token_id": base.image_token_id}
        spec.update({key: (overrides or {}).get(key, getattr(base, key)) for key in VISION})
        count = len(images) if placeholders is None else placeholders
        return {
            "name": name,
            "images": images,
            "vision_overrides": overrides,
            "spec": spec,
            "input_ids": [base.image_token_id] * count + text,
        }

    for name in FORMATS:
        yield case(name, [name])
    for name in SIZES:
        yield case(name, [name])
    for variant, (overrides, names) in VARIANTS.items():
        for name in names:
            yield case(f"{name} {variant}", [name], overrides)
    yield case("two images", ["rgb_96x80.png", "rgb_333x251.jpg"])
    yield case("two placeholders one image", ["rgb_96x80.png"], placeholders=2)


def request(case):
    """The PIL path, with the case's vision-config overrides."""
    return {"backend": "pil", "image_kwargs": case["vision_overrides"] or {}}


def output(input_ids, items):
    """Both columns' fields; `items` are `(start, count, patches, n_vit_h, n_vit_w)`."""
    features = [patches for _, _, patches, _, _ in items]
    assert all(f.dtype == torch.bfloat16 and f.device.type == "cpu" for f in features)
    return {
        "input_ids": [int(id_) for id_ in input_ids],
        "offsets": [[start, start + count - 1] for start, count, _, _, _ in items],
        "n_vit_h": [[int(h)] for _, _, _, h, _ in items],
        "n_vit_w": [[int(w)] for _, _, _, _, w in items],
        "feature_shapes": [list(f.shape) for f in features],
        "feature_dtypes": ["bfloat16"] * len(features),
        "feature_sha256": [
            sha256(f.contiguous().view(torch.int16).numpy().view(np.uint16), "<u2")
            for f in features
        ],
        "mrope_sha256": None,
        "mrope_delta": None,
    }


class Prompt:
    """The reference tokenizer, with the case's ids as the encoded prompt."""

    def __init__(self, tokenizer, ids):
        self.tokenizer, self.ids = tokenizer, ids
        self.unk_token_id = tokenizer.unk_token_id

    def convert_tokens_to_ids(self, token):
        return self.tokenizer.convert_tokens_to_ids(token)

    def encode(self, _prompt):
        return list(self.ids)


def load_reference(model_dir):
    """`inference/image_processor.py`, which imports `encoding/encoding.py` by name."""
    sys.path.insert(0, str(model_dir / "encoding"))
    spec = importlib.util.spec_from_file_location(
        "dsv41_image_processor", model_dir / "inference/image_processor.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_hf(request, args):
    model_dir = Path(request["model_dir"])
    reference, words, cases = load_reference(model_dir), tokenizer(model_dir), {}
    for case in request["cases"]:
        images = [
            {"data": (Path(request["images_dir"]) / name).read_bytes()} for name in case["images"]
        ]
        config = reference_args(model_dir, case["image_kwargs"])
        try:
            tokens, _, inputs = reference.prepare_vl_inputs(
                None, images, Prompt(words, case["input_ids"]), config
            )
        except Exception as error:  # noqa: BLE001 -- the refusal is the recorded result
            cases[case["name"]] = {"rejects": reason(error)}
            continue
        items = [
            (i.start, i.types.numel(), i.patches, i.n_vit_h, i.n_vit_w) for i in inputs or []
        ]
        cases[case["name"]] = {"output": output(tokens, items)}
    return {
        "version": "none: the checkpoint's own code at the table's revision",
        "source": "prepare_vl_inputs(prompt ids, [image bytes], args from inference/config.json "
        "with the case's vision overrides) on the CPU",
        "processor": "inference/image_processor.py prepare_vl_inputs",
        "backend": "PIL",
        "decode": "Image.open(bytes).convert('RGB') in the reference's load_image",
        "omits": [],
        "cases": cases,
    }


class SglangPath:
    """SGLang's DeepSeek-V4.1 processor on the CPU (PIL backend), for one set
    of vision-config overrides."""

    def __init__(self, model_dir, overrides):
        from sglang.srt.hf_transformers.config import get_config
        from sglang.srt.multimodal.processors.deepseek_v41 import DeepseekV41ImageProcessor
        from sglang.srt.runtime_context import publish
        from sglang.srt.server_args import ServerArgs

        server_args = ServerArgs(
            model_path=str(model_dir), image_processor_backend="pil", mm_feature_transport="cpu"
        )
        publish(server_args, role="tokenizer")
        # `get_config` caches the object it returns.
        config = copy.deepcopy(get_config(str(model_dir), trust_remote_code=False))
        for key, value in overrides.items():
            setattr(config, key, value)
        assert not DeepseekV41ImageProcessor.gpu_image_decode
        self.processor = DeepseekV41ImageProcessor(
            config, server_args, tokenizer(model_dir), None, skip_mm_pool=True
        )
        assert self.processor.preprocess_backend == "cpu"

    def process(self, input_ids, images):
        """The framework's own steps: decode, then the processor."""
        return asyncio.run(
            self.processor.process_mm_data_async(
                image_data=images,
                input_text=list(input_ids),
                request_obj=SimpleNamespace(
                    video_data=None, audio_data=None, rid="parity", mm_content_hashes=None
                ),
            )
        )

    def record(self, out):
        items = [
            (start, end - start + 1, item.feature, data["n_vit_h"], data["n_vit_w"])
            for item in out.mm_items
            for ((start, end),), data in [(item.offsets, item.model_specific_data)]
        ]
        return output(out.input_ids, items)

    def close(self):
        from sglang.srt.runtime_context import reset_context

        self.processor.io_executor.shutdown()
        self.processor.cpu_executor.shutdown()
        reset_context()


def run_sglang(request, args):
    model_dir, paths, cases = Path(request["model_dir"]), {}, {}
    for case in request["cases"]:
        key = json.dumps(case["image_kwargs"], sort_keys=True)
        if key not in paths:
            paths[key] = SglangPath(model_dir, case["image_kwargs"])
        images = [(Path(request["images_dir"]) / name).read_bytes() for name in case["images"]]
        try:
            out = paths[key].process(case["input_ids"], images)
        except Exception as error:  # noqa: BLE001 -- the refusal is the recorded result
            cases[case["name"]] = {"rejects": reason(error)}
            continue
        cases[case["name"]] = {"output": paths[key].record(out)}
    for path in paths.values():
        path.close()
    source = (
        "DeepseekV41ImageProcessor.process_mm_data_async(image bytes, token ids) on the CPU, "
        "PIL decode, --image-processor-backend pil, the case's vision overrides on hf_config"
    )
    return {"version": sglang_framework.version(), "source": source, "omits": [], "cases": cases}


# Columns whose module in frameworks/ cannot run this checkpoint's processor.
ADAPTERS = {"hf": run_hf, "sglang": run_sglang}
