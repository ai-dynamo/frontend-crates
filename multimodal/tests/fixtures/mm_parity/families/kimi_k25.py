# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi-K2.5 (`kimi_k25`): every decode form at the shipped limits and at a
4-patch budget, sizes below one patch and at extreme aspect ratios, two
images, and each `media_proc_cfg` knob. The checkpoint converts to RGB
before the resize, so the alpha and native-mode forms of Kimi-K3 resize here
in RGB. Kimi-K2.6 ships byte-identical processor files."""

import copy
from pathlib import Path

import numpy as np
import transformers

from frameworks import reason, sha256, spans

FILE = "kimi-k2.5.json"
TARGET = "hf"
# The checkpoint and vLLM name the grid `grid_thws`.
FIELDS = ("offsets", "grid_thws", "feature_shapes", "feature_sha256", "mrope_sha256", "mrope_delta")
ID_MAP = {}
CRATE = {
    "gray16_40x30.png": {
        "rust_error": "InvalidInput",
        "known_gap": "Dynamo rejects 16-bit samples, which PIL's convert('RGB') clips",
    },
    "truncated_96x80.png": {"rust_error": "InvalidInput"},
    "odd side limit": {"rust_error": "InvalidInput"},
    "two placeholders one image": {"rust_error": "InvalidInput"},
}

# At the shipped limits: the alpha forms, an EXIF chunk in a PNG, the sizes,
# and two refusals.
SHIPPED = [
    "rgb_96x80.png",
    "rgba_80x60.png",
    "palette_transparency_70x50.png",
    "gray16_40x30.png",
    "lossless_alpha_60x40.webp",
    "tiny_10x10.png",
    "aspect_201_4020x20.png",
    "alpha_noise_84x60.png",
    "gray_alpha_noise_84x60.png",
    "rgb_trns_64x48.png",
    "gray_trns_64x48.png",
    "bilevel_trns_64x48.png",
    "transparent_56x56.gif",
    "lossy_alpha_60x40.webp",
    "rgba_bitfields_56x56.bmp",
    "rgba_raw_exif6_56x48.png",
    "wide_300x24.png",
    "wide_alpha_300x24.png",
    "tall_2x1000.png",
    "tall_alpha_3x700.png",
    "one_1x1.png",
    "rgb_3x5.png",
    "truncated_96x80.png",
]
# Every decode form with more than 4 patches: the budget resizes each.
SMALL = [
    "rgb_96x80.png",
    "rgb_333x251.jpg",
    "rgb_444_120x90.jpg",
    "progressive_200x150.jpg",
    "cmyk_80x64.jpg",
    "exif_orientation6_64x48.jpg",
    "gray_64x64.png",
    "rgba_80x60.png",
    "palette_transparency_70x50.png",
    "animated_48x40.gif",
    "lossy_90x70.webp",
    "lossless_alpha_60x40.webp",
    "rgb_50x40.bmp",
    "large_800x600.jpg",
    "aspect_201_4020x20.png",
    "alpha_noise_84x60.png",
    "gray_alpha_noise_84x60.png",
    "rgb_trns_64x48.png",
    "gray_trns_64x48.png",
    "palette_64x48.png",
    "bilevel_64x48.png",
    "bilevel_trns_64x48.png",
    "gray4_64x48.png",
    "transparent_56x56.gif",
    "lossy_alpha_60x40.webp",
    "rgbx_56x40.bmp",
    "rgba_bitfields_56x56.bmp",
    "gray_90x70.jpg",
    "wide_300x24.png",
    "wide_alpha_300x24.png",
    "tall_2x1000.png",
    "tall_alpha_3x700.png",
    "libvpx_filter_above63_96x80.webp",
    "libvpx_filter_in_range_96x80.webp",
]
MEDIUM = {"in_patch_limit": 16}
CLIP = {
    "image_mean": [0.48145466, 0.4578275, 0.40821073],
    "image_std": [0.26862954, 0.26130258, 0.27577711],
}
SPEC_KEYS = [
    "patch_size",
    "merge_kernel_size",
    "in_patch_limit",
    "patch_limit_on_one_side",
    "image_mean",
    "image_std",
    "fixed_output_tokens",
]
ONE = "What is in <|media_begin|>image<|media_content|><|media_pad|><|media_end|>?"
TWO = "A <|media_pad|> and B <|media_pad|> end"


def tokenizer(model_dir):
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    return lambda text: list(tokenizer.encode(text, allowed_special="all"))


def cases(model_dir):
    """The prompt has one `<|media_pad|>` per image; the overrides go into `media_proc_cfg`."""
    encode = tokenizer(model_dir)
    shipped = HfPath.media_proc_cfg(model_dir)
    (pad,) = encode("<|media_pad|>")

    def case(name, images, overrides=None, prompt=ONE):
        cfg = {**shipped, **(overrides or {})}
        return {
            "name": name,
            "images": images,
            "media_proc_cfg": overrides,
            "spec": {
                "family": "kimi_k25",
                "image_token_id": pad,
                **{key: cfg[key] for key in SPEC_KEYS},
            },
            "input_ids": encode(prompt),
        }

    for name in SHIPPED:
        yield case(name, [name])
    for name in SMALL:
        yield case(f"{name} small", [name], {"in_patch_limit": 4})
    yield case("gray_alpha_noise_84x60.png medium", ["gray_alpha_noise_84x60.png"], MEDIUM)
    yield case("side cap", ["wide_300x24.png"], {"patch_limit_on_one_side": 8})
    yield case("tall", ["tall_2x1000.png"], {"patch_limit_on_one_side": 16})
    yield case("two images", ["rgb_96x80.png", "alpha_noise_84x60.png"], prompt=TWO)
    two = ["rgb_333x251.jpg", "alpha_noise_84x60.png"]
    yield case("two images medium", two, MEDIUM, prompt=TWO)
    yield case("clip normalize", ["rgb_96x80.png"], CLIP)
    # 7 px * 14 = 98 px pads to 112 px = 4 tokens of 2 patches, over the limit.
    yield case("odd side limit", ["wide_300x24.png"], {"patch_limit_on_one_side": 7})
    yield case("two placeholders one image", ["rgb_96x80.png"], prompt=TWO)


def request(case):
    """Kimi-K2.5 has one image processor; `media_proc_cfg` takes the overrides."""
    return {"backend": "pil", "image_kwargs": case["media_proc_cfg"] or {}}


class HfPath:
    """The checkpoint's remote-code `KimiK25Processor`: the text, and the
    image bytes, which its `media_utils` decodes. Its model expands each
    `<|media_pad|>` to the image's token count."""

    SOURCE = (
        "KimiK25Processor(medias=[image bytes], text) with media_proc_cfg overrides, "
        "each <|media_pad|> expanded to media_tokens_calculator"
    )
    DECODE = "media_utils.ensure_media_type (the checkpoint's remote code)"

    @staticmethod
    def media_proc_cfg(model_dir):
        processor = transformers.AutoImageProcessor.from_pretrained(
            model_dir, trust_remote_code=True
        )
        return copy.deepcopy(processor.media_proc_cfg)

    def __init__(self, model_dir):
        self.processor = transformers.AutoProcessor.from_pretrained(
            model_dir, trust_remote_code=True
        )
        self.shipped = copy.deepcopy(self.processor.image_processor.media_proc_cfg)
        (self.pad,) = self.encode("<|media_pad|>")

    def encode(self, text):
        return list(self.processor.tokenizer.encode(text, allowed_special="all"))

    def prompt(self, case):
        text = self.processor.tokenizer.decode(case["input_ids"])
        assert self.encode(text) == case["input_ids"], case["name"]
        return text

    def process(self, text, data):
        """The framework's own steps: each image's token count, then the processor."""
        medias = [{"type": "image", "image": image} for image in data]
        calculator = self.processor.image_processor.media_tokens_calculator
        counts = [calculator(dict(media)) for media in medias]
        return counts, self.processor(medias=medias, text=text, return_tensors="pt")

    def record(self, counts, out):
        counts = iter(counts)
        ids = [
            id_
            for model_id in out["input_ids"][0].tolist()
            for id_ in ([model_id] * next(counts) if model_id == self.pad else [model_id])
        ]
        assert next(counts, None) is None, "one <|media_pad|> per image"
        grids = out["grid_thws"].tolist()
        features = out["pixel_values"].float().numpy()
        features = np.split(features, np.cumsum([t * h * w for t, h, w in grids])[:-1])
        return {
            "input_ids": ids,
            "offsets": spans(ids, self.pad),
            "grid_thws": grids,
            "feature_shapes": [list(feature.shape) for feature in features],
            "feature_sha256": [sha256(feature, "<f4") for feature in features],
            "mrope_sha256": None,
            "mrope_delta": None,
        }

    def run(self, request):
        cases = {}
        cfg = self.processor.image_processor.media_proc_cfg
        for case in request["cases"]:
            text = self.prompt(case)
            cfg.clear()
            cfg.update(copy.deepcopy(self.shipped), **case["image_kwargs"])
            data = [(Path(request["images_dir"]) / name).read_bytes() for name in case["images"]]
            try:
                counts, out = self.process(text, data)
                output = self.record(counts, out)
            except Exception as error:  # noqa: BLE001 -- the refusal is the recorded result
                cases[case["name"]] = {"rejects": reason(error)}
                continue
            cases[case["name"]] = {"output": output}
        return {
            "version": transformers.__version__,
            "source": self.SOURCE,
            "processor": type(self.processor).__name__,
            "backend": type(self.processor.image_processor).__name__,
            "decode": self.DECODE,
            "omits": [],
            "cases": cases,
        }


def run_hf(request, args):
    return HfPath(request["model_dir"]).run(request)


# The remote-code processor, which the hf module of frameworks/ cannot run.
ADAPTERS = {"hf": run_hf}
