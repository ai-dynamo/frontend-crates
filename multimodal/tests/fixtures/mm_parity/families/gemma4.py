# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gemma 4 (`gemma4`): one case per decode form at the shipped 280 soft
tokens, sizes from one pixel to strips that the resize widens to one 48-pixel
row, every soft-token budget and one that the processor refuses, two images,
the PIL backend, and the inputs both sides refuse. Each image is its
`[max_patches, 768]` slice of `pixel_values`, zero-padded, so `ADAPTERS`
splits the batch and hashes `image_position_ids` (-1 padded) per image."""

import functools

import transformers

from frameworks import hf, reason, sha256, spans

FILE = "gemma-4-31B-it.json"
TARGET = "hf"
ID_MAP = {}
FIELDS = (
    "offsets",
    "feature_shapes",
    "feature_sha256",
    "image_position_ids_sha256",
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
    "rgba_raw_exif6_56x48.png",
    "gray_64x64.png",
    "gray_90x70.jpg",
    "la_40x30.png",
    "gray_alpha_noise_84x60.png",
    "palette_64x48.png",
    "palette_transparency_70x50.png",
    "rgba_80x60.png",
    "alpha_noise_84x60.png",
    "gray16_40x30.png",
    "rgb48_40x30.png",
    "rgba64_40x30.png",
    "animated_48x40.gif",
    "transparent_56x56.gif",
    "lossy_90x70.webp",
    "lossless_alpha_60x40.webp",
    "rgb_50x40.bmp",
    "rgba_bitfields_56x56.bmp",
]
# Upscales, downscales, and strips whose short side rounds to no 48-pixel row,
# so the resize gives it one row and caps the long side.
SIZES = [
    "one_1x1.png",
    "rgb_3x5.png",
    "tiny_10x10.png",
    "rgb_300x200.png",
    "on_tile_512x512.png",
    "large_800x600.jpg",
    "rgb_2048x1536.png",
    "wide_300x24.png",
    "tall_10x1100.png",
    "thin_640x3.png",
    "tall_2x1000.png",
    "thin_3080x1.png",
    "aspect_201_4020x20.png",
]
MULTI = ("two images", ["rgb_96x80.png", "tall_10x1100.png"])
BUDGETS = [
    *((f"rgb_2048x1536.png max_soft_tokens {n}", "rgb_2048x1536.png", n) for n in (70, 140, 560, 1120)),
    ("large_800x600.jpg max_soft_tokens 1120", "large_800x600.jpg", 1120),
    ("rgb_96x80.png max_soft_tokens 70", "rgb_96x80.png", 70),
    ("thin_3080x1.png max_soft_tokens 70", "thin_3080x1.png", 70),
    ("thin_3080x1.png max_soft_tokens 1120", "thin_3080x1.png", 1120),
    ("rgb_96x80.png max_soft_tokens 100", "rgb_96x80.png", 100),
]
PIL = [
    "rgb_333x251.jpg",
    "rgba_80x60.png",
    "gray16_40x30.png",
    "one_1x1.png",
    "large_800x600.jpg",
    "rgb_2048x1536.png",
    "tall_10x1100.png",
    "thin_3080x1.png",
]
PIL_MULTI = ("two images pil", ["rgb_96x80.png", "tall_10x1100.png"])
PIL_BUDGETS = [("rgb_2048x1536.png pil max_soft_tokens 1120", "rgb_2048x1536.png", 1120)]
REJECTED = ["truncated_96x80.png", "garbage.bin"]
CRATE = {
    **{name: {"rust_error": "InvalidInput"} for name in REJECTED},
    "rgb_96x80.png max_soft_tokens 100": {"rust_error": "InvalidInput"},
}
SOURCE = (
    "AutoProcessor(text, images=load_image(bytes)), the prompt without added special tokens; "
    "each image's slice of pixel_values and image_position_ids"
)


def prompt(images):
    """The chat template's prompt with one `<|image|>` per image."""
    return "<bos><|turn>user\n" + "<|image|>" * images + "Describe.<turn|>\n<|turn>model\n"


@functools.cache
def spec(model_dir, backend, max_soft_tokens):
    """The spec `spec_from_model_dir` resolves, at the case's backend and budget."""
    config = transformers.AutoConfig.from_pretrained(model_dir)
    image_processor = hf.processor(model_dir, backend).image_processor
    assert image_processor.resample == 3 and image_processor.rescale_factor == 1 / 255
    assert image_processor.do_rescale and not image_processor.do_normalize
    return {
        "family": "gemma4",
        "image_token_id": config.image_token_id,
        "boi_token_id": config.boi_token_id,
        "eoi_token_id": config.eoi_token_id,
        "patch_size": image_processor.patch_size,
        "pooling_kernel_size": image_processor.pooling_kernel_size,
        "max_soft_tokens": max_soft_tokens,
        "merge_patches": False,
        "resample": "pil" if backend == "pil" else "aten_u8",
    }


def cases(model_dir, backends=("torchvision", "pil")):
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir)
    shipped = hf.processor(model_dir, "torchvision").image_processor.max_soft_tokens

    def case(name, images, backend="torchvision", max_soft_tokens=None):
        kwargs = {} if max_soft_tokens is None else {"max_soft_tokens": max_soft_tokens}
        budget = shipped if max_soft_tokens is None else max_soft_tokens
        return {
            "name": name,
            "images": images,
            "backend": backend,
            "image_kwargs": kwargs,
            "spec": spec(model_dir, backend, budget),
            "input_ids": tokenizer.encode(prompt(len(images)), add_special_tokens=False),
        }

    for name in FORMATS + SIZES:
        yield case(name, [name])
    yield case(*MULTI)
    for name, image, budget in BUDGETS:
        yield case(name, [image], max_soft_tokens=budget)
    if "pil" in backends:
        for name in PIL:
            yield case(f"{name} pil", [name], "pil")
        yield case(*PIL_MULTI, "pil")
        for name, image, budget in PIL_BUDGETS:
            yield case(name, [image], "pil", budget)
    for name in REJECTED:
        yield case(name, [name])


def request(case):
    """The case as a framework runs it: the backend, the budget and the prompt text."""
    return {
        "backend": case["backend"],
        "image_kwargs": case["image_kwargs"],
        "text": prompt(len(case["images"])),
    }


def run_hf(request, args):
    from pathlib import Path

    processors, cases = {}, {}
    for case in request["cases"]:
        backend = case["backend"]
        if backend not in processors:
            processors[backend] = hf.processor(request["model_dir"], backend)
        processor = processors[backend]
        ids = processor.tokenizer.encode(case["text"], add_special_tokens=False)
        assert ids == case["input_ids"], case["name"]
        data = [(Path(request["images_dir"]) / name).read_bytes() for name in case["images"]]
        try:
            out = hf.process(processor, case, case["text"], data)
        except Exception as error:  # noqa: BLE001 -- the refusal is the recorded result
            cases[case["name"]] = {"rejects": reason(error)}
            continue
        ids = out["input_ids"][0].tolist()
        # Each image is one row of the batch: keep its batch axis.
        features = out["pixel_values"].numpy()[:, None]
        positions = out["image_position_ids"].numpy()[:, None]
        offsets = spans(ids, processor.image_token_id)
        assert len(offsets) == len(features) == len(positions), case["name"]
        cases[case["name"]] = {
            "output": {
                "input_ids": ids,
                "offsets": offsets,
                "feature_shapes": [list(feature.shape) for feature in features],
                "feature_sha256": [sha256(feature, "<f4") for feature in features],
                "image_position_ids_sha256": [sha256(p, "<i8") for p in positions],
                "mrope_sha256": None,
                "mrope_delta": None,
            }
        }
    default = transformers.AutoProcessor.from_pretrained(request["model_dir"])
    return {
        "version": transformers.__version__,
        "source": SOURCE,
        "processor": type(default).__name__,
        "backend": default.image_processor.backend,
        "omits": [],
        "cases": cases,
    }


ADAPTERS = {"hf": run_hf}
