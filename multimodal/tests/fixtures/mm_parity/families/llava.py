# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""LLaVA-1.5 (`llava`): one case per decode form at the shipped 336-pixel CLIP
pipeline, sizes that upscale, downscale or stretch the long side on both
backends, two-image prompts, the CLIP knobs that move the crop (an odd padding
pixel, a non-square crop, no resize), and the inputs both sides refuse."""

from frameworks import hf

FILE = "llava-1.5.json"
TARGET = "hf"
ID_MAP = {}
# One `[1, 3, H, W]` crop per image; LLaVA has no grid or M-RoPE.
FIELDS = ("offsets", "feature_shapes", "feature_sha256", "mrope_sha256", "mrope_delta")

# One image per decode form, as the Pixtral table orders them.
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
# Both backends: upscales from one pixel and an odd size, a downscale, and long
# sides stretched past 36,000 pixels, up to the one the crate refuses.
SIZES = [
    "one_1x1.png",
    "rgb_3x5.png",
    "tiny_10x10.png",
    "rgb_96x80.png",
    "rgb_333x251.jpg",
    "large_800x600.jpg",
    "rgb_2048x1536.png",
    "aspect_201_4020x20.png",
    "tall_10x1100.png",
    "thin_640x3.png",
    "thin_3080x1.png",
]
MULTI = ("two images", ["rgb_96x80.png", "tall_10x1100.png"])
# Request overrides of the CLIP knobs: a 335-pixel short side that the crop pads
# by one row, a crop that is not square, and a short side that needs no resize
# with a crop that is not a whole number of patches.
KNOBS = [
    ("odd padding row", "rgb_333x251.jpg", {"size": {"shortest_edge": 335}}),
    ("224x336 crop", "rgb_96x80.png", {"crop_size": {"height": 224, "width": 336}}),
    (
        "no resize, 200x200 crop",
        "rgb_300x200.png",
        {"size": {"shortest_edge": 200}, "crop_size": {"height": 200, "width": 200}},
    ),
]
# A truncated file and bytes that are no image.
REJECTED = ["truncated_96x80.png", "garbage.bin"]
CRATE = {
    "gray16_40x30.png": {
        "known_gap": "Dynamo rejects 16-bit samples, which PIL's convert('RGB') clips"
    },
    "thin_3080x1.png": {
        "known_gap": "Dynamo refuses a resize to more than 178,956,970 pixels "
        "(336 x 1,034,880 here); transformers allocates it",
        "rust_error": "LimitExceeded",
    },
    **{name: {"rust_error": "InvalidInput"} for name in REJECTED},
}


def cases(model_dir):
    processors = {
        "auto": hf.processor(model_dir, "torchvision"),
        "pil": hf.processor(model_dir, "pil"),
    }
    tokenizer = processors["auto"].tokenizer

    def case(name, images, backend="auto", kwargs=None):
        """The crate's spec for this backend and overrides, and the ids of the
        chat template's prompt."""
        return {
            "name": name,
            "images": images,
            "image_processor_backend": backend,
            "image_kwargs": kwargs or {},
            "spec": spec(processors[backend], kwargs or {}),
            "input_ids": tokenizer.encode(prompt(len(images)), add_special_tokens=False),
        }

    for name in FORMATS:
        yield case(name, [name])
    for name in SIZES:
        if name not in FORMATS:
            yield case(name, [name])
    for name in SIZES:
        yield case(f"{name} pil", [name], backend="pil")
    yield case(*MULTI)
    yield case(f"{MULTI[0]} pil", MULTI[1], backend="pil")
    for name, image, kwargs in KNOBS:
        yield case(name, [image], kwargs=kwargs)
        yield case(f"{name} pil", [image], backend="pil", kwargs=kwargs)
    for name in REJECTED:
        yield case(name, [name])


def prompt(images):
    """The chat template's prompt with one `<image>` line per image, after the
    BOS that the tokenizer adds. Sentencepiece puts spaces around special
    tokens when it decodes the ids, so the frameworks get this text."""
    return "<s>USER: " + "<image>\n" * images + "Describe. ASSISTANT:"


def request(case):
    """The case as a framework runs it: the transformers backend, the CLIP
    overrides, and the prompt text."""
    backend = "pil" if case["image_processor_backend"] == "pil" else "torchvision"
    return {
        "backend": backend,
        "image_kwargs": case["image_kwargs"],
        "text": prompt(len(case["images"])),
    }


def spec(processor, kwargs):
    """The spec the crate gets for this processor and these overrides."""
    image_processor = processor.image_processor
    size = kwargs.get("size", image_processor.size)
    crop = kwargs.get("crop_size", image_processor.crop_size)
    return {
        "family": "llava",
        "image_token_id": processor.image_token_id,
        "patch_size": processor.patch_size,
        "num_additional_image_tokens": processor.num_additional_image_tokens,
        "vision_feature_select_strategy": processor.vision_feature_select_strategy,
        "shortest_edge": size["shortest_edge"],
        "crop_size": [crop["height"], crop["width"]],
        "image_mean": list(image_processor.image_mean),
        "image_std": list(image_processor.image_std),
        "resample": {"torchvision": "aten_u8", "pil": "pil"}[image_processor.backend],
    }
