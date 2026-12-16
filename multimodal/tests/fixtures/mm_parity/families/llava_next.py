# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""LLaVA-NeXT (`llava_next`): one case per decode form, sizes on both backends
that pick each grid pinpoint but `[672, 336]` (no corpus image picks it) and
unpad rows or columns, a two-image prompt whose images have other tile counts,
and the inputs both sides refuse. A request override of the size or the
pinpoints changes the tiles but not `LlavaNextProcessor`'s count, so no case
sets one."""

from transformers.models.llava_next.modeling_llava_next import image_size_to_num_patches

from frameworks import hf, sha256, spans

FILE = "llava-v1.6-mistral-7b.json"
TARGET = "hf"
ID_MAP = {}
# One `[1 + tiles, 3, H, W]` stack per image and its `image_sizes`; no M-RoPE.
FIELDS = ("offsets", "image_sizes", "feature_shapes", "feature_sha256")
FIELDS += ("mrope_sha256", "mrope_delta")

# One image per decode form, as the LLaVA-1.5 table orders them.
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
# Both backends: small images that keep every pixel on each pinpoint (the
# smallest, [336, 672], wins), [672, 672] from 512x512 and larger, [336, 1008]
# and [1008, 336] from thin sides, and 3080x1, which keeps no pixel anywhere.
SIZES = [
    "one_1x1.png",
    "rgb_3x5.png",
    "tiny_10x10.png",
    "rgb_96x80.png",
    "rgb_333x251.jpg",
    "rgb_300x200.png",
    "on_tile_512x512.png",
    "large_800x600.jpg",
    "rgb_2048x1536.png",
    "wide_300x24.png",
    "aspect_201_4020x20.png",
    "thin_640x3.png",
    "thin_3080x1.png",
    "tall_2x1000.png",
    "tall_10x1100.png",
]
# Two and three tiles: HF pads the batch with a zero tile.
MULTI = ("two images", ["rgb_96x80.png", "tall_10x1100.png"])
# A truncated file and bytes that are no image.
REJECTED = ["truncated_96x80.png", "garbage.bin"]
CRATE = {
    **{name: {"rust_error": "InvalidInput"} for name in REJECTED},
}


def cases(model_dir):
    processors = {
        "auto": hf.processor(model_dir, "torchvision"),
        "pil": hf.processor(model_dir, "pil"),
    }
    tokenizer = processors["auto"].tokenizer

    def case(name, images, backend="auto"):
        return {
            "name": name,
            "images": images,
            "image_processor_backend": backend,
            "image_kwargs": {},
            "spec": spec(processors[backend]),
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
    for name in REJECTED:
        yield case(name, [name])


def prompt(images):
    """The chat template's prompt with one `<image>` line per image, after the
    BOS that the tokenizer adds. Sentencepiece puts spaces around special
    tokens when it decodes the ids, so the frameworks get this text."""
    return "<s>[INST] " + "<image>\n" * images + "Describe. [/INST]"


def request(case):
    backend = "pil" if case["image_processor_backend"] == "pil" else "torchvision"
    return {"backend": backend, "image_kwargs": {}, "text": prompt(len(case["images"]))}


def spec(processor):
    """The spec the crate gets for this processor."""
    image_processor = processor.image_processor
    crop = image_processor.crop_size
    return {
        "family": "llava_next",
        "image_token_id": processor.image_token_id,
        "patch_size": processor.patch_size,
        "num_additional_image_tokens": processor.num_additional_image_tokens,
        "vision_feature_select_strategy": processor.vision_feature_select_strategy,
        "shortest_edge": image_processor.size["shortest_edge"],
        "crop_size": [crop["height"], crop["width"]],
        "image_grid_pinpoints": image_processor.image_grid_pinpoints,
        "image_mean": list(image_processor.image_mean),
        "image_std": list(image_processor.image_std),
        "resample": {"torchvision": "aten_u8", "pil": "pil"}[image_processor.backend],
    }


def record(processor, config, out):
    """frameworks/hf.py's record for a batch `[N, tiles, 3, H, W]` that `do_pad`
    pads with zero tiles: each image is its first tiles, as many as
    `LlavaNextModel.get_image_features` keeps, and one run of image tokens."""
    ids = out["input_ids"][0].tolist()
    pixel_values = out["pixel_values"].float().numpy()
    sizes = out["image_sizes"].tolist()
    image_processor = processor.image_processor
    tiles = [
        image_size_to_num_patches(
            size, image_processor.image_grid_pinpoints, image_processor.crop_size["height"]
        )
        for size in sizes
    ]
    features = [pixel_values[i, :n] for i, n in enumerate(tiles)]
    offsets = spans(ids, processor.image_token_id)
    assert len(offsets) == len(features), (offsets, pixel_values.shape)
    return {
        "input_ids": ids,
        "offsets": offsets,
        "image_sizes": sizes,
        "feature_shapes": [list(feature.shape) for feature in features],
        "feature_sha256": [sha256(feature, "<f4") for feature in features],
        "mrope_sha256": None,
        "mrope_delta": None,
    }


def run_hf(request, args):
    return hf.run(request, args, record=record)


ADAPTERS = {"hf": run_hf}
