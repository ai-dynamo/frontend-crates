# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 (`inkling2`, `inkling2_loop`): the 40-pixel patches of each image,
raw on the 0..255 scale with -1 past the image, and their grid. One case per decode
form, transparency form and EXIF form, sizes on and off the 40-pixel grid, a
non-square `size` override with and without an EXIF orientation, two images, and
the refusals.

The baseline runs with rescale and normalize off, because vLLM's encoder normalizes
the raw values itself. `run_hf` stops when the defaults are not the processor's own
rescale and normalize of these values. vLLM's prompt has one `<|content_image|>` per
image and not the chat template's `<|unused_200054|>`, so `run_vllm` removes that id."""

import copy
import json
from pathlib import Path

import torch

from frameworks import hf, reason, worker

FILE = "inkling-2-mini.json"
TARGET = "vllm"
TARGET_REASON = (
    "vLLM serves Inkling 2. Its processor decodes the original bytes with no EXIF orientation "
    "and puts each image with transparency data over the 8-pixel 204/153 checkerboard of "
    "Inkling2ImageProcessor.convert_to_rgb. Transformers' load_image applies the orientation "
    "and converts to RGB first: this drops an alpha band and keeps the tRNS key of a palette, "
    "gray or RGB image, so HF puts only some forms over the checkerboard. vLLM ignores a "
    "request's size."
)
ID_MAP = {}
FIELDS = ("offsets", "image_grid_thw", "feature_shapes", "feature_sha256")
CONTENT_IMAGE = 200005
IMAGE_PAD = 200054
RAW = {"do_rescale": False, "do_normalize": False}

FORMATS = [
    "rgb_96x80.png",
    "rgb_333x251.jpg",
    "progressive_200x150.jpg",
    "rgb_444_120x90.jpg",
    "cmyk_80x64.jpg",
    "gray_90x70.jpg",
    "gray_64x64.png",
    "gray4_64x48.png",
    "bilevel_64x48.png",
    "gray16_40x30.png",
    "rgb48_40x30.png",
    "palette_64x48.png",
    "animated_48x40.gif",
    "animated_48x40.webp",
    "lossy_90x70.webp",
    "libvpx_filter_below0_96x80.webp",
    "libvpx_filter_above63_96x80.webp",
    "libvpx_filter_in_range_96x80.webp",
    "rgb_50x40.bmp",
    "rgbx_56x40.bmp",
    "rgb_32x24.tiff",
]
# Each form of transparency data: an alpha band, a tRNS entry of each PNG color type,
# GIF, WebP and BMP alpha, and alpha at sizes off the 8-pixel checkerboard.
ALPHA = [
    "rgba_80x60.png",
    "rgba64_40x30.png",
    "la_40x30.png",
    "la16_40x30.png",
    "alpha_noise_84x60.png",
    "gray_alpha_noise_84x60.png",
    "palette_transparency_70x50.png",
    "palette_trns_newline_40x30.png",
    "gray_trns_64x48.png",
    "gray4_trns_64x48.png",
    "bilevel_trns_64x48.png",
    "bilevel_trns2_64x48.png",
    "gray16_trns_40x30.png",
    "rgb_trns_64x48.png",
    "rgb48_trns_40x30.png",
    "transparent_56x56.gif",
    "two_controls_40x30.gif",
    "lossless_alpha_60x40.webp",
    "lossy_alpha_60x40.webp",
    "vp8x_unflagged_alpha_60x40.webp",
    "animated_alpha_blend_48x40.webp",
    "animated_lossless_blend_48x40.webp",
    "rgba_bitfields_56x56.bmp",
    "tall_alpha_3x700.png",
    "wide_alpha_300x24.png",
]
EXIF = [
    "exif_orientation6_64x48.jpg",
    "exif_orientation6_1000x600.jpg",
    "rgba_raw_exif6_56x48.png",
]
# Less than one patch; whole patches; sizes off the 40-pixel grid; thin and tall
# strips; the largest corpus images.
SIZES = [
    "one_1x1.png",
    "rgb_3x5.png",
    "tiny_10x10.png",
    "rgb_40x40.png",
    "rgb_56x56.png",
    "rgb_100x76.png",
    "rgb_300x200.png",
    "on_tile_512x512.png",
    "large_800x600.jpg",
    "tall_10x1100.png",
    "tall_2x1000.png",
    "wide_300x24.png",
    "wide_728x20.png",
    "thin_640x3.png",
    "thin_3080x1.png",
    "aspect_201_4020x20.png",
    "rgb_2048x1536.png",
    "rgb_6048x1001.png",
]
REJECTED = [
    "truncated_96x80.png",
    "corrupt.png",
    "garbage.bin",
    # More pixels than PIL's decompression-bomb error threshold (178,956,970).
    "huge_palette_14000x13000.png",
]
# Forms whose pixels the image crate decodes otherwise than Pillow, which the
# crate refuses as `decode_native` does.
BMP_GATE = "Dynamo refuses palette, RLE and 16-bit BMP; Pillow reads their pixels in its own way"
GATED = {
    "bmp16_555_50x40.bmp": BMP_GATE,
    "bmp16_565_50x40.bmp": BMP_GATE,
    "bmp16_alpha_mask_50x40.bmp": BMP_GATE,
    "palette_64x48.bmp": BMP_GATE,
    "rle8_gap_40x30.bmp": BMP_GATE,
    "two_color_8bit_40x30.bmp": BMP_GATE,
    "local_ramp_table_40x30.gif": "Dynamo refuses a gray-ramp local color table beside a global "
    "table; Pillow paints the frame with the global table",
    "interlace_text_1x32.png": "Dynamo refuses a text chunk named interlace before IDAT; Pillow "
    "reads the keyword back as its deinterlace switch",
}
REFUSED = {"rust_error": "InvalidInput"}
CRATE = {name: REFUSED for name in REJECTED}
CRATE["two placeholders, one image"] = {
    "known_gap": "vLLM expands the first <|content_image|> and keeps the second as text; the "
    "crate refuses a prompt whose placeholders and images differ in count",
    **REFUSED,
}
CRATE.update({name: {"rust_error": "Unsupported", "known_gap": gap} for name, gap in GATED.items()})
# The crate decodes as `decode_native` does, which refuses other formats.
CRATE["rgb_32x24.tiff"] = {
    "rust_error": "Unsupported",
    "known_gap": "Dynamo decodes JPEG, PNG, GIF, WebP and BMP only",
}
# Rows and columns take different patch sides, so a swap changes the count. vLLM reads
# no request kwargs, so the crate keeps the checkpoint's patch for the target.
OVERRIDE = {"size": {"height": 20, "width": 80}}
OVERRIDE_SPEC = {"patch_height": 20, "patch_width": 80} if TARGET == "hf" else {}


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

    for name in FORMATS + ALPHA + EXIF + SIZES + REJECTED + list(GATED):
        yield case(name, [name])
    yield case(
        "size override 20x80",
        ["rgb_333x251.jpg"],
        image_kwargs=OVERRIDE,
        spec=OVERRIDE_SPEC,
    )
    # A turn by 90 degrees keeps the count of a square patch, but not of this one.
    yield case(
        "exif_orientation6_64x48.jpg, size override 20x80",
        ["exif_orientation6_64x48.jpg"],
        image_kwargs=OVERRIDE,
        spec=OVERRIDE_SPEC,
    )
    yield case("two images", ["rgb_96x80.png", "rgb_333x251.jpg"])
    yield case("two images, alpha and EXIF", ["rgba_80x60.png", "exif_orientation6_64x48.jpg"])
    yield case("two placeholders, one image", ["rgb_96x80.png"], placeholders=2)


def request(case):
    return {"backend": "torchvision", "image_kwargs": case["image_kwargs"]}


def run_hf(request, args):
    """frameworks/hf.py's steps, twice per case: with the defaults, and with
    rescale and normalize off. The table records the second."""
    model_dir = request["model_dir"]
    processor = hf.processor(model_dir, "torchvision")
    image_processor = processor.image_processor
    cases = {}
    for case in request["cases"]:
        prompt = processor.tokenizer.decode(case["input_ids"])
        assert processor.tokenizer.encode(prompt, add_special_tokens=False) == case["input_ids"]
        data = [(Path(request["images_dir"]) / name).read_bytes() for name in case["images"]]
        try:
            out = hf.process(processor, case, prompt, data)
        except Exception as error:  # noqa: BLE001 -- the refusal is the recorded result
            cases[case["name"]] = {"rejects": reason(error)}
            continue
        raw = hf.process(
            processor, {**case, "image_kwargs": {**case["image_kwargs"], **RAW}}, prompt, data
        )
        assert torch.equal(raw["input_ids"], out["input_ids"]), case["name"]
        assert torch.equal(raw["image_grid_thw"], out["image_grid_thw"]), case["name"]
        normalized = image_processor.rescale_and_normalize(
            raw["pixel_values"].permute(0, 3, 1, 2),
            True,
            image_processor.rescale_factor,
            True,
            image_processor.image_mean,
            image_processor.image_std,
        ).permute(0, 2, 3, 1)
        assert torch.equal(normalized, out["pixel_values"]), case["name"]
        cases[case["name"]] = {"output": hf.record(processor, None, raw)}
    return {
        "version": hf.transformers.__version__,
        "source": "AutoProcessor(text, images=load_image(bytes), do_rescale=False, "
        "do_normalize=False); the defaults give the processor's rescale and normalize of it",
        "processor": type(processor).__name__,
        "backend": image_processor.backend,
        "omits": [],
        "cases": cases,
    }


# frameworks/vllm.py's worker with Inkling 2's fields: bfloat16 `vision_pixels` (its
# integer values are exact in float32) and `vision_grid_thw`.
VLLM_WORKER = """
import runpy, sys
module = runpy.run_path(sys.argv[1])
sha256 = module["sha256"]


def record(self, out):
    items = out["mm_kwargs"].get("image", [])
    features = [item["vision_pixels"].data for item in items]
    offsets = []
    for placeholder in out["mm_placeholders"].get("image", []):
        (span,) = placeholder.extract_embeds_range()
        offsets.append(list(span))
    return {
        "input_ids": list(out["prompt_token_ids"]),
        "offsets": offsets,
        "image_grid_thw": [item["vision_grid_thw"].data.tolist() for item in items],
        "feature_shapes": [list(feature.shape) for feature in features],
        "feature_dtypes": [str(feature.dtype) for feature in features],
        "feature_sha256": [sha256(feature.float().numpy(), "<f4") for feature in features],
    }


module["VllmPath"].record = record
# run_path returns a copy of the module's globals; the functions read their own.
module["respond"].__globals__["SOURCE"] = (
    "vLLM MediaConnector.fetch_image on base64 data URLs, then "
    "MULTIMODAL_REGISTRY.create_processor(ModelConfig).apply on the renderer's prompt "
    "(one <|content_image|> per image); vision_pixels (bfloat16) and vision_grid_thw"
)
module["main"]()
"""


def run_vllm(request, args):
    """vLLM's worker on the renderer's prompt: each `<|unused_200054|>` after a
    `<|content_image|>` removed."""
    from frameworks import vllm

    request = copy.deepcopy(request)
    for case in request["cases"]:
        ids = case["input_ids"]
        case["input_ids"] = [
            id_
            for i, id_ in enumerate(ids)
            if not (id_ == IMAGE_PAD and i and ids[i - 1] == CONTENT_IMAGE)
        ]
    return worker([args.vllm_python, "-I", "-c", VLLM_WORKER, vllm.__file__], request)


ADAPTERS = {"hf": run_hf, "vllm": run_vllm}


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
