# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""HY4-VL (`hy_v4_vl`) images: one case per decode form at the shipped pixel
bounds, sizes from one pixel to the aspect ratio limit of 200, request pixel
bounds, two images, the PIL backend, and the inputs both sides refuse. The
crate follows vLLM, which ignores a request's `size` and the PIL backend, so
those cases give the crate the checkpoint's bounds and the torchvision resize. The
prompt is the chat template's. An image is its `[h * w, 768]` slice of
`pixel_values` and takes `rows * (cols + 1)` placeholders: each merged row
ends with a newline token. The baseline's M-RoPE is `HYV4VLModel.get_rope_index`
on a model without weights, which reads `mm_token_type_ids`, so `hf` runs
through `run_hf`. Without CUDA, vLLM 0.35.0 loads a stub for the model class,
so `vllm` runs through `run_vllm`, which registers the real class."""

import functools
import json
from pathlib import Path

import torch
import transformers
from transformers.models.hy_v4_vl import HYV4VLModel

from frameworks import hf, reason, sha256, worker

FILE = "hy4.json"
TARGET = "vllm"
TARGET_REASON = (
    "vLLM 0.35.0 is the only engine that serves Hy4. It puts an image with alpha over white, "
    "replaces a request's size with the checkpoint's pixel bounds, and has no PIL backend."
)
ID_MAP = {}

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
# Sources whose transparency color `load_image` keeps in `info`: the image
# processor's `convert_to_rgb` paints each pixel of that color white.
TRANSPARENCY = [
    "gray_trns_64x48.png",
    "gray4_trns_64x48.png",
    "bilevel_trns_64x48.png",
    "gray16_trns_40x30.png",
    "rgb_trns_64x48.png",
    "rgb48_trns_40x30.png",
    "palette_trns_newline_40x30.png",
    "two_controls_40x30.gif",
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
# Upscales to the pixel minimum, sizes that round to whole 32-pixel cells, a
# strip that rounds to no cell, and the aspect ratios over 200 that both refuse.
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
# HF's `size`: `shortest_edge` is min_pixels, `longest_edge` is max_pixels.
BOUNDS = [
    ("large_800x600.jpg max_pixels 65536", "large_800x600.jpg", (4096, 65536)),
    ("rgb_2048x1536.png max_pixels 1003520", "rgb_2048x1536.png", (4096, 1003520)),
    ("wide_300x24.png max_pixels 4096", "wide_300x24.png", (1024, 4096)),
    ("rgb_96x80.png min_pixels 262144", "rgb_96x80.png", (262144, 4194304)),
]
# The min_pixels and max_pixels keys, which vLLM also honors.
KEY_BOUNDS = [("large_800x600.jpg pixel keys 65536", "large_800x600.jpg", (4096, 65536))]
PIL = [
    "rgb_333x251.jpg",
    "rgba_80x60.png",
    "transparent_56x56.gif",
    "gray16_40x30.png",
    "one_1x1.png",
    "large_800x600.jpg",
    "rgb_2048x1536.png",
    "tall_10x1100.png",
]
PIL_MULTI = ("two images pil", ["rgb_96x80.png", "tall_10x1100.png"])
PIL_BOUNDS = [("large_800x600.jpg pil max_pixels 65536", "large_800x600.jpg", (4096, 65536))]
REJECTED = ["truncated_96x80.png", "garbage.bin"]
CRATE = {
    name: {"rust_error": "InvalidInput"}
    for name in [
        *REJECTED,
        "thin_640x3.png",
        "tall_2x1000.png",
        "thin_3080x1.png",
        "aspect_201_4020x20.png",
    ]
}
CRATE.update(
    {name: {"rust_error": "Unsupported", "known_gap": gap} for name, gap in GATED.items()}
)


def prompt(images):
    """The chat template's generation prompt: one image block per image, then "Describe."."""
    tag = lambda name: f"<｜{name}:opensource｜>"  # noqa: E731
    turn = lambda role, text: tag("hy_start") + role + tag("hy_middle") + text  # noqa: E731
    image = tag("hy_image▁start") + tag("hy_image▁pad") + tag("hy_image▁end")
    return (
        turn("system", tag("reasoning_mode") + "reasoning_effort:high" + tag("hy_end"))
        + turn("user", image * images + "Describe." + tag("hy_end"))
        + turn("assistant", "<think:opensource>")
    )


def spec_shared(model_dir, load=hf.processor):
    """The spec fields of every case: the ids from `config.json`, the knobs
    from the image processor."""
    config = json.loads((Path(model_dir) / "config.json").read_text())
    image_processor = load(model_dir, "torchvision").image_processor
    assert image_processor.do_resize and image_processor.do_rescale
    assert image_processor.do_normalize and image_processor.rescale_factor == 1 / 255
    assert image_processor.temporal_patch_size == 1
    return {
        "family": "hy_v4_vl",
        "image_token_id": config["image_token_id"],
        "image_start_token_id": config["image_start_token_id"],
        "image_end_token_id": config["image_end_token_id"],
        "patch_size": image_processor.patch_size,
        "merge_size": image_processor.merge_size,
        "image_mean": [float(x) for x in image_processor.image_mean],
        "image_std": [float(x) for x in image_processor.image_std],
    }


def cases(model_dir, load=hf.processor):
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir)
    for images in (1, 2):
        content = [{"type": "image"}] * images + [{"type": "text", "text": "Describe."}]
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
        )
        assert rendered == prompt(images), rendered
    size = load(model_dir, "torchvision").image_processor.size
    shipped = (size.shortest_edge, size.longest_edge)

    def case(name, images, backend="torchvision", bounds=None, keys=False):
        min_pixels, max_pixels = bounds or shipped
        kwargs = (
            {"min_pixels": min_pixels, "max_pixels": max_pixels}
            if keys
            else {"size": {"shortest_edge": min_pixels, "longest_edge": max_pixels}}
        )
        honored = keys or TARGET == "hf"
        return {
            "name": name,
            "images": images,
            "backend": backend,
            "image_kwargs": {} if bounds is None else kwargs,
            "spec": {
                "min_pixels": min_pixels if honored else shipped[0],
                "max_pixels": max_pixels if honored else shipped[1],
                "resample": "pil" if backend == "pil" and TARGET == "hf" else "aten_u8",
            },
            "input_ids": tokenizer.encode(prompt(len(images)), add_special_tokens=False),
        }

    for name in FORMATS + TRANSPARENCY + list(GATED) + SIZES:
        yield case(name, [name])
    yield case(*MULTI)
    for name, image, bounds in BOUNDS:
        yield case(name, [image], bounds=bounds)
    for name, image, bounds in KEY_BOUNDS:
        yield case(name, [image], bounds=bounds, keys=True)
    for name in PIL:
        yield case(f"{name} pil", [name], "pil")
    yield case(*PIL_MULTI, "pil")
    for name, image, bounds in PIL_BOUNDS:
        yield case(name, [image], "pil", bounds)
    for name in REJECTED:
        yield case(name, [name])


def request(case):
    """The case as a framework runs it: the backend, the pixel bounds and the prompt text."""
    return {
        "backend": case["backend"],
        "image_kwargs": case["image_kwargs"],
        "text": prompt(len(case["images"])),
    }


def rope_model(model_dir):
    """`HYV4VLModel` on the meta device. `get_rope_index` reads only
    `vision_config.spatial_merge_size` of its config."""
    with torch.device("meta"):
        return HYV4VLModel(transformers.AutoConfig.from_pretrained(model_dir))


SOURCE = (
    "AutoProcessor(text, images=load_image(bytes)), the prompt without added special tokens, "
    "and HYV4VLModel.get_rope_index on the meta device"
)


def run_hf(request, args, load=hf.processor, rope=rope_model, source=SOURCE):
    model_dir = request["model_dir"]
    model = rope(model_dir)
    load = functools.cache(load)
    cases = {}
    for case in request["cases"]:
        processor = load(model_dir, case["backend"])
        ids = processor.tokenizer.encode(case["text"], add_special_tokens=False)
        assert ids == case["input_ids"], case["name"]
        data = [(Path(request["images_dir"]) / name).read_bytes() for name in case["images"]]
        try:
            out = hf.process(processor, case, case["text"], data)
        except Exception as error:  # noqa: BLE001 -- the refusal is the recorded result
            cases[case["name"]] = {"rejects": reason(error)}
            continue
        output = hf.record(processor, None, out)
        ids = out["input_ids"]
        positions, delta = model.get_rope_index(
            ids,
            out["mm_token_type_ids"],
            image_grid_thw=out["image_grid_thw"],
            attention_mask=torch.ones_like(ids),
        )
        output["mrope_sha256"] = sha256(positions[:, 0, :], "<i8")
        output["mrope_delta"] = int(delta.reshape(-1)[0])
        cases[case["name"]] = {"output": output}
    default = load(model_dir, "torchvision")
    return {
        "version": transformers.__version__,
        "source": source,
        "processor": type(default).__name__,
        "backend": default.image_processor.backend,
        "omits": [],
        "cases": cases,
    }


# vLLM's model package loads a stub class without CUDA; the worker runs on the CPU.
VLLM_WORKER = """
import os, runpy, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from vllm.model_executor.models.registry import ModelRegistry
from vllm.models.hy_v4.common.vl_model import HYV4VLForConditionalGeneration
ModelRegistry.register_model("HYV4VLForConditionalGeneration", HYV4VLForConditionalGeneration)
runpy.run_path(sys.argv[1], run_name="__main__")
"""


def run_vllm(request, args):
    """frameworks/vllm.py's worker with the real model classes registered."""
    from frameworks import vllm

    return worker([args.vllm_python, "-I", "-c", VLLM_WORKER, vllm.__file__], request)


ADAPTERS = {"hf": run_hf, "vllm": run_vllm}
