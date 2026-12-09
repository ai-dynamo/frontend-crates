# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Step3-VL (`step3_vl`): one case per decode form, sizes that take each window
rule of `ImagePatcher` (no window, the short side, 504, and the short side above
a ratio of 4), crops past the bottom edge, the black square pad and the 3024 cap,
two images in one placeholder run, and the inputs both sides refuse. The
baseline is the checkpoint's remote-code `Step3VLProcessor`, which
`frameworks/hf.py` cannot load, so `ADAPTERS` runs it. The processor takes no
image kwargs, so no case of this table sets one. The table `vllm` gates
`sizing = vllm`."""

import io
from pathlib import Path
from types import SimpleNamespace

import transformers
from PIL import Image
from transformers.image_utils import load_image

from frameworks import reason, sha256, spans

FILE = "step3.json"
TARGET = "hf"
ID_MAP = {}
# Each image is its global view `[1, 3, 728, 728]`, its `[n, 3, 504, 504]` crops,
# `n` and the crops' newline flags, and one feature run per crop and one for the
# global view.
FIELDS = (
    "item_offsets",
    "feature_shapes",
    "feature_sha256",
    "patch_pixel_values_sha256",
    "num_patches",
    "patch_newline_mask",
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
    "gray_alpha_noise_84x60.png",
]
# No window at a ratio up to 1.5 (one pixel, 512x512, 300x200, a long side of
# exactly 728); the short side as window up to 728 (3x5, 728x400); 504-pixel
# windows that stretch the image (800x600, 2048x1536) or run past its bottom
# edge (1000x300); the short side above a ratio of 4 (1000x200); the black square
# pad (10x1100, 728x20, 640x3); the pad then the 3024 cap (3080x1); the cap alone,
# to a fractional side (6048x1001); and an EXIF rotation that turns two columns
# into two rows.
SIZES = [
    "one_1x1.png",
    "tiny_10x10.png",
    "on_tile_512x512.png",
    "rgb_3x5.png",
    "rgb_300x200.png",
    "wide_728x400.png",
    "wide_728x20.png",
    "large_800x600.jpg",
    "wide_1000x300.png",
    "wide_1000x200.png",
    "rgb_2048x1536.png",
    "tall_10x1100.png",
    "thin_640x3.png",
    "thin_3080x1.png",
    "rgb_6048x1001.png",
    "exif_orientation6_1000x600.jpg",
]
# Two placeholders side by side: no crops, then two.
MULTI = ("two images", ["rgb_96x80.png", "large_800x600.jpg"])
# A truncated file and bytes that are no image.
REJECTED = ["truncated_96x80.png", "garbage.bin"]
CRATE = {name: {"rust_error": "InvalidInput"} for name in REJECTED}
SOURCE = "the checkpoint's remote-code Step3VLProcessor(text, images=load_image(bytes))"
# The chat template's prompt by image count, for the checkpoint that `cases` read last.
PROMPTS = {}
# The markers of one image's expansion, which ends at <im_end>.
MARKERS = ("<im_start>", "<im_end>", "<patch_start>", "<patch_end>", "<patch_newline>")


def load(model_dir):
    return transformers.AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)


def prompt(processor, images):
    """The chat template's prompt: one `<im_patch>` per image, then the text."""
    content = [{"type": "image"}] * images + [{"type": "text", "text": "Describe."}]
    messages = [{"role": "user", "content": content}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def ids(processor):
    convert = processor.tokenizer.convert_tokens_to_ids
    return {token: convert(token) for token in ("<im_patch>", *MARKERS)}


def collapse(input_ids, tokens):
    """The prompt before expansion: each image's expansion as one `<im_patch>`."""
    expansion = set(tokens.values())
    out = []
    for id_ in input_ids:
        if id_ == tokens["<im_end>"]:
            out.append(tokens["<im_patch>"])
        elif id_ not in expansion:
            out.append(id_)
    return out


def spec_shared(model_dir):
    tokens = ids(load(model_dir))
    return {
        "family": "step3_vl",
        "image_token_id": tokens["<im_patch>"],
        "image_start_token_id": tokens["<im_start>"],
        "image_end_token_id": tokens["<im_end>"],
        "patch_start_token_id": tokens["<patch_start>"],
        "patch_end_token_id": tokens["<patch_end>"],
        "patch_newline_token_id": tokens["<patch_newline>"],
    }


def table_cases(model_dir, names, extra=()):
    PROMPTS.clear()
    processor = load(model_dir)

    def case(name, images, spec=None):
        text = PROMPTS.setdefault(len(images), prompt(processor, len(images)))
        return {
            "name": name,
            "images": images,
            "spec": spec or {},
            "input_ids": processor.tokenizer(text)["input_ids"],
        }

    for name in names:
        yield case(name, [name])
    yield case(*MULTI)
    for args in extra:
        yield case(*args)
    for name in REJECTED:
        yield case(name, [name])


def cases(model_dir):
    return table_cases(model_dir, FORMATS + SIZES)


def request(case):
    """The case as a framework runs it: the prompt text, and the case's spec as
    vLLM's per-request `mm_processor_kwargs`."""
    return {
        "backend": "torchvision",
        "image_kwargs": dict(case["spec"]),
        "text": PROMPTS[len(case["images"])],
    }


def run_hf(request, args):
    processor = load(request["model_dir"])
    tokens = ids(processor)
    cases = {}
    for case in request["cases"]:
        data = [(Path(request["images_dir"]) / name).read_bytes() for name in case["images"]]
        try:
            images = [load_image(Image.open(io.BytesIO(image))) for image in data]
            out = processor(case["text"], images, return_tensors="pt")
        except Exception as error:  # noqa: BLE001 -- the refusal is the recorded result
            cases[case["name"]] = {"rejects": reason(error)}
            continue
        input_ids = out["input_ids"][0].tolist()
        assert collapse(input_ids, tokens) == case["input_ids"], case["name"]
        counts = [int(n) for n in out["num_patches"]]
        pixel_values = out["pixel_values"].float().numpy()
        patches = out["patch_pixel_values"].float().numpy() if "patch_pixel_values" in out else None
        newlines = out["patch_newline_mask"].tolist() if "patch_newline_mask" in out else []
        runs = iter(spans(input_ids, tokens["<im_patch>"]))
        item_offsets, patch_digests, masks, start = [], [], [], 0
        for count in counts:
            item_offsets.append([next(runs) for _ in range(count + 1)])
            crops = patches[start : start + count] if count else []
            patch_digests.append(sha256(crops, "<f4"))
            masks.append([int(flag) for flag in newlines[start : start + count]])
            start += count
        assert next(runs, None) is None, case["name"]
        features = [pixel_values[i : i + 1] for i in range(len(images))]
        cases[case["name"]] = {
            "output": {
                "input_ids": input_ids,
                "item_offsets": item_offsets,
                "feature_shapes": [list(feature.shape) for feature in features],
                "feature_sha256": [sha256(feature, "<f4") for feature in features],
                "patch_pixel_values_sha256": patch_digests,
                "num_patches": [[count] for count in counts],
                "patch_newline_mask": masks,
                "mrope_sha256": None,
                "mrope_delta": None,
            }
        }
    return {
        "version": transformers.__version__,
        "source": SOURCE,
        "processor": "Step3VLProcessor",
        "backend": "Step3VisionProcessor",
        "decode": "transformers.image_utils.load_image",
        "omits": [],
        "cases": cases,
    }


ADAPTERS = {"hf": run_hf}

# vLLM's port, for `sizing = vllm`, on Step-3.7-Flash, whose model card serves it
# on vLLM: the sizes, two images, crops that the request turns off, and the
# refusals. The decode forms stay in the table above, because vLLM's loader
# composites alpha onto white.
NO_PATCHES = ("no patches", ["large_800x600.jpg"], {"enable_patch": False})

vllm = SimpleNamespace(
    FILE="step-3.7-flash.json",
    TARGET="vllm",
    TARGET_REASON="vLLM gives a long side of exactly 728 the rule of the longer sides "
    "and reads enable_patch; Step-5-Preview ships no processor, so vLLM's port is its only one.",
    ID_MAP=ID_MAP,
    FIELDS=FIELDS,
    CRATE=CRATE,
    cases=lambda model_dir: table_cases(model_dir, SIZES, [NO_PATCHES]),
    request=request,
    spec_shared=lambda model_dir: {**spec_shared(model_dir), "sizing": "vllm"},
    ADAPTERS=ADAPTERS,
)
