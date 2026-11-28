# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Record the Muse Spark fixtures from SGLang's Python CPU path: cases.json and sizes.json.

Usage:
    CUDA_VISIBLE_DEVICES="" python generate.py [--check] <amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4 dir>

- `cases.json`: each case's chat-templated prompt, its token ids, and what
  `process_mm_data_async` returns for that prompt and the image bytes, with the
  preprocess cache off. A drawn image is a `corpus.draw` recipe, sent as PNG.
- `sizes.json`: `find_resize_target` over a sweep of image sizes.

`--check` writes nothing and fails when a committed file differs.
"""

import argparse
import asyncio
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import PIL
import torch
import transformers
from PIL import Image, ImageOps
from PIL.ExifTags import Base
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors import muse_spark_omni as muse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mm_parity"))
import generate  # noqa: E402
from corpus import IMAGES, draw, encode  # noqa: E402
from frameworks import reason, sha256  # noqa: E402
from frameworks import sglang as sglang_framework  # noqa: E402

MODEL = "amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4"
QUESTION = "What is in this image?"
# The template prints today's date unless the caller passes one.
CURRENT_DATE = "2026-11-28"
SPEC = {
    "family": "muse_spark",
    "image_token_id": 200092,
    "image_start_token_id": 200080,
    "image_end_token_id": 200081,
    "patch_size": 14,
    "merge_size": 2,
    "min_image_tokens": 1,
    "max_image_tokens": 4096,
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5],
}
TOKENS = ("<|patch|>", "<|image_start|>", "<|image_end|>")
CASES = [
    ("tie_40x40", ["rgb_40x40.png"]),
    ("below_min_1x1", ["one_1x1.png"]),
    ("rgb_100x76", ["rgb_100x76.png"]),
    ("large_800x600", ["large_800x600.jpg"]),
    ("aspect_4020x20", ["aspect_201_4020x20.png"]),
    ("tall_10x1100", ["tall_10x1100.png"]),
    ("exif6", ["exif_orientation6_64x48.jpg"]),
    ("rgba", ["alpha_noise_84x60.png"]),
    ("gray", ["gray_64x64.png"]),
    ("cmyk", ["cmyk_80x64.jpg"]),
    ("palette_trns", ["palette_transparency_70x50.png"]),
    ("webp_lossy", ["lossy_90x70.webp"]),
    ("gray16", ["gray16_40x30.png"]),
    ("two_images", ["rgb_40x40.png", "large_800x600.jpg"]),
    ("above_max_2400x1800", [{"kind": "rgb", "width": 2400, "height": 1800, "seed": 1}]),
    ("near_square_300x290", [{"kind": "rgb", "width": 300, "height": 290, "seed": 2}]),
]
EDGES = [1, 2, 13, 14, 15, 27, 28, 29, 30, 41, 42, 43, 55, 56, 57, 84, 100, 111, 112, 113]
EDGES += [200, 224, 256, 299, 300, 301, 448, 500, 512, 640, 720, 768, 800, 1000, 1024, 1080]
EDGES += [1280, 1792, 1920, 2048, 2400, 3000, 3840, 4096, 5000, 8000, 10000, 20000, 65535]
EDGES += [200000]


def processor_commit():
    """The last commit of SGLang's Muse processor, which these values come from."""
    import subprocess

    path = Path(muse.__file__)
    return subprocess.run(
        ["git", "-C", str(path.parent), "log", "-1", "--format=%h", "--abbrev=10", "--", path.name],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def revision(model_dir):
    metadata = model_dir / ".cache/huggingface/download/config.json.metadata"
    return metadata.read_text().split()[0]


class MusePath(sglang_framework.SglangPath):
    """SGLang's Muse Spark processor on the CPU, with the preprocess cache off."""

    def __init__(self, model_dir, backend):
        from sglang.srt.hf_transformers.config import get_config
        from sglang.srt.hf_transformers.processor import get_processor
        from sglang.srt.runtime_context import publish
        from sglang.srt.server_args import ServerArgs

        assert not torch.cuda.is_available(), 'run with CUDA_VISIBLE_DEVICES=""'
        server_args = ServerArgs(
            model_path=str(model_dir),
            model_impl="sglang",
            device="cpu",
            mm_feature_transport="cpu",
            mm_preprocess_cache_size_mb=0,
            image_processor_backend=backend,
        )
        publish(server_args, role="tokenizer")
        hf_config = get_config(str(model_dir), trust_remote_code=False)
        processor = get_processor(str(model_dir), image_processor_backend=backend)
        self.processor = muse.MuseSpark1xOmniMultimodalProcessor(
            hf_config, server_args, processor, None, skip_mm_pool=True
        )
        assert not self.processor.mm_preprocess_cache.enabled

    def process(self, prompt, images):
        """The text path the server takes for a chat request."""
        request = SimpleNamespace(
            video_data=None, audio_data=None, input_ids=None, rid="parity", mm_content_hashes=None
        )
        return asyncio.run(
            self.processor.process_mm_data_async(
                image_data=images, input_text=prompt, request_obj=request
            )
        )

    def check_spec(self):
        config = muse.make_preprocess_config(self.processor.hf_config.vision_config)
        resolved = {
            "family": "muse_spark",
            "image_token_id": self.processor.patch_id,
            "image_start_token_id": self.processor.image_start_id,
            "image_end_token_id": self.processor.image_end_id,
            "patch_size": config.patch_size,
            "merge_size": config.downsample_factor,
            "min_image_tokens": config.min_image_tokens,
            "max_image_tokens": config.max_image_tokens,
            "image_mean": list(config.image_mean),
            "image_std": list(config.image_std),
        }
        assert resolved == SPEC, resolved


def image_bytes(image):
    if isinstance(image, str):
        return (IMAGES / image).read_bytes()
    return encode(draw(**image), "PNG", compress_level=1)


def orientation(data):
    """Whether SGLang's loader turns the image by its EXIF orientation: `none`
    when the file has no turning tag, else `applied` or `ignored`."""
    stored = Image.open(io.BytesIO(data))
    if stored.getexif().get(Base.Orientation, 1) == 1:
        return "none"
    loaded = muse.MuseSpark1xOmniMultimodalProcessor._load_single_item(data, Modality.IMAGE)
    loaded = np.asarray(loaded)
    if np.array_equal(loaded, np.asarray(ImageOps.exif_transpose(stored).convert("RGB"))):
        return "applied"
    assert np.array_equal(loaded, np.asarray(stored.convert("RGB")))
    return "ignored"


def prompt(tokenizer, count):
    content = [{"type": "image"}] * count + [{"type": "text", "text": QUESTION}]
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        add_generation_prompt=True,
        tokenize=False,
        current_date=CURRENT_DATE,
    )
    ids = tokenizer.encode(text, add_special_tokens=False)
    assert ids.count(SPEC["image_token_id"]) == count, text
    return text, ids


def expected(output):
    ids = [int(id_) for id_ in output.input_ids]
    side = SPEC["patch_size"] * SPEC["merge_size"]
    features, offsets = [], []
    for item in output.mm_items:
        (span,) = item.offsets
        features.append(item.feature)
        offsets.append(list(span))
    counts = [end - start + 1 for start, end in offsets]
    for feature, count in zip(features, counts):
        assert feature.shape[0] == 3 and count * side * side == feature.shape[1] * feature.shape[2]
    return {
        "num_input_ids": len(ids),
        "input_ids_sha256": sha256(ids, "<i4"),
        "offsets": offsets,
        "feature_shapes": [list(feature.shape) for feature in features],
        "feature_dtypes": [str(feature.dtype).removeprefix("torch.") for feature in features],
        "feature_sha256": [sha256(feature.numpy(), "<f4") for feature in features],
        "token_counts": counts,
    }


def record(path, tokenizer):
    cases = []
    for name, images in CASES:
        data = [image_bytes(image) for image in images]
        text, ids = prompt(tokenizer, len(images))
        key = "draw" if isinstance(images[0], dict) else "images"
        case = {"name": name, key: images, "prompt": text, "input_ids": ids}
        case["decode"] = [orientation(one) for one in data]
        try:
            case["expected"] = expected(path.process(text, data))
        except Exception as error:  # noqa: BLE001 -- the refusal is the recorded result
            case["error"] = reason(error)
        cases.append(case)
    return cases


def checkpoint(model_dir):
    """config.json and processor_config.json cut to the image keys, and the image tokens."""
    config = json.loads((model_dir / "config.json").read_text())
    vision = config["vision_config"]
    processor = json.loads((model_dir / "processor_config.json").read_text())
    added = json.loads((model_dir / "tokenizer.json").read_text())["added_tokens"]
    keys = ("model_type", "image_token_id", "video_token_id", "audio_token_id")
    vision_keys = ("patch_size", "merge_size", "patch_temporal")
    return {
        "config": {key: config[key] for key in keys}
        | {"vision_config": {key: vision[key] for key in vision_keys}},
        "processor_config": {key: processor[key] for key in ("image_processor", "processor_class")},
        "added_tokens": [
            {key: token[key] for key in ("id", "content", "special")}
            for token in added
            if token["content"] in TOKENS
        ],
    }


def sizes():
    """`[width, height, target_width, target_height, token_count]` rows, and how
    many rows fall back to `_least_distance_fit`."""
    side = SPEC["patch_size"] * SPEC["merge_size"]
    pairs = [(width, height) for width in EDGES for height in EDGES]
    pairs += [(n * side + side // 2 + d,) * 2 for n in range(81) for d in (-1, 0, 1)]
    rows = []
    with mock.patch.object(muse, "_least_distance_fit", wraps=muse._least_distance_fit) as fit:
        for width, height in dict.fromkeys(pairs):
            target_h, target_w, count = muse.find_resize_target(
                height, width, side, SPEC["min_image_tokens"], SPEC["max_image_tokens"]
            )
            rows.append([width, height, target_w, target_h, count])
    lines = ",\n".join(f"    {json.dumps(row, separators=(',', ':'))}" for row in rows)
    text = f'{{\n  "spec": {json.dumps(SPEC)},\n  "rows": [\n{lines}\n  ]\n}}\n'
    return text, fit.call_count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    # SGLang pins pillow<13: Pillow 13 orders the two Lanczos passes differently.
    assert PIL.__version__.startswith("12."), f"Pillow {PIL.__version__}; SGLang pins pillow<13"
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_dir)
    path = MusePath(args.model_dir, "auto")
    path.check_spec()
    cases = record(path, tokenizer)
    path.close()
    # The default backend resizes with sglang-mm when SGLang's extension loads.
    pil = MusePath(args.model_dir, "pil")
    assert record(pil, tokenizer) == cases, "the pil backend gives other values"
    pil.close()
    sizes_text, fallbacks = sizes()
    fixture = {
        "model": MODEL,
        "revision": revision(args.model_dir),
        "sglang": processor_commit(),
        "pillow": PIL.__version__,
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
        },
        "checkpoint": checkpoint(args.model_dir),
        "spec": SPEC,
        "cases": cases,
    }
    files = {"cases.json": generate.dump(fixture), "sizes.json": sizes_text}
    print(f"size rows through _least_distance_fit: {fallbacks}")
    for case in cases:
        if "error" in case:
            print(f"refused {case['name']}: {case['error']}")
    if args.check:
        stale = [name for name, text in files.items() if (HERE / name).read_text() != text]
        assert not stale, f"differs: {stale}"
        print(f"checked {len(cases)} cases and {len(files)} files")
        return
    for name, text in files.items():
        (HERE / name).write_text(text)
    print(f"wrote {len(cases)} cases")


if __name__ == "__main__":
    main()
