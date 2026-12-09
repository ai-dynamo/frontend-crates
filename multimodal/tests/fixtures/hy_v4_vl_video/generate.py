# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regenerate the HY4-VL video golden fixtures from HF's processor.

Each case's media are u8 RGB noise from `noise` below (THWC for a video), which
the Rust test rebuilds. `<case>/case.json` holds what HF produces: the spec,
the media, the prompt ids, `HYV4VLProcessor.__call__`'s `input_ids`, the image
and video grids, the M-RoPE delta, and the blake3 of each stage: a resized
video's frames after `HYV4VLVideoProcessor.resize`, `pixel_values` and
`pixel_values_videos` (little-endian f32, every item in order), and
`get_rope_index`'s positions (little-endian i64, `[3, len]`).

The video processor takes the frames as given (`do_sample_frames` is off) and
resizes them with `resample=1`, LANCZOS, which torchvision runs on the uint8
frames on the CPU. The prompt names no timestamps.

The cases of `CHECKPOINTS` run each checkpoint's own processor files and name a
`model_dir` instead of a spec: `models/<name>/` holds the checkpoint's
`processor_config.json` and its `config.json` cut to the keys
`spec_from_model_dir` reads. Transformers has no `HYV4FlashProcessor`, the
class Hy4-flash names, so its cases run transformers'
`HYV4VLProcessor.from_pretrained`.

    python multimodal/tests/fixtures/hy_v4_vl_video/generate.py
"""

import json
import os
import shutil

import blake3
import numpy as np
import torch
import torchvision
import transformers
from huggingface_hub import hf_hub_download
from torchvision.transforms.v2 import functional as tvF
from transformers import AutoConfig, AutoProcessor, AutoTokenizer
from transformers.models.hy_v4_vl import (
    HYV4VLImageProcessor,
    HYV4VLModel,
    HYV4VLProcessor,
    HYV4VLVideoProcessor,
)

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL, REVISION = "tencent/Hy4", "d5189e504c89ca3bcf58a2d1b58e5a9f2ecdbe3d"
IMAGE_START, IMAGE_END, IMAGE_PAD = 120118, 120119, 120120
VIDEO_START, VIDEO_END, VIDEO_PAD = 120122, 120123, 120124


def tag(name):
    return f"<｜{name}:opensource｜>"


I = tag("hy_image▁start") + tag("hy_image▁pad") + tag("hy_image▁end")
V = tag("hy_video▁start") + tag("hy_video▁pad") + tag("hy_video▁end")


def prompt(content):
    """The chat template's generation prompt around the user turn `content`."""
    def turn(role, text):
        return tag("hy_start") + role + tag("hy_middle") + text

    return (
        turn("system", tag("reasoning_mode") + "reasoning_effort:high" + tag("hy_end"))
        + turn("user", content + tag("hy_end"))
        + turn("assistant", "<think:opensource>")
    )


# tencent/Hy4's processor settings.
IMAGE = dict(patch_size=16, merge_size=2, temporal_patch_size=1,
             min_pixels=4096, max_pixels=4194304, image_mean=[0.5] * 3, image_std=[0.5] * 3)
VIDEO = dict(patch_size=16, merge_size=2, temporal_patch_size=1, resample=1,
             size=dict(shortest_edge=4096, longest_edge=4194304),
             max_image_size=dict(longest_edge=1048576),
             image_mean=[0.5] * 3, image_std=[0.5] * 3)

# media: ("video", (frames, height, width)) or ("image", (height, width)).
CASES = {
    # LANCZOS shrinks the rows only: 3 rows of 5 cells fit 120x160 frames.
    "downscale_4f": dict(prompt=f"{V}Describe.", media=[("video", (4, 120, 160))]),
    # An image between two videos: items in placeholder order, each with its
    # own grid, and the M-RoPE of all three.
    "video_image_video": dict(prompt=f"{V}then {I} and {V}Describe.",
                              media=[("video", (3, 40, 64)), ("image", (48, 80)),
                                     ("video", (2, 32, 32))]),
}

# name: (repo, revision, cases).
CHECKPOINTS = {
    "hy4": (MODEL, REVISION, {
        "video": dict(prompt=f"{V}Describe.", media=[("video", (5, 72, 100))]),
        # The frames grow to one cell; the image keeps its size.
        "image_video": dict(prompt=f"{I}{V}Describe.",
                            media=[("image", (48, 80)), ("video", (2, 24, 40))]),
    }),
    # Hy4-flash differs only in the clip budget: Hy4's resizes these frames to 31 x 31 cells.
    "hy4_flash": ("tencent/Hy4-flash", "1e3e4005da28b6ef7f53c1298b09c8e00bfc659e", {
        "budget_4f": dict(prompt=f"{V}Describe.", media=[("video", (4, 1024, 1024))]),
    }),
}
CONFIG_KEYS = ("model_type", "image_token_id", "image_start_token_id", "image_end_token_id",
               "video_token_id")
VISION_KEYS = ("patch_size", "spatial_merge_size", "temporal_patch_size", "spatial_patch_size",
               "cat_extra_token")


def noise(shape, seed):
    """Byte `i` is `(((i + seed) * 2654435761) >> 20) & 255`, as in the fixtures README."""
    i = np.arange(int(np.prod(shape)), dtype=np.uint64)
    return (((i + np.uint64(seed)) * np.uint64(2654435761)) >> np.uint64(20)).astype(np.uint8).reshape(shape)


def digest(array):
    return blake3.blake3(np.ascontiguousarray(array).tobytes()).hexdigest()


def resized_frames(vp, frames_tchw):
    """`HYV4VLVideoProcessor.resize` alone, on the stacked uint8 frames, or
    `None` when the frames keep their size."""
    t, _, h, w = frames_tchw.shape
    th, tw = vp.smart_resize(h, w, t, factor=vp.patch_size * vp.merge_size,
                             max_pixels=vp.size["longest_edge"],
                             max_image_size=vp.max_image_size["longest_edge"])
    if (th, tw) == (h, w):
        return None
    return tvF.resize(frames_tchw, [th, tw], tvF.InterpolationMode.LANCZOS, antialias=True)


def normalize_patchify(vp, frames_thwc):
    """Fused normalize and HF's video flatten order, from resized frames:
    patches row-major, features `(C, tps, ps, ps)`."""
    mean = np.asarray(vp.image_mean, dtype=np.float32)
    std = np.asarray(vp.image_std, dtype=np.float32)
    x = (frames_thwc.astype(np.float32) - mean * np.float32(255)) / (std * np.float32(255))
    ps, tps = vp.patch_size, vp.temporal_patch_size
    t, h, w, _ = x.shape
    assert t % tps == 0
    gt, gh, gw = t // tps, h // ps, w // ps
    x = x.transpose(0, 3, 1, 2).reshape(gt, tps, 3, gh, ps, gw, ps)
    x = x.transpose(0, 3, 5, 2, 1, 4, 6)  # gt, gh, gw, C, tps, ps, ps
    return np.ascontiguousarray(x.reshape(gt * gh * gw, 3 * tps * ps * ps))


def rope_model(repo, revision):
    with torch.device("meta"):
        return HYV4VLModel(AutoConfig.from_pretrained(repo, revision=revision))


def write_model_dir(name, repo, revision):
    model_dir = os.path.join(ROOT, "models", name)
    os.makedirs(model_dir, exist_ok=True)
    shutil.copyfile(hf_hub_download(repo, "processor_config.json", revision=revision),
                    os.path.join(model_dir, "processor_config.json"))
    with open(hf_hub_download(repo, "config.json", revision=revision)) as f:
        config = json.load(f)
    trimmed = {k: config[k] for k in CONFIG_KEYS}
    trimmed["vision_config"] = {k: config["vision_config"][k] for k in VISION_KEYS}
    with open(os.path.join(model_dir, "config.json"), "w") as f:
        json.dump(trimmed, f, indent=1)
        f.write("\n")
    return f"models/{name}"


def generate(name, case, processor, model, source, tokenizer_ref):
    case_dir = os.path.join(ROOT, name)
    os.makedirs(case_dir, exist_ok=True)
    vp, tokenizer = processor.video_processor, processor.tokenizer

    images, videos, media, features = [], [], [], []
    for k, (kind, shape) in enumerate(case["media"]):
        seed = 1000 * k + sum(name.encode())
        rgb = noise((*shape, 3), seed)
        entry = dict(kind=kind, shape=list(shape), seed=seed)
        if kind == "image":
            images.append(torch.from_numpy(rgb).permute(2, 0, 1).contiguous())
            media.append(entry)
            continue
        tchw = torch.from_numpy(rgb).permute(0, 3, 1, 2).contiguous()
        videos.append(tchw)
        resized = resized_frames(vp, tchw)
        if resized is not None:
            entry["resized_blake3"] = digest(resized.permute(0, 2, 3, 1).contiguous().numpy())
            tchw = resized
        features.append(normalize_patchify(vp, tchw.permute(0, 2, 3, 1).numpy()))
        media.append(entry)

    text = prompt(case["prompt"])
    prompt_ids = tokenizer.encode(text, add_special_tokens=False)
    out = processor(text=[text], videos=videos, do_sample_frames=False, return_tensors="pt",
                    text_kwargs={"add_special_tokens": False}, **(dict(images=images) if images else {}))
    pixel_values_videos = out["pixel_values_videos"].numpy().astype(np.float32)
    assert np.array_equal(np.concatenate(features), pixel_values_videos), (
        f"{name}: the resized frames do not reproduce pixel_values_videos")

    ids = out["input_ids"]
    positions, delta = model.get_rope_index(
        ids, out["mm_token_type_ids"], image_grid_thw=out.get("image_grid_thw"),
        video_grid_thw=out["video_grid_thw"], attention_mask=torch.ones_like(ids))
    mrope = positions[:, 0, :].reshape(-1).numpy().astype("<i8")

    record = dict(
        **source, media=media, prompt_ids=prompt_ids, input_ids=ids[0].tolist(),
        image_grids=out["image_grid_thw"].tolist() if images else [],
        video_grids=out["video_grid_thw"].tolist(), mrope_delta=int(delta.reshape(-1)[0]),
        pixel_values_blake3=digest(out["pixel_values"].numpy().astype("<f4")) if images else None,
        pixel_values_videos_blake3=digest(pixel_values_videos.astype("<f4")),
        mrope_blake3=digest(mrope),
        provenance={"generator": "multimodal/tests/fixtures/hy_v4_vl_video/generate.py",
                    "tokenizer": tokenizer_ref,
                    "transformers": transformers.__version__, "torch": torch.__version__,
                    "torchvision": torchvision.__version__, "numpy": np.__version__})
    with open(os.path.join(case_dir, "case.json"), "w") as f:
        json.dump(record, f, indent=1)
        f.write("\n")


def spec():
    return dict(
        family="hy_v4_vl", image_token_id=IMAGE_PAD, image_start_token_id=IMAGE_START,
        image_end_token_id=IMAGE_END,
        **{k: IMAGE[k] for k in ("patch_size", "merge_size", "min_pixels", "max_pixels",
                                 "image_mean", "image_std")},
        resample="aten_u8",
        video=dict(video_token_id=VIDEO_PAD, max_pixels=VIDEO["size"]["longest_edge"],
                   max_image_size=VIDEO["max_image_size"]["longest_edge"], resample="lanczos",
                   image_mean=VIDEO["image_mean"], image_std=VIDEO["image_std"]))


if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    assert tokenizer.convert_tokens_to_ids(
        [tag("hy_image▁start"), tag("hy_image▁end"), tag("hy_image▁pad"),
         tag("hy_video▁start"), tag("hy_video▁end"), tag("hy_video▁pad")]
    ) == [IMAGE_START, IMAGE_END, IMAGE_PAD, VIDEO_START, VIDEO_END, VIDEO_PAD]
    model = rope_model(MODEL, REVISION)
    processor = HYV4VLProcessor(image_processor=HYV4VLImageProcessor(**IMAGE), tokenizer=tokenizer,
                                video_processor=HYV4VLVideoProcessor(**VIDEO))
    for name, case in CASES.items():
        generate(name, case, processor, model, dict(spec=spec()), f"{MODEL}@{REVISION}")
    for checkpoint, (repo, revision, cases) in CHECKPOINTS.items():
        if checkpoint == "hy4":
            processor = AutoProcessor.from_pretrained(repo, revision=revision)
        else:
            processor = HYV4VLProcessor.from_pretrained(repo, revision=revision)
        assert type(processor) is HYV4VLProcessor
        assert type(processor.video_processor) is HYV4VLVideoProcessor
        source = dict(model_dir=write_model_dir(checkpoint, repo, revision))
        for name, case in cases.items():
            generate(f"{checkpoint}_{name}", case, processor, model, source, f"{repo}@{revision}")
