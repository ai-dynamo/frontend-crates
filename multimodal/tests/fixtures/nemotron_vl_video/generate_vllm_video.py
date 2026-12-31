# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Record Nemotron 3 Nano Omni video inputs as vLLM 0.35.0 gives them to the model.

Each clip is u8 RGB noise from `noise` (THWC), which the Rust test rebuilds. A
case feeds the clip's frames at `frame_indices`, with the clip's fps, as the
decoded video and its metadata. Each column runs on the CPU:

- `vllm_cpu_normalize`, the target: `MultiModalProcessor.apply` on the token
  prompt at the case's `--video-pruning-rate`, with `mm_device_do_normalize=False`,
  which vLLM's Rust frontend forces. The processor resizes in float32 and
  normalizes to the config's dtype, bfloat16.
- `vllm`: the same with `mm_device_do_normalize` at its default (on for this
  model): `pixel_values_flat_video` is uint8. Its `model_input_blake3` is the
  bfloat16 that `FusedMMInputNorm.forward_native` makes of it in the ViT.

A vLLM cell holds the expanded ids as `[id, count]` runs, the offset, length and
`is_embed` runs of each placeholder (`null`: every position), and the kwargs
of each item by name: the field layout, `keep_on_cpu`, shape and dtype, with
the values of an integer tensor or the blake3 of a pixel tensor.
- `hf`: the checkpoint's remote-code processor (`processing.py` and
  `image_processing.py`), one video per prompt, float32.
- `sglang_profile`: SGLang d51c5aa9 `video_to_pixel_values` (PIL bicubic at
  its own frame size, `ToTensor`, `Normalize`, bfloat16), which the crate's
  `tile_rule = native_round` mirrors; it reproduces the
  `sglang_target_1024_*` goldens of the same clips.

Digests are blake3 of the little-endian bytes: u8, bfloat16 bits as `<u2`, `<f4`.

    <vLLM 0.35.0 python> generate_vllm_video.py <Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16 dir>
    <python> generate_vllm_video.py --crate

The directory holds the snapshot's json and jinja files and the remote code
(`configuration*.py`, `processing.py`, `image_processing.py`), not the weights.
A run keeps the committed `dynamo-multimodal` cells. `--crate` records them
again: it runs `tests/nemotron_omni_video.rs` with `MM_PARITY_RECORD_CRATE`.
"""

import importlib.metadata
import json
import math
import os
import subprocess
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import blake3
import numpy as np
import PIL
import torch
import transformers
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from generate_vllm import AFTER, BEFORE, digest, runs, separators  # noqa: E402

REPO, REVISION = "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16", "e5e9932441de940c9a62185c870ea5bcd4cd24e2"
FILE = "vllm_nano_omni_video.json"
CRATE = "dynamo-multimodal"
TARGET = "vllm_cpu_normalize"
TARGET_REASON = (
    "vLLM serves Nano Omni with its own processor, and its Rust frontend sets mm_device_do_normalize=False. "
    "The processor then resizes in float32 and gives bfloat16 frames, and with EVS it puts every kept "
    "<image> in the first frame group and makes the whole replacement an embedding span."
)
EVS = 0.7  # the checkpoint's `video_pruning_rate`; vLLM reads only the flag
ONE = "<video>\nDescribe it."
TWO = "<video>\n<video>\nCompare them."


def clip(width, height, total, fps, indices=None, seed=None):
    return dict(width=width, height=height, total=total, fps=fps,
                frame_indices=list(range(total)) if indices is None else indices, seed=seed)


# The clips of sglang_target_1024_{wide,portrait_odd,two_videos} (seeds and sampled frames).
WIDE = clip(160, 90, 60, 30.0, [0, 19, 39, 59], 425)
PORTRAIT = clip(96, 128, 25, 10.0, [0, 6, 12, 18, 24], 1291)
WIDE_B = clip(160, 90, 40, 25.0, [0, 19, 39], 618)
# name: (case class, user text, clips, pruning rate)
CASES = {
    "wide_upscale": ("sizes: upscale, golden frames", ONE, [WIDE], 0.0),
    "wide_upscale_evs": ("sizes, pruning", ONE, [WIDE], EVS),
    "portrait_odd": ("sizes: odd frame count, golden frames", ONE, [PORTRAIT], 0.0),
    "portrait_odd_evs": ("pruning, odd frame count", ONE, [PORTRAIT], EVS),
    "two_videos": ("two items, golden frames", TWO, [WIDE, WIDE_B], 0.0),
    "two_videos_evs": ("two items, pruning", TWO, [WIDE, WIDE_B], EVS),
    "on_target_512": ("sizes: no resize", ONE, [clip(512, 512, 31, 30.0, [0, 10, 20, 30])], 0.0),
    "downscale_720p": ("sizes: downscale", ONE, [clip(1280, 720, 100, 25.0, [0, 25, 50, 75])], 0.0),
    "rounds_down_400x252": ("sizes: the grid rounds down", ONE, [clip(400, 252, 24, 24.0, [0, 12])], 0.0),
    "thin_3760x1120": ("sizes: thin, the grid rounds down, fps 29.97", ONE, [clip(3760, 1120, 91, 29.97, [0, 45, 90])], 0.0),
    "thin_3000x10": ("sizes: more patches than the target", ONE, [clip(3000, 10, 2, 30.0)], 0.0),
    "single_frame_evs": ("pruning: one group keeps every token", ONE, [clip(640, 360, 1, 30.0)], EVS),
    "ntsc_offset_indices": ("request: fps 23.976, indices from 3", ONE,
                            [clip(360, 640, 100, 23.976, [3, 27, 51, 75, 99])], 0.0),
    "half_fps": ("request: fps 0.5", ONE, [clip(512, 288, 2, 0.5)], 0.0),
    "two_sizes": ("two items: frame sizes differ", TWO, [clip(640, 360, 4, 30.0), clip(360, 640, 4, 30.0)], 0.0),
    "reject_fps_zero": ("rejection: fps 0", ONE, [clip(512, 512, 2, 0.0)], 0.0),
    # The second `<video>` stays text.
    "extra_placeholder": ("request: more placeholders than videos", TWO, [clip(512, 512, 2, 30.0)], 0.0),
    "reject_no_placeholder": ("rejection: no placeholder", "Describe it.", [clip(512, 512, 2, 30.0)], 0.0),
    "reject_no_frames": ("rejection: no frames", ONE, [clip(512, 512, 0, 30.0)], 0.0),
}


def noise(shape, seed):
    """Byte `i` is `(((i + seed) * 2654435761) >> 20) & 255`, as in `generate.py`."""
    i = np.arange(int(np.prod(shape)), dtype=np.uint64)
    return (((i + np.uint64(seed)) * np.uint64(2654435761)) >> np.uint64(20)).astype(np.uint8).reshape(shape)


def frames_of(name, k, c):
    c["seed"] = c["seed"] if c["seed"] is not None else 1000 * k + sum(name.encode())
    return noise((c["total"], c["height"], c["width"], 3), c["seed"])[c["frame_indices"]]


def b3(tensor, dtype):
    if tensor.dtype == torch.bfloat16:
        tensor = tensor.view(torch.int16)
    return blake3.blake3(tensor.contiguous().numpy().astype(dtype).tobytes()).hexdigest()


def reason(error):
    """The innermost cause: vLLM wraps the processor's error with the request's arrays."""
    while error.__cause__ is not None:
        error = error.__cause__
    return f"{type(error).__name__}: {str(error).splitlines()[0] if str(error) else ''}"


class Vllm:
    def __init__(self, model_dir):
        from vllm.config import ModelConfig
        from vllm.multimodal import MULTIMODAL_REGISTRY

        self.model_dir, self.processors = model_dir, {}
        self.ModelConfig, self.registry = ModelConfig, MULTIMODAL_REGISTRY

    def processor(self, rate, device_normalize):
        key = (rate, device_normalize)
        if key not in self.processors:
            kwargs = {} if device_normalize else {"mm_device_do_normalize": False}
            config = self.ModelConfig(model=self.model_dir, trust_remote_code=True, video_pruning_rate=rate,
                                      limit_mm_per_prompt={"image": 0, "video": 2, "audio": 0}, **kwargs)
            assert config.multimodal_config.mm_device_do_normalize == device_normalize
            self.processors[key] = self.registry.create_processor(config)
        return self.processors[key]

    def run(self, prompt_ids, videos, rate, device_normalize):
        from vllm.multimodal.processing import ProcessorInputs, TimingContext

        p = self.processor(rate, device_normalize)
        items = p.info.parse_mm_data({"video": videos})
        return p.apply(ProcessorInputs(prompt_ids, items, hf_processor_mm_kwargs={}), TimingContext(enabled=False))


def model_input(pixels, config):
    """`FusedMMInputNorm.forward_native` on the uint8 frames: fp32 `x * w + b`, then bfloat16."""
    std = torch.tensor(config["norm_std"], dtype=torch.float32)
    weight = (1 / 255) / std
    bias = -torch.tensor(config["norm_mean"], dtype=torch.float32) / std
    p, c, h, w = pixels.shape
    x = pixels.reshape(p, c, h * w) * weight.view(1, c, 1) + bias.view(1, c, 1)
    return x.reshape(p, c, h, w).to(torch.bfloat16)


def kwarg(elem, config):
    data = elem.data
    cell = dict(layout=type(elem.field).__name__.removeprefix("MultiModal").removesuffix("Field").lower(),
                keep_on_cpu=elem.field.keep_on_cpu, shape=list(data.shape),
                dtype=str(data.dtype).removeprefix("torch."))
    if data.dtype == torch.uint8:
        cell.update(blake3=b3(data, "<u1"), model_input_blake3=b3(model_input(data, config), "<u2"))
    elif data.is_floating_point():
        cell["blake3"] = b3(data, "<u2")
    else:
        cell["values"] = data.tolist()
    return cell


def vllm_cell(out, config):
    items = [{name: kwarg(item[name], config) for name in sorted(item)} for item in out["mm_kwargs"]["video"]]
    placeholders = [[r.offset, r.length, None if r.is_embed is None else runs(r.is_embed.tolist())]
                    for r in out["mm_placeholders"]["video"]]
    return dict(ids=runs(out["prompt_token_ids"]), placeholders=placeholders, items=items)


def hf_processor(model_dir):
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    # The snapshot's `preprocessor_config.json` names `video_processing.py` for
    # AutoVideoProcessor; the processor's video path calls only the image processor.
    image = transformers.AutoImageProcessor.from_pretrained(model_dir, trust_remote_code=True)
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir)
    cls = get_class_from_dynamic_module("processing.NemotronH_Nano_Omni_Reasoning_V3Processor", model_dir,
                                        trust_remote_code=True)
    return cls(image_processor=image, tokenizer=tokenizer)


def hf_cell(hf, text, frames, c):
    from transformers.video_utils import VideoMetadata

    meta = VideoMetadata(total_num_frames=c["total"], fps=c["fps"], frames_indices=c["frame_indices"])
    out = hf(text=[text], videos=[Image.fromarray(f) for f in frames], videos_kwargs={"video_metadata": meta})
    pixels = out["pixel_values_videos"]
    return dict(ids=runs(out["input_ids"][0]), frame_size=list(pixels.shape[-2:]), shape=list(pixels.shape),
                dtype=str(pixels.dtype).removeprefix("torch."), pixels_blake3=b3(pixels, "<f4"),
                bf16_blake3=b3(pixels.to(torch.bfloat16), "<u2"))


def sglang_size(width, height, target):
    """SGLang d51c5aa9 `get_video_target_size_and_feature_size`, aspect ratio kept."""
    aspect = width / max(height, 1)
    ph = max(round(math.sqrt(target / aspect)), 1)
    pw = max(round(math.sqrt(target * aspect)), 1)
    ph_up, pw_up = ph + ph % 2, pw + pw % 2
    if ph_up * pw_up <= target:
        return pw_up * 16, ph_up * 16
    return max(2, pw - pw % 2) * 16, max(2, ph - ph % 2) * 16


def sglang_cell(frames, c, config, target):
    w, h = sglang_size(c["width"], c["height"], target)
    mean = torch.tensor(config["norm_mean"]).view(1, 3, 1, 1)
    std = torch.tensor(config["norm_std"]).view(1, 3, 1, 1)
    resized = np.stack([np.asarray(Image.fromarray(f).resize((w, h), Image.BICUBIC)) for f in frames])
    x = torch.from_numpy(resized).permute(0, 3, 1, 2).float().div(255)
    return dict(frame_size=[h, w], pixels_blake3=b3(((x - mean) / std).to(torch.bfloat16), "<u2"))


def prompt_texts(tokenizer, prompt_ids, clips, rate, temporal):
    """The prompt's text, each replacement's ids and text, and the tokenizer's ids
    for each text the crate encodes, as `generate_vllm.py` records them."""
    encode = lambda s: tokenizer.encode(s, add_special_tokens=False)
    prompt_text = tokenizer.decode(prompt_ids)
    spans = prompt_text.split("<video>", len(clips))
    markers = [tokenizer.convert_tokens_to_ids(t) for t in ("<img>", "<image>", "</img>")]
    texts, replacements, decoded = ["<video>"], [], []
    for c in clips:
        labels = separators(c["frame_indices"], c["fps"], temporal)
        texts += labels
        ids = []
        for group, label in enumerate(labels):
            ids += encode(label) + [markers[0]] + [markers[1]] * (group == 0 or rate == 0.0) + [markers[2]]
        replacements.append(tokenizer.decode(ids))
        decoded.append([ids, replacements[-1]])
    for index, span in enumerate(spans):
        before = replacements[index - 1] if index else ""
        texts.append(before + span + (replacements[index] if index + 1 < len(spans) else ""))
    return dict(prompt_text=prompt_text, decoded=decoded, texts={s: encode(s) for s in texts})


def write(fixture):
    head = json.dumps({k: v for k, v in fixture.items() if k != "cases"}, indent=1)[:-2]
    with open(os.path.join(ROOT, FILE), "w") as f:
        f.write(head + ',\n "cases": [\n' + ",\n".join(json.dumps(case) for case in fixture["cases"]) + "\n ]\n}\n")


def record_crate():
    """The crate's cells, as `tests/nemotron_omni_video.rs` computes them against the target."""
    with tempfile.TemporaryDirectory() as out:
        command = ["cargo", "test", "-p", "dynamo-multimodal", "--test", "nemotron_omni_video", "--locked"]
        if subprocess.run(command, cwd=ROOT, env={**os.environ, "MM_PARITY_RECORD_CRATE": out}).returncode:
            print("tests/nemotron_omni_video.rs fails; the column records the crate as it is", file=sys.stderr)
        crate = json.load(open(os.path.join(out, FILE)))
    fixture = json.load(open(os.path.join(ROOT, FILE)))
    fixture[CRATE] = {"version": crate["version"], "source": "tests/nemotron_omni_video.rs through the public API"}
    for case in fixture["cases"]:
        case[CRATE] = crate["cases"][case["name"]]
    write(fixture)


def main(model_dir):
    config = json.load(open(os.path.join(model_dir, "config.json")))
    committed = os.path.join(ROOT, FILE)
    committed = json.load(open(committed)) if os.path.exists(committed) else {"cases": []}
    crate_cells = {case["name"]: case[CRATE] for case in committed["cases"] if CRATE in case}
    vision = config["vision_config"]
    video = {k: vision[k] for k in ("video_temporal_patch_size", "video_target_num_patches",
                                    "video_maintain_aspect_ratio")}
    vllm, hf = Vllm(model_dir), hf_processor(model_dir)
    tokenizer = vllm.processor(0.0, True).info.get_tokenizer()
    cases = []
    for name, (kind, user, clips, rate) in CASES.items():
        text = BEFORE + user + AFTER
        prompt_ids = tokenizer.encode(text, add_special_tokens=False)
        clips = [dict(c) for c in clips]
        frames = [frames_of(name, k, c) for k, c in enumerate(clips)]
        videos = [(f, {"fps": c["fps"], "frames_indices": c["frame_indices"], "total_num_frames": c["total"],
                       "duration": c["total"] / c["fps"] if c["fps"] else 0.0}) for f, c in zip(frames, clips)]
        case = dict(name=name, kind=kind, pruning_rate=rate,
                    videos=[dict(shape=[c["total"], c["height"], c["width"]], seed=c["seed"],
                                 frame_indices=c["frame_indices"], fps=c["fps"]) for c in clips],
                    prompt_ids=prompt_ids)
        for column, device_normalize in (("vllm", True), ("vllm_cpu_normalize", False)):
            try:
                out = vllm.run(prompt_ids, videos, rate, device_normalize)
                case[column] = vllm_cell(out, config)
            except Exception as error:  # noqa: BLE001 -- the refusal is the recorded result
                case[column] = {"rejects": reason(error)}
        if len(clips) != 1:
            case["hf"] = {"n/a": "the processor takes one video per prompt"}
        else:
            try:
                case["hf"] = hf_cell(hf, text, frames[0], clips[0])
            except Exception as error:  # noqa: BLE001 -- the refusal is the recorded result
                case["hf"] = {"rejects": reason(error)}
        if "items" in case[TARGET]:
            case["sglang_profile"] = [sglang_cell(f, c, config, video["video_target_num_patches"])
                                      for f, c in zip(frames, clips)]
        # The frame labels need each clip's fps.
        if all(c["fps"] for c in clips):
            case.update(prompt_texts(tokenizer, prompt_ids, clips, rate, video["video_temporal_patch_size"]))
        if name in crate_cells:
            case[CRATE] = crate_cells[name]
        cases.append(case)
        print(name, json.dumps({k: case[k] for k in (TARGET, "hf") if k in case})[:400])
    versions = {p: importlib.metadata.version(p) for p in ("vllm", "torch", "transformers", "numpy", "pillow")}
    fixture = {
        "source": f"vLLM {versions['vllm']} MultiModalProcessor.apply on the token prompt, CPU",
        "checkpoint": f"{REPO}@{REVISION}",
        "versions": versions,
        "torch_cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "target": TARGET,
        "target_reason": TARGET_REASON,
        "sha256": {n: digest(os.path.join(model_dir, n)) for n in
                   ("config.json", "tokenizer.json", "preprocessor_config.json", "processing.py",
                    "image_processing.py")},
        "video": video,
        "norm": {"mean": config["norm_mean"], "std": config["norm_std"]},
        **({CRATE: committed[CRATE]} if CRATE in committed else {}),
        "cases": cases,
    }
    write(fixture)


if __name__ == "__main__":
    record_crate() if sys.argv[1] == "--crate" else main(sys.argv[1])
