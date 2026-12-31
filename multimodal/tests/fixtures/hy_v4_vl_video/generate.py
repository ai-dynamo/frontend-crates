# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regenerate the HY4-VL (tencent/Hy4) video parity fixtures from two references.

Each case's media are u8 RGB noise from `noise` below (THWC for a source clip),
which the Rust test rebuilds. Both references take the whole source clip:

- `hf`: transformers' `HYV4VLProcessor` with `videos=` the clip, its
  `VideoMetadata` and the case's request kwargs. The checkpoint sets
  `do_sample_frames: false`, so HF keeps every frame unless a request samples.
  Its M-RoPE is `HYV4VLModel.get_rope_index` on the meta device.
- `vllm`: vLLM's own `HYV4VLProcessor` (`vllm/transformers_utils/processors/hy_v4.py`)
  through `MULTIMODAL_REGISTRY.create_processor(...).apply` on the token prompt,
  in a worker under `--vllm-python`. The worker first samples the clip as vLLM's
  default `opencv` loader does (`VideoMediaIO` with the case's `media_io_kwargs`,
  then `VideoBackend.compute_frames_index_to_sample` and `create_hf_metadata`), so
  only the decode is skipped. Its M-RoPE is the model class's
  `get_mrope_input_positions`.

`<case>/case.json` holds, per reference, the sampled source frames, the video grids, the
inclusive feature spans of each video, the blake3 of `pixel_values_videos` (little-endian
f32) and of the M-RoPE (little-endian i64, `[3, len]`) and its delta. The `hf` record also
holds the length and sha256 (little-endian i32) of the expanded `input_ids`. The `vllm`
record holds them in `served_bfloat16`, with the `video_timestamps`, from a second run at
the served dtype. HF writes no timestamps. `vllm_differs` names the fields where vLLM and
HF differ. The Rust test gates on `vllm`. A case with `video_budget` runs on a copy of the
checkpoint whose `video_processor` section has that budget.
`checkpoints.json` holds what every case shares: the checkpoint's files that the Rust
resolver reads, the spec that it must resolve, the target and its reason, the fields that
`hf` omits, the tokenizer's ids of each timestamp label and the provenance.

    TMPDIR=<dir> python -I -B generate.py <tencent/Hy4 dir> --vllm-python <python> [--ids <ids dir>]

`--ids` also writes each case's `input_ids` lists to `<ids dir>/<case>.json`. With
`HY4_VIDEO_IDS=<ids dir>`, the Rust test names the first id where the crate differs.

The directory needs the checkpoint's json and jinja files, not the weights. The
driver runs under transformers 5.27.0; `--vllm-python` is an environment with vLLM.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import blake3
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "..", "mm_parity"))
# Ahead of mm_parity, which has a generate.py of its own.
sys.path.insert(0, os.path.join(ROOT, "..", "gemma4_video"))
from frameworks import reason, spans  # noqa: E402
from generate import dumps  # noqa: E402

MODEL, REVISION = "tencent/Hy4", "d5189e504c89ca3bcf58a2d1b58e5a9f2ecdbe3d"
TARGET = "vllm"
TARGET_REASON = (
    "vLLM 0.35.0 is the only engine that serves Hy4. Its HYV4VLProcessor samples the clip in two "
    "steps (the loader's 32 frames, then 2 fps segment midpoints when the loader kept every frame), "
    "sizes each frame with adaptive_resize under a budget that reserves timestamp tokens, and "
    "writes a '<t seconds>' label and an image start and end around each frame. HF's "
    "HYV4VLProcessor keeps every frame, sizes them with its own smart_resize and expands the pad "
    "with no labels."
)
IMAGE_TOKEN, VIDEO_TOKEN = 120120, 120124
IMAGE_START, IMAGE_END, VIDEO_START, VIDEO_END = 120118, 120119, 120122, 120123


def tag(name):
    return f"<｜{name}:opensource｜>"


V = tag("hy_video▁start") + tag("hy_video▁pad") + tag("hy_video▁end")
I = tag("hy_image▁start") + tag("hy_image▁pad") + tag("hy_image▁end")

# media: ("video", (frames, height, width), fps) or ("image", (height, width)).
# kwargs: the request's mm_processor_kwargs, to both references. loader: the request's
# media_io_kwargs for video, which only vLLM has. video_budget: a processor_config.json
# whose video_processor section alone has this max_pixels.
CASES = {
    # 3 s at 30 fps: vLLM's loader keeps 32 frames; HF keeps all 90.
    "fps30_3s": dict(user=f"{V}Describe.", media=[("video", (90, 48, 64), 30.0)]),
    # 2.5 s at 10 fps: the loader keeps all 25 frames, so vLLM's processor samples 5 at 2 fps.
    "fps10_25f": dict(user=f"{V}Describe.", media=[("video", (25, 40, 40), 10.0)]),
    # 1 fps is below the 2 fps target: vLLM's midpoint sampler repeats a frame.
    "slow_source": dict(user=f"{V}What?", media=[("video", (4, 56, 28), 1.0)]),
    # NTSC rate and a tall frame: timestamps that are not multiples of 0.1.
    "ntsc_tall": dict(user=f"{V}Go.", media=[("video", (60, 70, 30), 30000 / 1001)]),
    # 20 fps: an odd frame's time ends in 5 at the second decimal, a rounding tie at one decimal.
    "fps20_ties": dict(user=f"{V}Describe.", media=[("video", (40, 32, 32), 20.0)]),
    # 0.2 s of frames under one 32-pixel cell: vLLM's sampler keeps its 2-frame minimum.
    "short_clip": dict(user=f"{V}Hi.", media=[("video", (6, 28, 28), 30.0)]),
    "single_frame": dict(user=f"{V}Describe.", media=[("video", (1, 64, 64), 30.0)]),
    # Full HD: the clip budget shrinks every frame.
    "full_hd": dict(user=f"{V}Describe.", media=[("video", (4, 1080, 1920), 2.0)]),
    # A strip under one cell high.
    "wide_strip": dict(user=f"{V}Describe.", media=[("video", (4, 24, 300), 2.0)]),
    # An aspect ratio of 201.
    "aspect_201": dict(user=f"{V}Describe.", media=[("video", (2, 20, 4020), 2.0)]),
    "two_videos": dict(user=f"{V}and {V}Compare.",
                       media=[("video", (8, 140, 140), 4.0), ("video", (8, 140, 112), 4.0)]),
    "video_image_video": dict(user=f"{V}then {I} and {V}Compare.",
                              media=[("video", (8, 140, 140), 4.0), ("image", (48, 80)),
                                     ("video", (8, 140, 112), 4.0)]),
    "kw_fps4": dict(user=f"{V}Describe.", media=[("video", (25, 40, 40), 10.0)],
                    kwargs={"fps": 4}),
    "kw_num_frames3": dict(user=f"{V}Describe.", media=[("video", (25, 40, 40), 10.0)],
                           kwargs={"num_frames": 3}),
    "kw_do_sample": dict(user=f"{V}Describe.", media=[("video", (90, 48, 64), 30.0)],
                         kwargs={"do_sample_frames": True}),
    "kw_second_per_grid": dict(user=f"{V}Describe.", media=[("video", (25, 40, 40), 10.0)],
                               kwargs={"second_per_grid_ts": [0.5]}),
    # A narrowed budget as vLLM's key and as HF's size.
    "kw_max_pixels": dict(user=f"{V}Sum up.", media=[("video", (16, 192, 256), 4.0)],
                          kwargs={"max_pixels": 262144}),
    "kw_size_budget": dict(user=f"{V}Sum up.", media=[("video", (16, 192, 256), 4.0)],
                           kwargs={"size": {"shortest_edge": 4096, "longest_edge": 262144}}),
    # 32 frames of one cell exceed a 16-cell budget.
    "kw_max_pixels_overflow": dict(user=f"{V}Describe.", media=[("video", (90, 48, 64), 30.0)],
                                   kwargs={"max_pixels": 16384}),
    "io_num_frames8": dict(user=f"{V}Describe.", media=[("video", (90, 48, 64), 30.0)],
                           loader={"num_frames": 8}),
    "io_fps1": dict(user=f"{V}Describe.", media=[("video", (90, 48, 64), 30.0)],
                    loader={"fps": 1}),
    # The loader keeps 1100 frames, over max_frames 1024.
    "io_over_max_frames": dict(user=f"{V}Describe.", media=[("video", (1200, 32, 32), 30.0)],
                               loader={"num_frames": 1100}),
    "video_section_budget": dict(user=f"{V}Sum up.", media=[("video", (16, 192, 256), 4.0)],
                                 video_budget=262144),
    # One frame each, so both keep the same frame: a bicubic upscale and a downscale.
    "single_strip": dict(user=f"{V}Describe.", media=[("video", (1, 24, 300), 30.0)]),
    "single_full_hd": dict(user=f"{V}Describe.", media=[("video", (1, 1080, 1920), 30.0)]),
    # 400 s at 1 fps: at bfloat16, the served dtype, a time over 256 s moves in steps of 2 s.
    "long_400s": dict(user=f"{V}Describe.", media=[("video", (400, 32, 32), 1.0)]),
}
FIELDS = ("sampled", "video_grids", "input_ids", "video_spans", "pixel_values_videos_blake3",
          "mrope_blake3", "mrope_delta")
# The fields of `summary` and `split_ids` that the Rust test does not read in `vllm`; `hf` keeps them.
VLLM_UNREAD = ("num_input_ids", "image_spans", "pixel_values_videos_shape", "input_ids_sha256")


def noise(shape, seed):
    """Byte `i` is `(((i + seed) * 2654435761) >> 20) & 255`, as in the Qwen3-VL fixtures."""
    i = np.arange(int(np.prod(shape)), dtype=np.uint64)
    return (((i + np.uint64(seed)) * np.uint64(2654435761)) >> np.uint64(20)).astype(np.uint8).reshape(shape)


def digest(array):
    return blake3.blake3(np.ascontiguousarray(array).tobytes()).hexdigest()


def media_of(name, case):
    out = []
    for k, (kind, shape, *rest) in enumerate(case["media"]):
        seed = 1000 * k + sum(name.encode())
        out.append(dict(kind=kind, shape=list(shape), seed=seed, fps=rest[0] if rest else None))
    return out


def prompt(user):
    """The chat template's generation prompt for one user turn."""
    turn = lambda role, text: tag("hy_start") + role + tag("hy_middle") + text  # noqa: E731
    return (turn("system", tag("reasoning_mode") + "reasoning_effort:high" + tag("hy_end"))
            + turn("user", user + tag("hy_end")) + turn("assistant", "<think:opensource>"))


def model_variant(model_dir, video_budget):
    """A copy of the checkpoint's processor files whose video_processor section alone has
    a narrowed clip budget."""
    if video_budget is None:
        return model_dir
    variant = tempfile.mkdtemp(prefix="hy_v4_vl_video_")
    for entry in os.listdir(model_dir):
        if entry.endswith((".json", ".jinja")):
            shutil.copy(os.path.join(model_dir, entry), variant)
    path = os.path.join(variant, "processor_config.json")
    with open(path) as f:
        config = json.load(f)
    config["video_processor"]["max_pixels"] = video_budget
    config["video_processor"]["size"]["longest_edge"] = video_budget
    with open(path, "w") as f:
        json.dump(config, f, indent=2)
    return variant


def split_ids(record):
    """Replaces each `input_ids` list of the record with its length and sha256 (little-endian
    i32), and returns the lists by the path of the part that held them."""
    lists = {}

    def walk(part, path):
        if "input_ids" in part:
            ids = lists[path] = part.pop("input_ids")
            part["num_input_ids"] = len(ids)
            part["input_ids_sha256"] = hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()
        for key, value in part.items():
            if isinstance(value, dict):
                walk(value, f"{path}.{key}")

    for column in ("vllm", "hf"):
        walk(record[column], column)
    return lists


def item_spans(ids, token, start):
    """The inclusive spans of `token` inside each item that `start` opens, one list per item."""
    items = []
    for first, last in spans(ids, token):
        index = ids[:first].count(start) - 1
        while len(items) <= index:
            items.append([])
        items[index].append([first, last])
    return items


def summary(ids, sampled, grids, pixels, positions, delta):
    return dict(sampled=sampled, input_ids=ids, num_input_ids=len(ids), video_grids=grids,
                video_spans=item_spans(ids, VIDEO_TOKEN, VIDEO_START),
                image_spans=item_spans(ids, IMAGE_TOKEN, IMAGE_START) if IMAGE_TOKEN in ids else [],
                pixel_values_videos_blake3=digest(pixels.astype("<f4")),
                pixel_values_videos_shape=list(pixels.shape),
                mrope_blake3=digest(np.asarray(positions).astype("<i8")), mrope_delta=int(delta))


def run_hf(model_dir, case, media):
    import torch
    import transformers
    from PIL import Image
    from transformers.models.hy_v4_vl import HYV4VLModel
    from transformers.video_utils import VideoMetadata

    processor = transformers.AutoProcessor.from_pretrained(model_dir)
    images = [Image.fromarray(noise((*m["shape"], 3), m["seed"])) for m in media if m["kind"] == "image"]
    videos, metadata = [], []
    for m in media:
        if m["kind"] == "video":
            videos.append(torch.from_numpy(noise((*m["shape"], 3), m["seed"])).permute(0, 3, 1, 2).contiguous())
            total = m["shape"][0]
            # transformers' own video loaders set duration = total / fps.
            metadata.append(VideoMetadata(total_num_frames=total, fps=m["fps"], duration=total / m["fps"],
                                          frames_indices=list(range(total))))
    try:
        out = processor(text=[prompt(case["user"])], images=images or None, videos=videos,
                        video_metadata=metadata, return_metadata=True, return_tensors="pt",
                        **case.get("kwargs", {}))
    except Exception as error:  # noqa: BLE001 -- the refusal is the recorded result
        return {"rejects": reason(error)}
    sampled = [[int(i) for i in meta.frames_indices] for meta in out["video_metadata"]]
    grids = out["video_grid_thw"].tolist()
    assert [g[0] for g in grids] == [len(s) for s in sampled], (grids, sampled)
    with torch.device("meta"):
        model = HYV4VLModel(transformers.AutoConfig.from_pretrained(model_dir))
    ids = out["input_ids"]
    positions, delta = model.get_rope_index(ids, out["mm_token_type_ids"],
                                            image_grid_thw=out.get("image_grid_thw"),
                                            video_grid_thw=out["video_grid_thw"],
                                            attention_mask=torch.ones_like(ids))
    record = summary(ids[0].tolist(), sampled, grids, out["pixel_values_videos"].float().numpy(),
                     positions[:, 0, :].numpy(), delta.reshape(-1)[0])
    if "image_grid_thw" in out:
        record["image_grids"] = out["image_grid_thw"].tolist()
    return record


VLLM_SETUP = """
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from vllm.model_executor.models.registry import ModelRegistry
from vllm.models.hy_v4.common.vl_model import HYV4VLForConditionalGeneration
ModelRegistry.register_model("HYV4VLForConditionalGeneration", HYV4VLForConditionalGeneration)
"""


def vllm_worker():
    """Under vLLM's interpreter: the request on stdin, the response on stdout. Without
    CUDA, vLLM 0.35.0 loads a stub for the model class, so the setup registers the real one."""
    exec(VLLM_SETUP, {})
    import importlib.metadata

    import torch
    import torchvision
    import transformers
    from vllm.config import ModelConfig
    from vllm.models.hy_v4.common.vl_model import HYV4VLForConditionalGeneration
    from vllm.multimodal import MULTIMODAL_REGISTRY
    from vllm.multimodal.inputs import MultiModalFeatureSpec
    from vllm.multimodal.media.image import ImageMediaIO
    from vllm.multimodal.media.video import VideoMediaIO
    from vllm.multimodal.processing import ProcessorInputs, TimingContext
    from vllm.multimodal.video_decoders import VideoSourceMetadata, VideoTargetMetadata
    from vllm.transformers_utils.processors import hy_v4

    request = json.load(sys.stdin)
    calls = []
    sample_frames = hy_v4.HYV4VLVideoProcessor.sample_frames

    def recording(self, metadata, *args, **kwargs):
        indices = sample_frames(self, metadata, *args, **kwargs)
        calls.append([int(i) for i in indices])
        return indices

    hy_v4.HYV4VLVideoProcessor.sample_frames = recording
    paths, resolved, cases = {}, {}, {}

    def path(model_dir, dtype):
        if (model_dir, dtype) not in paths:
            # The cache would skip the HF processor, and with it the sampler, on a repeated clip.
            config = ModelConfig(model=model_dir, dtype=dtype, mm_device_do_normalize=False,
                                 mm_processor_cache_gb=0, limit_mm_per_prompt={"image": 2, "video": 2})
            rope = object.__new__(HYV4VLForConditionalGeneration)
            rope.config = config.hf_config
            paths[model_dir, dtype] = (MULTIMODAL_REGISTRY.create_processor(config), rope)
        return paths[model_dir, dtype]

    for case in request["cases"]:
        model_dir = case["model_dir"]
        processor, rope = path(model_dir, "float32")
        if model_dir not in resolved:
            video = processor.info.get_hf_processor().video_processor
            resolved[model_dir] = {key: getattr(video, key) for key in (
                "fps", "min_frames", "max_frames", "timestamp_token_per_frame",
                "timestamp_token_reserve", "video_max_image_size", "patch_size", "merge_size")}
            resolved[model_dir]["max_pixels"] = video.size["longest_edge"]
        images, videos, loader = [], [], []
        for m in case["media"]:
            rgb = noise((*m["shape"], 3), m["seed"])
            if m["kind"] == "image":
                from PIL import Image

                images.append(Image.fromarray(rgb))
                continue
            # VideoMediaIO's own defaults: num_frames 32 unless the request sets it.
            io = VideoMediaIO(ImageMediaIO(), **case.get("loader", {}))
            total = m["shape"][0]
            source = VideoSourceMetadata(total, m["fps"], total / m["fps"])
            target = VideoTargetMetadata(num_frames=io.num_frames, fps=io.kwargs.get("fps", -1),
                                         max_duration=io.kwargs.get("max_duration", 300))
            indices = io.video_loader.compute_frames_index_to_sample(source, target)
            metadata = io.video_loader.create_hf_metadata(source=source, valid_frame_indices=indices,
                                                          video_backend="opencv")
            videos.append((rgb[indices], metadata))
            loader.append(dict(frames=[int(i) for i in indices], do_sample_frames=metadata["do_sample_frames"]))
        data = {"video": videos, **({"image": images} if images else {})}
        calls.clear()
        try:
            inputs = ProcessorInputs(case["prompt_ids"], processor.info.parse_mm_data(data),
                                     hf_processor_mm_kwargs=case.get("kwargs", {}))
            out = processor.apply(inputs, TimingContext(enabled=False))
        except Exception as error:  # noqa: BLE001 -- the refusal is the recorded result
            # vLLM's message ends with the request's data, whole frames included.
            cases[case["name"]] = {"rejects": re.sub(r" on data=.*", "", reason(error), flags=re.S)}
            continue
        # The processor samples only the clips whose loader kept every frame, in order.
        pending = iter(calls)
        sampled = [[item["frames"][i] for i in next(pending)] if item["do_sample_frames"] else item["frames"]
                   for item in loader]
        assert next(pending, None) is None, calls
        ids = list(out["prompt_token_ids"])
        specs = [MultiModalFeatureSpec(data=item, modality=modality, identifier=mm_hash, mm_position=place)
                 for modality in ("image", "video")
                 for item, mm_hash, place in zip(out["mm_kwargs"].get(modality, []),
                                                 out["mm_hashes"].get(modality, []),
                                                 out["mm_placeholders"].get(modality, []), strict=True)]
        specs.sort(key=lambda spec: spec.mm_position.offset)
        positions, delta = rope.get_mrope_input_positions(ids, specs)
        items = out["mm_kwargs"]["video"]
        pixels = np.concatenate([item["pixel_values_videos"].data.numpy() for item in items])
        grids = [item["video_grid_thw"].data.tolist() for item in items]
        stamps = [item["video_timestamps"].data for item in items]
        record = summary(ids, sampled, grids, pixels, positions.numpy(), delta)
        record["timestamp_texts"] = [[f"<{float(t):.1f} seconds>" for t in s.tolist()] for s in stamps]
        if images:
            record["image_grids"] = [item["image_grid_thw"].data.tolist() for item in out["mm_kwargs"]["image"]]
        # vLLM casts every float output of the HF processor to the model dtype, the
        # timestamps included, before it writes the labels. Hy4 serves bfloat16.
        served = path(model_dir, "bfloat16")[0].apply(inputs, TimingContext(enabled=False))
        stamps = [item["video_timestamps"].data for item in served["mm_kwargs"]["video"]]
        texts = [[f"<{float(t):.1f} seconds>" for t in s.tolist()] for s in stamps]
        record["served_bfloat16"] = dict(
            video_timestamps=[s.float().tolist() for s in stamps], timestamp_texts=texts,
            input_ids=list(served["prompt_token_ids"]))
        placeholders = [[list(span) for span in p.extract_embeds_range()] for p in out["mm_placeholders"]["video"]]
        assert placeholders == record["video_spans"], (placeholders, record["video_spans"])
        cases[case["name"]] = record
    import PIL

    json.dump({"version": importlib.metadata.version("vllm"), "resolved": resolved, "cases": cases,
               "versions": {"vllm": importlib.metadata.version("vllm"), "transformers": transformers.__version__,
                            "torch": torch.__version__, "torchvision": torchvision.__version__,
                            "pillow": PIL.__version__, "numpy": np.__version__}}, sys.stdout)


def checkpoint_files(model_dir):
    """config.json, cut to the fields a resolver reads, and processor_config.json."""
    with open(os.path.join(model_dir, "config.json")) as f:
        config = json.load(f)
    with open(os.path.join(model_dir, "processor_config.json")) as f:
        processor = json.load(f)
    ids = [k for k in config if k.endswith("_token_id") and k.split("_")[0] in ("image", "video")]
    vision = {k: config["vision_config"][k] for k in ("patch_size", "spatial_merge_size",
                                                       "temporal_patch_size", "spatial_patch_size",
                                                       "cat_extra_token")}
    return dict(config=dict(model_type=config["model_type"], **{k: config[k] for k in ids},
                            vision_config=vision),
                processor_config=processor)


def rust_spec(files, resolved):
    """The crate's spec: the image spec of hy4.json, plus the video knobs that vLLM resolved.
    vLLM builds its video processor from the image_processor section, so the video shares
    the image's patch and merge sizes."""
    config, image = files["config"], files["processor_config"]["image_processor"]
    assert (resolved["patch_size"], resolved["merge_size"]) == (image["patch_size"], image["merge_size"])
    return dict(family="hy_v4_vl", image_token_id=IMAGE_TOKEN,
                image_start_token_id=config["image_start_token_id"],
                image_end_token_id=config["image_end_token_id"],
                patch_size=image["patch_size"], merge_size=image["merge_size"],
                min_pixels=image["min_pixels"], max_pixels=image["max_pixels"],
                image_mean=image["image_mean"], image_std=image["image_std"],
                video=dict(video_token_id=config["video_token_id"],
                           video_start_token_id=config["video_start_token_id"],
                           video_end_token_id=config["video_end_token_id"],
                           **{key: resolved[key] for key in (
                               "fps", "min_frames", "max_frames", "timestamp_token_per_frame",
                               "timestamp_token_reserve", "video_max_image_size", "max_pixels")}))


def main(model_dir, vllm_python, ids_dir):
    import torch
    import torchvision
    import transformers

    tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir)
    assert tokenizer.convert_tokens_to_ids(
        [tag("hy_image▁pad"), tag("hy_video▁pad"), tag("hy_image▁start"), tag("hy_image▁end"),
         tag("hy_video▁start"), tag("hy_video▁end")]
    ) == [IMAGE_TOKEN, VIDEO_TOKEN, IMAGE_START, IMAGE_END, VIDEO_START, VIDEO_END]
    content = [{"type": "video"}, {"type": "text", "text": "Describe."}]
    rendered = tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                             add_generation_prompt=True)
    assert rendered == prompt(f"{V}Describe."), rendered
    work = []
    for name, case in CASES.items():
        media = media_of(name, case)
        work.append(dict(name=name, model_dir=model_variant(model_dir, case.get("video_budget")), media=media,
                         prompt_ids=tokenizer.encode(prompt(case["user"]), add_special_tokens=False),
                         kwargs=case.get("kwargs", {}), loader=case.get("loader", {})))
    done = subprocess.run([vllm_python, "-I", "-B", os.path.abspath(__file__), "--vllm-worker"],
                          input=json.dumps({"cases": work}), capture_output=True, text=True)
    if done.returncode:
        sys.exit(f"vLLM worker: exit {done.returncode}\n{done.stderr[-4000:]}")
    response = json.loads(done.stdout)
    files = checkpoint_files(model_dir)
    spec = rust_spec(files, response["resolved"][model_dir])
    texts = set()
    for job in work:
        name, case = job["name"], CASES[job["name"]]
        assert rust_spec(checkpoint_files(job["model_dir"]), response["resolved"][job["model_dir"]]) == spec, name
        hf = run_hf(job["model_dir"], case, job["media"])
        vllm = response["cases"][name]
        served = vllm.get("served_bfloat16", {})
        texts.update(t for stamps in vllm.pop("timestamp_texts", []) + served.pop("timestamp_texts", [])
                     for t in stamps)
        differs = (["rejects"] if ("rejects" in hf) != ("rejects" in vllm) else
                   [f for f in FIELDS if hf.get(f) != vllm.get(f)])
        budget = {"video_budget": case["video_budget"]} if "video_budget" in case else {}
        record = dict(media=job["media"], prompt_ids=job["prompt_ids"], kwargs=job["kwargs"],
                      loader=job["loader"], **budget, vllm=vllm, hf=hf, vllm_differs=differs)
        lists = split_ids(record)
        for key in VLLM_UNREAD:
            vllm.pop(key, None)
        os.makedirs(os.path.join(ROOT, name), exist_ok=True)
        with open(os.path.join(ROOT, name, "case.json"), "w") as f:
            f.write(dumps(record) + "\n")
        if ids_dir:
            os.makedirs(ids_dir, exist_ok=True)
            with open(os.path.join(ids_dir, f"{name}.json"), "w") as f:
                json.dump(lists, f)
        print(name, "vllm differs from hf in:", differs or "nothing")
    shared = dict(
        spec=spec, checkpoint=files, target=TARGET, target_reason=TARGET_REASON,
        hf_omits=["video_timestamps", "loader"],
        timestamp_ids={t: tokenizer.encode(t, add_special_tokens=False) for t in sorted(texts)},
        provenance={"generator": "multimodal/tests/fixtures/hy_v4_vl_video/generate.py",
                    "checkpoint": f"{MODEL}@{REVISION}", "vllm": response["versions"],
                    "hf": {"transformers": transformers.__version__, "torch": torch.__version__,
                           "torchvision": torchvision.__version__, "numpy": np.__version__}})
    with open(os.path.join(ROOT, "checkpoints.json"), "w") as f:
        f.write(dumps(shared) + "\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["--vllm-worker"]:
        vllm_worker()
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("model_dir")
        parser.add_argument("--vllm-python", required=True)
        parser.add_argument("--ids", help="a directory for each case's input_ids lists")
        args = parser.parse_args()
        main(args.model_dir, args.vllm_python, args.ids)
