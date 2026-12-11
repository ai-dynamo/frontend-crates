# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regenerate the Gemma 4 video parity fixtures from two references.

Each case's media are u8 RGB noise from `noise` below (THWC for a source clip),
which the Rust test rebuilds. Each reference takes the whole source clip and
samples it itself:

- `hf`: transformers' `Gemma4Processor` with `videos=` the clip and its
  `VideoMetadata`, and the case's request options as processor kwargs.
- `vllm`: vLLM's default video loader (`MediaConnector.fetch_video` with the
  case's `num_frames` and `fps` as `media_io_kwargs`) on a decoder that
  serves the same frames, then its Gemma 4 processor with
  `mm_device_do_normalize` off, so the host computes the f32 values that the
  device computes from the uint8 values.

`<case>/case.json` holds, per reference, the sampled source frames of each
video, the blake3 of the expanded `input_ids` (little-endian i32), the
inclusive span of each frame's `<|video|>` tokens, and the blake3 of
`pixel_values_videos` (little-endian f32) and of the video position ids
(little-endian i64), or the refusal.
`checkpoints.json` holds the files that the Rust resolver reads of each
checkpoint and the spec that it must resolve. The Rust test gates on both.

    python multimodal/tests/fixtures/gemma4_video/generate.py --vllm-python <python with vLLM> \\
        <google/gemma-4-31B-it dir> [<another gemma4 checkpoint dir>...]

The directories need the checkpoint's json files, not the weights.
"""

import argparse
import base64
import json
import os
import subprocess
import sys
import tempfile

import blake3
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "..", "mm_parity"))
from frameworks import reason, spans  # noqa: E402

V, I = "<|video|>", "<|image|>"
VIDEO_TOKEN = 258884

# media: ("video", (frames, height, width), fps) or ("image", (height, width)).
# `request`: the request's video options; `max_soft_tokens` is the video budget.
CASES = {
    "landscape": dict(content=f"{V}Describe.", media=[("video", (90, 72, 128), 30.0)]),
    "tiny": dict(content=f"{V}Describe.", media=[("video", (40, 6, 10), 25.0)]),
    # The short side rounds to no window: one 48-pixel row.
    "strip": dict(content=f"{V}Describe.", media=[("video", (34, 3, 300), 30.0)]),
    # Above the 70-window budget: the frames scale down.
    "budget_bound": dict(content=f"{V}Describe.", media=[("video", (36, 360, 640), 30.0)]),
    # 10 x 7 windows, the whole budget: no resize.
    "on_budget": dict(content=f"{V}Describe.", media=[("video", (40, 336, 480), 20.0)]),
    # Exactly num_frames: every frame.
    "exact_32": dict(content=f"{V}Describe.", media=[("video", (32, 64, 48), 16.0)]),
    # Fewer than num_frames: transformers refuses; vLLM keeps every frame.
    "short_clip": dict(content=f"{V}Describe.", media=[("video", (10, 48, 64), 25.0)]),
    # 80 s: timestamps past a minute.
    "long_clip": dict(content=f"{V}Describe.", media=[("video", (2000, 24, 40), 25.0)]),
    # NTSC rate, and text glued to the placeholder.
    "ntsc_glued": dict(content=f"Watch {V}now.", media=[("video", (75, 54, 96), 30000 / 1001)]),
    "two_videos": dict(content=f"{V}{V}Compare.",
                       media=[("video", (50, 64, 96), 25.0), ("video", (33, 96, 64), 30.0)]),
    "video_and_image": dict(content=f"{I}\n{V}Compare.",
                            media=[("image", (48, 80)), ("video", (34, 64, 64), 30.0)]),
    "num_frames_8": dict(content=f"{V}Describe.", media=[("video", (90, 72, 128), 30.0)],
                         request={"num_frames": 8}),
    # More frames than the clip has.
    "num_frames_40": dict(content=f"{V}Describe.", media=[("video", (34, 48, 64), 30.0)],
                          request={"num_frames": 40}),
    "fps_1": dict(content=f"{V}Describe.", media=[("video", (90, 72, 128), 30.0)],
                  request={"fps": 1.0}),
    "max_soft_tokens_280": dict(content=f"{V}Describe.", media=[("video", (90, 72, 128), 30.0)],
                                request={"max_soft_tokens": 280}),
}


def prompt(case):
    """The chat template's user turn, as the mm_parity Gemma 4 table writes it."""
    return f"<bos><|turn>user\n{case['content']}<turn|>\n<|turn>model\n"


def noise(shape, seed):
    """Byte `i` is `(((i + seed) * 2654435761) >> 20) & 255`, as in the Qwen3-VL fixtures."""
    i = np.arange(int(np.prod(shape)), dtype=np.uint64)
    return (((i + np.uint64(seed)) * np.uint64(2654435761)) >> np.uint64(20)).astype(np.uint8).reshape(shape)


def digest(array, dtype):
    return blake3.blake3(np.ascontiguousarray(array, dtype=dtype).tobytes()).hexdigest()


def media_of(name, case):
    out = []
    for k, (kind, shape, *rest) in enumerate(case["media"]):
        seed = 1000 * k + sum(name.encode())
        out.append(dict(kind=kind, shape=list(shape), seed=seed, fps=rest[0] if rest else None,
                        rgb=noise((*shape, 3), seed)))
    return out


def dumps(value, indent=""):
    """JSON with one key per line and each list without objects on one line."""
    if isinstance(value, dict) and value:
        items = [f"{indent} {json.dumps(k)}: {dumps(v, indent + ' ')}" for k, v in value.items()]
        return "{\n" + ",\n".join(items) + f"\n{indent}}}"
    if isinstance(value, list) and any(isinstance(v, dict) for v in value):
        items = [f"{indent} {dumps(v, indent + ' ')}" for v in value]
        return "[\n" + ",\n".join(items) + f"\n{indent}]"
    return json.dumps(value)


def summary(ids, sampled, pixels, positions):
    return dict(sampled=sampled, input_ids_blake3=digest(ids, "<i4"), video_spans=spans(ids, VIDEO_TOKEN),
                pixel_values_videos_shape=list(pixels.shape),
                pixel_values_videos_blake3=digest(pixels, "<f4"),
                video_position_ids_blake3=digest(positions, "<i8"))


def run_hf(processor, case, media):
    import torch
    from PIL import Image
    from transformers.video_utils import VideoMetadata

    images = [Image.fromarray(m["rgb"]) for m in media if m["kind"] == "image"]
    videos, metadata = [], []
    for m in media:
        if m["kind"] == "video":
            videos.append(torch.from_numpy(m["rgb"]).permute(0, 3, 1, 2).contiguous())
            total = m["shape"][0]
            metadata.append(VideoMetadata(total_num_frames=total, fps=m["fps"], duration=total / m["fps"],
                                          frames_indices=list(range(total))))
    request = case.get("request", {})
    try:
        out = processor(text=[prompt(case)], images=images or None, videos=videos, video_metadata=metadata,
                        add_special_tokens=False, return_tensors="pt", **request)
    except Exception as error:  # noqa: BLE001 -- the refusal is the recorded result
        return {"rejects": reason(error)}
    # The processor drops its metadata; its sampler is a pure function of it.
    count = {k: v for k, v in request.items() if k == "num_frames"}
    sampled = [processor.video_processor.sample_frames(meta, **count).tolist() for meta in metadata]
    assert [len(s) for s in sampled] == out["num_frames_per_video"].tolist(), sampled
    return summary(out["input_ids"][0].tolist(), sampled, out["pixel_values_videos"].numpy(),
                   out["video_position_ids"].numpy())


def vllm_worker(model_dir, out_path):
    """Every case through vLLM, written to `out_path`: run in vLLM's environment."""
    import vllm.multimodal.video as video
    from PIL import Image
    from vllm.config import ModelConfig
    from vllm.multimodal import MULTIMODAL_REGISTRY
    from vllm.multimodal.media import MediaConnector
    from vllm.multimodal.media.connector import merge_media_io_kwargs
    from vllm.multimodal.processing import ProcessorInputs, TimingContext
    from vllm.multimodal.video_decoders import VideoSourceMetadata
    from vllm.transformers_utils.processor import get_video_processor_cls_name
    from vllm.utils.torch_utils import set_default_torch_num_threads

    clips = {}

    def decode_noise(backend, loader_cls, data, target, sampling_kwargs, backend_kwargs, *, frame_recovery):
        frames, fps = clips[data]
        total = len(frames)
        source = loader_cls._prepare_source(VideoSourceMetadata(total, fps, total / fps))
        index = loader_cls.compute_frames_index_to_sample(source=source, target=target, **sampling_kwargs)
        return frames[index], source, index, list(index)

    video.decode_video = decode_noise
    config = ModelConfig(model=model_dir, dtype="float32", mm_device_do_normalize=False)
    processor = MULTIMODAL_REGISTRY.create_processor(config)
    tokenizer = processor.info.get_tokenizer()
    video_processor, video_io_defaults = get_video_processor_cls_name(config), processor.info.get_video_frame_limits()
    records = {}
    for name, case in CASES.items():
        media = media_of(name, case)
        request = case.get("request", {})
        io_kwargs = {k: v for k, v in request.items() if k in ("num_frames", "fps")}
        mm_kwargs = {k: v for k, v in request.items() if k not in io_kwargs}
        try:
            connector = MediaConnector(media_io_kwargs=merge_media_io_kwargs(None, {"video": io_kwargs}) or {})
            videos = []
            for k, m in enumerate(media):
                if m["kind"] == "video":
                    key = f"noise:{name}:{k}".encode()
                    clips[key] = (m["rgb"], m["fps"])
                    videos.append(connector.fetch_video("data:video/mp4;base64," + base64.b64encode(key).decode(),
                                                        video_processor=video_processor,
                                                        video_io_defaults=video_io_defaults))
            images = [Image.fromarray(m["rgb"]) for m in media if m["kind"] == "image"]
            items = processor.info.parse_mm_data({"video": videos, **({"image": images} if images else {})})
            ids = tokenizer(prompt(case), add_special_tokens=False).input_ids
            with set_default_torch_num_threads():
                out = processor.apply(ProcessorInputs(ids, items, hf_processor_mm_kwargs=mm_kwargs),
                                      TimingContext(enabled=False))
        except Exception as error:  # noqa: BLE001 -- the refusal is the recorded result
            records[name] = {"rejects": reason(error)}
            continue
        outputs = out["mm_kwargs"]["video"]
        pixels = np.concatenate([item["pixel_values_videos"].data.numpy() for item in outputs])
        positions = np.concatenate([item["pixel_position_ids_videos"].data.numpy() for item in outputs])
        sampled = [[int(i) for i in meta["frames_indices"]] for _, meta in videos]
        records[name] = summary([int(i) for i in out["prompt_token_ids"]], sampled, pixels, positions)
    import torch
    import transformers
    import vllm

    commit = subprocess.run(["git", "-C", os.path.dirname(os.path.dirname(vllm.__file__)), "rev-parse",
                             "--short=10", "HEAD"], capture_output=True, text=True).stdout.strip()
    with open(out_path, "w") as f:
        json.dump({"records": records, "versions": {"vllm": commit or vllm.__version__,
                                                    "transformers": transformers.__version__,
                                                    "torch": torch.__version__}}, f)


def checkpoint_name(model_dir):
    """`org/name@revision` for a hub snapshot directory, else the directory name."""
    parts = os.path.normpath(model_dir).split(os.sep)
    if len(parts) > 2 and parts[-2] == "snapshots" and parts[-3].startswith("models--"):
        return parts[-3].removeprefix("models--").replace("--", "/") + "@" + parts[-1]
    return parts[-1]


def checkpoint_files(model_dir):
    """config.json, cut to the fields the Rust resolver reads, and processor_config.json."""
    with open(os.path.join(model_dir, "config.json")) as f:
        config = json.load(f)
    with open(os.path.join(model_dir, "processor_config.json")) as f:
        processor = json.load(f)
    ids = ("image_token_id", "boi_token_id", "eoi_token_id", "video_token_id")
    vision = {k: config["vision_config"][k] for k in ("patch_size", "pooling_kernel_size")}
    return dict(config=dict(model_type=config["model_type"], **{k: config[k] for k in ids},
                            vision_config=vision),
                processor_config=processor)


def rust_spec(model_dir):
    """The spec the Rust resolver must give: the processors' own values."""
    import transformers

    processor = transformers.AutoProcessor.from_pretrained(model_dir)
    image, video = processor.image_processor, processor.video_processor
    assert type(video).__name__ == "Gemma4VideoProcessor" and video.do_sample_frames and video.fps is None
    assert video.do_rescale and video.do_normalize and list(video.image_mean) == [0, 0, 0]
    assert list(video.image_std) == [1, 1, 1] and video.rescale_factor == 1 / 255
    assert (video.patch_size, video.pooling_kernel_size) == (image.patch_size, image.pooling_kernel_size)
    assert processor.video_token_id == VIDEO_TOKEN
    return dict(family="gemma4", image_token_id=processor.image_token_id,
                boi_token_id=processor.tokenizer.convert_tokens_to_ids(processor.boi_token),
                eoi_token_id=processor.tokenizer.convert_tokens_to_ids(processor.eoi_token),
                patch_size=image.patch_size, pooling_kernel_size=image.pooling_kernel_size,
                max_soft_tokens=image.max_soft_tokens, merge_patches=False, resample="aten_u8",
                video=dict(video_token_id=processor.video_token_id, max_soft_tokens=video.max_soft_tokens,
                           num_frames=video.num_frames))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dirs", nargs="+")
    parser.add_argument("--vllm-python", required=True)
    parser.add_argument("--vllm-worker", metavar="OUT", help=argparse.SUPPRESS)
    args = parser.parse_args()
    model_dir = args.model_dirs[0]
    if args.vllm_worker:
        return vllm_worker(model_dir, args.vllm_worker)
    import torch
    import transformers

    with tempfile.NamedTemporaryFile(suffix=".json") as out:
        subprocess.run([args.vllm_python, __file__, model_dir, "--vllm-python", args.vllm_python,
                        "--vllm-worker", out.name], check=True)
        with open(out.name) as f:
            vllm = json.load(f)
    spec = rust_spec(model_dir)
    checkpoints = {}
    for directory in args.model_dirs:
        assert rust_spec(directory) == spec, directory
        checkpoints[checkpoint_name(directory)] = checkpoint_files(directory)
    with open(os.path.join(ROOT, "checkpoints.json"), "w") as f:
        f.write(dumps(dict(spec=spec, checkpoints=checkpoints)) + "\n")
    processor = transformers.AutoProcessor.from_pretrained(model_dir)
    tokenizer = processor.tokenizer
    for name, case in CASES.items():
        media = media_of(name, case)
        request = case.get("request", {})
        prompt_ids = tokenizer.encode(prompt(case), add_special_tokens=False)
        hf = run_hf(processor, case, media)
        texts = set()
        for ref in (hf, vllm["records"][name]):
            for sampled, m in zip(ref.get("sampled", []), [m for m in media if m["kind"] == "video"]):
                for k, i in enumerate(sampled):
                    seconds = i / m["fps"]
                    texts.add(f"{' ' if k else ''}{int(seconds // 60):02d}:{int(seconds % 60):02d} ")
        record = dict(
            media=[{k: v for k, v in m.items() if k != "rgb" and v is not None} for m in media],
            request=request, prompt_ids=prompt_ids,
            timestamp_ids={t: tokenizer.encode(t, add_special_tokens=False) for t in sorted(texts)},
            hf=hf, vllm=vllm["records"][name],
            provenance={"generator": "multimodal/tests/fixtures/gemma4_video/generate.py",
                        "transformers": transformers.__version__, "torch": torch.__version__,
                        "numpy": np.__version__, "vllm": vllm["versions"]})
        os.makedirs(os.path.join(ROOT, name), exist_ok=True)
        with open(os.path.join(ROOT, name, "case.json"), "w") as f:
            f.write(dumps(record) + "\n")
        outcome = {k: "rejects" if "rejects" in r else len(r["video_spans"])
                   for k, r in (("hf", hf), ("vllm", vllm["records"][name]))}
        print(name, outcome, flush=True)


if __name__ == "__main__":
    main()
