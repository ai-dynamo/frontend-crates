# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regenerate the video golden cases: `smart_resize.json`,
`qwen3_vl_frames.txt`, `glm_walk_frames.txt`, `even_frames_pre_resize.txt`,
`round_f32_frames.txt` and `engine_loader_frames.txt`.

The expected sizes come from HF's own `smart_resize` in
`Qwen3VLVideoProcessor`, executed verbatim: the function is cut out of the
pinned source file with `ast`, so no transformers install is needed.
The per-frame cap lines are copied from `Qwen3VLVideoProcessor.resize`
(`cap_pixels_per_frame`), with `frame_cap` standing in for
`max_video_tokens * factor * factor`.

    python multimodal/tests/fixtures/video/generate.py [path-to-video_processing_qwen3_vl.py]

With no argument the pinned file is downloaded.

`qwen3_vl_frames.txt` holds, per line, `frames fps:` and the source frames
that `Qwen3VLVideoProcessor.sample_frames` keeps at its class defaults, or
`frames fps num_frames:` and the frames that it keeps for that `num_frames`.
The method and the defaults are cut out of the same pinned file.

`glm_walk_frames.txt` holds, per line,
`frames fps target_fps max_frames step_divisor sparse_clip:` and the source
frames that the GLM walk keeps, with `duration = frames / fps` unless a 7th
column gives the decoder's duration, or `none` for no duration: `1 walk` from
SGLang's `glm_sample_frame_indices` (25c1c439), `1 keep_all` from
`Glm5NextVideoProcessor.sample_frames` at the pinned transformers commit, and
`2 keep_all` from vLLM's `Glm5NextVideoBackend._sample_frame_indices`
(04493a5). The functions are cut out of the pinned files. transformers and
vLLM keep no frame of a clip shorter than `1 / target_fps`, so their lines
for those clips list no frame.

`even_frames_pre_resize.txt` holds the frames that the even-count frame rule
keeps from a clip and the size that the pre-resize gives the kept frames, from
SGLang's Qwen-VL `preprocess_video_sync`. Its constants and functions are cut
out of the pinned SGLang file with `ast` and executed verbatim; a stub clip
gives the frame count, rate and size, and a stub torchvision resize records
the target size. Each `@` line gives the values that the lines below it use.
A `pick frames fps:` line gives the kept frames, and a `size n height width:`
line the size of `n` kept frames (a clip of `n` frames at 2 fps, which keeps
all of them); `error` marks a clip that SGLang refuses. A
`pick frames fps nframes:` line gives the frames kept for a request's
`nframes`. The file is downloaded unless a second argument gives a path to it.

`round_f32_frames.txt` holds, per line, `frames n:` and
`torch.linspace(0, frames - 1, n).round()`, the frame indices of
qwen-vl-utils 0.0.14. torch must be importable (recorded with torch 2.15.0 and
its AVX2 CPU kernels).

`engine_loader_frames.txt` holds the source frames that the engines' own video
loaders keep, from the frame count and rate that their decoder reports:

* `vllm frames fps dn df rn rf:` vLLM's default loader. `dn df` are the
  deployment's `num_frames` and `fps` of `media_io_kwargs["video"]` and
  `rn rf` the request's, `-` for a key the map does not hold. The maps go
  through `VideoMediaIO.merge_kwargs`; `VideoMediaIO.__init__` and
  `VideoBackend.load_bytes` give the defaults (read from their signatures);
  `VideoBackend.compute_frames_index_to_sample` picks the frames, with
  `duration = frames / fps` as its OpenCV reader reports it.
* `vllm_qwen3_vl frames fps target:` `Qwen3VLVideoBackend`, for a request
  `fps` of `target`. A clip `fps` of 0 is one whose rate vLLM does not know.
* `sglang frames fps desired max_frames:` SGLang's `sample_video_frames`.

The classes and the function are cut out of the pinned files (vLLM v0.35.0,
SGLang v1.0.0) and executed. `MediaIO.merge_kwargs`, which `VideoMediaIO`
calls through `super()`, is restated here from `vllm/multimodal/media/base.py`.
"""

import ast
import inspect
import json
import logging
import math
import sys
import time
import types
import urllib.request
from pathlib import Path

SOURCE_SHA = "528c26713c8f3774fb56d409da766bc95452aafb"  # transformers, 2026-09-30
SOURCE_URL = (
    "https://raw.githubusercontent.com/huggingface/transformers/"
    f"{SOURCE_SHA}/src/transformers/models/qwen3_vl/video_processing_qwen3_vl.py"
)


FPSS = [1.0, 2.0, 10.0, 23.976, 24000 / 1001, 24.0, 25.0, 29.97, 30000 / 1001, 30.0, 59.94,
        60.0]

SGLANG_SHA = "168f85b3a1d85935da845cef2dd7fdd777329db1"  # SGLang v1.0.0
SGLANG_URL = (
    "https://raw.githubusercontent.com/sgl-project/sglang/"
    f"{SGLANG_SHA}/python/sglang/srt/multimodal/qwen_vl_media_processing.py"
)
SGLANG_CONSTANTS = {
    "IMAGE_FACTOR", "MIN_PIXELS", "MAX_PIXELS", "MAX_RATIO", "VIDEO_TOTAL_PIXELS",
    "VIDEO_MIN_PIXELS", "VIDEO_MAX_PIXELS", "FRAME_FACTOR", "FPS", "FPS_MIN_FRAMES",
    "FPS_MAX_FRAMES",
}
GLM_URL = (
    "https://raw.githubusercontent.com/huggingface/transformers/"
    f"{SOURCE_SHA}/src/transformers/models/glm5_next/video_processing_glm5_next.py"
)
SGLANG_GLM_SHA = "25c1c439424d0d781d409c462e944cf6197b250c"
SGLANG_GLM_URL = (
    "https://raw.githubusercontent.com/sgl-project/sglang/"
    f"{SGLANG_GLM_SHA}/python/sglang/srt/multimodal/processors/glm4v.py"
)
VLLM_SHA = "04493a58325153c58b373ef0546ddc87a6ef036a"
VLLM_URL = (
    f"https://raw.githubusercontent.com/vllm-project/vllm/{VLLM_SHA}/vllm/multimodal/video.py"
)
VLLM_LOADER_SHA = "4cc0dd4cb95e7cbe783e2532778520cfda95b914"  # vLLM v0.35.0
VLLM_LOADER_URL = (
    "https://raw.githubusercontent.com/vllm-project/vllm/"
    f"{VLLM_LOADER_SHA}/vllm/multimodal/video.py"
)
VLLM_MEDIA_IO_URL = (
    "https://raw.githubusercontent.com/vllm-project/vllm/"
    f"{VLLM_LOADER_SHA}/vllm/multimodal/media/video.py"
)
SGLANG_MEDIA_IO_URL = (
    "https://raw.githubusercontent.com/sgl-project/sglang/"
    f"{SGLANG_SHA}/python/sglang/srt/multimodal/media_io.py"
)
SGLANG_FUNCTIONS = {
    "round_by_factor", "ceil_by_factor", "floor_by_factor", "smart_resize",
    "smart_nframes", "preprocess_video_sync",
}


def load_function(text: str, name: str):
    import numpy as np

    tree = ast.parse(text)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = {"math": math, "np": np}
    exec(compile(ast.Module([fn], []), name, "exec"), ns)  # noqa: S102
    return ns[name]


def capped_max_pixels(longest_edge, shortest_edge, num_frames, frame_cap):
    """`Qwen3VLVideoProcessor.resize` when `cap_pixels_per_frame` is set."""
    pixels_per_frame = max(
        min(frame_cap, longest_edge // num_frames), int(shortest_edge * 1.05)
    )
    return pixels_per_frame * num_frames


def load_method(text: str, cls: str, name: str):
    """A method of `cls`, without its decorators, and the class's literal
    attributes."""
    import numpy as np

    tree = ast.parse(text)
    klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    fn = next(n for n in klass.body if isinstance(n, ast.FunctionDef) and n.name == name)
    fn.decorator_list = []
    ns = {"math": math, "np": np, "logger": logging.getLogger(cls), "VideoMetadata": object}
    exec(compile(ast.Module([fn], []), name, "exec"), ns)  # noqa: S102
    attrs = {
        n.targets[0].id: ast.literal_eval(n.value)
        for n in klass.body
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
        and isinstance(n.value, ast.Constant)
    }
    return ns[name], attrs


def write_qwen3_vl_frames(text: str) -> None:
    sample_frames, attrs = load_method(text, "Qwen3VLVideoProcessor", "sample_frames")
    processor = types.SimpleNamespace(
        **{k: attrs[k] for k in ("fps", "min_frames", "max_frames")}
    )
    # Below min_frames, odd counts, the 2.5 s clip at 23.976 fps, and long
    # enough to reach max_frames.
    frames = [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 31, 32, 46, 59, 60, 61, 89, 90, 120, 299,
              301, 600, 1200]
    # A clip of 4 frames or fewer keeps all its frames at every fps.
    cases = [(n, fps) for fps in FPSS for n in frames if n > 4 or fps == FPSS[0]]
    # 23 of 26 frames: numpy's linspace(0, 25, 23)[11] is 12.500000000000002.
    cases.append((26, 2.2))
    # Long clips with large indices, below and past the 768-frame cap.
    cases += [(3001, 29.97), (9000, 30.0), (100_000, 0.5)]
    # A request's num_frames: one frame, the 12.5 tie, past the clip's frames.
    counts = [(60, 23.976, n) for n in [1, 2, 7, 59, 60, 61, 100]]
    counts += [(26, 2.2, 23), (1, 30.0, 4), (3001, 29.97, 768)]
    lines = []
    for n, fps in cases:
        picked = sample_frames(processor, types.SimpleNamespace(total_num_frames=n, fps=fps))
        lines.append(f"{n} {fps!r}: {' '.join(map(str, picked.tolist()))}")
    for n, fps, count in counts:
        clip = types.SimpleNamespace(total_num_frames=n, fps=fps)
        picked = sample_frames(processor, clip, num_frames=count)
        lines.append(f"{n} {fps!r} {count}: {' '.join(map(str, picked.tolist()))}")
    out = Path(__file__).with_name("qwen3_vl_frames.txt")
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out} ({len(lines)} cases)")


def write_glm_walk_frames(hf_glm: str, sglang_glm: str, vllm_video: str) -> None:
    hf_walk, attrs = load_method(hf_glm, "Glm5NextVideoProcessor", "sample_frames")
    sglang_walk = load_function(sglang_glm, "glm_sample_frame_indices")
    vllm_walk, _ = load_method(vllm_video, "Glm5NextVideoBackend", "_sample_frame_indices")

    def hf(frames, fps, target, max_frames, duration):
        processor = types.SimpleNamespace(
            fps=attrs["fps"], max_frames=max_frames, max_duration=attrs["max_duration"]
        )
        clip = types.SimpleNamespace(total_num_frames=frames, fps=fps, duration=duration)
        return hf_walk(processor, clip, fps=target).tolist()

    def sglang(frames, fps, target, max_frames, duration):
        return sglang_walk(frames, fps, duration, target_fps=target,
                           max_frame_count=max_frames)

    def vllm(frames, fps, target, max_frames, duration):
        return vllm_walk(types.SimpleNamespace(), frames, fps, duration, target_fps=target,
                         max_frame_count=max_frames, temporal_patch_size=2)

    cases = []
    # Fixture rates, NTSC, below the 2 fps target; under 0.5 s, odd counts.
    for fps in [0.5, 1.0, 1.5, 2.0, 2.5, 10.0, 23.976, 24000 / 1001, 25.0, 29.97,
                30000 / 1001, 30.0, 59.94]:
        for frames in [1, 2, 3, 6, 7, 15, 16, 25, 31, 61, 91]:
            cases.append((frames, fps, 2.0, 2048))
    # Counts around max_frames: the boundary picks, then the whole-clip linspace.
    for fps, base in [(30.0, 960), (29.97, 959), (2.0, 64), (1.0, 32), (23.976, 768)]:
        for delta in [-31, -1, 0, 1, 31]:
            cases.append((base + delta, fps, 2.0, 64))
    for max_frames in [1, 2, 3, 4, 16]:
        for frames, fps in [(300, 30.0), (25, 10.0), (7, 1.0), (6, 30.0)]:
            cases.append((frames, fps, 2.0, max_frames))
    for target in [1.0, 0.7, 3.0]:
        for frames, fps in [(300, 30.0), (25, 10.0), (91, 29.97)]:
            cases.append((frames, fps, target, 2048))
    # Sources slower than the target: the walk stops at the last whole second,
    # so it can drop frames that the sparse-clip rule keeps.
    for frames, fps in [(2, 2.5), (5, 3.1), (7, 3.5), (11, 3.9), (13, 1.9), (40, 3.0)]:
        cases.append((frames, fps, 4.0, 2048))
    # A decoder's duration other than frames / fps (torchcodec's approximate mode
    # on a 60-frame clip), and no duration, which each reference derives.
    timed = [(60, 45.0, 4.0, 2048, 2.427188), (60, 45.0, 4.0, 2048, None),
             (90, 30.0, 2.0, 2048, None), (25, 10.0, 2.0, 2048, None)]

    lines = []
    for variant, walk in [("1 walk", sglang), ("1 keep_all", hf), ("2 keep_all", vllm)]:
        def record(frames, fps, target, max_frames, duration, column=""):
            picks = " ".join(map(str, walk(frames, fps, target, max_frames, duration)))
            lines.append(f"{frames} {fps!r} {target!r} {max_frames} {variant}{column}:"
                         + (f" {picks}" if picks else ""))

        for frames, fps, target, max_frames in cases:
            record(frames, fps, target, max_frames, frames / fps)
        for frames, fps, target, max_frames, duration in timed:
            record(frames, fps, target, max_frames, duration,
                   f" {duration!r}" if duration else " none")
    out = Path(__file__).with_name("glm_walk_frames.txt")
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out} ({len(lines)} cases)")


class StubFrames:
    """A frame tensor's shape, which is all `preprocess_video_sync` reads."""

    def __init__(self, shape):
        self.shape = tuple(shape)

    def permute(self, *dims):
        return StubFrames(self.shape[d] for d in dims)


class StubClip:
    """Stands in for SGLang's `VideoDecoderWrapper`."""

    def __init__(self, frames, fps, height, width):
        self.frames, self.avg_fps, self.size = frames, fps, (height, width)

    def __len__(self):
        return self.frames

    def get_frames_as_tensor(self, indices):
        return StubFrames((len(indices), *self.size, 3))


def stub_resize(video, size, **_):
    if min(size) <= 0:
        raise ValueError(f"torchvision refuses size {size}")
    return StubFrames((*video.shape[:2], *size))


def load_sglang_qwen_video(text: str, video_max_pixels=None):
    """SGLang's constants and `preprocess_video_sync`, with `VIDEO_MAX_PIXELS`
    set in the environment that the module reads at import."""
    import numpy as np

    tree = ast.parse(text)
    body = [
        n for n in tree.body
        if (isinstance(n, ast.Assign) and n.targets[0].id in SGLANG_CONSTANTS)
        or (isinstance(n, ast.FunctionDef) and n.name in SGLANG_FUNCTIONS)
    ]
    stub = types.SimpleNamespace
    ns = {
        "math": math, "np": np, "time": time,
        "os": stub(environ={} if video_max_pixels is None
                   else {"VIDEO_MAX_PIXELS": str(video_max_pixels)}),
        "logger": logging.getLogger("sglang_qwen_video"),
        "envs": stub(SGLANG_IMAGE_MAX_PIXELS=stub(get=lambda: 16384 * 28 * 28)),
        "torch": stub(Tensor=StubFrames),
        "torchvision": stub(transforms=stub(functional=stub(resize=stub_resize))),
        "InterpolationMode": stub(BILINEAR="bilinear"),
        "is_cpu": lambda: True,
        "VideoDecoderWrapper": StubClip,
    }
    exec(compile(ast.Module(body, []), "qwen_vl_media_processing", "exec"), ns)  # noqa: S102
    return ns


def write_even_frames_pre_resize(text: str) -> None:
    # Clip lengths: below the frame factor, around the 4-frame minimum, the
    # 2.5 s clip at 23.976 fps that HF samples differently, and long enough to
    # reach 768 frames.
    frames = [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 31, 32, 46, 59, 60, 61, 89, 90, 120,
              299, 301, 600, 1200]
    # A clip of 4 frames or fewer keeps the same frames at every fps.
    picks = [(n, fps) for fps in FPSS for n in frames if n > 4 or fps == FPSS[0]]
    # Sizes: inside the frame bounds, a tie at 14.5 factors, the total budget,
    # below the minimum, 200:1 frames and past it.
    sizes = [(240, 320), (320, 240), (480, 640), (406, 700), (720, 1280), (1080, 1920),
             (2160, 3840), (4320, 7680), (28, 28), (10, 10), (1, 1), (100, 4000),
             (20000, 100)]
    sized = [(n, h, w) for n in [2, 4, 20, 64, 150, 300, 400, 768] for h, w in sizes]
    # Refused before the frame count matters.
    sized += [(4, 5, 1001), (4, 0, 320)]
    # A request's nframes: rounded to the frame factor, ties to even, then
    # refused outside the factor and the clip's frames.
    counts = [(n, 30.0, k) for n in [3, 8, 60] for k in [1, 2, 3, 5, 7, 8, 59, 60, 61]]
    # A zero budget gives every frame count the same size.
    zero_budget = [(2, h, w) for h, w in sizes]

    lines = []
    for video_max_pixels, cases in [(None, picks + counts + sized), (4_000_000, sized),
                                    (0, zero_budget)]:
        ns = load_sglang_qwen_video(text, video_max_pixels)
        values = [ns[k] for k in ("FPS", "FPS_MIN_FRAMES", "FPS_MAX_FRAMES", "FRAME_FACTOR",
                                  "IMAGE_FACTOR", "VIDEO_MIN_PIXELS", "VIDEO_MAX_PIXELS",
                                  "VIDEO_TOTAL_PIXELS")]
        lines.append("@ " + " ".join(map(repr, values)))
        for case in cases:
            config = {}
            if isinstance(case[1], float):
                line, clip = f"pick {case[0]} {case[1]!r}:", StubClip(*case[:2], 240, 320)
                if len(case) == 3:
                    line, config = f"pick {case[0]} {case[1]!r} {case[2]}:", {"nframes": case[2]}
            else:
                line = f"size {case[0]} {case[1]} {case[2]}:"
                clip = StubClip(case[0], 2.0, *case[1:])
            try:
                video, meta = ns["preprocess_video_sync"](clip, video_config=config)
            except (ValueError, ZeroDivisionError):
                lines.append(f"{line} error")
                continue
            picked = meta["frames_indices"].tolist()
            if line.startswith("pick"):
                lines.append(f"{line} {' '.join(map(str, picked))}")
            else:
                assert picked == list(range(case[0])), case
                lines.append(f"{line} {video.shape[2]} {video.shape[3]}")
    out = Path(__file__).with_name("even_frames_pre_resize.txt")
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out} ({len(lines)} lines)")


def write_round_f32_frames() -> None:
    import torch

    # One frame, repeats, the 12.5 tie, and long clips where a separate multiply
    # and subtract would round some points the other way.
    cases = [(1, 1), (1, 4), (3, 5), (26, 23), (60, 4), (60, 5), (61, 8), (100, 99),
             (108_000, 768), (216_000, 767), (1_000_000, 32), (1_000_000, 767),
             (1_000_000, 768), (1 << 24, 768)]
    lines = []
    for frames, n in cases:
        picked = torch.linspace(0, frames - 1, n).round().long().tolist()
        lines.append(f"{frames} {n}: {' '.join(map(str, picked))}")
    out = Path(__file__).with_name("round_f32_frames.txt")
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out} ({len(lines)} cases)")


def load_class(text: str, name: str, methods: set, ns: dict, base=None):
    """Class `name` with only `methods` and its constants, without its
    decorators and with `base` as its only base class."""
    tree = ast.parse(text)
    klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    klass.decorator_list = []
    klass.bases = [ast.Name("_Base", ast.Load())] if base else []
    klass.body = [
        n for n in klass.body
        if isinstance(n, (ast.Assign, ast.AnnAssign))
        or (isinstance(n, ast.FunctionDef) and n.name in methods)
    ]
    ns = {"math": math, "_Base": base, **ns}
    exec(compile(ast.fix_missing_locations(ast.Module([klass], [])), name, "exec"), ns)  # noqa: S102
    return ns[name]


def write_engine_loader_frames(vllm_video: str, vllm_media_io: str, sglang_media_io: str):
    import typing
    from collections import namedtuple

    import numpy as np

    source_type = namedtuple("VideoSourceMetadata", "total_frames_num original_fps duration")
    target_type = namedtuple("VideoTargetMetadata", "num_frames fps max_duration")
    ns = {
        "np": np, "Any": typing.Any, "ClassVar": typing.ClassVar, "npt": np.typing,
        "DecodedFrames": object, "VideoDecoderBackend": str,
        "VideoSourceMetadata": source_type, "VideoTargetMetadata": target_type,
    }
    pick = "compute_frames_index_to_sample"
    backend = load_class(vllm_video, "VideoBackend", {pick, "load_bytes"}, ns)
    qwen3 = load_class(vllm_video, "Qwen3VLVideoBackend", {pick, "_prepare_source"}, ns)

    class MediaIO:
        """`MediaIO.merge_kwargs` of vllm/multimodal/media/base.py."""

        @classmethod
        def merge_kwargs(cls, default_kwargs, runtime_kwargs):
            merged = dict(default_kwargs or {})
            if runtime_kwargs:
                merged.update(runtime_kwargs)
            return merged

    stub = types.SimpleNamespace
    media_ns = {
        **ns, "ImageMediaIO": object, "MediaWithBytes": typing.Generic,
        "VIDEO_LOADER_REGISTRY": stub(backend_requires_gpu=lambda name: False),
        "incompatible_backend_options": lambda old, new: set(),
        "logger": logging.getLogger("vllm_media_io"),
    }
    media_io = load_class(vllm_media_io, "VideoMediaIO", {"merge_kwargs", "__init__"}, media_ns,
                          base=MediaIO)
    default_num_frames = inspect.signature(media_io.__init__).parameters["num_frames"].default
    loader_defaults = inspect.signature(backend.load_bytes).parameters
    assert default_num_frames == 32, default_num_frames

    def vllm(frames, fps, deployment, request):
        merged = media_io.merge_kwargs(deployment, request)
        # `VideoMediaIO.__init__` and its `load_bytes`:
        # `self.video_loader.load_bytes(data, num_frames=self.num_frames, **self.kwargs)`.
        num_frames = merged.get("num_frames", default_num_frames)
        target_fps = merged.get("fps", loader_defaults["fps"].default)
        source = source_type(frames, fps, frames / fps)
        return backend.compute_frames_index_to_sample(
            source, target_type(num_frames, target_fps, 300)
        )

    def maps(dn, df, rn, rf):
        deployment = {k: v for k, v in (("num_frames", dn), ("fps", df)) if v is not None}
        request = {k: v for k, v in (("num_frames", rn), ("fps", rf)) if v is not None}
        return deployment, request

    clips = [(1, 30.0), (2, 2.0), (6, 2.0), (10, 10.0), (31, 23.976), (32, 30.0),
             (33, 29.97), (40, 10.0), (105, 10.0), (300, 30.0), (3750, 30.0),
             (100_000, 59.94), (9, 10.0), (26, 2.2)]
    # (deployment num_frames, deployment fps, request num_frames, request fps).
    options = [
        (None, None, None, None),  # VideoMediaIO's own 32
        (32, None, None, None),  # Dynamo's worker default
        (32, None, None, 1),  # a request rate under the cap of 32
        (32, None, None, 0.5),
        (32, None, 8, None),
        (32, None, 16, 2),  # both: the lower count wins
        (32, 1, 8, None),  # a request count drops the deployment's rate
        (16, None, None, 1),  # a request rate drops the deployment's count: 32
        (16, 4, None, None),
        (8, None, 64, None),  # a request can raise the count
        (32, None, None, -1),  # -1 is a key the request holds
        (32, None, 3, 2.5),
        (4, 30, None, None),
    ]
    # Every frame: only for the short clips.
    every = [(None, None, -1, None), (-1, None, None, None), (0, None, None, None),
             (32, None, -1, 1), (8, None, 0, None)]
    lines = []
    token = lambda v: "-" if v is None else repr(v)  # noqa: E731
    for case in options + every:
        for frames, fps in clips:
            if case in every and frames > 105:
                continue
            picked = vllm(frames, fps, *maps(*case))
            lines.append(f"vllm {frames} {fps!r} {' '.join(map(token, case))}: "
                         + " ".join(map(str, picked)))

    # Below min_frames, the 2.5 s clip at 23.976 fps, past the 768-frame cap,
    # a rate above the cap of 30, and a clip of unknown rate.
    qwen_clips = [(1, 30.0), (3, 30.0), (5, 2.0), (26, 2.2), (60, 23.976), (61, 29.97),
                  (300, 30.0), (1200, 59.94), (60, 0.0), (300, 0)]
    for target in [2, 1, 0.5, 4, 60]:
        for frames, fps in qwen_clips:
            picked = qwen3.compute_frames_index_to_sample(
                source_type(frames, fps, frames / fps if fps else 0), target_type(-1, target, 300)
            )
            lines.append(f"vllm_qwen3_vl {frames} {float(fps)!r} {target!r}: "
                         + " ".join(map(str, picked)))
    picked = qwen3.compute_frames_index_to_sample(
        source_type(108_000, 30.0, 3600.0), target_type(-1, 2, 300)
    )
    lines.append("vllm_qwen3_vl 108000 30.0 2: " + " ".join(map(str, picked)))

    sample_video_frames = load_function(sglang_media_io, "sample_video_frames")
    for desired, max_frames in [(2, 128), (1, 8), (30, 128), (0.5, 4), (2, 1)]:
        for frames, fps in clips:
            picked = sample_video_frames(StubClip(frames, fps, 240, 320),
                                         desired_fps=desired, max_frames=max_frames)
            lines.append(f"sglang {frames} {fps!r} {desired!r} {max_frames}: "
                         + " ".join(map(str, picked)))
    out = Path(__file__).with_name("engine_loader_frames.txt")
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out} ({len(lines)} cases)")


def main() -> None:
    if len(sys.argv) > 1:
        text = Path(sys.argv[1]).read_text()
    else:
        text = urllib.request.urlopen(SOURCE_URL).read().decode()  # noqa: S310
    smart_resize = load_function(text, "smart_resize")

    # Qwen3-VL video: patch 16, merge 2 -> factor 32, temporal 2.
    factor, temporal = 32, 2
    min_px, max_px = 65536, 16777216

    resize_cases = []
    for frames, h, w, lo, hi in [
        (8, 480, 640, min_px, max_px),  # inside the budget: plain rounding
        (32, 1080, 1920, min_px, max_px),  # 1080p, default budget
        (64, 1080, 1920, min_px, 8_000_000),  # budget binds: downscale
        (128, 2160, 3840, min_px, 16777216),  # 4K, many frames
        (6, 90, 160, 200_000, max_px),  # below min_pixels: upscale
        (4, 20, 200, min_px, max_px),  # frame smaller than factor
        (4, 31, 33, min_px, max_px),  # just under the factor
        (16, 100, 4000, min_px, 2_000_000),  # very wide, budget binds
        (2, 1, 1, 1024, 1024),  # extreme upscale
        # t_bar = round(n / 2) * 2. Ties go to even (n=5: round(2.5) = 2, t_bar 4),
        # and the budget sits between the tie-even and tie-away clip volumes, so
        # rounding ties away from zero (t_bar 6) would downscale instead.
        (5, 480, 640, min_px, 1_300_000),
        (9, 480, 640, min_px, 2_800_000),  # same, round(4.5) = 4, t_bar 8 vs 10
        (4, 20, 200, 1024, 30_000),  # scale-up, then the max branch
        (4, 20, 200, 2_000_000, max_px),  # scale-up, then the min branch
        (4, 10, 3000, min_px, max_px),  # aspect ratio > 200 after scale-up: error
        (1, 480, 640, min_px, max_px),  # fewer frames than temporal_factor: error
    ]:
        try:
            expected = list(smart_resize(frames, h, w, temporal, factor, lo, hi))
        except ValueError:
            expected = None
        resize_cases.append(
            dict(num_frames=frames, height=h, width=w, temporal_factor=temporal,
                 factor=factor, min_pixels=lo, max_pixels=hi, expected=expected)
        )

    # The budget cases' model, as a `video_preprocessor_config.json` would give it.
    video_config = dict(video_processor_type="Qwen3VLVideoProcessor", patch_size=16,
                        merge_size=2, temporal_patch_size=temporal,
                        size=dict(shortest_edge=min_px, longest_edge=max_px))
    budget_cases = []
    for frames, h, w, total, cap in [
        (32, 1080, 1920, None, None),
        (32, 1080, 1920, 4_000_000, None),
        (32, 1080, 1920, None, 100_000),
        (32, 1080, 1920, 8_000_000, 200_000),
        (8, 1080, 1920, 16_777_216, 1_000_000),
        (64, 720, 1280, 6_000_000, 50_000),  # cap below the floor: floor wins
        (16, 720, 1280, 1_000_000, 10_000_000),  # cap above the share; the 1.05*min floor wins
    ]:
        longest = total if total is not None else max_px
        max_pixels = longest
        if cap is not None:
            max_pixels = capped_max_pixels(longest, min_px, frames, cap)
        expected = list(smart_resize(frames, h, w, temporal, factor, min_px, max_pixels))
        budget_cases.append(
            dict(num_frames=frames, height=h, width=w, total_pixels=total,
                 max_pixels_per_frame=cap, expected=expected)
        )

    out = Path(__file__).with_name("smart_resize.json")
    out.write_text(json.dumps(
        dict(source=SOURCE_URL, video_config=video_config, resize=resize_cases,
             budget=budget_cases),
        indent=1) + "\n")
    print(f"wrote {out}")
    write_qwen3_vl_frames(text)
    hf_glm, sglang_glm, vllm_video = (
        urllib.request.urlopen(url).read().decode()  # noqa: S310
        for url in (GLM_URL, SGLANG_GLM_URL, VLLM_URL)
    )
    write_glm_walk_frames(hf_glm, sglang_glm, vllm_video)
    write_round_f32_frames()
    if len(sys.argv) > 2:
        sglang = Path(sys.argv[2]).read_text()
    else:
        sglang = urllib.request.urlopen(SGLANG_URL).read().decode()  # noqa: S310
    write_even_frames_pre_resize(sglang)
    write_engine_loader_frames(*(
        urllib.request.urlopen(url).read().decode()  # noqa: S310
        for url in (VLLM_LOADER_URL, VLLM_MEDIA_IO_URL, SGLANG_MEDIA_IO_URL)
    ))


if __name__ == "__main__":
    main()
