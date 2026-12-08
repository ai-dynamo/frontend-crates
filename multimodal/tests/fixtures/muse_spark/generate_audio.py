# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Record SGLang's Muse Spark audio path as `audio.json`: `preprocess_audio`
over drawn PCM, and the steps of `_process_pretokenized` and `_build_output`
that expand audio placeholders and find their feature runs, with the
checkpoint's tokenizer and `audio_config`.

    PYTHONPATH=<sglang>/python python generate_audio.py <checkpoint dir> > audio.json
"""

import hashlib
import json
import math
import sys

import numpy as np
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()
from sglang.srt.multimodal.processors.muse_spark_omni import (  # noqa: E402
    MuseSpark1xOmniMultimodalProcessor,
    _encode,
    _find_runs,
    _replace_unexpanded_hf_markers,
    _token_id,
    preprocess_audio,
)
from transformers import PreTrainedTokenizerFast  # noqa: E402

checkpoint = sys.argv[1]
config = json.load(open(f"{checkpoint}/config.json"))
samples_per_token = math.prod(config["audio_config"]["patch_sizes"])
tokenizer = PreTrainedTokenizerFast(tokenizer_file=f"{checkpoint}/tokenizer.json")


def pcm(channels, frames):
    """Channel c, frame n: ((7919 n + 104729 c) % 2001 - 1000) / 1000 in float32."""
    n = np.arange(frames, dtype=np.int64)[None, :]
    c = np.arange(channels, dtype=np.int64)[:, None]
    return ((n * 7919 + c * 104729) % 2001 - 1000).astype(np.float32) / np.float32(1000)


out = {"samples_per_token": samples_per_token, "waveforms": [], "prompts": []}
for channels, frames in [(1, 1), (1, 1919), (1, 1920), (1, 1921), (1, 72000), (2, 4801), (3, 1000), (4, 999)]:
    value = pcm(channels, frames)
    feature, tokens = preprocess_audio(value[0] if channels == 1 else value, samples_per_token)
    out["waveforms"].append(
        {
            "channels": channels,
            "frames": frames,
            "tokens": tokens,
            "shape": list(feature.shape),
            "sha256": hashlib.sha256(feature.numpy().astype("<f4").tobytes()).hexdigest(),
        }
    )

proc = object.__new__(MuseSpark1xOmniMultimodalProcessor)
proc._tokenizer = tokenizer
for attr, token in [
    ("patch_id", "<|patch|>"),
    ("image_start_id", "<|image_start|>"),
    ("image_end_id", "<|image_end|>"),
    ("video_id", "<|video|>"),
    ("video_start_id", "<|vid_start|>"),
    ("video_end_id", "<|vid_end|>"),
    ("audio_id", "<|audio|>"),
    ("audio_start_id", "<|soft_audio_start|>"),
    ("audio_end_id", "<|soft_audio_end|>"),
]:
    setattr(proc, attr, _token_id(tokenizer, token))
for modality in ["image", "video", "audio"]:
    setattr(proc, f"{modality}_placeholder_ids", _encode(tokenizer, f"<{modality}>"))
out["ids"] = {"audio": proc.audio_id, "audio_start": proc.audio_start_id, "audio_end": proc.audio_end_id}

head, tail = _encode(tokenizer, "Listen: "), _encode(tokenizer, " What is it?")
patch, audio, start, end = proc.patch_id, proc.audio_id, proc.audio_start_id, proc.audio_end_id
for name, ids, images, audios in [
    ("one", head + [audio] + tail, [], [2]),
    ("two", head + [audio] + tail + [audio], [], [1, 3]),
    ("expanded", head + [start, audio, audio, end] + tail, [], [2]),
    ("expanded-then-raw", head + [start, audio, end, audio] + tail, [], [1, 2]),
    ("short-span", head + [start, audio, end] + tail, [], [2]),
    ("image-then-audio", head + [patch] + tail + [audio], [4], [3]),
]:
    case = {"name": name, "input_ids": ids, "images": images, "audios": audios}
    try:
        expanded = _replace_unexpanded_hf_markers(
            ids,
            {patch: proc.image_placeholder_ids, proc.video_id: proc.video_placeholder_ids, audio: proc.audio_placeholder_ids},
            {proc.image_start_id: proc.image_end_id, proc.video_start_id: proc.video_end_id, start: end},
        )
        expanded = proc._expand_mm_placeholders(
            expanded, [(None, n) for n in images], [], [(None, n) for n in audios]
        )
        runs = _find_runs(expanded, patch, [[n] for n in images])
        runs += _find_runs(expanded, audio, [[n] for n in audios])
        case["expanded"] = expanded
        case["runs"] = sorted([start, end + 1] for item in runs for start, end in item)
    except ValueError as error:
        case["error"] = str(error)
    out["prompts"].append(case)

json.dump(out, sys.stdout, indent=1)
print()
