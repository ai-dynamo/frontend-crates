# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Record Nemotron 3 Nano Omni video prompts from vLLM 0.34.0.

Each case writes a chat prompt with `<video>`, encodes it with the checkpoint's
tokenizer, and runs vLLM's `MultiModalProcessor.apply` on the token prompt, on
the CPU, at the case's `--video-pruning-rate`, with black frames of the case's
size. vLLM first looks for the ids of `<video>`. When a video has no match, it
replaces the text and encodes the prompt again.

`vllm_nano_omni_prompts.json` holds the sha256 of the config and tokenizer it
read, the video settings of `config.json` and, for each case, the prompt ids and their text, each video, the tokenizer's ids for
each text that the crate encodes, and vLLM's ids as `[id, count]` runs or its error.

    <vLLM 0.34.0 python> generate_vllm.py <Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16 dir, non-weight files>
"""

import hashlib
import importlib.metadata
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
BEFORE = "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n"
AFTER = "<|im_end|>\n<|im_start|>assistant\n<think>\n"
# The start of each video's first frame label, which the crate encodes after the text before a video.
LABEL = "Frame 1 sampled at"
# name: (user text, videos as (width, height, frames, fps), pruning rate[, tokens to add to the tokenizer])
CASES = {
    "text_after_newline": ("<video>\nDescribe it.", [(512, 512, 8, 30.0)], 0.75),
    "video_only": ("<video>", [(512, 512, 8, 30.0)], 0.75),
    "blank_line": ("<video>\n\nDescribe it.", [(512, 512, 8, 30.0)], 0.0),
    "portrait_odd": ("<video>\nWhat happens?", [(360, 640, 5, 23.976)], 0.0),
    "two_videos": ("<video>\n<video>\nCompare them.", [(640, 360, 4, 24.0), (640, 360, 6, 30.0)], 0.75),
    "tab_before_video": ("Look \t<video>\nDescribe it.", [(512, 512, 2, 30.0)], 0.0),
    "literal_image": ("<video>\nWhat does the literal <image> mean?", [(512, 512, 8, 30.0)], 0.75),
    # vLLM fails: " Frame" is one id, so the replacement is not found.
    "space_before_video": ("Look <video>\nDescribe it.", [(512, 512, 2, 30.0)], 0.0),
    # A "Frame 1" token splits " Frame" off, so vLLM serves it. Last: it changes the shared tokenizer.
    "added_frame_token": ("Look <video>\nDescribe it.", [(512, 512, 2, 30.0)], 0.0, ["Frame 1"]),
}


def digest(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def runs(ids):
    out = []
    for id_ in ids:
        if out and out[-1][0] == id_:
            out[-1][1] += 1
        else:
            out.append([id_, 1])
    return out


def separators(indices, fps, temporal):
    """vLLM's `get_video_repl` frame labels, one per group of frames."""
    from vllm.transformers_utils.processors.nano_nemotron_vl import calculate_timestamps

    stamps = calculate_timestamps(indices, int(1000 / fps))
    out = []
    for group, start in enumerate(range(0, len(indices), temporal)):
        frames = [
            f"{'Frame' if i == start else 'frame'} {i + 1} sampled at {stamps[i]:.2f} seconds"
            for i in range(start, min(start + temporal, len(indices)))
        ]
        out.append(("\n" if group else "") + " and ".join(frames) + ": ")
    return out


def main(model_dir):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from vllm.config import ModelConfig
    from vllm.multimodal import MULTIMODAL_REGISTRY
    from vllm.multimodal.processing import ProcessorInputs, TimingContext

    vision = json.load(open(os.path.join(model_dir, "config.json")))["vision_config"]
    video = {
        key: vision[key]
        for key in ("video_temporal_patch_size", "video_target_num_patches", "video_maintain_aspect_ratio")
    }
    processors = {}
    cases = []
    for name, (text, videos, rate, *added) in CASES.items():
        if rate not in processors:
            config = ModelConfig(
                model=model_dir,
                trust_remote_code=True,
                video_pruning_rate=rate,
                limit_mm_per_prompt={"image": 0, "video": 2, "audio": 0},
            )
            processors[rate] = MULTIMODAL_REGISTRY.create_processor(config)
        processor = processors[rate]
        tokenizer = processor.info.get_tokenizer()
        if added:
            tokenizer.add_tokens(added[0])
        encode = lambda s: tokenizer.encode(s, add_special_tokens=False)
        prompt_ids = encode(BEFORE + text + AFTER)
        prompt_text = tokenizer.decode(prompt_ids)
        spans = prompt_text.split("<video>", len(videos))
        items, records = [], []
        texts = ["<video>", LABEL, *spans, *(span + LABEL for span in spans[:-1])]
        for width, height, frames, fps in videos:
            indices = list(range(frames))
            metadata = {"fps": fps, "frames_indices": indices, "total_num_frames": frames, "duration": frames / fps}
            items.append((np.zeros((frames, height, width, 3), np.uint8), metadata))
            records.append({"width": width, "height": height, "frame_indices": indices, "fps": fps})
            texts += separators(indices, fps, video["video_temporal_patch_size"])
        inputs = ProcessorInputs(prompt_ids, processor.info.parse_mm_data({"video": items}), hf_processor_mm_kwargs={})
        case = {
            "name": name,
            "pruning_rate": rate,
            "videos": records,
            "prompt_ids": prompt_ids,
            "prompt_text": prompt_text,
            "texts": {s: encode(s) for s in texts},
        }
        if added:
            case["added_tokens"] = added[0]
        try:
            case["vllm_ids"] = runs(processor.apply(inputs, TimingContext(enabled=False))["prompt_token_ids"])
        except RuntimeError as error:
            case["vllm_error"] = str(error).splitlines()[0]
        cases.append(case)
    record = {
        "source": f"vLLM {importlib.metadata.version('vllm')} MultiModalProcessor.apply on the token prompt",
        "sha256": {name: digest(os.path.join(model_dir, name)) for name in ("config.json", "tokenizer.json")},
        "video": video,
        "cases": cases,
    }
    # One case per line: the id lists are long.
    head = json.dumps({key: record[key] for key in ("source", "sha256", "video")}, indent=1)[:-2]
    with open(os.path.join(ROOT, "vllm_nano_omni_prompts.json"), "w") as f:
        f.write(head + ',\n "cases": [\n' + ",\n".join(json.dumps(case) for case in cases) + "\n ]\n}\n")


if __name__ == "__main__":
    main(sys.argv[1])
