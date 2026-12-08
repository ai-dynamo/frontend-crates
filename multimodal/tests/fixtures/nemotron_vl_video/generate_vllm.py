# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Record Nemotron 3 Nano Omni video prompts from vLLM 0.34.0.

Each case writes a chat prompt with `<video>`, encodes it with the checkpoint's
tokenizer, and runs vLLM's `MultiModalProcessor.apply` on the token prompt, on
the CPU, at the case's `--video-pruning-rate`, with black frames of the case's
size. vLLM first looks for the ids of `<video>`. When a video has no match, it
replaces the text and encodes the prompt again.

`vllm_nano_omni_prompts.json` holds the sha256 of the config and tokenizer it
read, the video settings of `config.json` and, for each case, the prompt ids and their text, each video, the ids of each
video's replacement and their text, the tokenizer's ids for each text that the crate encodes, and vLLM's ids as
`[id, count]` runs or its error.

    <vLLM 0.34.0 python> generate_vllm.py <Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16 dir, non-weight files>
"""

import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
BEFORE = "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n"
AFTER = "<|im_end|>\n<|im_start|>assistant\n<think>\n"
# name: (user text, videos as (width, height, frames, fps), pruning rate[, tokens to add, each a string or (string, options)])
CASES = {
    "text_after_newline": ("<video>\nDescribe it.", [(512, 512, 8, 30.0)], 0.75),
    "video_only": ("<video>", [(512, 512, 8, 30.0)], 0.75),
    "blank_line": ("<video>\n\nDescribe it.", [(512, 512, 8, 30.0)], 0.0),
    "portrait_odd": ("<video>\nWhat happens?", [(360, 640, 5, 23.976)], 0.0),
    "two_videos": ("<video>\n<video>\nCompare them.", [(640, 360, 4, 24.0), (640, 360, 6, 30.0)], 0.75),
    "tab_before_video": ("Look \t<video>\nDescribe it.", [(512, 512, 2, 30.0)], 0.0),
    "literal_image": ("<video>\nWhat does the literal <image> mean?", [(512, 512, 8, 30.0)], 0.75),
    # A copy of the replacement with one `<image>`: vLLM looks for the whole run, so it skips the copy.
    "replacement_copy": (
        "Frame 1 sampled at 0.00 seconds and frame 2 sampled at 0.03 seconds: <img><image></img>\n<video>\nDescribe it.",
        [(512, 512, 2, 30.0)],
        0.0,
    ),
    # vLLM fails: " Frame" is one id, so the replacement is not found.
    "space_before_video": ("Look <video>\nDescribe it.", [(512, 512, 2, 30.0)], 0.0),
    # Each case below adds a token to the tokenizer, as tokenizer.json lists one (not normalized, so it
    # can cross a special token), in its own process: vLLM shares one tokenizer.
    # "Frame 1" splits " Frame" off, so vLLM serves it.
    "added_frame_token": ("Look <video>\nDescribe it.", [(512, 512, 2, 30.0)], 0.0, ["Frame 1"]),
    # The token runs into the first label's timestamp, and vLLM serves it.
    "timestamp_token": ("Look <video>\nDescribe it.", [(512, 512, 2, 30.0)], 0.0, ["Frame 1 sampled at 0.00"]),
    # vLLM fails: the token runs from the text into the label.
    "crossing_token": ("Look <video>\nDescribe it.", [(512, 512, 2, 30.0)], 0.0, ["Look Frame 1 sampled at 0.00"]),
    # vLLM fails: the token runs from the replacement's `</img>` into the text.
    "closing_token": ("Look\t<video>\nDescribe it.", [(512, 512, 2, 30.0)], 0.0, ["</img>\nDescribe"]),
    # vLLM fails: it encodes each label alone, and the token crosses `</img>` between two frame groups.
    "inner_token": ("<video>\nDescribe it.", [(512, 512, 4, 30.0)], 0.0, ["</img>\nFrame 3"]),
    # vLLM fails: the token crosses `<img>` after each label.
    "image_start_token": ("<video>\nDescribe it.", [(512, 512, 4, 30.0)], 0.0, ["seconds: <img>"]),
    # vLLM fails: with EVS, a frame group with no tokens writes `<img></img>`, which the token joins.
    "empty_group_token": ("<video>\nDescribe it.", [(512, 512, 4, 30.0)], 0.75, ["<img></img>"]),
    # vLLM writes the decoded replacement into the prompt, and decoding drops the space before a token
    # added with `lstrip`: "Frame 1sampled". The label still encodes to its ids, so vLLM serves it.
    "lstrip_token": ("<video>\nDescribe it.", [(512, 512, 2, 30.0)], 0.0, [("sampled", {"lstrip": True})]),
    # vLLM fails: with `single_word`, "1sampled" does not take the token, so the label encodes to other ids.
    "lstrip_word_token": (
        "<video>\nDescribe it.",
        [(512, 512, 2, 30.0)],
        0.0,
        [("sampled", {"lstrip": True, "single_word": True})],
    ),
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


def record(model_dir, names):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from vllm.config import ModelConfig
    from vllm.multimodal import MULTIMODAL_REGISTRY
    from tokenizers import AddedToken
    from vllm.multimodal.processing import ProcessorInputs, TimingContext

    vision = json.load(open(os.path.join(model_dir, "config.json")))["vision_config"]
    video = {
        key: vision[key]
        for key in ("video_temporal_patch_size", "video_target_num_patches", "video_maintain_aspect_ratio")
    }
    processors = {}
    cases = []
    for name in names:
        text, videos, rate, *added = CASES[name]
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
            tokens = [(token, {}) if isinstance(token, str) else token for token in added[0]]
            tokenizer.add_tokens([AddedToken(token, normalized=False, **options) for token, options in tokens])
        encode = lambda s: tokenizer.encode(s, add_special_tokens=False)
        prompt_ids = encode(BEFORE + text + AFTER)
        prompt_text = tokenizer.decode(prompt_ids)
        spans = prompt_text.split("<video>", len(videos))
        markers = [tokenizer.convert_tokens_to_ids(token) for token in ("<img>", "<image>", "</img>")]
        items, records, replacements, decoded = [], [], [], []
        texts = ["<video>"]
        for width, height, frames, fps in videos:
            indices = list(range(frames))
            metadata = {"fps": fps, "frames_indices": indices, "total_num_frames": frames, "duration": frames / fps}
            items.append((np.zeros((frames, height, width, 3), np.uint8), metadata))
            records.append({"width": width, "height": height, "frame_indices": indices, "fps": fps})
            labels = separators(indices, fps, video["video_temporal_patch_size"])
            texts += labels
            # One `<image>` for each group that keeps tokens: with EVS, vLLM keeps them all in the first.
            kept = [group == 0 or rate == 0.0 for group in range(len(labels))]
            ids = []
            for label, keep in zip(labels, kept):
                ids += encode(label) + [markers[0]] + [markers[1]] * keep + [markers[2]]
            replacements.append(tokenizer.decode(ids))
            decoded.append([ids, replacements[-1]])
        # Each span with the replacements on either side of it.
        for index, span in enumerate(spans):
            before = replacements[index - 1] if index else ""
            texts.append(before + span + (replacements[index] if index + 1 < len(spans) else ""))
        inputs = ProcessorInputs(prompt_ids, processor.info.parse_mm_data({"video": items}), hf_processor_mm_kwargs={})
        case = {
            "name": name,
            "pruning_rate": rate,
            "videos": records,
            "prompt_ids": prompt_ids,
            "prompt_text": prompt_text,
            "decoded": decoded,
            "texts": {s: encode(s) for s in texts},
        }
        if added:
            case["added_tokens"] = added[0]
        try:
            case["vllm_ids"] = runs(processor.apply(inputs, TimingContext(enabled=False))["prompt_token_ids"])
        except RuntimeError as error:
            case["vllm_error"] = str(error).splitlines()[0]
        cases.append(case)
    return video, cases


def main(model_dir):
    stock = [name for name, case in CASES.items() if len(case) == 3]
    video, cases = record(model_dir, stock)
    for name in CASES:
        if name not in stock:
            child = [sys.executable, os.path.abspath(__file__), model_dir, name]
            out = subprocess.run(child, check=True, capture_output=True, text=True).stdout
            cases.append(json.loads(out.splitlines()[-1]))
    fixture = {
        "source": f"vLLM {importlib.metadata.version('vllm')} MultiModalProcessor.apply on the token prompt",
        "sha256": {name: digest(os.path.join(model_dir, name)) for name in ("config.json", "tokenizer.json")},
        "video": video,
        "cases": cases,
    }
    # One case per line: the id lists are long.
    head = json.dumps({key: fixture[key] for key in ("source", "sha256", "video")}, indent=1)[:-2]
    with open(os.path.join(ROOT, "vllm_nano_omni_prompts.json"), "w") as f:
        f.write(head + ',\n "cases": [\n' + ",\n".join(json.dumps(case) for case in cases) + "\n ]\n}\n")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        print(json.dumps(record(sys.argv[1], [sys.argv[2]])[1][0]))
    else:
        main(sys.argv[1])
