# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run in an upstream container with cached Qwen3-VL/Qwen3-ASR processor files.

HF_HUB_OFFLINE=1 python generate.py /path/to/families > hf.json
"""

import hashlib
import json
from pathlib import Path
import sys

import PIL
from PIL import Image, ImageOps
import torch
import transformers
from torchcodec.decoders import AudioDecoder
from transformers import AutoProcessor

torch.set_num_threads(1)
here = Path(__file__).resolve().parent
families = Path(sys.argv[1])
vl = AutoProcessor.from_pretrained(families / "qwen3_vl", local_files_only=True)
ip = vl.image_processor
spec = {
    "family": "qwen_vl",
    "image_token_id": vl.tokenizer.convert_tokens_to_ids(vl.image_token),
    "patch_size": ip.patch_size,
    "merge_size": ip.merge_size,
    "temporal_patch_size": ip.temporal_patch_size,
    "min_pixels": ip.size["shortest_edge"],
    "max_pixels": ip.size["longest_edge"],
    "image_mean": ip.image_mean,
    "image_std": ip.image_std,
}
image_cases = []
for names in [
    ["tiff_lzw_32x32.tif"],
    ["ico.ico"],
    ["avif_32x32.avif"],
    ["avif_10bit.avif"],
    ["jpeg_exif_orient6.jpg"],
    ["png_palette_trns.png"],
    ["jpeg_exif_orient6.jpg", "tiff_lzw_32x32.tif"],
]:
    images = [ImageOps.exif_transpose(Image.open(here / name)).convert("RGB") for name in names]
    out = vl(text=[vl.image_token * len(names)], images=images, return_tensors="pt")
    image_cases.append({
        "files": names,
        "sizes": [list(im.size) for im in images],
        "grids": out["image_grid_thw"].tolist(),
        "num_input_ids": out["input_ids"].numel(),
        "input_ids_sha256": hashlib.sha256(out["input_ids"].numpy().astype("<i4").tobytes()).hexdigest(),
    })

asr = AutoProcessor.from_pretrained(families / "qwen3_asr", local_files_only=True)
audio_cases = []
for name in ["m4a_aac.m4a", "ogg_opus.opus", "webm_vorbis.webm"]:
    data = AudioDecoder((here / name).read_bytes(), sample_rate=16000, num_channels=1)
    samples = data.get_all_samples().data[0].numpy()
    out = asr(text=[asr.audio_token], audio=[samples], sampling_rate=16000, return_tensors="pt")
    token_id = asr.tokenizer.convert_tokens_to_ids(asr.audio_token)
    audio_cases.append({
        "file": name,
        "frames_16khz": len(samples),
        "tokens": int((out["input_ids"] == token_id).sum()),
    })

print(json.dumps({
    "target": "hf",
    "transformers": transformers.__version__,
    "pillow": PIL.__version__,
    "image_spec": spec,
    "images": image_cases,
    "audio": audio_cases,
}, indent=2))
