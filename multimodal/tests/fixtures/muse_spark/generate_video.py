# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Record SGLang's Muse Spark video path as `video.json`: `_video_frames` over
decoder-like inputs, and `preprocess_video` over drawn frames, with the
checkpoint's `video_processor` values and the Pillow resize.

    PYTHONPATH=<sglang>/python python generate_video.py > video.json
"""

import hashlib
import json
import sys
from sglang.test.test_utils import maybe_stub_sgl_kernel
maybe_stub_sgl_kernel()
import torch
from sglang.srt.multimodal.processors.muse_spark_omni import PreprocessConfig, _video_frames, preprocess_video

cfg = PreprocessConfig(patch_size=14, patch_temporal=2, downsample_factor=2, num_frames_per_video=600,
                       max_tokens_per_frame=256, timestamp_format="Time: {timestamp:.2f}s", sampling_fps=2.0,
                       use_rust_resize=False)

class Fake:
    def __init__(self, n, fps, frame=None):
        self.n, self.avg_fps, self.frame = n, fps, frame
    def __len__(self):
        return self.n
    def __getitem__(self, i):
        return i if self.frame is None else self.frame(i)

out = {"indices": [], "videos": []}
for n, fps in [(1, 30.0), (3, 30.0), (5, 30.0), (12, 4.0), (299, 29.97), (300, 30.0), (601, 0.0), (7200, 24.0), (40000, 59.94), (31, 2.0)]:
    frames, _ = _video_frames(Fake(n, fps), cfg)
    out["indices"].append({"total": n, "fps": fps, "frames": frames})

def pattern(h, w, seed):
    def frame(i):
        y = torch.arange(h).view(h, 1, 1); x = torch.arange(w).view(1, w, 1); c = torch.arange(3).view(1, 1, 3)
        return ((seed + i * 7 + y * 3 + x * 5 + c * 11) % 256).to(torch.uint8)
    return frame

for n, fps, h, w in [(3, 30.0, 30, 40), (12, 4.0, 60, 90), (1, 25.0, 450, 800)]:
    video = preprocess_video(Fake(n, fps, pattern(h, w, n)), cfg)
    t = video.tensor.contiguous()
    out["videos"].append({"total": n, "fps": fps, "h": h, "w": w, "shape": list(t.shape),
        "sha256": hashlib.sha256(t.numpy().astype("<f4").tobytes()).hexdigest(),
        "patches_per_clip": video.patches_per_clip, "timestamps": video.timestamps,
        "text": [cfg.format_timestamp(s) for s in video.timestamps]})
json.dump(out, sys.stdout)
