# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regenerate `loader_facts.txt`: the frame count, rate and duration that
vLLM's video loaders read for each clip of this directory.

Each line is `file library total fps duration`, or `file library error` when
the library refuses the clip. `opencv` lines come from
`OpenCVVideoBackendMixin.get_video_metadata` and `torchcodec` lines from
`TorchCodecVideoBackendMixin.get_torchcodec_metadata`, both of vLLM v0.35.0
(`vllm/multimodal/video_decoders/`), run unchanged on the real libraries.
SGLang v1.0.0 reads the same two torchcodec values (`len(decoder)` and
`metadata.average_fps`) in its `VideoDecoderWrapper`.

    pip install opencv-python-headless torch torchcodec
    python multimodal/tests/fixtures/video_decode/loader_facts.py

The two vLLM files are downloaded at the pinned commit into a temporary
package. The vLLM modules that they import but do not need for this (logger,
environment, platform, import helpers) are replaced by the stubs below, so
vLLM itself is not installed. The recorded file was made with
opencv-python-headless 5.1.0.95 (its own FFmpeg, libavformat 63.1.102), and
torchcodec 0.17.0+cpu on torch 2.14.1+cpu and FFmpeg 6.1.1.
"""

import logging
import sys
import tempfile
import urllib.request
from pathlib import Path

VLLM_SHA = "4cc0dd4cb95e7cbe783e2532778520cfda95b914"  # vLLM v0.35.0
VLLM_URL = f"https://raw.githubusercontent.com/vllm-project/vllm/{VLLM_SHA}/"
PINNED = [
    "vllm/multimodal/video_decoders/base.py",
    "vllm/multimodal/video_decoders/opencv.py",
    "vllm/multimodal/video_decoders/torchcodec.py",
]
STUBS = {
    "vllm/__init__.py": "",
    "vllm/multimodal/__init__.py": "",
    "vllm/multimodal/video_decoders/__init__.py": "",
    "vllm/utils/__init__.py": "",
    # The default of `VLLM_MAX_IMAGE_PIXELS`.
    "vllm/envs.py": "VLLM_MAX_IMAGE_PIXELS = 178_956_970\n",
    "vllm/logger.py": (
        "import logging\n"
        "def init_logger(name):\n"
        "    logger = logging.getLogger(name)\n"
        "    logger.warning_once = logger.warning\n"
        "    return logger\n"
    ),
    "vllm/platforms.py": (
        "class _Cpu:\n"
        "    def is_cuda(self):\n"
        "        return False\n"
        "current_platform = _Cpu()\n"
    ),
    "vllm/utils/import_utils.py": (
        "class PlaceholderModule:\n"
        "    def __init__(self, name):\n"
        "        self.name = name\n"
        "    def placeholder_attr(self, attr):\n"
        "        return self\n"
        "def check_torchcodec_available():\n"
        "    import torchcodec  # noqa: F401\n"
    ),
}


def main() -> None:
    here = Path(__file__).parent
    with tempfile.TemporaryDirectory() as package:
        for name, text in STUBS.items():
            path = Path(package, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        for name in PINNED:
            text = urllib.request.urlopen(VLLM_URL + name).read().decode()  # noqa: S310
            Path(package, name).write_text(text)
        sys.path.insert(0, package)
        logging.disable(logging.CRITICAL)
        from vllm.multimodal.video_decoders.opencv import OpenCVVideoBackendMixin
        from vllm.multimodal.video_decoders.torchcodec import TorchCodecVideoBackendMixin

        def opencv(data):
            return OpenCVVideoBackendMixin.get_video_metadata(data)

        def torchcodec(data):
            decoder = TorchCodecVideoBackendMixin.make_torchcodec_decoder(data)
            return TorchCodecVideoBackendMixin.get_torchcodec_metadata(decoder)

        lines = []
        clips = sorted(p for p in here.rglob("*") if p.suffix in (".mp4", ".webm"))
        for clip in clips:
            data = clip.read_bytes()
            name = clip.relative_to(here).as_posix()
            for library, read in [("opencv", opencv), ("torchcodec", torchcodec)]:
                try:
                    source = read(data)
                except Exception:  # noqa: BLE001
                    lines.append(f"{name} {library} error")
                    continue
                lines.append(f"{name} {library} {source.total_frames_num} "
                             f"{float(source.original_fps)!r} {float(source.duration)!r}")
    out = here / "loader_facts.txt"
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
