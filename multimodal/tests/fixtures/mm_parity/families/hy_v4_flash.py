# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hy4-flash (`hy_v4_flash`): the cases of `families/hy_v4_vl.py`, with the
same spec. Transformers has no `hy_v4_flash` model type and no
`HYV4FlashProcessor`, the class that `processor_config.json` names, so
`AutoProcessor` gives only the tokenizer. The baseline is transformers'
`HYV4VLProcessor` on the checkpoint's files. vLLM serves the checkpoint with
its own `HYV4VLProcessor` (`vllm/transformers_utils/processors/hy_v4.py`).
Its image settings equal Hy4's; its video settings differ.
`get_rope_index` runs on a default `HYV4VLConfig` with the checkpoint's
`spatial_merge_size`, the one field of the config that it reads."""

import functools
import json
from pathlib import Path

import torch
from transformers.models.hy_v4_vl import (
    HYV4VLConfig,
    HYV4VLImageProcessorPil,
    HYV4VLModel,
    HYV4VLProcessor,
)

from families import hy_v4_vl

FILE = "hy4-flash.json"
TARGET = hy_v4_vl.TARGET
ID_MAP = hy_v4_vl.ID_MAP
CRATE = hy_v4_vl.CRATE
request = hy_v4_vl.request


def load(model_dir, backend):
    """`HYV4VLProcessor` on the checkpoint's files, with the image processor of `backend`."""
    processor = HYV4VLProcessor.from_pretrained(model_dir)
    if backend == "pil":
        processor.image_processor = HYV4VLImageProcessorPil.from_pretrained(model_dir)
    return processor


def rope_model(model_dir):
    config = json.loads((Path(model_dir) / "config.json").read_text())
    merge = config["vision_config"]["spatial_merge_size"]
    with torch.device("meta"):
        return HYV4VLModel(HYV4VLConfig(vision_config={"spatial_merge_size": merge}))


spec_shared = functools.partial(hy_v4_vl.spec_shared, load=load)
cases = functools.partial(hy_v4_vl.cases, load=load)
ADAPTERS = {
    "hf": functools.partial(
        hy_v4_vl.run_hf,
        load=load,
        rope=rope_model,
        source="HYV4VLProcessor.from_pretrained(model_dir)(text, images=load_image(bytes)), the "
        "prompt without added special tokens, and HYV4VLModel.get_rope_index on the meta device",
    ),
    "vllm": hy_v4_vl.run_vllm,
}
