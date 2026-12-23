# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gemma 4 12B (`gemma4_unified`): the cases of `families/gemma4.py` on the
torchvision backend, its only one. The processor packs each 3x3 window of
16-pixel patches into one 48-pixel patch, so an image is its
`[max_soft_tokens, 6912]` slice of `pixel_values`."""

from families import gemma4

FILE = "gemma-4-12B.json"
TARGET = gemma4.TARGET
ID_MAP = gemma4.ID_MAP
FIELDS = gemma4.FIELDS
CRATE = gemma4.CRATE
ADAPTERS = gemma4.ADAPTERS
request = gemma4.request


def cases(model_dir):
    for case in gemma4.cases(model_dir, backends=("torchvision",)):
        case["spec"] = {**case["spec"], "merge_patches": True}
        yield case
