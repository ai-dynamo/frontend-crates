# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""vLLM's own processor on the inputs `vllm_python_parity.rs` gives the wrapper.

Media loads as vLLM's server loads it, with vLLM's default video decoder.
"""

import json

import numpy as np
import torch
from PIL import Image
from vllm import EngineArgs
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalKwargsItem
from vllm.multimodal.media import ImageMediaIO, VideoMediaIO
from vllm.multimodal.processing.context import TimingContext
from vllm.multimodal.processing.inputs import ProcessorInputs
from vllm.multimodal.video import get_video_loader_backend_for_processor
from vllm.transformers_utils.processor import get_video_processor_cls_name
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder


class Reference:
    def __init__(self, engine_args):
        options = json.loads(engine_args)
        options["mm_device_do_normalize"] = False
        config = EngineArgs(**options).create_model_config()
        self.processor = MULTIMODAL_REGISTRY.create_processor(config)
        self.video_io_kwargs = dict(config.get_multimodal_config().media_io_kwargs.get("video", {}))
        # As MediaConnector.fetch_video picks the model's loader.
        if "video_backend" not in self.video_io_kwargs and (
            backend := get_video_loader_backend_for_processor(get_video_processor_cls_name(config))
        ):
            self.video_io_kwargs["video_backend"] = backend
        self.encoder = MsgpackEncoder(size_threshold=1 << 60)
        self.decoder = MsgpackDecoder(MultiModalKwargsItem)

    def tokenize(self, text):
        return self.processor.info.get_tokenizer().encode(text, add_special_tokens=False)

    def _load(self, item):
        if item["modality"] == "image":
            return Image.frombytes("RGB", (item["width"], item["height"]), item["pixels"])
        if item["modality"] == "audio":
            return np.frombuffer(item["samples"], dtype="<f4").copy(), item["sample_rate"]
        runtime = None if item["fps"] is None else {"fps": item["fps"]}
        kwargs = VideoMediaIO.merge_kwargs(self.video_io_kwargs, runtime)
        return VideoMediaIO(ImageMediaIO(), **kwargs).load_bytes(item["data"]).media

    def apply(self, ids, media):
        """Expanded ids and `(modality, index, offset, length, mask, item)` per item."""
        grouped = {}
        for item in media:
            grouped.setdefault(item["modality"], []).append(self._load(item))
        inputs = ProcessorInputs(
            prompt=ids, mm_data_items=self.processor.info.parse_mm_data(grouped, validate=False)
        )
        with torch.inference_mode():
            output = self.processor.apply(inputs, TimingContext(enabled=False))
        items = []
        for modality, positions in output["mm_placeholders"].items():
            for index, position in enumerate(positions):
                mask = None if position.is_embed is None else position.is_embed.tolist()
                item = output["mm_kwargs"][modality][index]
                items.append((modality, index, position.offset, position.length, mask, item))
        return output["prompt_token_ids"], items

    def compare(self, kwargs_msgpack, reference, atol):
        """Differences between the wrapper's item and the reference item.

        Integer tensors must be equal; float tensors may differ by `atol`.
        Returns `(mismatches, largest float difference)`.
        """
        ours = self.decoder.decode(kwargs_msgpack)
        # Compare what the engine reads: the wire form normalizes field slices.
        reference = self.decoder.decode(self.encoder.encode(reference))
        if ours.keys() != reference.keys():
            return [f"fields {sorted(ours)} != {sorted(reference)}"], 0.0
        mismatches, largest = [], [0.0]

        def check(name, a, b):
            if isinstance(b, (list, tuple)):
                if not isinstance(a, (list, tuple)) or len(a) != len(b):
                    mismatches.append(f"{name}: nesting differs")
                    return
                for i, (x, y) in enumerate(zip(a, b)):
                    check(f"{name}[{i}]", x, y)
            elif not isinstance(b, torch.Tensor):
                if a != b:
                    mismatches.append(f"{name}: {a!r} != {b!r}")
            elif not isinstance(a, torch.Tensor) or a.shape != b.shape or a.dtype != b.dtype:
                mismatches.append(f"{name}: {_describe(a)} != {_describe(b)}")
            elif not b.is_floating_point():
                if not torch.equal(a, b):
                    mismatches.append(f"{name}: integer values differ")
            elif b.numel():
                diff = (a.float() - b.float()).abs().max().item()
                largest[0] = max(largest[0], diff)
                if diff > atol:
                    mismatches.append(f"{name}: max |diff| {diff} > {atol}")

        for name in reference:
            # The field says how the engine batches the value.
            if ours[name].field != reference[name].field:
                mismatches.append(f"{name}: field {ours[name].field} != {reference[name].field}")
            check(name, ours[name].data, reference[name].data)
        return mismatches, largest[0]


def _describe(value):
    if isinstance(value, torch.Tensor):
        return f"{value.dtype}{list(value.shape)}"
    return type(value).__name__
