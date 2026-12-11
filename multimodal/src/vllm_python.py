# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The installed vLLM's own processor, called from `vllm_python.rs`.

Model rules stay in vLLM. Beyond its public API this file reaches into vLLM
internals, which a vLLM release may change (see `TESTED_VLLM_VERSION`):
- `video_decoders._BACKEND_OPTION_DEFAULTS` and a module injected as
  `vllm.multimodal.video_decoders.dynamo` register the crate's decoder;
- `loader_cls._prepare_source` and `compute_frames_index_to_sample` let the
  model's loader pick the frames, as vLLM's OpenCV backend does.
"""

import json
import sys
import types

import numpy as np
import torch
import vllm
from PIL import Image
from vllm import EngineArgs
from vllm.model_executor.model_loader.utils import get_model_architecture
from vllm.multimodal import MULTIMODAL_REGISTRY, video_decoders
from vllm.multimodal.media import ImageMediaIO, VideoMediaIO
from vllm.multimodal.processing.context import TimingContext
from vllm.multimodal.processing.inputs import ProcessorInputs
from vllm.multimodal.video import get_video_loader_backend_for_processor
from vllm.multimodal.video_decoders import (
    VideoSourceMetadata,
    charge_sampled_frames,
    check_frame_pixel_limit,
    incompatible_backend_options,
)
from vllm.transformers_utils.processor import get_video_processor_cls_name
from vllm.v1.serial_utils import MsgpackEncoder

BACKEND = "dynamo"
_decoder = None


class UnsupportedModel(Exception):
    """The installed vLLM has no multimodal processor for this model."""


def decode_dynamo(loader_cls, data, target, sampling_kwargs):
    """vLLM decoder backend: the model's loader picks frames, the crate decodes."""
    total, fps, width, height = _decoder.probe(data)
    check_frame_pixel_limit(width, height)
    source = loader_cls._prepare_source(
        VideoSourceMetadata(total, fps, total / fps if fps > 0 else 0)
    )
    indices = [
        int(i)
        for i in loader_cls.compute_frames_index_to_sample(
            source=source, target=target, **sampling_kwargs
        )
    ]
    # The crate decodes each distinct frame once.
    charge_sampled_frames(len(set(indices)), width, height)
    rgb, count, height, width = _decoder.decode(data, indices)
    frames = np.frombuffer(rgb, np.uint8).reshape(count, height, width, 3)
    return frames, source, indices, indices


def register_backend(decoder):
    """Called once per process, before any processor is built."""
    global _decoder
    _decoder = decoder
    module = types.ModuleType(f"{video_decoders.__name__}.{BACKEND}")
    module.decode_dynamo = decode_dynamo
    sys.modules[module.__name__] = module
    video_decoders._BACKEND_OPTION_DEFAULTS.setdefault(BACKEND, {})


def _rgb_image(item):
    return Image.frombytes("RGB", (item["width"], item["height"]), item["pixels"])


def _audio_waveform(item):
    samples = np.frombuffer(item["samples"], dtype="<f4").copy()
    return samples, item["sample_rate"]


class PythonProcessor:
    def __init__(self, engine_args):
        options = json.loads(engine_args)
        model = options.get("model")
        if not isinstance(model, str) or not model:
            raise ValueError("engine_args must name the model")
        # The Rust-frontend engine forces device normalization off, so normalize here.
        if options.get("mm_device_do_normalize"):
            raise ValueError("mm_device_do_normalize is not supported with the Rust frontend")
        options["mm_device_do_normalize"] = False
        self.config = EngineArgs(**options).create_model_config()
        if not self.config.is_multimodal_model:
            raise UnsupportedModel(f"{model} is not a multimodal model for vLLM {vllm.__version__}")
        self.processor = MULTIMODAL_REGISTRY.create_processor(self.config)
        model_class, _ = get_model_architecture(self.config)
        mm_config = self.config.get_multimodal_config()
        self.converters = {"image": _rgb_image, "video": self._encoded_video, "audio": _audio_waveform}
        supported = dict(self.processor.info.get_supported_mm_limits())
        self.capabilities = {}
        for m in self.converters:
            limit = mm_config.get_limit_per_prompt(m) if m in supported else 0
            if limit:
                self.capabilities[m] = limit if supported[m] is None else min(limit, supported[m])
        if not self.capabilities:
            raise UnsupportedModel(f"{model} has no enabled image, video or audio input")
        # As MediaConnector.fetch_video builds them, with the crate as decoder.
        self.video_io_kwargs = dict(mm_config.media_io_kwargs.get("video", {}))
        if "video_backend" not in self.video_io_kwargs and (
            backend := get_video_loader_backend_for_processor(get_video_processor_cls_name(self.config))
        ):
            self.video_io_kwargs["video_backend"] = backend
        self.metadata = json.dumps({
            "capabilities": self.capabilities,
            "model_capabilities": supported,
            "placeholders": {m: model_class.get_placeholder_str(m, 0) for m in self.capabilities},
            "max_model_len": self.config.max_model_len,
            "dtype": str(self.config.dtype),
            "vllm_version": vllm.__version__,
        })
        self.encoder = MsgpackEncoder(size_threshold=1 << 60)

    def _encoded_video(self, item):
        runtime = None if item["fps"] is None else {"fps": item["fps"]}
        kwargs = VideoMediaIO.merge_kwargs(self.video_io_kwargs, runtime)
        for name in incompatible_backend_options(kwargs.get("backend"), BACKEND):
            kwargs.pop(name, None)
        kwargs["backend"] = BACKEND
        return VideoMediaIO(ImageMediaIO(), **kwargs).load_bytes(item["data"]).media

    def prepare(self, ids, media):
        # The caller checked the modalities and matches the outputs to the inputs.
        grouped = {}
        for item in media:
            grouped.setdefault(item["modality"], []).append(self.converters[item["modality"]](item))
        inputs = ProcessorInputs(
            prompt=ids,
            mm_data_items=self.processor.info.parse_mm_data(grouped, validate=False),
        )
        with torch.inference_mode():
            output = self.processor.apply(inputs, TimingContext(enabled=False))
        features = []
        for modality, positions in output["mm_placeholders"].items():
            for index, position in enumerate(positions):
                buffers = self.encoder.encode(output["mm_kwargs"][modality][index])
                if len(buffers) != 1:
                    raise RuntimeError("Expected inline processor output")
                mask = None if position.is_embed is None else position.is_embed.tolist()
                features.append((modality, index, position.offset, position.length, mask, bytes(buffers[0])))
        return output["prompt_token_ids"], features
