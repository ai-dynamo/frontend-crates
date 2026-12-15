// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde::Deserialize;
use std::collections::HashMap;

#[derive(Clone, Debug, Deserialize)]
pub struct VllmProcessorMetadata {
    /// Intersection of processor support and implemented wrapper input paths.
    pub capabilities: HashMap<String, Option<usize>>,
    /// Processor-declared support; not a claim of wrapper implementation.
    pub model_capabilities: HashMap<String, Option<usize>>,
    /// The model's placeholder text per enabled modality; `None` when vLLM
    /// inserts the placeholder itself.
    pub placeholders: HashMap<String, Option<String>>,
    pub max_model_len: usize,
    pub dtype: String,
    /// The installed vLLM's `__version__`.
    pub vllm_version: String,
}

/// Tightly packed RGB pixels. The caller owns decode and alpha policy.
pub struct RgbImageInput<'a> {
    pub width: u32,
    pub height: u32,
    pub pixels: &'a [u8],
}

/// An encoded video and its request-level sampling rate. vLLM's video loader
/// for the model picks the frames; this crate decodes them.
pub struct EncodedVideoInput<'a> {
    pub bytes: &'a [u8],
    /// Request `fps`, merged over the configured `media_io_kwargs["video"]`.
    pub fps: Option<f64>,
}

/// Mono float32 PCM at its actual decoded rate. vLLM's data parser owns
/// resampling to the model feature extractor's target rate.
pub struct AudioWaveformInput<'a> {
    pub samples: &'a [f32],
    pub sample_rate: u32,
    pub channels: u16,
}

/// Ordered media for one request: decoded images and audio, encoded video.
#[non_exhaustive]
pub enum MediaInput<'a> {
    Image(RgbImageInput<'a>),
    Video(EncodedVideoInput<'a>),
    Audio(AudioWaveformInput<'a>),
}

impl MediaInput<'_> {
    pub fn modality(&self) -> &'static str {
        match self {
            Self::Image(_) => "image",
            Self::Video(_) => "video",
            Self::Audio(_) => "audio",
        }
    }
}

#[non_exhaustive]
pub struct VllmProcessorRequest<'a> {
    pub prompt_token_ids: &'a [u32],
    pub media: &'a [MediaInput<'a>],
}

impl<'a> VllmProcessorRequest<'a> {
    pub fn new(prompt_token_ids: &'a [u32], media: &'a [MediaInput<'a>]) -> Self {
        Self {
            prompt_token_ids,
            media,
        }
    }
}

/// vLLM-specific export, not a native ProcessedItem. `item_index` is local to
/// `modality` in request order, rather than the item's output iteration order.
/// Opaque kwargs retain the Python processor's layouts and CPU field policies.
#[derive(Debug)]
pub struct VllmPreparedItem {
    pub modality: String,
    pub item_index: usize,
    pub offset: usize,
    pub length: usize,
    pub is_embed: Option<Vec<bool>>,
    pub kwargs_msgpack: Vec<u8>,
}

#[derive(Debug)]
pub struct VllmPreparedOutput {
    pub prompt_token_ids: Vec<u32>,
    pub items: Vec<VllmPreparedItem>,
}
