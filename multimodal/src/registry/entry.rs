// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The registry entry of each family and modality: the facts a host reads at
//! load to serve that modality, so a host keeps no table of families.

use super::ProcessorSpec;
use crate::models::glm5_next::Glm5NextVideoBudget;
use crate::models::muse_spark::MuseSparkAudioSpec;
use crate::processor::Modality;
use crate::{MmError, Result};

/// How a host serves one modality of a spec.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ModalityEntry {
    pub marker: Marker,
    /// The processor reads the alpha channel: it composites transparency
    /// itself after the resize, so the image it takes keeps its alpha. When
    /// false, it takes RGB, and [`crate::processor::MmFamilyProcessor::decode_image`]
    /// gives the family's own way to flatten transparency.
    pub reads_alpha: bool,
    /// The rate the processor takes audio at, so a host resamples to it.
    /// `None` for image and video.
    pub sample_rate: Option<u32>,
}

/// How the prompt marks each item before the layout expands it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Marker {
    /// An unexpanded prompt holds this id once per item.
    Id(i32),
    /// The prompt holds `-k` for item `k` (from 1, in prompt order), and the
    /// layout keeps `-k` at each of its feature positions. The model reads
    /// this id there, so a host writes it over each negative id after the
    /// layout.
    Ordinal(i32),
}

impl ProcessorSpec {
    /// The registry entry of `modality`, when the crate runs the whole pipeline
    /// for it: decode, resize, patch, the token count and the named fields of
    /// [`crate::processor::MmFamilyProcessor::engine_fields`]. One arm per
    /// family, so a new variant does not compile until it declares its entries.
    /// `Err(Unsupported)` otherwise: the spec takes no `modality`, no one id
    /// marks its items (a video id that equals the image id marks no video apart
    /// from the images, and GLM-5.3-Flash's layout reads that id as video), the
    /// family names no fields for it, or an item's token count depends on the
    /// request's other items, so a host that caches items gets other counts
    /// (GLM-5.3-Flash video under the opt-in [`Glm5NextVideoBudget::Split`]).
    /// Nemotron 3 Nano Omni images under the vLLM profile size by the request
    /// too, and still have an entry, because vLLM's processor cache also keeps an
    /// image's item from the request that first processed it.
    pub fn entry(&self, modality: Modality) -> Result<ModalityEntry> {
        use Modality::{Audio, Image, Video};
        let id = |id| ModalityEntry {
            marker: Marker::Id(id),
            reads_alpha: false,
            sample_rate: None,
        };
        let video = |video: i32, image: i32| (video != image).then(|| id(video));
        let image = |marker| (modality == Image).then(|| id(marker));
        let entry = match self {
            ProcessorSpec::QwenVl(spec) => match modality {
                Image => Some(id(spec.image_token_id)),
                Video => {
                    (spec.video.as_ref()).and_then(|v| video(v.video_token_id, spec.image_token_id))
                }
                Audio => None,
            },
            ProcessorSpec::Glm5NextImage(spec) => match modality {
                Image => (spec.planner.video_token_id != Some(spec.planner.image_token_id))
                    .then(|| id(spec.planner.image_token_id)),
                Video => (spec.planner.video.as_ref())
                    .filter(|v| v.budget == Glm5NextVideoBudget::PerVideo)
                    .and(spec.planner.video_token_id)
                    .and_then(|v| video(v, spec.planner.image_token_id)),
                Audio => None,
            },
            ProcessorSpec::KimiK3(spec) => image(spec.image_token_id).map(|entry| ModalityEntry {
                reads_alpha: true,
                ..entry
            }),
            ProcessorSpec::KimiK25(spec) => image(spec.image_token_id),
            ProcessorSpec::DeepseekV41(spec) => image(spec.image_token_id),
            ProcessorSpec::MuseSpark(spec) => image(spec.image_token_id),
            ProcessorSpec::MuseSparkOmni(spec) => match modality {
                Image => Some(id(spec.image.image_token_id)),
                Audio => spec.audio.as_ref().map(|audio| ModalityEntry {
                    sample_rate: Some(MuseSparkAudioSpec::SAMPLE_RATE),
                    ..id(audio.audio_token_id)
                }),
                Video => (spec.video.as_ref())
                    .and_then(|v| video(v.video_token_id, spec.image.image_token_id)),
            },
            ProcessorSpec::Llava(spec) => image(spec.image_token_id),
            ProcessorSpec::Phi3V(spec) => image(spec.image_token_id).map(|entry| ModalityEntry {
                marker: Marker::Ordinal(spec.image_token_id),
                ..entry
            }),
            ProcessorSpec::Step3Vl(spec) => image(spec.image_token_id),
            ProcessorSpec::Gemma4(spec) => image(spec.image_token_id),
            ProcessorSpec::LlavaNext(spec) => image(spec.image_token_id),
            ProcessorSpec::Llama4(spec) => image(spec.image_id),
            ProcessorSpec::Pixtral(spec) => image(spec.image_token_id),
            ProcessorSpec::HyV4Vl(spec) => match modality {
                Image => Some(id(spec.image_token_id)),
                Video => {
                    (spec.video.as_ref()).and_then(|v| video(v.video_token_id, spec.image_token_id))
                }
                Audio => None,
            },
            ProcessorSpec::Inkling(spec) => image(spec.image_token_id),
            // vLLM's worker fixes the marker, the placeholder and a 40x40 patch.
            ProcessorSpec::Inkling2(spec) => image(spec.image_token_id).filter(|_| {
                (spec.image_token_id, spec.patch_height, spec.patch_width) == (200054, 40, 40)
                    && spec.content_image_id.is_none_or(|id| id == 200005)
            }),
            ProcessorSpec::NemotronVl(spec) if spec.vllm_profile() => image(spec.image_token_id),
            ProcessorSpec::Glm5Next(_) | ProcessorSpec::NemotronVl(_) => None,
            #[cfg(feature = "audio")]
            ProcessorSpec::Qwen3Asr(spec) => (modality == Audio).then(|| ModalityEntry {
                sample_rate: Some(crate::models::qwen3_asr::SAMPLE_RATE),
                ..id(spec.audio_token_id)
            }),
        };
        entry.ok_or_else(|| MmError::unsupported(format!("this spec has no {modality:?} entry")))
    }
}
