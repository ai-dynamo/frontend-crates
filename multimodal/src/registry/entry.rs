// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The registry entry of each family and modality: the facts a host reads at
//! load to serve that modality, so a host keeps no table of families.

use super::ProcessorSpec;
use crate::models::glm5_next::Glm5NextVideoBudget;
use crate::models::muse_spark::MuseSparkAudioSpec;
use crate::models::nemotron_vl::{NemotronVlBudget, NemotronVlTileRule};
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
    /// [`crate::processor::MmFamilyProcessor::decode_image`] composites
    /// transparency over the background of the model's own processor, which no
    /// loader flatten gives, so a host must not flatten the image first. Image
    /// entries only.
    pub flattens_alpha: bool,
    /// The rate the processor takes audio at, so a host resamples to it.
    /// `None` for image and video.
    pub sample_rate: Option<u32>,
    /// The item's token count depends on the rest of the request, so a host that
    /// caches items by content keys them by the request or does not cache them.
    pub count_depends_on_request: bool,
    /// `[before, after]`: the template ids next to the placeholder run that the
    /// engine's prompt replacement writes again. The item's span excludes them.
    pub around: [Option<i32>; 2],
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
    /// How an unexpanded prompt marks each item of `modality`, or `None` when
    /// the family has no marker for it. One arm per family and no default, so
    /// a new variant does not compile until it names its markers.
    /// [`entry`](Self::entry) and [`super::ModelFacts::image_marker`] both
    /// read the marker here.
    ///
    /// Every family that takes images has an image marker, whether or not
    /// the spec has an image entry. A video or audio marker is the one of the
    /// entries that exist: a family whose video has no entry (Nemotron VL,
    /// GLM-5-Next without its image processor) gives `None` for it.
    pub fn marker(&self, modality: Modality) -> Option<Marker> {
        use Modality::{Audio, Image, Video};
        let image = |id: i32| (modality == Image).then_some(Marker::Id(id));
        match self {
            ProcessorSpec::QwenVl(spec) => match modality {
                Image => Some(Marker::Id(spec.image_token_id)),
                Video => (spec.video.as_ref()).map(|v| Marker::Id(v.video_token_id)),
                Audio => None,
            },
            ProcessorSpec::Glm5Next(planner) => image(planner.image_token_id),
            ProcessorSpec::Glm5NextImage(spec) => match modality {
                Image => Some(Marker::Id(spec.planner.image_token_id)),
                Video => (spec.planner.video.as_ref())
                    .and(spec.planner.video_token_id)
                    .map(Marker::Id),
                Audio => None,
            },
            ProcessorSpec::KimiK3(spec) => image(spec.image_token_id),
            ProcessorSpec::KimiK25(spec) => image(spec.image_token_id),
            ProcessorSpec::DeepseekV41(spec) => image(spec.image_token_id),
            ProcessorSpec::MuseSpark(spec) => image(spec.image_token_id),
            ProcessorSpec::MuseSparkOmni(spec) => match modality {
                Image => Some(Marker::Id(spec.image.image_token_id)),
                Video => (spec.video.as_ref()).map(|v| Marker::Id(v.video_token_id)),
                Audio => (spec.audio.as_ref()).map(|a| Marker::Id(a.audio_token_id)),
            },
            ProcessorSpec::Llava(spec) => image(spec.image_token_id),
            // `-k` for image `k`. The model reads this id at the features.
            ProcessorSpec::Phi3V(spec) => {
                (modality == Image).then_some(Marker::Ordinal(spec.image_token_id))
            }
            ProcessorSpec::Step3Vl(spec) => image(spec.image_token_id),
            ProcessorSpec::Gemma4(spec) => match modality {
                Image => Some(Marker::Id(spec.image_token_id)),
                Video => (spec.video.as_ref()).map(|v| Marker::Id(v.video_token_id)),
                Audio => None,
            },
            ProcessorSpec::LlavaNext(spec) => image(spec.image_token_id),
            // `<|image|>` in the prompt. The features sit at `<|patch|>`.
            ProcessorSpec::Llama4(spec) => image(spec.image_id),
            ProcessorSpec::Pixtral(spec) => image(spec.image_token_id),
            ProcessorSpec::HyV4Vl(spec) => match modality {
                Image => Some(Marker::Id(spec.image_token_id)),
                Video => (spec.video.as_ref()).map(|v| Marker::Id(v.video_token_id)),
                Audio => None,
            },
            ProcessorSpec::Inkling(spec) => image(spec.image_token_id),
            ProcessorSpec::Inkling2(spec) => image(spec.image_token_id),
            ProcessorSpec::NemotronVl(spec) => image(spec.image_token_id),
            ProcessorSpec::MiniMaxM3(spec) => image(spec.image_token_id),
            #[cfg(feature = "audio")]
            ProcessorSpec::Qwen3Asr(spec) => {
                (modality == Audio).then_some(Marker::Id(spec.audio_token_id))
            }
        }
    }

    /// The registry entry of `modality`, when the crate runs the whole pipeline
    /// for it: decode, resize, patch, the token count and the named fields of
    /// [`crate::processor::MmFamilyProcessor::engine_fields`]. One arm per
    /// family, so a new variant does not compile until it declares its entries.
    /// `Err(Unsupported)` otherwise: the spec takes no `modality`, no one id
    /// marks its items (a video id that equals the image id marks no video apart
    /// from the images, and GLM-5.3-Flash's layout reads that id as video), a
    /// Qwen-VL image or video id is also a vision start or end id, an HY4-VL start
    /// or end id is also an image or video id, the family names no fields for it,
    /// the profile has no pixel path for it (Nemotron VL images under
    /// `closest_patch` with `per_image`), or an Inkling 2 spec has other cells or
    /// marker ids than vLLM's worker fixes.
    pub fn entry(&self, modality: Modality) -> Result<ModalityEntry> {
        use Modality::{Audio, Image, Video};
        // The marker is the family's. The arms say when the crate serves the
        // modality and what else the entry holds.
        let plain = self.marker(modality).map(|marker| ModalityEntry {
            marker,
            reads_alpha: false,
            flattens_alpha: false,
            sample_rate: None,
            count_depends_on_request: false,
            around: [None; 2],
        });
        let distinct = |video: i32, image: i32| plain.filter(|_| video != image);
        let entry = match self {
            ProcessorSpec::QwenVl(spec) if !spec.media_ids_are_distinct() => None,
            ProcessorSpec::QwenVl(spec) => match modality {
                Image => plain,
                Video => (spec.video.as_ref())
                    .and_then(|v| distinct(v.video_token_id, spec.image_token_id)),
                Audio => None,
            },
            ProcessorSpec::Glm5NextImage(spec) => match modality {
                Image => plain
                    .filter(|_| spec.planner.video_token_id != Some(spec.planner.image_token_id)),
                Video => (spec.planner.video.as_ref())
                    .zip(spec.planner.video_token_id)
                    .and_then(|(v, id)| {
                        distinct(id, spec.planner.image_token_id).map(|entry| ModalityEntry {
                            count_depends_on_request: v.budget == Glm5NextVideoBudget::Split,
                            ..entry
                        })
                    }),
                Audio => None,
            },
            ProcessorSpec::KimiK3(_) => plain.map(|entry| ModalityEntry {
                reads_alpha: true,
                ..entry
            }),
            ProcessorSpec::KimiK25(_) => plain,
            ProcessorSpec::DeepseekV41(_) => plain,
            ProcessorSpec::MuseSpark(_) => plain,
            ProcessorSpec::MuseSparkOmni(spec) => match modality {
                Image => plain,
                Audio => plain.map(|entry| ModalityEntry {
                    sample_rate: Some(MuseSparkAudioSpec::SAMPLE_RATE),
                    ..entry
                }),
                Video => (spec.video.as_ref())
                    .and_then(|v| distinct(v.video_token_id, spec.image.image_token_id)),
            },
            ProcessorSpec::Llava(_) => plain,
            ProcessorSpec::Phi3V(_) => plain,
            ProcessorSpec::Step3Vl(_) => plain,
            ProcessorSpec::Gemma4(spec) => match modality {
                Image => plain,
                Video => (spec.video.as_ref())
                    .and_then(|v| distinct(v.video_token_id, spec.image_token_id)),
                Audio => None,
            },
            ProcessorSpec::LlavaNext(_) => plain,
            ProcessorSpec::Llama4(_) => plain,
            ProcessorSpec::Pixtral(_) => plain,
            ProcessorSpec::HyV4Vl(spec) => {
                let placeholder = |id: &i32| {
                    *id == spec.image_token_id
                        || (spec.video.as_ref()).is_some_and(|v| v.video_token_id == *id)
                };
                let entry = match modality {
                    Image => plain.map(|entry| ModalityEntry {
                        around: [spec.image_start_token_id, spec.image_end_token_id],
                        ..entry
                    }),
                    Video => (spec.video.as_ref()).and_then(|v| {
                        distinct(v.video_token_id, spec.image_token_id).map(|entry| ModalityEntry {
                            around: [v.video_start_token_id, v.video_end_token_id],
                            ..entry
                        })
                    }),
                    Audio => None,
                };
                // A start or end id that is also a placeholder counts as a second item.
                entry.filter(|entry| !entry.around.iter().flatten().any(placeholder))
            }
            ProcessorSpec::Inkling(_) => plain,
            // vLLM's worker fixes 40x40 cells, the marker 200005 and the placeholder
            // 200054. A negative placeholder is the host's own (SGLang's -101).
            ProcessorSpec::Inkling2(spec) => plain
                .filter(|_| {
                    (spec.patch_height, spec.patch_width) == (40, 40)
                        && (spec.image_token_id == 200054 || spec.image_token_id < 0)
                        && spec.content_image_id.is_none_or(|id| id == 200005)
                })
                .map(|entry| ModalityEntry {
                    around: [spec.marker(), None],
                    flattens_alpha: true,
                    ..entry
                }),
            ProcessorSpec::NemotronVl(spec) => plain
                .filter(|_| {
                    spec.vllm_profile() || spec.tile_rule == NemotronVlTileRule::NativeRound
                })
                .map(|entry| ModalityEntry {
                    count_depends_on_request: spec.request_budget != NemotronVlBudget::PerImage,
                    ..entry
                }),
            ProcessorSpec::Glm5Next(_) | ProcessorSpec::MiniMaxM3(_) => None,
            #[cfg(feature = "audio")]
            ProcessorSpec::Qwen3Asr(_) => plain.map(|entry| ModalityEntry {
                sample_rate: Some(crate::models::qwen3_asr::SAMPLE_RATE),
                ..entry
            }),
        };
        entry.ok_or_else(|| MmError::unsupported(format!("this spec has no {modality:?} entry")))
    }
}
