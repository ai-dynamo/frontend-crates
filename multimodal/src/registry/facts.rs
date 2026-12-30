// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The facts a host reads around the processor. They come from the spec
//! alone, so a spec from a model directory and the same spec as JSON give
//! the same facts.

use super::{Marker, ProcessorSpec};
use crate::models::gemma4::Gemma4FramePick;
use crate::models::glm5_next::Glm5NextImageSpec;
use crate::models::qwen_vl::{QWEN3_VL_FRAMES, Resampler};
use crate::processor::Modality;
use crate::video::sample::{
    FrameRule, GlmWalk, LinspaceFrames, Midpoints, SparseClip, StrideFrames,
};
use crate::{MmError, Result};

/// What a host reads around the processor.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ModelFacts {
    pub positions: PositionKind,
    pub token_ids: MediaTokenIds,
    pub resize: ResizeOwner,
    /// How the prompt marks each image: [`ProcessorSpec::marker`] for an
    /// image, which the spec's image entry ([`ProcessorSpec::entry`]) reads
    /// too. It is `Marker::Id(token_ids.image)` for every family but Llama 4
    /// and Phi-3 Vision.
    pub image_marker: Marker,
}

/// The position scheme that the family's processor returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PositionKind {
    /// [`crate::processor::PositionOutput::Rope1D`].
    Rope1D,
    /// [`crate::processor::PositionOutput::MRope`].
    MRope,
}

/// Token ids in the expanded prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct MediaTokenIds {
    /// The id at each image feature position.
    pub image: i32,
    /// The id at each video feature position, when the processor takes video.
    /// A family that expands a video into image tokens gives `image`.
    pub video: Option<i32>,
    /// The id right before each image's feature tokens, when the spec names
    /// one.
    pub image_start: Option<i32>,
    /// The id right after them, under the same condition.
    pub image_end: Option<i32>,
}

/// The code that selects the resize kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ResizeOwner {
    /// The HF image processor class. The spec has the kernel that the
    /// resolver picks from the checkpoint files; a host that loads another
    /// class calls [`ProcessorSpec::with_resampler`].
    ImageProcessor,
    /// The family's own code, whatever class the host loads. A spec without
    /// pixels has no kernel.
    Family,
}

impl ProcessorSpec {
    /// The facts of this spec's family. One arm per family, so a new variant
    /// does not compile until it declares its facts here and in `resampler`.
    /// `Err` for `qwen3_asr`, which takes no image.
    pub fn model_facts(&self) -> Result<ModelFacts> {
        use PositionKind::{MRope, Rope1D};
        use ResizeOwner::{Family, ImageProcessor};
        let ids = |image: i32| MediaTokenIds {
            image,
            video: None,
            image_start: None,
            image_end: None,
        };
        let (positions, resize, token_ids) = match self {
            ProcessorSpec::QwenVl(spec) => (
                MRope,
                ImageProcessor,
                MediaTokenIds {
                    video: spec.video.as_ref().map(|video| video.video_token_id),
                    image_start: spec.vision_start_token_id,
                    image_end: spec.vision_end_token_id,
                    ..ids(spec.image_token_id)
                },
            ),
            ProcessorSpec::Glm5Next(planner) => (
                Rope1D,
                Family,
                MediaTokenIds {
                    image_start: planner.image_start_token_id,
                    image_end: planner.image_end_token_id,
                    ..ids(planner.image_token_id)
                },
            ),
            ProcessorSpec::Glm5NextImage(Glm5NextImageSpec { planner, .. }) => (
                MRope,
                ImageProcessor,
                MediaTokenIds {
                    video: planner.video.as_ref().map(|_| planner.image_token_id),
                    image_start: planner.image_start_token_id,
                    image_end: planner.image_end_token_id,
                    ..ids(planner.image_token_id)
                },
            ),
            ProcessorSpec::KimiK3(spec) => (Rope1D, Family, ids(spec.image_token_id)),
            ProcessorSpec::KimiK25(spec) => (Rope1D, Family, ids(spec.image_token_id)),
            ProcessorSpec::NemotronVl(spec) => (
                Rope1D,
                Family,
                MediaTokenIds {
                    video: spec.video.as_ref().map(|_| spec.image_token_id),
                    image_start: Some(spec.image_start_token_id),
                    image_end: Some(spec.image_end_token_id),
                    ..ids(spec.image_token_id)
                },
            ),
            ProcessorSpec::Pixtral(spec) => (
                Rope1D,
                ImageProcessor,
                MediaTokenIds {
                    image_end: Some(spec.image_end_token_id),
                    ..ids(spec.image_token_id)
                },
            ),
            ProcessorSpec::DeepseekV41(spec) => (Rope1D, Family, ids(spec.image_token_id)),
            ProcessorSpec::MuseSpark(spec) => (
                Rope1D,
                Family,
                MediaTokenIds {
                    image_start: Some(spec.image_start_token_id),
                    image_end: Some(spec.image_end_token_id),
                    ..ids(spec.image_token_id)
                },
            ),
            ProcessorSpec::MuseSparkOmni(spec) => (
                Rope1D,
                Family,
                MediaTokenIds {
                    video: spec.video.as_ref().map(|video| video.video_token_id),
                    image_start: Some(spec.image.image_start_token_id),
                    image_end: Some(spec.image.image_end_token_id),
                    ..ids(spec.image.image_token_id)
                },
            ),
            ProcessorSpec::Inkling(spec) => (Rope1D, Family, ids(spec.image_token_id)),
            ProcessorSpec::Inkling2(spec) => (Rope1D, Family, ids(spec.image_token_id)),
            ProcessorSpec::Llava(spec) => (Rope1D, ImageProcessor, ids(spec.image_token_id)),
            ProcessorSpec::Phi3V(spec) => (Rope1D, Family, ids(spec.image_token_id)),
            ProcessorSpec::Step3Vl(spec) => (
                Rope1D,
                Family,
                MediaTokenIds {
                    image_end: Some(spec.image_end_token_id),
                    ..ids(spec.image_token_id)
                },
            ),
            ProcessorSpec::Gemma4(spec) => (
                Rope1D,
                ImageProcessor,
                MediaTokenIds {
                    video: spec.video.as_ref().map(|video| video.video_token_id),
                    image_start: Some(spec.boi_token_id),
                    image_end: Some(spec.eoi_token_id),
                    ..ids(spec.image_token_id)
                },
            ),
            ProcessorSpec::LlavaNext(spec) => (Rope1D, ImageProcessor, ids(spec.image_token_id)),
            ProcessorSpec::HyV4Vl(spec) => (
                MRope,
                ImageProcessor,
                MediaTokenIds {
                    video: spec.video.as_ref().map(|video| video.video_token_id),
                    image_start: spec.image_start_token_id,
                    image_end: spec.image_end_token_id,
                    ..ids(spec.image_token_id)
                },
            ),
            ProcessorSpec::Llama4(spec) => (
                Rope1D,
                Family,
                MediaTokenIds {
                    image_start: Some(spec.image_start_id),
                    image_end: Some(spec.image_end_id),
                    ..ids(spec.patch_id)
                },
            ),
            ProcessorSpec::MiniMaxM3(spec) => (
                Rope1D,
                Family,
                MediaTokenIds {
                    image_start: Some(spec.image_start_token_id),
                    image_end: Some(spec.image_end_token_id),
                    ..ids(spec.image_token_id)
                },
            ),
            #[cfg(feature = "audio")]
            ProcessorSpec::Qwen3Asr(_) => {
                return Err(MmError::unsupported("qwen3_asr has no image facts"));
            }
        };
        // No default: each family that takes images names its marker.
        let image_marker = (self.marker(Modality::Image))
            .ok_or_else(|| MmError::unsupported("this spec marks no image"))?;
        Ok(ModelFacts {
            positions,
            token_ids,
            resize,
            image_marker,
        })
    }

    /// The family's decode applies the EXIF orientation, so a router sizes an
    /// image by its oriented size.
    pub fn exif_oriented(&self) -> bool {
        match self {
            ProcessorSpec::QwenVl(spec) => spec.exif_transpose,
            ProcessorSpec::DeepseekV41(spec) => spec.exif_transpose,
            ProcessorSpec::Inkling(spec) => spec.exif_transpose,
            ProcessorSpec::KimiK3(spec) => spec.exif_transpose,
            ProcessorSpec::KimiK25(spec) => spec.exif_transpose,
            ProcessorSpec::MuseSpark(spec) => spec.exif_transpose,
            ProcessorSpec::MuseSparkOmni(spec) => spec.image.exif_transpose,
            ProcessorSpec::NemotronVl(spec) => spec.exif_transpose || spec.vllm_profile(),
            ProcessorSpec::Pixtral(spec) => spec.exif_transpose,
            ProcessorSpec::Glm5NextImage(_)
            | ProcessorSpec::Gemma4(_)
            | ProcessorSpec::HyV4Vl(_)
            | ProcessorSpec::Llava(_)
            | ProcessorSpec::LlavaNext(_)
            | ProcessorSpec::Llama4(_)
            | ProcessorSpec::MiniMaxM3(_)
            | ProcessorSpec::Phi3V(_)
            | ProcessorSpec::Step3Vl(_) => true,
            _ => false,
        }
    }

    /// The frame rule of the checkpoint's video processor. `Ok(None)` when the
    /// host picks the frames: a Qwen or GLM spec with `pre_sampled`, and Nemotron VL,
    /// whose checkpoint holds no frame rule. `Ok(None)` also for Muse Spark
    /// Omni, whose frames come from
    /// [`MuseSparkVideoSpec::frame_indices`](crate::models::muse_spark::MuseSparkVideoSpec::frame_indices).
    /// `Err` for a spec that takes no video.
    pub fn frame_rule(&self) -> Result<Option<FrameRule>> {
        let no_video = || MmError::unsupported("the spec takes no video");
        Ok(match self {
            ProcessorSpec::QwenVl(spec) => {
                let video = spec.video.as_ref().ok_or_else(no_video)?;
                (!video.pre_sampled).then_some(FrameRule::Uniform(QWEN3_VL_FRAMES))
            }
            ProcessorSpec::Glm5Next(planner)
            | ProcessorSpec::Glm5NextImage(Glm5NextImageSpec { planner, .. }) => {
                let video = planner.video.as_ref().ok_or_else(no_video)?;
                (!video.pre_sampled).then_some(FrameRule::GlmWalk(GlmWalk {
                    fps: video.fps,
                    max_frames: video.max_frames,
                    step_divisor: 1,
                    sparse_clip: SparseClip::KeepAll,
                }))
            }
            ProcessorSpec::NemotronVl(spec) => {
                spec.video.as_ref().ok_or_else(no_video)?;
                None
            }
            ProcessorSpec::MuseSparkOmni(spec) => {
                spec.video.as_ref().ok_or_else(no_video)?;
                None
            }
            ProcessorSpec::Gemma4(spec) => {
                let video = spec.video.as_ref().ok_or_else(no_video)?;
                Some(match video.frame_pick {
                    Gemma4FramePick::Stride => FrameRule::Stride(StrideFrames {
                        num_frames: video.num_frames,
                    }),
                    Gemma4FramePick::Linspace => FrameRule::Linspace(LinspaceFrames {
                        num_frames: Some(video.num_frames),
                        fps: None,
                    }),
                })
            }
            ProcessorSpec::HyV4Vl(spec) => {
                let video = spec.video.as_ref().ok_or_else(no_video)?;
                Some(FrameRule::Midpoints(Midpoints {
                    // `VideoMediaIO`'s default `num_frames`.
                    loader_frames: 32,
                    loader_fps: None,
                    fps: video.fps,
                    min_frames: video.min_frames,
                    max_frames: video.max_frames,
                }))
            }
            ProcessorSpec::KimiK3(_)
            | ProcessorSpec::KimiK25(_)
            | ProcessorSpec::Pixtral(_)
            | ProcessorSpec::DeepseekV41(_)
            | ProcessorSpec::MuseSpark(_)
            | ProcessorSpec::Inkling(_)
            | ProcessorSpec::Inkling2(_)
            | ProcessorSpec::Llava(_)
            | ProcessorSpec::Phi3V(_)
            | ProcessorSpec::Step3Vl(_)
            | ProcessorSpec::LlavaNext(_)
            | ProcessorSpec::Llama4(_)
            | ProcessorSpec::MiniMaxM3(_) => return Err(no_video()),
            #[cfg(feature = "audio")]
            ProcessorSpec::Qwen3Asr(_) => return Err(no_video()),
        })
    }

    /// This spec with the kernel of the image processor class that the host
    /// loaded. `Err` when the resize belongs to [`ResizeOwner::Family`].
    pub fn with_resampler(mut self, resample: Resampler) -> Result<Self> {
        let kernel = resampler(&mut self).ok_or_else(|| {
            MmError::unsupported("the spec has no resize kernel for the host to set")
        })?;
        *kernel = resample;
        Ok(self)
    }
}

/// The kernel of a spec whose HF image processor class selects it.
fn resampler(spec: &mut ProcessorSpec) -> Option<&mut Resampler> {
    match spec {
        ProcessorSpec::QwenVl(spec) => Some(&mut spec.resample),
        ProcessorSpec::Glm5NextImage(spec) => Some(&mut spec.resample),
        ProcessorSpec::Pixtral(spec) => Some(&mut spec.resample),
        ProcessorSpec::Llava(spec) => Some(&mut spec.resample),
        ProcessorSpec::Gemma4(spec) => Some(&mut spec.resample),
        ProcessorSpec::LlavaNext(spec) => Some(&mut spec.resample),
        ProcessorSpec::HyV4Vl(spec) => Some(&mut spec.resample),
        ProcessorSpec::Glm5Next(_)
        | ProcessorSpec::KimiK3(_)
        | ProcessorSpec::KimiK25(_)
        | ProcessorSpec::Llama4(_)
        | ProcessorSpec::NemotronVl(_)
        | ProcessorSpec::DeepseekV41(_)
        | ProcessorSpec::MuseSpark(_)
        | ProcessorSpec::MuseSparkOmni(_)
        | ProcessorSpec::Inkling(_)
        | ProcessorSpec::Inkling2(_)
        | ProcessorSpec::MiniMaxM3(_)
        | ProcessorSpec::Phi3V(_)
        | ProcessorSpec::Step3Vl(_) => None,
        #[cfg(feature = "audio")]
        ProcessorSpec::Qwen3Asr(_) => None,
    }
}
