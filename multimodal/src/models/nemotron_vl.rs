// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Size math adapted from SGLang's internvl_utils.py (Apache-2.0), pinned source
// sgl-project/sglang@a2ffd214696ea7144d3c237133a15df3315d900b, and from
// image_processing_nemotron_h_omni.py (Apache-2.0) in
// nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16@fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe, with
// its processing_nemotron_h_omni.py. Video math adapted from SGLang's nano_nemotron_vl.py,
// internvl_utils.py and evs_core.py (Apache-2.0), pinned source
// sgl-project/sglang@d51c5aa9c14c24e586fedf1b18866b510729f631. The strict request budget and
// the inline video prompt adapted from vLLM's transformers_utils/processors/nano_nemotron_vl.py
// (Apache-2.0) at vllm-project/vllm@v0.34.0.

//! Nemotron 3.5 Super VL (`nemotron_h_omni`) and Nemotron 3 Nano Omni
//! (`NemotronH_Nano_Omni_Reasoning_V3`) images and videos.
//!
//! Each image becomes one dynamic-resolution tile, and its `<image>`
//! placeholder expands to `<img>`, one `<image>` per feature token, `</img>`.
//! The spec selects each rule by a field: [`NemotronVlTileRule`] sets the tile
//! size and the resize kernel, and [`NemotronVlBudget`] sets how the images of
//! a request share the context. The crate README lists the covered profiles.
//!
//! The tile size depends on the whole request, so `process_item` is
//! `Unsupported`: engines call [`MmFamilyProcessor::process_items`]. Routers
//! call `layout_from_metadata`, which is exact for the request; its `Feature`
//! parts, like [`NemotronVlProcessor::plan_images`], hold the feature counts.
//! `num_media_tokens` is `Unsupported` with a shared request budget, because
//! an image's span depends on the request; with `request_budget = per_image` it
//! is the feature tokens and the two markers.
//!
//! A video's placeholder is `<image>` too, as the model sees it;
//! [`MmFamilyProcessor::rewrite_prompt`] turns the chat template's `<video>`
//! into it. With `prompt = inline_replacement`, [`NemotronVlProcessor::rewrite_video_prompt`]
//! and [`MmFamilyProcessor::rewrite_prompt_with_media`] turn it into
//! [`VIDEO_SLOT_MARKER`], and `rewrite_prompt` refuses a video. Each group
//! of `temporal_patch_size` frames expands to its frame label, `<img>`, its
//! `<image>` run and `</img>`, with the groups joined by a newline. The host
//! samples the frames. Labels are text, so a video layout needs the host's
//! encoder: `layout_with_text` for processed items, or
//! [`NemotronVlProcessor::video_layout`] from metadata alone. A request holds
//! images or videos, not both.
//!
//! Audio and the InternVL tile path (`min_num_patches = 0`) are unsupported.

use crate::engine_fields::EngineField;
use crate::image::decode::{DecodeLimits, decode_rgb_on_white};
use crate::image::resize::{Filter, Resample, resize_rgb_f32_bicubic, try_resize_rgb};
use crate::models::qwen_vl::{Resampler, bf16_bits, normalize_lut};
use crate::processor::{
    Capabilities, DecodedMedia, ExpansionPart, Geometry, ItemMetadata, MediaMetadata,
    MmFamilyProcessor, Modality, ProcessedItem, Tensor, TensorData, TextEncoder, TokenLayout,
    int_tensor, try_collect, try_name, try_vec,
};
use crate::token_layout::layout_by_placeholder_reserving;
use crate::video::evs_retained_tokens;
use crate::{MmError, Result};

/// How an image's tile size follows its pixel size.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NemotronVlTileRule {
    /// The closest patch grid, scaled into the patch limit. With
    /// `request_budget = strict`, the image pixel path resizes with ATen's
    /// float32 antialias bicubic and rounds the normalized values to bfloat16, as
    /// vLLM does; with `per_image`, sizes and token counts only. A video frame does
    /// not use this rule. Its grid starts from `target_num_patches` at the frame's
    /// aspect ratio, then rounds each side to an even count of at least 2, so a
    /// very wide or tall frame can get another ratio and more patches than the
    /// target. With `maintain_aspect_ratio` false, the grid is square. Parity
    /// reference: the checkpoint's HF remote code.
    #[default]
    ClosestPatch,
    /// The native patch grid, each side rounded half to even, scaled into the
    /// patch limit. It enables the pixel path, which resizes 8-bit pixels with
    /// PIL's bicubic. A video frame gets the [`Self::ClosestPatch`] video grid, or
    /// one square `image_size` tile with `target_num_patches = 0`. Parity
    /// reference: SGLang 25c1c439, and d51c5aa9 for the video grid.
    NativeRound,
}

/// How the images of a request share `max_model_len`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NemotronVlBudget {
    /// Every image gets the same patch limit, and no image shrinks for the
    /// others. Parity reference: the checkpoint's HF remote code.
    #[default]
    PerImage,
    /// The images share `max_model_len` less the text ids of the prompt. Up to
    /// 10 rounds shrink the images toward that budget, and the last sizes serve,
    /// over budget or not. Parity reference: SGLang 25c1c439 on a prompt of
    /// token ids; it counts the text of a string prompt another way.
    TextAware,
    /// The images share `max_model_len - 4` tokens, and text does not count. The
    /// budget is never less than `min_num_patches / 4` tokens for each image. To
    /// count text, lower `max_model_len` by the text ids. Up to 10 rounds
    /// shrink the images toward that budget. A round where no limit shrinks
    /// gives every image `min_num_patches`. After 10 rounds the request is
    /// `InvalidInput`. Parity reference: vLLM 0.34.0.
    Strict,
}

/// Where the video `<image>` tokens that EVS keeps go, with `pruning_rate > 0`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NemotronVlPrunedTokens {
    /// An even share in each frame group, and the remainder in the last group.
    /// Parity reference: SGLang 25c1c439.
    #[default]
    Spread,
    /// Every kept token in the first frame group. Parity reference: vLLM 0.34.0.
    FirstGroup,
}

/// The frame labels of a video whose fps is 0 (unknown).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NemotronVlMissingFps {
    /// Labels without a time. Parity reference: the checkpoint's HF remote code.
    #[default]
    Omit,
    /// Labels at 0.00 seconds. Parity reference: SGLang 25c1c439.
    Zero,
    /// `InvalidInput`. Parity reference: vLLM 0.34.0.
    Refuse,
}

/// How the prompt holds each video before its layout.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NemotronVlVideoPrompt {
    /// [`MmFamilyProcessor::rewrite_prompt`] puts `<image>` at each video, and
    /// each span between the videos encodes alone. Parity reference: SGLang 25c1c439.
    #[default]
    SplitSpans,
    /// [`NemotronVlProcessor::rewrite_video_prompt`] puts [`VIDEO_SLOT_MARKER`] at
    /// each video, and the text next to a video encodes with the video's
    /// replacement text in place. A request cannot mix images and videos.
    /// Parity reference: vLLM 0.34.0.
    InlineReplacement,
}

/// Resolved parameters. The host sets the rule fields and `max_model_len`
/// for the context it serves.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct NemotronVlSpec {
    /// `<image>`: the chat-template placeholder and the expanded feature id.
    pub image_token_id: i32,
    /// `<img>`, written before each image's feature tokens.
    pub image_start_token_id: i32,
    /// `</img>`, written after them.
    pub image_end_token_id: i32,
    pub patch_size: u32,
    /// Pixel-shuffle factor, `1 / downsample_ratio`. Only 2 is supported.
    pub downsample_factor: u32,
    pub min_num_patches: u32,
    pub max_num_patches: u32,
    /// The context length of the request budget. The HF image processor
    /// reads it from its `max_model_len`.
    pub max_model_len: u32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    #[serde(default)]
    pub tile_rule: NemotronVlTileRule,
    #[serde(default)]
    pub request_budget: NemotronVlBudget,
    /// Absent: images only.
    #[serde(default)]
    pub video: Option<NemotronVlVideoSpec>,
    /// Apply the EXIF orientation before `convert("RGB")`.
    #[serde(default)]
    pub exif_transpose: bool,
}

impl NemotronVlSpec {
    /// The vLLM profile (`request_budget = strict`): its images have vLLM's pixel
    /// path and engine fields.
    pub(crate) fn vllm_profile(&self) -> bool {
        self.request_budget == NemotronVlBudget::Strict
    }
}

/// Video parameters, from the checkpoint's processor files or `config.json`.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct NemotronVlVideoSpec {
    /// Frames per group: `video_temporal_patch_dim` in the processor files,
    /// `video_temporal_patch_size` in `config.json`. Must be at least 2.
    pub temporal_patch_size: u32,
    /// `video_target_num_patches`. With 0 and `tile_rule = native_round`,
    /// each frame is one square `image_size` tile.
    pub target_num_patches: u32,
    pub maintain_aspect_ratio: bool,
    /// `vision_config.image_size`.
    pub image_size: u32,
    /// The EVS pruning rate that the host serves. Above 0, the prompt holds
    /// only the feature tokens that EVS keeps. The HF profile needs 0, because
    /// its processor writes every token.
    pub pruning_rate: f64,
    #[serde(default)]
    pub pruned_tokens: NemotronVlPrunedTokens,
    #[serde(default)]
    pub missing_fps: NemotronVlMissingFps,
    /// `video_context_token`: the chat template's video text, which is not one
    /// token. [`MmFamilyProcessor::rewrite_prompt`] replaces it with `<image>`;
    /// with `prompt = inline_replacement`, [`NemotronVlProcessor::rewrite_video_prompt`]
    /// replaces it with [`VIDEO_SLOT_MARKER`].
    #[serde(default = "default_video_placeholder")]
    pub placeholder: String,
    #[serde(default)]
    pub prompt: NemotronVlVideoPrompt,
}

/// `NemotronH_Nano_VL_V2_Config`'s `video_context_token`.
pub(crate) fn default_video_placeholder() -> String {
    "<video>".to_owned()
}

/// The id that [`NemotronVlProcessor::rewrite_video_prompt`] puts at each video
/// with `prompt = inline_replacement`. No tokenizer gives a negative id, so a
/// literal `<image>` in the text stays text. The video layout replaces each marker.
pub const VIDEO_SLOT_MARKER: i32 = -1;

impl NemotronVlVideoSpec {
    pub(crate) fn validate(&self) -> Result<()> {
        if self.temporal_patch_size < 2 {
            return Err(MmError::unsupported(
                "nemotron_vl: video needs temporal_patch_size of at least 2",
            ));
        }
        if !(0.0..1.0).contains(&self.pruning_rate) {
            return Err(MmError::invalid_input(
                "nemotron_vl: pruning_rate must be in [0, 1)",
            ));
        }
        Ok(())
    }
}

/// Resize target and `<image>` count of one image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NemotronVlImagePlan {
    pub resized_width: u32,
    pub resized_height: u32,
    pub num_image_tokens: u32,
}

/// Resize target of each frame of a video, and the `<image>` count of each
/// group of frames as the prompt holds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NemotronVlVideoPlan {
    pub resized_width: u32,
    pub resized_height: u32,
    pub group_tokens: Vec<u32>,
}

/// One video of a request, for [`NemotronVlProcessor::rewrite_video_prompt`] and
/// [`NemotronVlProcessor::video_layout`].
#[derive(Clone, Copy, Debug)]
pub struct NemotronVlVideo<'a> {
    pub width: u32,
    pub height: u32,
    /// Each sampled frame's index in the source video.
    pub frame_indices: &'a [u64],
    /// The source frame rate; 0 when unknown. SGLang reads torchcodec's
    /// `average_fps`.
    pub fps: f64,
}

/// Counts and layout for every profile. Image and video pixels for the SGLang
/// and vLLM profiles.
///
/// ```
/// use dynamo_multimodal::processor::{ExpansionPart, MediaMetadata, Segment};
/// use dynamo_multimodal::{Result, registry, token_layout};
/// # fn main() -> Result<()> {
/// // A host that serves 16384 tokens; ids from the checkpoint's tokenizer.json.
/// let family = registry::processor_from_spec(r#"{
///     "family": "nemotron_vl", "tile_rule": "native_round", "request_budget": "text_aware",
///     "max_model_len": 16384,
///     "image_token_id": 18, "image_start_token_id": 19, "image_end_token_id": 20,
///     "patch_size": 16, "downsample_factor": 2,
///     "min_num_patches": 1024, "max_num_patches": 13312,
///     "image_mean": [0.48145466, 0.4578275, 0.40821073],
///     "image_std": [0.26862954, 0.26130258, 0.27577711]
/// }"#)?;
/// let media = [MediaMetadata::Image { width: 1280, height: 720 }];
/// let ids = [7, 18, 9];
/// let layout = family.layout_from_metadata(&ids, &media)?;
/// // The request's counts: the Feature part of each media segment.
/// let counts: Vec<usize> = layout.segments.iter().filter_map(|segment| match segment {
///     Segment::Media { expansion, .. } => Some(expansion.iter().map(|part| match part {
///         ExpansionPart::Feature { n, .. } => *n,
///         _ => 0,
///     }).sum()),
///     _ => None,
/// }).collect();
/// assert_eq!(counts, [880]); // 1280x704 tile; closest_patch gives 920
/// assert!(family.num_media_tokens(&media[0]).is_err()); // the request decides the span
/// let expanded = token_layout::apply_layout(&ids, &layout, &counts, 16384)?;
/// assert_eq!(expanded.offsets, [(1, 882)]); // <img> ... </img>
/// assert_eq!(expanded.feature_ranges[0][0], 2..882); // parity reference SGLang: (2, 881)
/// # Ok(())
/// # }
/// ```
pub struct NemotronVlProcessor {
    spec: NemotronVlSpec,
    video_rules: VideoRules,
    /// Per-channel u8 to normalized bfloat16 bits.
    lut: [[u16; 256]; 3],
}

impl NemotronVlProcessor {
    /// Refuses a field combination that no parity reference covers. The crate
    /// README lists the covered profiles.
    pub fn new(spec: NemotronVlSpec) -> Result<Self> {
        if [
            spec.image_token_id,
            spec.image_start_token_id,
            spec.image_end_token_id,
        ]
        .iter()
        .any(|id| *id < 0)
        {
            return Err(MmError::invalid_input(
                "nemotron_vl: token ids must be nonnegative",
            ));
        }
        if spec.patch_size == 0 {
            return Err(MmError::invalid_input(
                "nemotron_vl: patch_size must be positive",
            ));
        }
        if spec.downsample_factor != 2 {
            return Err(MmError::unsupported(
                "nemotron_vl: only downsample_factor = 2 is supported",
            ));
        }
        let video_rules = check_profile(&spec)?;
        check_context(spec.request_budget, spec.max_model_len)?;
        if spec.tile_rule == NemotronVlTileRule::NativeRound && spec.min_num_patches == 0 {
            return Err(MmError::unsupported(
                "nemotron_vl: min_num_patches = 0 selects the InternVL tile path, which is not implemented",
            ));
        }
        if spec
            .image_std
            .iter()
            .any(|std| !std.is_finite() || *std <= 0.0)
        {
            return Err(MmError::invalid_input(
                "nemotron_vl: image_std must be positive",
            ));
        }
        if spec.image_mean.iter().any(|mean| !mean.is_finite()) {
            return Err(MmError::invalid_input(
                "nemotron_vl: image_mean must be finite",
            ));
        }
        if let Some(video) = &spec.video {
            video.validate()?;
            if spec.tile_rule == NemotronVlTileRule::NativeRound
                && video.target_num_patches == 0
                && video.image_size / spec.patch_size < 2
            {
                return Err(MmError::invalid_input(
                    "nemotron_vl: image_size must hold at least 2 patches per side",
                ));
            }
            if video_rules.tile_sized_frames && video.target_num_patches == 0 {
                return Err(MmError::unsupported(
                    "nemotron_vl: the selected profile sizes a video with target_num_patches = 0 \
                     by the image tile, which is not implemented",
                ));
            }
        }
        // torchvision `ToTensor` then `Normalize`, in f32.
        let lut = core::array::from_fn(|c| {
            normalize_lut(Resampler::Pil, spec.image_mean[c], spec.image_std[c]).map(bf16_bits)
        });
        Ok(Self {
            spec,
            video_rules,
            lut,
        })
    }

    /// One plan per image of a request, in prompt order; `sizes` are
    /// `(width, height)`. `request_budget = text_aware` reads the text length
    /// off `input_ids`; the other budgets ignore `input_ids`.
    pub fn plan_images(
        &self,
        input_ids: &[i32],
        sizes: &[(u32, u32)],
    ) -> Result<Vec<NemotronVlImagePlan>> {
        self.plan_images_with_context(input_ids, sizes, self.spec.max_model_len)
    }

    /// [`Self::plan_images`] under `max_model_len` instead of the spec's.
    pub fn plan_images_with_context(
        &self,
        input_ids: &[i32],
        sizes: &[(u32, u32)],
        max_model_len: u32,
    ) -> Result<Vec<NemotronVlImagePlan>> {
        check_context(self.spec.request_budget, max_model_len)?;
        if sizes
            .iter()
            .any(|&(width, height)| width == 0 || height == 0)
        {
            return Err(MmError::invalid_input(
                "nemotron_vl: image dimensions must be positive",
            ));
        }
        match self.spec.request_budget {
            NemotronVlBudget::TextAware => self.plan_text_aware(input_ids, sizes, max_model_len),
            NemotronVlBudget::PerImage | NemotronVlBudget::Strict => {
                self.plan_tiler(sizes, max_model_len)
            }
        }
    }

    /// [`MmFamilyProcessor::layout_from_metadata`] under `max_model_len`
    /// instead of the spec's.
    pub fn layout_with_context(
        &self,
        input_ids: &[i32],
        media: &[MediaMetadata],
        max_model_len: u32,
    ) -> Result<TokenLayout> {
        let sizes = media
            .iter()
            .map(|item| match item {
                MediaMetadata::Image { width, height } => Ok((*width, *height)),
                _ => Err(MmError::unsupported(
                    "nemotron_vl: metadata covers images only; for a video call video_layout",
                )),
            })
            .collect::<Result<Vec<_>>>()?;
        let counts: Vec<usize> = self
            .plan_images_with_context(input_ids, &sizes, max_model_len)?
            .iter()
            .map(|plan| plan.num_image_tokens as usize)
            .collect();
        self.expand(input_ids, &counts, Vec::new())
    }

    /// `compute_budgeted_image_sizes` under `max_model_len`.
    fn plan_text_aware(
        &self,
        input_ids: &[i32],
        sizes: &[(u32, u32)],
        max_model_len: u32,
    ) -> Result<Vec<NemotronVlImagePlan>> {
        let spec = &self.spec;
        let text_tokens = input_ids
            .iter()
            .filter(|&&id| id != spec.image_token_id)
            .count();
        let budget = i64::from(max_model_len) - text_tokens as i64;
        let first = u64::from(spec.max_num_patches);
        self.rescale(sizes, budget * self.shuffle(), first)
    }

    /// Patches per feature token.
    fn shuffle(&self) -> i64 {
        i64::from(self.spec.downsample_factor).pow(2)
    }

    /// Plans the request with each image's patch limit, then shrinks the limits
    /// toward `budget` patches for at most 10 rounds: SGLang's
    /// `compute_budgeted_image_sizes` and vLLM's `compute_params`.
    fn rescale(
        &self,
        sizes: &[(u32, u32)],
        budget: i64,
        first: u64,
    ) -> Result<Vec<NemotronVlImagePlan>> {
        let strict = self.spec.request_budget == NemotronVlBudget::Strict;
        let min_patches = i64::from(self.spec.min_num_patches);
        let patches =
            |plan: &NemotronVlImagePlan| i64::from(plan.num_image_tokens) * self.shuffle();
        let mut limits = try_vec(std::iter::repeat_n(first, sizes.len()))?;
        let mut plans = Vec::new();
        for _ in 0..10 {
            plans = try_collect(
                (sizes.iter().zip(&limits))
                    .map(|(&(width, height), &limit)| self.plan_image(width, height, limit)),
            )?;
            let total: i64 = plans.iter().map(patches).sum();
            if total <= budget {
                return Ok(plans);
            }
            // Negative when the text alone is longer than the context.
            let scale = budget as f64 / total as f64;
            let mut shrank = false;
            for (limit, plan) in limits.iter_mut().zip(&plans) {
                let scaled = ((patches(plan) as f64 * scale) as i64).max(min_patches) as u64;
                shrank |= scaled < *limit;
                *limit = scaled;
            }
            if strict && !shrank {
                limits.fill(min_patches as u64);
            }
        }
        if strict {
            return Err(MmError::invalid_input(
                "nemotron_vl: the strict request budget finds no image sizes in 10 rounds",
            ));
        }
        // A text-aware budget serves the last sizes, over budget or not.
        Ok(plans)
    }

    fn plan_image(&self, width: u32, height: u32, max_patches: u64) -> Result<NemotronVlImagePlan> {
        match self.spec.tile_rule {
            NemotronVlTileRule::ClosestPatch => self.plan_hf_image(width, height, max_patches),
            NemotronVlTileRule::NativeRound => {
                self.plan_native_round_image(width, height, max_patches)
            }
        }
    }

    /// `compute_dynamic_image_size`.
    fn plan_native_round_image(
        &self,
        width: u32,
        height: u32,
        max_patches: u64,
    ) -> Result<NemotronVlImagePlan> {
        let spec = &self.spec;
        let downsample = u64::from(spec.downsample_factor);
        let min_patches = u64::from(spec.min_num_patches);
        let native_side = |pixels: u32| {
            ((f64::from(pixels) / f64::from(spec.patch_size)).round_ties_even() as u64).max(1)
        };
        let (native_w, native_h) = (native_side(width), native_side(height));
        let native = patch_count(native_w, native_h)?;
        let budget = native.min(max_patches).max(min_patches);
        let factor = (budget as f64 / native as f64).sqrt().min(1.0);
        let snap = |side: u64, scale: f64, round: fn(f64) -> f64| {
            ((round(side as f64 * scale / downsample as f64) as u64) * downsample).max(downsample)
        };
        let mut w = snap(native_w, factor, f64::round_ties_even);
        let mut h = snap(native_h, factor, f64::round_ties_even);
        if w * h < min_patches {
            let up = (min_patches as f64 / (w * h) as f64).sqrt();
            (w, h) = (snap(w, up, f64::ceil), snap(h, up, f64::ceil));
        }
        if w * h > max_patches {
            let down = (max_patches as f64 / (w * h) as f64).sqrt();
            (w, h) = (snap(w, down, f64::floor), snap(h, down, f64::floor));
        }
        self.plan(w, h)
    }

    /// The first patch limit from `max_model_len`. A strict budget then shrinks
    /// the images together, as vLLM's `compute_params` does. A per-image budget
    /// gives every image that limit, as HF's `_preprocess` does.
    fn plan_tiler(
        &self,
        sizes: &[(u32, u32)],
        max_model_len: u32,
    ) -> Result<Vec<NemotronVlImagePlan>> {
        let spec = &self.spec;
        let min_patches = i64::from(spec.min_num_patches);
        let budget = ((i64::from(max_model_len) - 4) * self.shuffle())
            .max(min_patches.saturating_mul(sizes.len() as i64));
        let mut first = budget;
        if spec.max_num_patches > 0 {
            first = first.min(i64::from(spec.max_num_patches));
        }
        let first = first.max(min_patches) as u64;
        if spec.request_budget == NemotronVlBudget::Strict {
            self.rescale(sizes, budget, first)
        } else {
            (sizes.iter())
                .map(|&(width, height)| self.plan_image(width, height, first))
                .collect()
        }
    }

    /// `_compute_target_patches`, which is vLLM's `process_media`.
    fn plan_hf_image(&self, width: u32, height: u32, budget: u64) -> Result<NemotronVlImagePlan> {
        let spec = &self.spec;
        let downsample = u64::from(spec.downsample_factor);
        let min_patches = u64::from(spec.min_num_patches);
        let closest_side = |pixels: u32| {
            (f64::from(pixels) / f64::from(spec.patch_size) + 0.5).round_ties_even() as u64
        };
        let (closest_w, closest_h) = (closest_side(width), closest_side(height));
        let closest = patch_count(closest_w, closest_h)?;
        let factor = (budget as f64 / closest as f64).sqrt().min(1.0);
        let mut h = (factor * closest_h as f64).floor() as u64;
        let mut w = (factor * closest_w as f64).floor() as u64;
        // Python divides by `h * w` in the upscale, or resizes to an empty tile.
        if w == 0 || h == 0 {
            return Err(MmError::invalid_input(
                "nemotron_vl: the image is too thin for a dynamic-resolution tile",
            ));
        }
        if budget > min_patches && w * h < min_patches {
            let up = (min_patches as f64 / (w * h) as f64).sqrt();
            h = (up * h as f64).ceil() as u64;
            w = (up * w as f64).ceil() as u64;
        }
        let snap = |side: u64, other: u64| match side % downsample {
            0 => side,
            rest if (side + downsample - rest) * other <= budget => side + downsample - rest,
            rest => (side - rest).max(downsample),
        };
        let h = snap(h, w);
        let w = snap(w, h);
        self.plan(w, h)
    }

    fn plan(&self, patches_w: u64, patches_h: u64) -> Result<NemotronVlImagePlan> {
        let spec = &self.spec;
        let limit = || MmError::limit_exceeded("nemotron_vl: planned tile exceeds u32 range");
        let pixels = |patches: u64| {
            patches
                .checked_mul(u64::from(spec.patch_size))
                .and_then(|pixels| u32::try_from(pixels).ok())
                .ok_or_else(limit)
        };
        let downsample = u64::from(spec.downsample_factor);
        Ok(NemotronVlImagePlan {
            resized_width: pixels(patches_w)?,
            resized_height: pixels(patches_h)?,
            num_image_tokens: u32::try_from(patches_w * patches_h / (downsample * downsample))
                .map_err(|_| limit())?,
        })
    }

    /// `resize_image_to_pixels` then `.to(torch.bfloat16)`: `[1, 3, H, W]`, planar.
    /// `process_items` checks that `rgb` holds `width * height` pixels.
    fn pixels(
        &self,
        rgb: &[u8],
        size: (u32, u32),
        plan: &NemotronVlImagePlan,
    ) -> Result<ProcessedItem> {
        let (out_h, out_w) = (plan.resized_height as usize, plan.resized_width as usize);
        let mut feature = feature_buffer(Some(3 * out_h * out_w))?;
        let out_size = (plan.resized_width, plan.resized_height);
        self.append_pixels(rgb, size, out_size, &mut feature)?;
        Ok(ProcessedItem {
            modality: Modality::Image,
            feature_token_count: plan.num_image_tokens as usize,
            feature: Tensor {
                shape: try_vec([1, 3, out_h, out_w])?,
                data: TensorData::Bf16(feature),
            },
            aux: Vec::new(),
            geometry: None,
        })
    }

    /// vLLM's `_bicubic_resize_and_normalize` and `DynamicResolutionImageTiler.stack`
    /// for one image: ATen's float32 antialias bicubic, `(x / 255 - mean) / std`,
    /// bfloat16, then `c (py yy) (px xx) -> (py px) (c yy xx)` into
    /// `[patches, 3 * p * p]`.
    fn vllm_pixels(
        &self,
        rgb: &[u8],
        (width, height): (u32, u32),
        plan: &NemotronVlImagePlan,
    ) -> Result<ProcessedItem> {
        let spec = &self.spec;
        let (out_h, out_w) = (plan.resized_height as usize, plan.resized_width as usize);
        let resized = resize_rgb_f32_bicubic(rgb, height as usize, width as usize, out_h, out_w)?;
        let p = spec.patch_size as usize;
        let mut feature = feature_buffer(Some(3 * out_h * out_w))?;
        for y0 in (0..out_h).step_by(p) {
            for x0 in (0..out_w).step_by(p) {
                for c in 0..3 {
                    for y in y0..y0 + p {
                        let row = &resized[(y * out_w + x0) * 3..(y * out_w + x0 + p) * 3];
                        feature.extend(row.iter().skip(c).step_by(3).map(|&value| {
                            bf16_bits((value / 255.0 - spec.image_mean[c]) / spec.image_std[c])
                        }));
                    }
                }
            }
        }
        Ok(ProcessedItem {
            modality: Modality::Image,
            feature_token_count: plan.num_image_tokens as usize,
            feature: Tensor {
                shape: try_vec([(out_h / p) * (out_w / p), 3 * p * p])?,
                data: TensorData::Bf16(feature),
            },
            aux: try_vec([int_tensor("imgs_sizes", [out_h as i64, out_w as i64])?])?,
            geometry: None,
        })
    }

    /// One RGB frame resized as `resize_image_to_pixels` does, then
    /// `.to(torch.bfloat16)`, appended planar.
    fn append_pixels(
        &self,
        rgb: &[u8],
        (width, height): (u32, u32),
        (out_w, out_h): (u32, u32),
        feature: &mut Vec<u16>,
    ) -> Result<()> {
        let (height, width) = (height as usize, width as usize);
        let (out_h, out_w) = (out_h as usize, out_w as usize);
        let resized;
        let tile = if (out_h, out_w) != (height, width) {
            let resample = Resample::Pil(Filter::Bicubic);
            resized = try_resize_rgb(rgb, height, width, out_h, out_w, resample)?;
            resized.as_slice()
        } else {
            rgb
        };
        for (channel, lut) in self.lut.iter().enumerate() {
            feature.extend(
                tile.iter()
                    .skip(channel)
                    .step_by(3)
                    .map(|&value| lut[value as usize]),
            );
        }
        Ok(())
    }

    fn video(&self) -> Result<&NemotronVlVideoSpec> {
        self.spec
            .video
            .as_ref()
            .ok_or_else(|| MmError::unsupported("nemotron_vl: this spec has no video"))
    }

    /// Frame size and `<image>` counts of a video of `num_frames` sampled
    /// frames, each `width` x `height`.
    pub fn plan_video(
        &self,
        width: u32,
        height: u32,
        num_frames: usize,
    ) -> Result<NemotronVlVideoPlan> {
        let video = self.video()?;
        if width == 0 || height == 0 || num_frames == 0 {
            return Err(MmError::invalid_input(
                "nemotron_vl: a video needs frames with positive dimensions",
            ));
        }
        let frame = match self.spec.tile_rule {
            NemotronVlTileRule::NativeRound if video.target_num_patches == 0 => {
                // One `image_size` tile; the prompt holds `rows * cols` of its tokens.
                let side = u64::from(video.image_size / self.spec.patch_size);
                let rows = (side * side / 4).isqrt();
                NemotronVlImagePlan {
                    resized_width: video.image_size,
                    resized_height: video.image_size,
                    num_image_tokens: u32::try_from(rows * rows).map_err(|_| {
                        MmError::limit_exceeded("nemotron_vl: video token count exceeds u32 range")
                    })?,
                }
            }
            _ => {
                let (w, h) = hf_video_patches(video, f64::from(width) / f64::from(height));
                self.plan(w, h)?
            }
        };
        let groups = num_frames.div_ceil(video.temporal_patch_size as usize);
        let per_group = frame.num_image_tokens;
        let limit = || MmError::limit_exceeded("nemotron_vl: video token count exceeds u32 range");
        u64::from(per_group)
            .checked_mul(groups as u64)
            .filter(|total| *total <= u64::from(u32::MAX))
            .ok_or_else(limit)?;
        let mut group_tokens = Vec::new();
        group_tokens
            .try_reserve_exact(groups)
            .map_err(|_| MmError::allocation_failed("nemotron_vl: token list allocation failed"))?;
        group_tokens.resize(groups, per_group);
        if video.pruning_rate > 0.0 {
            let kept = evs_retained_tokens(u64::from(per_group), groups as u64, video.pruning_rate);
            match video.pruned_tokens {
                NemotronVlPrunedTokens::FirstGroup => {
                    group_tokens.fill(0);
                    group_tokens[0] = kept as u32;
                }
                NemotronVlPrunedTokens::Spread => {
                    // SGLang fails to embed a pruned video that has an empty frame group.
                    if kept < groups as u64 {
                        return Err(MmError::invalid_input(
                            "nemotron_vl: pruning_rate keeps fewer tokens than the video has \
                             frame groups; raise target_num_patches or lower pruning_rate",
                        ));
                    }
                    let base = kept / groups as u64;
                    group_tokens.fill(base as u32);
                    group_tokens[groups - 1] = (base + kept % groups as u64) as u32;
                }
            }
        }
        Ok(NemotronVlVideoPlan {
            resized_width: frame.resized_width,
            resized_height: frame.resized_height,
            group_tokens,
        })
    }

    /// Each frame's timestamp, `index * int(1000 / fps) / 1000` seconds.
    fn frame_timestamps(&self, frame_indices: &[u64], fps: f64) -> Result<Vec<Option<f64>>> {
        if !(fps.is_finite() && fps >= 0.0) {
            return Err(MmError::invalid_input(
                "nemotron_vl: video fps must be finite and nonnegative",
            ));
        }
        if fps == 0.0 {
            match self.video()?.missing_fps {
                NemotronVlMissingFps::Omit => {
                    return try_vec(std::iter::repeat_n(None, frame_indices.len()));
                }
                NemotronVlMissingFps::Zero => {}
                NemotronVlMissingFps::Refuse => {
                    return Err(MmError::invalid_input(
                        "nemotron_vl: missing_fps = refuse needs the video fps",
                    ));
                }
            }
        }
        let exact = |value: f64| value < (1u64 << 53) as f64;
        let ms = frame_duration_ms(fps);
        try_collect(frame_indices.iter().map(|&index| {
            let total = index as f64 * ms;
            if exact(index as f64) && exact(ms) && exact(total) {
                Ok(Some(total / 1000.0))
            } else {
                Err(MmError::invalid_input(
                    "nemotron_vl: video frame timestamp is out of range",
                ))
            }
        }))
    }

    /// Per group: the frame label, `<img>`, the `<image>` run, `</img>`.
    fn video_expansion(
        &self,
        tokens: &[u32],
        timestamps: &[Option<f64>],
        text: &dyn TextEncoder,
    ) -> Result<Vec<ExpansionPart>> {
        let spec = &self.spec;
        let video = self.video()?;
        let group = video.temporal_patch_size as usize;
        if tokens.len() != timestamps.len().div_ceil(group) {
            return Err(MmError::invalid_input(
                "nemotron_vl: video groups do not match its frames",
            ));
        }
        let text_part: fn(Vec<i32>) -> ExpansionPart =
            if self.video_rules.embeds_pruned_replacement && video.pruning_rate > 0.0 {
                ExpansionPart::Embedded
            } else {
                ExpansionPart::Literal
            };
        let mut parts = Vec::with_capacity(4 * tokens.len());
        for (index, &n) in tokens.iter().enumerate() {
            let separator = group_separator(index, group, timestamps);
            parts.push(text_part(text.encode(&separator)?));
            parts.push(text_part(vec![spec.image_start_token_id]));
            parts.push(ExpansionPart::Feature {
                id: spec.image_token_id,
                n: n as usize,
            });
            parts.push(text_part(vec![spec.image_end_token_id]));
        }
        Ok(parts)
    }

    /// The inline replacement of a video with these `<image>` counts and frame
    /// timestamps, with one `<image>` for each frame group that keeps tokens.
    fn inline_replacement(
        &self,
        group_tokens: &[u32],
        timestamps: &[Option<f64>],
        text: &dyn TextEncoder,
    ) -> Result<InlineReplacement> {
        let spec = &self.spec;
        let group = self.video()?.temporal_patch_size as usize;
        let mut ids = Vec::new();
        for (index, &n) in group_tokens.iter().enumerate() {
            ids.extend(text.encode(&group_separator(index, group, timestamps))?);
            ids.push(spec.image_start_token_id);
            if n > 0 {
                ids.push(spec.image_token_id);
            }
            ids.push(spec.image_end_token_id);
        }
        Ok(InlineReplacement {
            text: text.decode(&ids)?,
            ids,
        })
    }

    /// `process_mm_data_async` for one video: `[frames, 3, H, W]` bfloat16, with the
    /// frame indices and `frame_duration_ms` that vLLM's model reads.
    fn process_video(
        &self,
        rgb: &[u8],
        (height, width): (usize, usize),
        frame_indices: &[u64],
        fps: f64,
    ) -> Result<ProcessedItem> {
        let invalid =
            || MmError::invalid_input("nemotron_vl: invalid video dimensions or buffer length");
        let num_frames = frame_indices.len();
        let size = (u32::try_from(width), u32::try_from(height));
        let (Ok(w), Ok(h)) = size else {
            return Err(invalid());
        };
        let plan = self.plan_video(w, h, num_frames)?;
        let frame_len = height.checked_mul(width).and_then(|n| n.checked_mul(3));
        let Some(frame_len) = frame_len.filter(|n| n.checked_mul(num_frames) == Some(rgb.len()))
        else {
            return Err(invalid());
        };
        let timestamps = self.frame_timestamps(frame_indices, fps)?;
        let (out_w, out_h) = (plan.resized_width, plan.resized_height);
        let shape = try_vec([num_frames, 3, out_h as usize, out_w as usize])?;
        let mut feature = feature_buffer(shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d)))?;
        for frame in rgb.chunks_exact(frame_len) {
            // An unresized frame takes the normalize table, which gives the same values.
            if self.video_rules.float_frames && (out_w, out_h) != (w, h) {
                self.append_float_frame(frame, (w, h), (out_w, out_h), &mut feature)?;
            } else {
                self.append_pixels(frame, (w, h), (out_w, out_h), &mut feature)?;
            }
        }
        let timestamps = try_collect(timestamps.into_iter().flatten().map(Ok))?;
        let duration = Tensor {
            shape: Vec::new(),
            data: TensorData::I64(try_vec([frame_duration_ms(fps) as i64])?),
        };
        Ok(ProcessedItem {
            modality: Modality::Video,
            feature_token_count: plan.group_tokens.iter().map(|&n| n as usize).sum(),
            feature: Tensor {
                shape,
                data: TensorData::Bf16(feature),
            },
            aux: try_vec([
                int_tensor(
                    "frames_indices",
                    frame_indices.iter().map(|&index| index as i64),
                )?,
                (try_name("frame_duration_ms")?, duration),
            ])?,
            geometry: Some(Geometry::FrameGroups {
                tokens: plan.group_tokens,
                timestamps,
            }),
        })
    }

    /// One RGB frame as vLLM's `_bicubic_resize_and_normalize` makes it on the CPU:
    /// float32 antialias bicubic, `x / 255`, the normalize, then bfloat16, appended planar.
    fn append_float_frame(
        &self,
        rgb: &[u8],
        (width, height): (u32, u32),
        (out_w, out_h): (u32, u32),
        feature: &mut Vec<u16>,
    ) -> Result<()> {
        let (height, width) = (height as usize, width as usize);
        let tile = resize_rgb_f32_bicubic(rgb, height, width, out_h as usize, out_w as usize)?;
        for (channel, (mean, std)) in self
            .spec
            .image_mean
            .iter()
            .zip(&self.spec.image_std)
            .enumerate()
        {
            feature.extend(
                (tile.iter().skip(channel).step_by(3))
                    .map(|&value| bf16_bits((value / 255.0 - mean) / std)),
            );
        }
        Ok(())
    }

    /// The prompt layout of a request whose placeholders are all videos, from
    /// metadata alone, for every profile. `input_ids` come from
    /// [`Self::rewrite_video_prompt`].
    pub fn video_layout(
        &self,
        input_ids: &[i32],
        videos: &[NemotronVlVideo<'_>],
        text: &dyn TextEncoder,
    ) -> Result<TokenLayout> {
        let sizes: Vec<_> = (videos.iter())
            .map(|video| (video.width, video.height))
            .collect();
        self.check_video_sizes(&sizes)?;
        let mut counts = Vec::with_capacity(videos.len());
        let mut expansions = Vec::with_capacity(videos.len());
        for video in videos {
            let plan = self.plan_video(video.width, video.height, video.frame_indices.len())?;
            let timestamps = self.frame_timestamps(video.frame_indices, video.fps)?;
            counts.push(plan.group_tokens.iter().map(|&n| n as usize).sum());
            expansions.push(Some(self.video_expansion(
                &plan.group_tokens,
                &timestamps,
                text,
            )?));
        }
        self.expand(input_ids, &counts, expansions)
    }

    fn check_video_sizes(&self, sizes: &[(u32, u32)]) -> Result<()> {
        self.video()?;
        if self.video_rules.first_video_only && sizes.len() > 1 {
            return Err(MmError::unsupported(
                "nemotron_vl: the selected profile expands only the first video of a prompt",
            ));
        }
        if self.spec.tile_rule == NemotronVlTileRule::NativeRound {
            let mut frame = None;
            for &(width, height) in sizes {
                let plan = self.plan_video(width, height, 1)?;
                let size = (plan.resized_width, plan.resized_height);
                if *frame.get_or_insert(size) != size {
                    return Err(MmError::invalid_input(
                        "nemotron_vl: tile_rule = native_round needs every video of a request \
                         to resize to the same frame size",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Wraps each image in `<img>` and `</img>`; `videos[item]` replaces a video's expansion.
    fn expand(
        &self,
        input_ids: &[i32],
        counts: &[usize],
        mut videos: Vec<Option<Vec<ExpansionPart>>>,
    ) -> Result<TokenLayout> {
        let spec = &self.spec;
        let has_video = videos.iter().any(Option::is_some);
        let inline = self.inline_prompt();
        if inline && has_video && videos.iter().any(Option::is_none) {
            return Err(MmError::unsupported(
                "nemotron_vl: a request with both images and videos is not supported",
            ));
        }
        let placeholder = if has_video {
            self.video_placeholder()
        } else {
            spec.image_token_id
        };
        let reserved = if inline {
            VIDEO_SLOT_MARKER
        } else {
            placeholder
        };
        layout_by_placeholder_reserving(input_ids, placeholder, reserved, counts.len(), |item| {
            Ok(videos
                .get_mut(item)
                .and_then(Option::take)
                .unwrap_or_else(|| {
                    vec![
                        ExpansionPart::Literal(vec![spec.image_start_token_id]),
                        ExpansionPart::Feature {
                            id: spec.image_token_id,
                            n: counts[item],
                        },
                        ExpansionPart::Literal(vec![spec.image_end_token_id]),
                    ]
                }))
        })
    }

    /// [`MmFamilyProcessor::rewrite_prompt`] for a request whose media are all
    /// `videos`, and the only rewrite with `prompt = inline_replacement`: that rule
    /// writes each video's replacement into the prompt and encodes the prompt whole,
    /// so the ids of the text next to a video depend on the video. `text` must
    /// implement `decode`.
    pub fn rewrite_video_prompt(
        &self,
        input_ids: &[i32],
        videos: &[NemotronVlVideo<'_>],
        text: &dyn TextEncoder,
    ) -> Result<Vec<i32>> {
        let frames = if self.inline_prompt() {
            (videos.iter())
                .map(|video| {
                    let plan =
                        self.plan_video(video.width, video.height, video.frame_indices.len())?;
                    let timestamps = self.frame_timestamps(video.frame_indices, video.fps)?;
                    Ok((plan.group_tokens, timestamps))
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        self.rewrite_videos(input_ids, videos.len(), &frames, text)
    }

    /// Puts the video placeholder at the first `<video>` of each video.
    /// `frames[i]`, with `prompt = inline_replacement`, is video i's `<image>`
    /// count for each frame group and its frame timestamps.
    fn rewrite_videos(
        &self,
        input_ids: &[i32],
        videos: usize,
        frames: &[(Vec<u32>, Vec<Option<f64>>)],
        text: &dyn TextEncoder,
    ) -> Result<Vec<i32>> {
        let video = self.video()?;
        if videos == 0 {
            return Ok(input_ids.to_vec());
        }
        let inline = self.inline_prompt();
        if inline
            && let Some(ids) = self.match_video_ids(input_ids, videos, &video.placeholder, text)?
        {
            return Ok(ids);
        }
        let prompt = text.decode(input_ids)?;
        let spans = prompt.splitn(videos + 1, video.placeholder.as_str());
        if !inline {
            let mut ids = Vec::with_capacity(input_ids.len());
            for (index, span) in spans.enumerate() {
                if index > 0 {
                    ids.push(self.video_placeholder());
                }
                ids.extend(text.encode(span)?);
            }
            return Ok(ids);
        }
        // The prompt encodes whole with each replacement's decoded text in place, so
        // each span encodes between its two replacements and must keep their ids.
        let targets = prompt
            .matches(video.placeholder.as_str())
            .take(videos)
            .count();
        let replacements = (frames.iter().take(targets))
            .map(|(tokens, timestamps)| self.inline_replacement(tokens, timestamps, text))
            .collect::<Result<Vec<_>>>()?;
        let mut ids = Vec::with_capacity(input_ids.len());
        let mut spans = spans.enumerate().peekable();
        while let Some((index, span)) = spans.next() {
            let before = index.checked_sub(1).map(|video| &replacements[video]);
            let after = replacements.get(index).filter(|_| spans.peek().is_some());
            let (before_text, before_ids) = before.map_or(("", &[][..]), InlineReplacement::whole);
            let (after_text, after_ids) = after.map_or(("", &[][..]), InlineReplacement::whole);
            let joined = text.encode(&format!("{before_text}{span}{after_text}"))?;
            let span_ids = (joined.strip_prefix(before_ids))
                .and_then(|ids| ids.strip_suffix(after_ids))
                .ok_or_else(|| {
                    MmError::invalid_input(
                        "nemotron_vl: the encoded prompt does not hold a video's replacement, which inline_replacement needs",
                    )
                })?;
            if index > 0 {
                ids.push(VIDEO_SLOT_MARKER);
            }
            ids.extend_from_slice(span_ids);
        }
        Ok(ids)
    }

    fn video_placeholder(&self) -> i32 {
        if self.inline_prompt() {
            VIDEO_SLOT_MARKER
        } else {
            self.spec.image_token_id
        }
    }

    fn inline_prompt(&self) -> bool {
        (self.spec.video.as_ref())
            .is_some_and(|video| video.prompt == NemotronVlVideoPrompt::InlineReplacement)
    }

    /// The first step of the inline rule: the first run of the ids of `<video>`
    /// for each video becomes [`VIDEO_SLOT_MARKER`]. `None` when the prompt holds
    /// fewer runs: the rule then replaces the text. The template's `<video>\n` merges the
    /// newline into the last id of `<video>`, so the text path is the usual one.
    fn match_video_ids(
        &self,
        input_ids: &[i32],
        videos: usize,
        placeholder: &str,
        text: &dyn TextEncoder,
    ) -> Result<Option<Vec<i32>>> {
        let target = text.encode(placeholder)?;
        if target.is_empty() {
            return Err(MmError::invalid_input(
                "nemotron_vl: the video placeholder encodes to no ids",
            ));
        }
        let mut starts = Vec::with_capacity(videos);
        let mut from = 0;
        while starts.len() < videos {
            let mut window = input_ids[from..].windows(target.len());
            let Some(at) = window.position(|ids| ids == target) else {
                return Ok(None);
            };
            starts.push(from + at);
            from += at + target.len();
        }
        let mut ids = Vec::with_capacity(input_ids.len() - videos * (target.len() - 1));
        let mut from = 0;
        for start in starts {
            ids.extend_from_slice(&input_ids[from..start]);
            ids.push(VIDEO_SLOT_MARKER);
            from = start + target.len();
        }
        ids.extend_from_slice(&input_ids[from..]);
        Ok(Some(ids))
    }
}

impl MmFamilyProcessor for NemotronVlProcessor {
    fn capabilities(&self) -> Capabilities {
        let capabilities = Capabilities::new(true, self.spec.video.is_some(), false);
        if self.spec.tile_rule == NemotronVlTileRule::ClosestPatch && !self.spec.vllm_profile() {
            return capabilities.counts_only();
        }
        capabilities
    }

    /// The strict profile's image is its flat patches, and its tile size and
    /// token count as plain ints on the CPU. The other profiles give each image
    /// as one `[3, H, W]` value, because the images of a request differ in size,
    /// and a video's frames flat.
    fn engine_fields(&self, mut item: ProcessedItem) -> Result<Vec<EngineField>> {
        use crate::engine_fields::{batched, flat, ints, list, scalar, take_aux, unbatch};
        match (item.modality, &item.feature.shape[..]) {
            (Modality::Image, _) if self.spec.vllm_profile() => Ok(vec![
                list("imgs_sizes", true, take_aux(&mut item, "imgs_sizes")?),
                list(
                    "num_tokens_per_image",
                    true,
                    scalar(item.feature_token_count),
                ),
                flat("pixel_values_flat", false, item.feature),
            ]),
            (Modality::Image, _) => Ok(vec![batched("pixel_values", false, unbatch(item.feature))]),
            (Modality::Video, &[frames, _, height, width]) if self.video_rules.float_frames => {
                let duration = take_aux(&mut item, "frame_duration_ms")?;
                let indices = take_aux(&mut item, "frames_indices")?;
                Ok(vec![
                    batched("frame_duration_ms", true, duration),
                    batched("frames_indices", true, indices),
                    batched("pixel_values_flat_video", false, item.feature),
                    batched(
                        "video_frame_sizes",
                        true,
                        ints(vec![height as i64, width as i64]),
                    ),
                    batched("video_num_patches", true, scalar(frames)),
                ])
            }
            _ if !self.spec.vllm_profile() => Ok(vec![flat("pixel_values", false, item.feature)]),
            _ => Err(MmError::unsupported(
                "nemotron_vl: a video of the strict profile needs float frames",
            )),
        }
    }

    /// The vLLM profile decodes as vLLM's `MediaConnector` does: the EXIF
    /// orientation applied, then alpha over white. The other profiles keep the
    /// default decode.
    fn decode_image(&self, data: &[u8], limits: &DecodeLimits) -> Result<DecodedMedia> {
        if self.spec.vllm_profile() {
            let (rgb, height, width) = decode_rgb_on_white(data, limits)?;
            return Ok(DecodedMedia::Image { rgb, height, width });
        }
        crate::processor::decode_rgb_image(data, limits, self.spec.exif_transpose)
    }

    fn num_media_tokens(&self, media: &MediaMetadata) -> Result<usize> {
        match media {
            MediaMetadata::Image { .. }
                if self.spec.request_budget != NemotronVlBudget::PerImage =>
            {
                Err(MmError::unsupported(
                    "nemotron_vl: with a shared request budget an image's span depends on the \
                     request; use layout_from_metadata",
                ))
            }
            MediaMetadata::Image { width, height } => {
                let plan = self.plan_images(&[], &[(*width, *height)])?[0];
                Ok(plan.num_image_tokens as usize + 2)
            }
            _ => Err(MmError::unsupported(
                "nemotron_vl: metadata covers images only; for a video call video_layout",
            )),
        }
    }

    fn layout_from_metadata(
        &self,
        input_ids: &[i32],
        media: &[MediaMetadata],
    ) -> Result<TokenLayout> {
        self.layout_with_context(input_ids, media, self.spec.max_model_len)
    }

    fn process_item(&self, _media: &DecodedMedia) -> Result<ProcessedItem> {
        Err(MmError::unsupported(
            "nemotron_vl sizes an image by its whole request; call process_items",
        ))
    }

    /// `prompt = split_spans`: each span between placeholders encodes alone,
    /// because `video_context_token` is not one token. With `prompt = inline_replacement`
    /// a video is `Unsupported`: call [`MmFamilyProcessor::rewrite_prompt_with_media`].
    fn rewrite_prompt(
        &self,
        input_ids: &[i32],
        modalities: &[Modality],
        text: &dyn TextEncoder,
    ) -> Result<Option<Vec<i32>>> {
        let videos = (modalities.iter())
            .filter(|&&m| m == Modality::Video)
            .count();
        if videos > 0 && self.inline_prompt() {
            return Err(MmError::unsupported(
                "nemotron_vl: with prompt = inline_replacement the rewrite needs each video's \
                 frames; call rewrite_prompt_with_media",
            ));
        }
        if videos == 0 || self.spec.video.is_none() {
            return Ok(None);
        }
        self.rewrite_videos(input_ids, videos, &[], text).map(Some)
    }

    fn rewrite_prompt_with_media(
        &self,
        input_ids: &[i32],
        media: &[ItemMetadata<'_>],
        text: &dyn TextEncoder,
    ) -> Result<Option<Vec<i32>>> {
        let videos: Vec<_> = (media.iter())
            .filter(|item| item.modality == Modality::Video)
            .map(|item| NemotronVlVideo {
                width: item.width,
                height: item.height,
                frame_indices: item.frame_indices,
                fps: item.fps,
            })
            .collect();
        if videos.is_empty() || self.spec.video.is_none() {
            return Ok(None);
        }
        if videos.len() < media.len() {
            return Err(MmError::unsupported(
                "nemotron_vl: a request with both images and videos is not supported",
            ));
        }
        (self.rewrite_video_prompt(input_ids, &videos, text)).map(Some)
    }

    fn process_items(
        &self,
        input_ids: &[i32],
        media: &[DecodedMedia],
    ) -> Result<Vec<ProcessedItem>> {
        let has_video = (media.iter()).any(|item| matches!(item, DecodedMedia::Video { .. }));
        if self.spec.tile_rule != NemotronVlTileRule::NativeRound && !self.spec.vllm_profile() {
            return Err(MmError::unsupported(
                "nemotron_vl: with tile_rule = closest_patch, only request_budget = strict \
                 has a pixel path; other profiles need tile_rule = native_round",
            ));
        }
        let placeholder = if has_video {
            self.video_placeholder()
        } else {
            self.spec.image_token_id
        };
        let placeholders = input_ids.iter().filter(|&&id| id == placeholder).count();
        // vLLM's processor cache passes the whole prompt with only the items that it lacks.
        // SGLang sizes each item by the whole request, so it needs every item.
        if placeholders < media.len() || (placeholders > media.len() && !self.spec.vllm_profile()) {
            return Err(MmError::invalid_input(format!(
                "nemotron_vl: prompt has {placeholders} placeholder(s) but {} media item(s)",
                media.len()
            )));
        }
        if media.iter().any(|item| item.modality() == Modality::Video) {
            let videos = try_collect(media.iter().map(|item| match item {
                DecodedMedia::Video {
                    rgb,
                    height,
                    width,
                    frame_indices,
                    fps,
                } => Ok((rgb, (*height, *width), frame_indices, *fps)),
                _ => Err(MmError::unsupported(
                    "nemotron_vl: a request with both images and videos is not supported",
                )),
            }))?;
            let sizes = try_vec(
                (videos.iter()).map(|&(_, (height, width), ..)| (width as u32, height as u32)),
            )?;
            self.check_video_sizes(&sizes)?;
            return try_collect(videos.into_iter().map(|(rgb, size, frame_indices, fps)| {
                self.process_video(rgb, size, frame_indices, fps)
            }));
        }
        let images = try_collect(media.iter().map(|item| {
            let DecodedMedia::Image { rgb, height, width } = item else {
                return Err(MmError::unsupported("nemotron_vl: expects an RGB image"));
            };
            let pixels = height.checked_mul(*width).and_then(|n| n.checked_mul(3));
            match (u32::try_from(*width), u32::try_from(*height)) {
                (Ok(width), Ok(height)) if pixels == Some(rgb.len()) => {
                    Ok((rgb.as_slice(), (width, height)))
                }
                _ => Err(MmError::invalid_input(
                    "nemotron_vl: invalid RGB dimensions or buffer length",
                )),
            }
        }))?;
        let sizes = try_vec(images.iter().map(|&(_, size)| size))?;
        let plans = self.plan_images(input_ids, &sizes)?;
        try_collect((images.iter().zip(&plans)).map(|(&(rgb, size), plan)| {
            if self.spec.vllm_profile() {
                self.vllm_pixels(rgb, size, plan)
            } else {
                self.pixels(rgb, size, plan)
            }
        }))
    }

    fn layout(&self, input_ids: &[i32], items: &[ProcessedItem]) -> Result<TokenLayout> {
        if items.iter().any(|item| item.modality == Modality::Video) {
            return Err(MmError::invalid_input(
                "nemotron_vl: a video layout needs the host's text encoder; call layout_with_text",
            ));
        }
        let counts: Vec<usize> = items.iter().map(|item| item.feature_token_count).collect();
        self.expand(input_ids, &counts, Vec::new())
    }

    fn layout_with_text(
        &self,
        input_ids: &[i32],
        items: &[ProcessedItem],
        text: &dyn TextEncoder,
    ) -> Result<TokenLayout> {
        let videos = items
            .iter()
            .map(|item| match &item.geometry {
                Some(Geometry::FrameGroups { tokens, timestamps }) => {
                    let timestamps: Vec<_> = timestamps.iter().copied().map(Some).collect();
                    self.video_expansion(tokens, &timestamps, text).map(Some)
                }
                _ if item.modality == Modality::Video => Err(MmError::invalid_input(
                    "nemotron_vl: a video item needs its frame groups",
                )),
                _ => Ok(None),
            })
            .collect::<Result<Vec<_>>>()?;
        let counts: Vec<usize> = items.iter().map(|item| item.feature_token_count).collect();
        self.expand(input_ids, &counts, videos)
    }
}

struct InlineReplacement {
    /// The decoded `ids`, which the prompt holds in place of the video. Decoding can
    /// change a frame label: it drops the space before a token added with `lstrip`.
    text: String,
    /// The replacement's ids, with one `<image>` for each frame group that keeps
    /// tokens: each frame label encoded alone, then the markers.
    ids: Vec<i32>,
}

impl InlineReplacement {
    fn whole(&self) -> (&str, &[i32]) {
        (&self.text, &self.ids)
    }
}

/// `int(1000 / fps)`, and 0 when the fps is 0 (unknown).
fn frame_duration_ms(fps: f64) -> f64 {
    if fps > 0.0 {
        (1000.0 / fps).trunc()
    } else {
        0.0
    }
}

/// Frame group `index`'s text before its `<img>`.
fn group_separator(index: usize, group: usize, timestamps: &[Option<f64>]) -> String {
    let first = index * group;
    let label = (first..(first + group).min(timestamps.len()))
        .map(|frame| {
            let prefix = if frame == first { "Frame" } else { "frame" };
            match timestamps[frame] {
                Some(seconds) => format!("{prefix} {} sampled at {seconds:.2} seconds", frame + 1),
                None => format!("{prefix} {}", frame + 1),
            }
        })
        .collect::<Vec<_>>()
        .join(" and ");
    let newline = if index == 0 { "" } else { "\n" };
    format!("{newline}{label}: ")
}

/// `_compute_target_patches_video`, and SGLang's
/// `get_video_target_size_and_feature_size` with a target: `(w, h)` in patches.
fn hf_video_patches(video: &NemotronVlVideoSpec, aspect: f64) -> (u64, u64) {
    let target = u64::from(video.target_num_patches);
    if !video.maintain_aspect_ratio {
        let side = ((target as f64).sqrt() as u64 / 2 * 2).max(2);
        return (side, side);
    }
    let side = |patches: f64| (patches.sqrt().round_ties_even() as u64).max(1);
    let (w, h) = (side(target as f64 * aspect), side(target as f64 / aspect));
    let up = |patches: u64| patches + patches % 2;
    if up(w).saturating_mul(up(h)) <= target {
        (up(w), up(h))
    } else {
        ((w - w % 2).max(2), (h - h % 2).max(2))
    }
}

fn feature_buffer(len: Option<usize>) -> Result<Vec<u16>> {
    let failed = || MmError::allocation_failed("nemotron_vl: feature allocation failed");
    let len = len.ok_or_else(failed)?;
    let mut feature = Vec::new();
    if feature.try_reserve_exact(len).is_err() {
        crate::buffers::release();
        feature.try_reserve_exact(len).map_err(|_| failed())?;
    }
    Ok(feature)
}

/// The video rules of a covered profile. They come from the whole profile, not
/// from one field, so a new profile states its own.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct VideoRules {
    /// The processor expands only the first video of a prompt.
    first_video_only: bool,
    /// The processor writes every video token, so `pruning_rate` must be 0.
    unpruned: bool,
    /// A video with `target_num_patches = 0` takes the image tile, which is
    /// not implemented.
    tile_sized_frames: bool,
    /// Video frames resize in float32 and normalize to bfloat16, as vLLM's
    /// processor does with `mm_device_do_normalize=False`.
    float_frames: bool,
    /// With `pruning_rate > 0`, the model embeds the whole replacement of a video,
    /// its frame labels and markers too.
    embeds_pruned_replacement: bool,
}

pub(crate) fn check_profile(spec: &NemotronVlSpec) -> Result<VideoRules> {
    let video = (spec.video.as_ref()).map(|video| {
        let pruned_tokens = (video.pruning_rate > 0.0).then_some(video.pruned_tokens);
        (pruned_tokens, video.missing_fps, video.prompt)
    });
    let rules = match ((spec.tile_rule, spec.request_budget), video) {
        (
            (NemotronVlTileRule::ClosestPatch, NemotronVlBudget::PerImage),
            None | Some((_, NemotronVlMissingFps::Omit, NemotronVlVideoPrompt::SplitSpans)),
        ) => VideoRules {
            first_video_only: true,
            unpruned: true,
            ..VideoRules::default()
        },
        (
            (NemotronVlTileRule::NativeRound, NemotronVlBudget::TextAware),
            None
            | Some((
                None | Some(NemotronVlPrunedTokens::Spread),
                NemotronVlMissingFps::Zero,
                NemotronVlVideoPrompt::SplitSpans,
            )),
        ) => VideoRules::default(),
        (
            (NemotronVlTileRule::ClosestPatch, NemotronVlBudget::Strict),
            None
            | Some((
                None | Some(NemotronVlPrunedTokens::FirstGroup),
                NemotronVlMissingFps::Refuse,
                NemotronVlVideoPrompt::InlineReplacement,
            )),
        ) => VideoRules {
            tile_sized_frames: true,
            float_frames: true,
            embeds_pruned_replacement: true,
            ..VideoRules::default()
        },
        _ => {
            return Err(MmError::unsupported(
                "nemotron_vl: tile_rule, request_budget, pruned_tokens, missing_fps and prompt must be \
                 (closest_patch, per_image, any, omit, split_spans), \
                 (native_round, text_aware, spread, zero, split_spans) or \
                 (closest_patch, strict, first_group, refuse, inline_replacement); \
                 pruned_tokens counts only when pruning_rate > 0, and a spec without video needs only \
                 tile_rule and request_budget",
            ));
        }
    };
    if rules.unpruned && (spec.video.as_ref()).is_some_and(|video| video.pruning_rate > 0.0) {
        return Err(MmError::unsupported(
            "nemotron_vl: the selected profile writes every video token, so pruning_rate must be 0",
        ));
    }
    Ok(rules)
}

fn check_context(budget: NemotronVlBudget, max_model_len: u32) -> Result<()> {
    if budget == NemotronVlBudget::TextAware && max_model_len == 0 {
        return Err(MmError::invalid_input(
            "nemotron_vl: request_budget = text_aware needs a positive max_model_len",
        ));
    }
    Ok(())
}

/// Python's `int / int` equals the f64 division only while both ints convert
/// exactly, so larger patch counts fail closed.
fn patch_count(width: u64, height: u64) -> Result<u64> {
    width
        .checked_mul(height)
        .filter(|count| *count < 1 << 53)
        .ok_or_else(|| {
            MmError::limit_exceeded("nemotron_vl: image is too large for exact size planning")
        })
}
