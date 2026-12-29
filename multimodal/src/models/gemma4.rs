// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Resize, patch layout and expansion adapted from transformers' image_processing_gemma4.py,
// image_processing_gemma4_unified.py, video_processing_gemma4.py and processing_gemma4.py
// (Apache-2.0), v5.19.0.

//! Gemma 4 images and video as transformers' `Gemma4Processor` and
//! `Gemma4UnifiedProcessor` run them. `load_image` decodes with the EXIF
//! orientation applied. The image keeps its aspect ratio and resizes to the
//! largest size within the patch budget whose sides are whole pooling windows.
//! The values rescale to `[0, 1]` with no normalize. The patches follow in row
//! order, zero-padded to a fixed count, and `image_position_ids` holds the
//! `(x, y)` of each patch, padded with -1. Each `<|image|>` expands to
//! `<|image>`, one `<|image|>` per pooling window, and `<image|>`. A video is
//! each sampled frame as an image at the video budget, and each `<|video|>`
//! expands to one `MM:SS <|image>`, `<|video|>` per window, `<image|>` per
//! frame, joined by spaces.

use std::borrow::Cow;

use crate::engine_fields::EngineField;
use crate::image::decode::{DecodeLimits, decode_rgb_exif_transposed};
use crate::image::resize::{Resample, try_resize_rgb};
use crate::image::try_filled;
use crate::models::qwen_vl::Resampler;
use crate::processor::{
    Capabilities, DecodedMedia, ExpansionPart, Geometry, MediaMetadata, MmFamilyProcessor,
    Modality, ProcessedItem, Segment, Tensor, TensorData, TextEncoder, TokenLayout, try_collect,
    try_name, try_vec,
};
use crate::token_layout::layout_by_placeholder_with;
use crate::{MmError, Result, buffers};

/// The budgets that `Gemma4ImageProcessor` accepts.
pub const MAX_SOFT_TOKENS: [u32; 5] = [70, 140, 280, 560, 1120];

/// Resolved processor params: the ids from `config.json`, the knobs from the
/// image processor.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct Gemma4Spec {
    /// `<|image|>`: the prompt's placeholder and every feature position.
    pub image_token_id: i32,
    /// `<|image>`, right before each image's feature tokens.
    pub boi_token_id: i32,
    /// `<image|>`, right after them.
    pub eoi_token_id: i32,
    pub patch_size: u32,
    pub pooling_kernel_size: u32,
    /// The most feature tokens of one image, one of [`MAX_SOFT_TOKENS`].
    pub max_soft_tokens: u32,
    /// `gemma4_unified`: each pooling window of patches is one feature row.
    #[serde(default)]
    pub merge_patches: bool,
    #[serde(default)]
    pub resample: Resampler,
    /// `Gemma4VideoProcessor`, when the checkpoint has one that the crate
    /// honors.
    #[serde(default)]
    pub video: Option<Gemma4VideoSpec>,
}

/// `Gemma4VideoProcessor` knobs. The last three fields default to transformers'
/// processor. vLLM's are `linspace`, `image_processor` and its preprocessing
/// limit, and vLLM samples 32 frames at 70 tokens each whatever the checkpoint
/// sets. Each frame pads to the whole `max_soft_tokens` budget whatever its
/// size.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct Gemma4VideoSpec {
    /// `<|video|>`: the prompt's placeholder and every feature position.
    pub video_token_id: i32,
    /// The most feature tokens of one frame, one of [`MAX_SOFT_TOKENS`].
    pub max_soft_tokens: u32,
    /// The frames that the processor samples from a clip.
    pub num_frames: u64,
    #[serde(default)]
    pub frame_pick: Gemma4FramePick,
    #[serde(default)]
    pub frame_pixels: Gemma4FramePixels,
    /// vLLM's `VLLM_MAX_MEDIA_PREPROCESSING_BYTES`, 715827880 by default: a
    /// request whose padded video patch bytes, counted twice, pass it is
    /// `LimitExceeded` before any frame is patched. `None`, as in transformers,
    /// sets no limit.
    #[serde(default)]
    pub max_preprocessing_bytes: Option<usize>,
}

/// Which source frames a clip keeps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Gemma4FramePick {
    /// `num_frames` frames at `floor(i * total / num_frames)`, so a clip of
    /// more than `num_frames` frames loses its last frame, and a shorter clip
    /// is an error. A request `fps` is an error. Parity reference:
    /// transformers 5.19.0.
    #[default]
    Stride,
    /// `num_frames` frames of a truncated linspace over the clip, fewer for a
    /// shorter clip or a request `fps`, as
    /// [`LinspaceFrames`](crate::video::sample::LinspaceFrames) says. Parity
    /// reference: vLLM 7d68d76fe0's default video loader.
    Linspace,
}

/// How each sampled frame becomes patch values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Gemma4FramePixels {
    /// `Gemma4VideoProcessor`: torchvision's uint8 bicubic, then the fused
    /// rescale and normalize, which divides by 255 in f32. Parity reference:
    /// transformers 5.19.0.
    #[default]
    VideoProcessor,
    /// The image processor of [`Gemma4Spec::resample`], frame by frame. Its
    /// rescale multiplies by 1/255, as vLLM's device normalize does to the
    /// uint8 values. Parity reference: vLLM 7d68d76fe0.
    ImageProcessor,
}

/// Gemma 4 image processor: HF `Gemma4Processor` (or `Gemma4UnifiedProcessor`)
/// pixels and prompt layout.
///
/// ```
/// use dynamo_multimodal::{Result, registry, token_layout};
/// use dynamo_multimodal::processor::MediaMetadata;
/// # fn main() -> Result<()> {
/// // google/gemma-4-31B-it: config.json and processor_config.json.
/// let family = registry::processor_from_spec(r#"{
///     "family": "gemma4", "image_token_id": 258880, "boi_token_id": 255999,
///     "eoi_token_id": 258882, "patch_size": 16, "pooling_kernel_size": 3,
///     "max_soft_tokens": 280
/// }"#)?;
/// // 800x600 resizes to 912x672: 19 x 14 pooling windows of 48 pixels.
/// let media = [MediaMetadata::Image { width: 800, height: 600 }];
/// assert_eq!(family.num_media_tokens(&media[0])?, 266 + 2);
/// // <bos><|turn>user\n<|image|>Describe.<turn|>\n<|turn>model\n
/// let ids = [2, 105, 2364, 107, 258880, 82858, 236761, 106, 107, 105, 4368, 107];
/// let layout = family.layout_from_metadata(&ids, &media)?;
/// let expanded = token_layout::apply_layout(&ids, &layout, &[266], usize::MAX)?;
/// assert_eq!(expanded.input_ids[4], 255999);
/// assert_eq!(expanded.feature_ranges[0], [5..271]); // HF's offsets: (5, 270)
/// assert_eq!(expanded.input_ids[271], 258882);
/// # Ok(())
/// # }
/// ```
pub struct Gemma4Processor {
    spec: Gemma4Spec,
    /// The side of a pooling window, in pixels.
    window: usize,
    /// u8 → the rescaled value, rounded as the backend rounds.
    lut: [f32; 256],
}

impl Gemma4Processor {
    pub fn new(spec: Gemma4Spec) -> Result<Self> {
        if !MAX_SOFT_TOKENS.contains(&spec.max_soft_tokens) {
            return Err(MmError::invalid_input(format!(
                "gemma4 spec: max_soft_tokens must be one of {MAX_SOFT_TOKENS:?}, got {}",
                spec.max_soft_tokens
            )));
        }
        let window = (spec.patch_size.checked_mul(spec.pooling_kernel_size))
            .filter(|window| *window > 0 && *window <= 1024)
            .ok_or_else(|| {
                MmError::invalid_input(
                    "gemma4 spec: patch_size * pooling_kernel_size must be between 1 and 1024",
                )
            })?;
        if spec.merge_patches && spec.resample == Resampler::Pil {
            return Err(MmError::unsupported(
                "gemma4 spec: HF has no PIL image processor for merge_patches",
            ));
        }
        if let Some(video) = &spec.video {
            if !MAX_SOFT_TOKENS.contains(&video.max_soft_tokens)
                || video.num_frames == 0
                || video.video_token_id == spec.image_token_id
            {
                return Err(MmError::invalid_input(format!(
                    "gemma4 spec: video max_soft_tokens must be one of {MAX_SOFT_TOKENS:?}, \
                     num_frames positive and video_token_id not the image id, got {}, {} and {}",
                    video.max_soft_tokens, video.num_frames, video.video_token_id
                )));
            }
            if spec.merge_patches {
                return Err(MmError::unsupported(
                    "gemma4 spec: the crate has no video for merge_patches",
                ));
            }
        }
        let scale = 1.0f64 / 255.0;
        let lut = match spec.resample {
            // `uint8_tensor * rescale_factor`: torch multiplies in f32.
            Resampler::AtenU8 => core::array::from_fn(|v| v as f32 * scale as f32),
            // `image.astype(float64) * rescale_factor`, then `astype(float32)`.
            Resampler::Pil => core::array::from_fn(|v| (v as f64 * scale) as f32),
        };
        Ok(Self {
            window: window as usize,
            spec,
            lut,
        })
    }

    /// `get_aspect_ratio_preserving_size`: `(height, width)`, both whole
    /// pooling windows, the largest within `windows` windows. A side that
    /// rounds to no window gets one, and the other side the ratio of the sides
    /// in whole windows, capped at `windows` windows.
    fn target(&self, height: usize, width: usize, windows: usize) -> Result<(usize, usize)> {
        if height == 0 || width == 0 {
            return Err(MmError::invalid_input(
                "gemma4: image sides must be positive",
            ));
        }
        let window = self.window;
        let target_px = windows * window * window;
        let factor = int_quotient(target_px as u64, height as u64 * width as u64).sqrt();
        let fit = |side: usize| (factor * side as f64 / window as f64).floor() as usize * window;
        let (mut th, mut tw) = (fit(height), fit(width));
        let ratio =
            |a: usize, b: usize| ((a as f64 / b as f64).floor() as usize).min(windows) * window;
        match (th, tw) {
            (0, _) => (th, tw) = (window, ratio(width, height)),
            (_, 0) => (th, tw) = (ratio(height, width), window),
            _ => {}
        }
        if th * tw > target_px {
            return Err(MmError::invalid_input(format!(
                "gemma4: a {width}x{height} image resizes to {tw}x{th}, over the patch budget"
            )));
        }
        Ok((th, tw))
    }

    /// The feature tokens of one image: one per pooling window.
    fn soft_tokens(&self, media: &MediaMetadata) -> Result<usize> {
        let MediaMetadata::Image { width, height } = *media else {
            return Err(MmError::unsupported(
                "gemma4 lays out only images from metadata",
            ));
        };
        let windows = self.spec.max_soft_tokens as usize;
        let (th, tw) = self.target(height as usize, width as usize, windows)?;
        Ok(th / self.window * (tw / self.window))
    }

    fn image_expansion(&self, n: usize) -> Vec<ExpansionPart> {
        let spec = &self.spec;
        vec![
            ExpansionPart::Literal(vec![spec.boi_token_id]),
            ExpansionPart::Feature {
                id: spec.image_token_id,
                n,
            },
            ExpansionPart::Literal(vec![spec.eoi_token_id]),
        ]
    }

    fn placeholder_modality(&self, id: i32) -> Option<Modality> {
        if id == self.spec.image_token_id {
            return Some(Modality::Image);
        }
        let video = self.spec.video.as_ref()?;
        (id == video.video_token_id).then_some(Modality::Video)
    }

    /// HF replaces `<|video|>` in the prompt text, so text right before it can
    /// tokenize with the first timestamp; this encodes each timestamp alone, as vLLM does.
    fn layout_items(
        &self,
        input_ids: &[i32],
        items: &[ProcessedItem],
        text: Option<&dyn TextEncoder>,
    ) -> Result<TokenLayout> {
        let found = (input_ids.iter())
            .filter(|&&id| self.placeholder_modality(id).is_some())
            .count();
        if found != items.len() {
            return Err(MmError::invalid_input(format!(
                "prompt has {found} media placeholder(s) but {} media item(s)",
                items.len()
            )));
        }
        let mut segments = Vec::new();
        let (mut text_start, mut next) = (0, 0);
        for (pos, &id) in input_ids.iter().enumerate() {
            let Some(modality) = self.placeholder_modality(id) else {
                continue;
            };
            let item = &items[next];
            let expansion = match (modality, &item.geometry) {
                (Modality::Image, _) if item.modality == modality => {
                    self.image_expansion(item.feature_token_count)
                }
                (Modality::Video, Some(Geometry::FrameGroups { tokens, timestamps }))
                    if item.modality == modality =>
                {
                    self.video_expansion(tokens, timestamps, text)?
                }
                _ => {
                    return Err(MmError::invalid_input(format!(
                        "gemma4: media placeholder {next} is {modality:?} but its item is {:?}",
                        item.modality
                    )));
                }
            };
            if text_start < pos {
                segments.push(Segment::Text(text_start..pos));
            }
            segments.push(Segment::Media {
                item: next,
                src: pos..pos + 1,
                expansion,
            });
            next += 1;
            text_start = pos + 1;
        }
        if text_start < input_ids.len() {
            segments.push(Segment::Text(text_start..input_ids.len()));
        }
        Ok(TokenLayout { segments })
    }

    /// `replace_video_token`: per frame `MM:SS <|image>`, the feature tokens
    /// and `<image|>`, joined by spaces.
    fn video_expansion(
        &self,
        tokens: &[u32],
        timestamps: &[f64],
        text: Option<&dyn TextEncoder>,
    ) -> Result<Vec<ExpansionPart>> {
        let (Some(video), Some(text)) = (&self.spec.video, text) else {
            return Err(MmError::invalid_input(
                "gemma4: a video layout needs a video spec and a text encoder (layout_with_text)",
            ));
        };
        let mut parts = Vec::with_capacity(3 * tokens.len());
        for (frame, (&n, &seconds)) in tokens.iter().zip(timestamps).enumerate() {
            // Python's float `//`: floor, then up when the rounded quotient is over half past.
            let rest = seconds % 60.0;
            let quotient = (seconds - rest) / 60.0;
            let mut minutes = quotient.floor();
            if quotient - minutes > 0.5 {
                minutes += 1.0;
            }
            let separator = if frame == 0 { "" } else { " " };
            let label = format!("{separator}{minutes:02.0}:{:02.0} ", rest.trunc());
            let mut literal = text.encode(&label)?;
            literal.push(self.spec.boi_token_id);
            parts.push(ExpansionPart::Literal(literal));
            parts.push(ExpansionPart::Feature {
                id: video.video_token_id,
                n: n as usize,
            });
            parts.push(ExpansionPart::Literal(vec![self.spec.eoi_token_id]));
        }
        Ok(parts)
    }

    /// vLLM 7d68d76fe0's video preprocessing check, before any frame is
    /// patched: twice the padded patch bytes of the videos stay within
    /// [`Gemma4VideoSpec::max_preprocessing_bytes`].
    fn check_video_bytes(&self, media: &[DecodedMedia]) -> Result<()> {
        let Some(video) = &self.spec.video else {
            return Ok(());
        };
        let Some(limit) = video.max_preprocessing_bytes else {
            return Ok(());
        };
        let frames: usize = (media.iter())
            .map(|item| match item {
                DecodedMedia::Video { frame_indices, .. } => frame_indices.len(),
                _ => 0,
            })
            .sum();
        // An f32 for each of the 3 values of each pixel of each window.
        let frame_bytes = video.max_soft_tokens as usize * self.window.pow(2) * 3 * 4;
        if frames
            .checked_mul(2 * frame_bytes)
            .is_none_or(|bytes| bytes > limit)
        {
            return Err(MmError::limit_exceeded(format!(
                "gemma4: {frames} video frames exceed the {limit} byte preprocessing limit"
            )));
        }
        Ok(())
    }

    /// `frames` frames of `h x w`, each resized to fit `windows` pooling
    /// windows: the `[frames, rows, values]` patches, the `[frames, rows, 2]`
    /// positions, and the feature tokens of one frame.
    fn patches(
        &self,
        rgb: &[u8],
        (frames, h, w): (usize, usize, usize),
        windows: usize,
        (resample, lut): (Resample, &[f32; 256]),
    ) -> Result<(Tensor, Tensor, usize)> {
        let frame_len = h.checked_mul(w).and_then(|n| n.checked_mul(3));
        if frame_len.and_then(|n| n.checked_mul(frames)) != Some(rgb.len()) {
            return Err(MmError::invalid_input(
                "gemma4: rgb length does not match frames * height * width * 3",
            ));
        }
        let (th, tw) = self.target(h, w, windows)?;
        // `patches_merge` packs each window's patches in pixel order, which is
        // the window patchified whole.
        let patch = if self.spec.merge_patches {
            self.window
        } else {
            self.spec.patch_size as usize
        };
        let rows = windows * (self.window / patch).pow(2);
        let line = patch * 3;
        // Before the resize: a spec, not an image, sets these sizes.
        let failed = "gemma4: feature allocation failed";
        let all_rows = rows.checked_mul(frames);
        let mut values = all_rows
            .and_then(|n| n.checked_mul(patch * line))
            .and_then(|len| buffers::try_dirty(len).ok())
            .ok_or_else(|| MmError::allocation_failed(failed))?;
        let mut positions = try_filled(all_rows.and_then(|n| n.checked_mul(2)), -1i64, failed)?;
        let (grid_h, grid_w) = (th / patch, tw / patch);
        for ((frame, values), positions) in (rgb.chunks_exact(h * w * 3))
            .zip(values.chunks_exact_mut(rows * patch * line))
            .zip(positions.chunks_exact_mut(rows * 2))
        {
            let resized = if (th, tw) == (h, w) {
                Cow::Borrowed(frame)
            } else {
                Cow::Owned(try_resize_rgb(frame, h, w, th, tw, resample)?)
            };
            values[grid_h * grid_w * patch * line..].fill(0.0);
            for (row, (out, xy)) in (values.chunks_exact_mut(patch * line))
                .zip(positions.chunks_exact_mut(2))
                .take(grid_h * grid_w)
                .enumerate()
            {
                let (y, x) = (row / grid_w, row % grid_w);
                for (dy, out) in out.chunks_exact_mut(line).enumerate() {
                    let start = ((y * patch + dy) * tw + x * patch) * 3;
                    for (value, byte) in out.iter_mut().zip(&resized[start..start + line]) {
                        *value = lut[*byte as usize];
                    }
                }
                xy.copy_from_slice(&[x as i64, y as i64]);
            }
            if let Cow::Owned(resized) = resized {
                buffers::give_back(resized);
            }
        }
        let feature = Tensor {
            shape: try_vec([frames, rows, patch * line])?,
            data: TensorData::F32(values),
        };
        let positions = Tensor {
            shape: try_vec([frames, rows, 2])?,
            data: TensorData::I64(positions),
        };
        Ok((feature, positions, th / self.window * (tw / self.window)))
    }
}

impl MmFamilyProcessor for Gemma4Processor {
    fn capabilities(&self) -> Capabilities {
        Capabilities::new(true, self.spec.video.is_some(), false)
    }

    fn engine_fields(&self, mut item: ProcessedItem) -> Result<Vec<EngineField>> {
        use crate::engine_fields::{batched, flat, ints, scalar, take_aux, unbatch};
        if let Some(Geometry::FrameGroups { tokens, timestamps }) = item.geometry.take() {
            let positions = take_aux(&mut item, "video_position_ids")?;
            let seconds = Tensor {
                shape: vec![timestamps.len()],
                data: TensorData::F32(timestamps.iter().map(|&t| t as f32).collect()),
            };
            return Ok(vec![
                flat("pixel_position_ids_videos", false, positions),
                flat("pixel_values_videos", false, item.feature),
                batched("video_frame_counts", true, scalar(tokens.len())),
                batched(
                    "video_num_soft_tokens",
                    true,
                    ints(tokens.iter().map(|&n| n.into()).collect()),
                ),
                batched("video_timestamps", true, seconds),
            ]);
        }
        let positions = unbatch(take_aux(&mut item, "image_position_ids")?);
        Ok(vec![
            batched("pixel_position_ids", false, positions),
            batched("pixel_values", false, unbatch(item.feature)),
        ])
    }

    /// `transformers.image_utils.load_image`: the EXIF orientation applied,
    /// then `convert("RGB")`.
    fn decode_image(&self, data: &[u8], limits: &DecodeLimits) -> Result<DecodedMedia> {
        let (rgb, height, width) = decode_rgb_exif_transposed(data, limits)?;
        Ok(DecodedMedia::Image { rgb, height, width })
    }

    /// The prompt span: `<|image>`, the feature tokens and `<image|>`.
    fn num_media_tokens(&self, media: &MediaMetadata) -> Result<usize> {
        Ok(self.soft_tokens(media)? + 2)
    }

    /// Images only: a `<|video|>` in the prompt is `Unsupported`.
    fn layout_from_metadata(
        &self,
        input_ids: &[i32],
        media: &[MediaMetadata],
    ) -> Result<TokenLayout> {
        let spec = &self.spec;
        let video_id = spec.video.as_ref().map(|video| video.video_token_id);
        if media
            .iter()
            .any(|item| !matches!(item, MediaMetadata::Image { .. }))
            || video_id.is_some_and(|id| input_ids.contains(&id))
        {
            return Err(MmError::unsupported(
                "gemma4 lays out video only from decoded frames",
            ));
        }
        layout_by_placeholder_with(input_ids, spec.image_token_id, media.len(), |item| {
            Ok(self.image_expansion(self.soft_tokens(&media[item])?))
        })
    }

    /// A video's frames go through the processor that
    /// [`Gemma4VideoSpec::frame_pixels`] names, and `video_position_ids` holds
    /// each frame's positions.
    fn process_item(&self, media: &DecodedMedia) -> Result<ProcessedItem> {
        let (feature, (name, positions), windows, geometry) = match media {
            DecodedMedia::Image { rgb, height, width } => {
                let windows = self.spec.max_soft_tokens as usize;
                let pixels = (self.spec.resample.into(), &self.lut);
                let (feature, positions, tokens) =
                    self.patches(rgb, (1, *height, *width), windows, pixels)?;
                (feature, ("image_position_ids", positions), tokens, None)
            }
            DecodedMedia::Video {
                rgb,
                height,
                width,
                frame_indices,
                fps,
            } => {
                let video = (self.spec.video.as_ref())
                    .ok_or_else(|| MmError::unsupported("gemma4: the spec takes no video"))?;
                self.check_video_bytes(std::slice::from_ref(media))?;
                if frame_indices.is_empty()
                    || !(fps.is_finite() && *fps > 0.0)
                    || (frame_indices.iter()).any(|&i| !(i as f64 / fps).is_finite())
                {
                    return Err(MmError::invalid_input(
                        "gemma4: a video needs a frame, a positive fps and finite frame times",
                    ));
                }
                let divided: [f32; 256] = core::array::from_fn(|v| v as f32 / 255.0);
                let pixels = match video.frame_pixels {
                    Gemma4FramePixels::VideoProcessor => (Resample::AtenU8, &divided),
                    Gemma4FramePixels::ImageProcessor => (self.spec.resample.into(), &self.lut),
                };
                let frames = frame_indices.len();
                let (feature, positions, tokens) = self.patches(
                    rgb,
                    (frames, *height, *width),
                    video.max_soft_tokens as usize,
                    pixels,
                )?;
                let geometry = Geometry::FrameGroups {
                    tokens: try_vec(std::iter::repeat_n(tokens as u32, frames))?,
                    timestamps: try_vec(frame_indices.iter().map(|&i| i as f64 / fps))?,
                };
                let windows = tokens * frames;
                (
                    feature,
                    ("video_position_ids", positions),
                    windows,
                    Some(geometry),
                )
            }
            DecodedMedia::ImageRgba { .. } | DecodedMedia::Audio { .. } => {
                return Err(MmError::unsupported(
                    "gemma4: expects an RGB image or video",
                ));
            }
        };
        Ok(ProcessedItem {
            modality: media.modality(),
            feature_token_count: windows,
            feature,
            aux: try_vec([(try_name(name)?, positions)])?,
            geometry,
        })
    }

    /// The videos pass the preprocessing check together before any is patched.
    fn process_items(
        &self,
        _input_ids: &[i32],
        media: &[DecodedMedia],
    ) -> Result<Vec<ProcessedItem>> {
        self.check_video_bytes(media)?;
        try_collect(media.iter().map(|item| self.process_item(item)))
    }

    fn layout(&self, input_ids: &[i32], items: &[ProcessedItem]) -> Result<TokenLayout> {
        self.layout_items(input_ids, items, None)
    }

    fn placeholder_modalities(&self, input_ids: &[i32]) -> Result<Vec<Modality>> {
        Ok((input_ids.iter())
            .filter_map(|&id| self.placeholder_modality(id))
            .collect())
    }

    fn layout_with_text(
        &self,
        input_ids: &[i32],
        items: &[ProcessedItem],
        text: &dyn TextEncoder,
    ) -> Result<TokenLayout> {
        self.layout_items(input_ids, items, Some(text))
    }
}

/// `n / d` as Python divides two ints: the exact quotient, rounded once.
fn int_quotient(n: u64, d: u64) -> f64 {
    if n.max(d) < 1 << f64::MANTISSA_DIGITS {
        return n as f64 / d as f64;
    }
    let bits = |x: u128| (128 - x.leading_zeros()) as i32;
    let (n, d) = (u128::from(n), u128::from(d));
    // 55 or 56 quotient bits: the 53 of the result, then the bits that round it.
    let shift = 55 + bits(d) - bits(n);
    let (n, d) = if shift < 0 {
        (n, d << -shift)
    } else {
        (n << shift, d)
    };
    let (quotient, rest) = (n / d, n % d);
    let extra = bits(quotient) - 53;
    let (mut mantissa, dropped) = (quotient >> extra, quotient & ((1 << extra) - 1));
    let half = 1 << (extra - 1);
    if dropped > half || dropped == half && (rest != 0 || mantissa & 1 == 1) {
        mantissa += 1;
    }
    mantissa as f64 * 2f64.powi(extra - shift)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// google/gemma-4-31B-it.
    fn spec(max_soft_tokens: u32) -> Gemma4Spec {
        Gemma4Spec {
            image_token_id: 258880,
            boi_token_id: 255999,
            eoi_token_id: 258882,
            patch_size: 16,
            pooling_kernel_size: 3,
            max_soft_tokens,
            merge_patches: false,
            resample: Resampler::AtenU8,
            video: None,
        }
    }

    #[test]
    fn metadata_counts_match_hf() {
        // HF `Gemma4Processor._get_num_multimodal_tokens` at each budget.
        for (budget, width, height, tokens) in [
            (280, 16384, 16384, 256),
            (70, 480, 336, 70),
            (140, 1073799580, 69029973, 138),
            (280, 100_000, 100_000, 256),
            (280, 1, 268_435_456, 280),
        ] {
            let processor = Gemma4Processor::new(spec(budget)).unwrap();
            let media = MediaMetadata::Image { width, height };
            assert_eq!(
                processor.soft_tokens(&media).unwrap(),
                tokens,
                "{width}x{height} at {budget}"
            );
        }
    }

    #[test]
    fn the_layout_counts_the_placeholders_before_it_sizes_an_image() {
        let processor = Gemma4Processor::new(spec(280)).unwrap();
        let unsized_image = [MediaMetadata::Image {
            width: 0,
            height: 0,
        }];
        let Err(error) = processor.layout_from_metadata(&[1, 2], &unsized_image) else {
            panic!("a prompt without a placeholder has no layout");
        };
        assert_eq!(
            error.to_string(),
            "prompt has 0 media placeholder(s) but 1 media item(s)"
        );
    }

    #[test]
    fn an_image_on_the_budget_keeps_its_pixels() {
        // 480x336 is 10 x 7 windows, the whole budget of 70: HF skips the resize.
        let processor = Gemma4Processor::new(spec(70)).unwrap();
        let (h, w) = (336, 480);
        let rgb: Vec<u8> = (0..h * w * 3).map(|i| (i * 7 % 251) as u8).collect();
        let item = processor
            .process_item(&DecodedMedia::Image {
                rgb: rgb.clone(),
                height: h,
                width: w,
            })
            .unwrap();
        assert_eq!(item.feature_token_count, 70);
        assert_eq!(item.feature.shape, [1, 630, 768]);
        assert_eq!(item.aux[0].1.shape, [1, 630, 2]);
        let TensorData::F32(values) = &item.feature.data else {
            unreachable!()
        };
        let (x, y, dy, dx, c) = (1, 2, 3, 4, 2);
        let byte = rgb[((y * 16 + dy) * w + x * 16 + dx) * 3 + c];
        assert_eq!(
            values[(y * 30 + x) * 768 + (dy * 16 + dx) * 3 + c],
            byte as f32 / 255.0
        );
    }

    #[test]
    fn spec_refuses_what_hf_refuses() {
        for spec in [
            Gemma4Spec {
                patch_size: 0,
                ..spec(280)
            },
            Gemma4Spec {
                pooling_kernel_size: 0,
                ..spec(280)
            },
            Gemma4Spec {
                merge_patches: true,
                resample: Resampler::Pil,
                ..spec(280)
            },
        ] {
            assert!(Gemma4Processor::new(spec.clone()).is_err(), "{spec:?}");
        }
    }

    #[test]
    fn video_needs_decoded_frames_and_its_own_id() {
        let video = Gemma4VideoSpec {
            video_token_id: 258884,
            max_soft_tokens: 70,
            num_frames: 32,
            frame_pick: Gemma4FramePick::Stride,
            frame_pixels: Gemma4FramePixels::VideoProcessor,
            max_preprocessing_bytes: None,
        };
        let shared = Gemma4VideoSpec {
            video_token_id: 258880,
            ..video.clone()
        };
        let with = |video| Gemma4Spec {
            video: Some(video),
            ..spec(280)
        };
        assert!(Gemma4Processor::new(with(shared)).is_err());
        let processor = Gemma4Processor::new(with(video)).unwrap();
        let Err(error) = processor.layout_from_metadata(&[258884], &[]) else {
            panic!("a video placeholder has no metadata layout");
        };
        assert!(matches!(error, MmError::Unsupported { .. }), "{error}");
    }

    #[test]
    fn timestamps_print_as_python_does() {
        struct Labels(std::cell::RefCell<Vec<String>>);
        impl TextEncoder for Labels {
            fn encode(&self, text: &str) -> Result<Vec<i32>> {
                self.0.borrow_mut().push(text.to_owned());
                Ok(Vec::new())
            }
        }
        let processor = Gemma4Processor::new(Gemma4Spec {
            video: Some(Gemma4VideoSpec {
                video_token_id: 258884,
                max_soft_tokens: 70,
                num_frames: 32,
                frame_pick: Gemma4FramePick::Stride,
                frame_pixels: Gemma4FramePixels::VideoProcessor,
                max_preprocessing_bytes: None,
            }),
            ..spec(280)
        })
        .unwrap();
        let labels = Labels(Default::default());
        // f"{int(s // 60):02d}:{int(s % 60):02d}" for 61.5 and 44 / 3e-16.
        (processor.video_expansion(&[1, 1, 1], &[0.0, 61.5, 44.0 / 3e-16], Some(&labels))).unwrap();
        assert_eq!(
            labels.0.into_inner(),
            ["00:00 ", " 01:01 ", " 2444444444444443:16 "]
        );
    }

    #[test]
    fn videos_over_vllms_preprocessing_limit_fail_before_patching() {
        let processor = Gemma4Processor::new(Gemma4Spec {
            video: Some(Gemma4VideoSpec {
                video_token_id: 258884,
                max_soft_tokens: 70,
                num_frames: 32,
                frame_pick: Gemma4FramePick::Linspace,
                frame_pixels: Gemma4FramePixels::ImageProcessor,
                max_preprocessing_bytes: Some(715_827_880),
            }),
            ..spec(280)
        })
        .unwrap();
        let video = |frames: u64| DecodedMedia::Video {
            rgb: vec![0; frames as usize * 3],
            height: 1,
            width: 1,
            frame_indices: (0..frames).collect(),
            fps: 1.0,
        };
        // Twice 70 windows of 48 x 48 pixels, 3 f32 values each: 3870720 bytes
        // a frame, so 184 frames fit in 715827880 bytes and 185 do not.
        for (clips, fits) in [
            (&[184][..], true),
            (&[185], false),
            (&[92, 92], true),
            (&[92, 93], false),
        ] {
            let media: Vec<_> = clips.iter().map(|&frames| video(frames)).collect();
            assert_eq!(
                processor.check_video_bytes(&media).is_ok(),
                fits,
                "{clips:?}"
            );
        }
        for result in [
            processor.process_items(&[], &[video(92), video(93)]),
            processor.process_item(&video(185)).map(|item| vec![item]),
        ] {
            assert!(matches!(result, Err(MmError::LimitExceeded { .. })));
        }
        // transformers sets no limit.
        let mut hf = processor.spec.clone();
        hf.video.as_mut().unwrap().max_preprocessing_bytes = None;
        let hf = Gemma4Processor::new(hf).unwrap();
        assert!(hf.check_video_bytes(&[video(185)]).is_ok());
    }
}
