// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Adapted from sgl-project/sglang PR #46563 (Apache-2.0), by Kan Wu and Zhihan Guo.

//! GLM-5.3-Flash images: the edge-contrast alpha decode (`decode_rgb_smart`),
//! resize to the content size, zero-pad to Dynamo's planned canvas, then
//! Qwen-VL's normalize and patch order. Parity reference: SGLang a2ffd21469,
//! `Glm4vImageProcessor` over transformers' `Glm5NextImageProcessor`.

use crate::MmError;
use crate::buffers;
use crate::engine_fields::EngineField;
use crate::image::decode::{DecodeLimits, decode_rgb_smart};
use crate::image::resize::{Resample, try_resize_rgb};
use crate::models::glm5_next::video::{self, VideoStage};
use crate::models::glm5_next::{
    Glm5NextProcessor, Glm5NextSpec, Glm5NextVideoBudget, Glm5NextVideoPrompt,
};
use crate::models::qwen_vl::{MropeItem, Normalize, Resampler, mrope_image_only};
use crate::processor::{
    Capabilities, DecodedMedia, ExpansionPart, Geometry, MediaMetadata, MmFamilyProcessor,
    Modality, PositionOutput, ProcessedItem, Segment, Tensor, TensorData, TextEncoder, TokenLayout,
    grid_tensor, try_collect, try_vec,
};

/// Full image pipeline parameters, including the shared metadata planner.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct Glm5NextImageSpec {
    #[serde(flatten)]
    pub planner: Glm5NextSpec,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    /// PIL preprocessing requires the planner's `patch_expand_factor` to be 1.
    #[serde(default)]
    pub resample: Resampler,
}

pub struct Glm5NextImageProcessor {
    planner: Glm5NextProcessor,
    spec: Glm5NextImageSpec,
    /// Per-channel u8 to normalized f32, as Dynamo's Qwen-VL `normalize_lut`.
    lut: [[f32; 256]; 3],
    /// The video processor's lookup; HF's video processor is torchvision-backed.
    video_lut: Option<Normalize>,
}

fn check_mean_std(mean: &[f32; 3], std: &[f32; 3]) -> Result<(), MmError> {
    if std.iter().any(|std| !std.is_finite() || *std <= 0.0) {
        return Err(MmError::invalid_input(
            "glm5_next: image_std must be positive",
        ));
    }
    if mean.iter().any(|mean| !mean.is_finite()) {
        return Err(MmError::invalid_input(
            "glm5_next: image_mean must be finite",
        ));
    }
    Ok(())
}

impl Glm5NextImageProcessor {
    pub fn new(spec: Glm5NextImageSpec) -> Result<Self, MmError> {
        let planner = Glm5NextProcessor::new(spec.planner.clone())?;
        // The pinned HF PIL `_preprocess` ignores `patch_expand_factor` when
        // calling resize. Refuse specs that would disagree with the shared
        // metadata planner's canvas and token count.
        if spec.resample == Resampler::Pil && spec.planner.geometry.patch_expand_factor != 1 {
            return Err(MmError::unsupported(
                "glm5_next: PIL preprocessing requires patch_expand_factor = 1 to match the shared planner",
            ));
        }
        check_mean_std(&spec.image_mean, &spec.image_std)?;
        let video_lut = match &spec.planner.video {
            Some(video) => {
                check_mean_std(&video.image_mean, &video.image_std)?;
                Some(Normalize::new(
                    Resampler::AtenU8,
                    &video.image_mean,
                    &video.image_std,
                ))
            }
            None => None,
        };
        let lut = core::array::from_fn(|c| {
            let (mean, std) = (spec.image_mean[c], spec.image_std[c]);
            match spec.resample {
                Resampler::Pil => core::array::from_fn(|v| (v as f32 / 255.0 - mean) / std),
                // torchvision folds the rescale into mean and std first.
                Resampler::AtenU8 => {
                    core::array::from_fn(|v| (v as f32 - mean * 255.0) / (std * 255.0))
                }
            }
        });
        Ok(Self {
            planner,
            spec,
            lut,
            video_lut,
        })
    }

    /// `[grid_h * grid_w, 3 * tps * ps * ps]` in merged-block order, each still
    /// repeated over the temporal patch.
    fn patchify(&self, rgb: &[u8], h: usize, w: usize) -> Result<Vec<f32>, MmError> {
        let geometry = &self.spec.planner.geometry;
        let (ps, m, tps) = (
            geometry.patch_size as usize,
            geometry.merge_size as usize,
            geometry.temporal_patch_size as usize,
        );
        let (gh, gw) = (h / ps, w / ps);
        let overflow = || MmError::limit_exceeded("glm5_next: feature size overflows usize");
        let patch = (ps.checked_mul(ps))
            .and_then(|n| n.checked_mul(tps))
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(overflow)?;
        let block_row = ((gw / m).checked_mul(m))
            .and_then(|n| n.checked_mul(m))
            .and_then(|n| n.checked_mul(patch))
            .ok_or_else(overflow)?;
        let len = (gh / m).checked_mul(block_row).ok_or_else(overflow)?;
        let mut out = buffers::try_dirty(len)
            .map_err(|_| MmError::allocation_failed("glm5_next: feature allocation failed"))?;
        if len == 0 {
            return Ok(out);
        }
        for (bh, part) in out.chunks_exact_mut(block_row).enumerate() {
            for (i, patch) in part.chunks_exact_mut(patch).enumerate() {
                let (bw, mh, mw) = (i / (m * m), i / m % m, i % m);
                let (y0, x0) = ((bh * m + mh) * ps, (bw * m + mw) * ps);
                let channels = patch.chunks_exact_mut(tps * ps * ps);
                for (c, (lut, plane)) in self.lut.iter().zip(channels).enumerate() {
                    let (first, copies) = plane.split_at_mut(ps * ps);
                    for (y, line) in (y0..).zip(first.chunks_exact_mut(ps)) {
                        let row = &rgb[(y * w + x0) * 3..][..ps * 3];
                        for (v, pixel) in line.iter_mut().zip(row.chunks_exact(3)) {
                            *v = lut[usize::from(pixel[c])];
                        }
                    }
                    for copy in copies.chunks_exact_mut(ps * ps) {
                        copy.copy_from_slice(first);
                    }
                }
            }
        }
        Ok(out)
    }
}

impl MmFamilyProcessor for Glm5NextImageProcessor {
    fn engine_fields(&self, item: ProcessedItem) -> crate::Result<Vec<EngineField>> {
        crate::engine_fields::grid_patches(item)
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities::new(true, self.spec.planner.video.is_some(), false)
    }

    fn decode_image(&self, data: &[u8], limits: &DecodeLimits) -> crate::Result<DecodedMedia> {
        let (rgb, height, width) = decode_rgb_smart(data, limits)?;
        Ok(DecodedMedia::Image { rgb, height, width })
    }

    fn num_media_tokens(&self, media: &MediaMetadata) -> Result<usize, MmError> {
        self.planner.num_media_tokens(media)
    }

    fn layout_from_metadata(
        &self,
        input_ids: &[i32],
        media: &[MediaMetadata],
    ) -> Result<TokenLayout, MmError> {
        self.planner.layout_from_metadata(input_ids, media)
    }

    fn process_items(
        &self,
        _input_ids: &[i32],
        media: &[DecodedMedia],
    ) -> Result<Vec<ProcessedItem>, MmError> {
        let videos = media
            .iter()
            .filter(|item| item.modality() == Modality::Video)
            .count();
        try_collect(media.iter().map(|item| self.process_media(item, videos)))
    }

    fn process_item(&self, media: &DecodedMedia) -> Result<ProcessedItem, MmError> {
        let split = (self.spec.planner.video.as_ref())
            .is_some_and(|video| video.budget == Glm5NextVideoBudget::Split);
        if media.modality() == Modality::Video && split {
            return Err(MmError::unsupported(
                "glm5_next splits the video budget across the request; call process_items",
            ));
        }
        self.process_media(media, 1)
    }

    fn layout(&self, input_ids: &[i32], items: &[ProcessedItem]) -> Result<TokenLayout, MmError> {
        self.layout_with_text(input_ids, items, &NoTextEncoder)
    }

    fn placeholder_modalities(&self, input_ids: &[i32]) -> Result<Vec<Modality>, MmError> {
        Ok(input_ids
            .iter()
            .filter_map(|&id| self.placeholder_modality(id))
            .collect())
    }

    fn layout_with_text(
        &self,
        input_ids: &[i32],
        items: &[ProcessedItem],
        text: &dyn TextEncoder,
    ) -> Result<TokenLayout, MmError> {
        let planner = &self.spec.planner;
        if planner.video.is_none()
            && planner
                .video_token_id
                .is_some_and(|id| input_ids.contains(&id))
        {
            return Err(MmError::unsupported("glm5_next supports only images"));
        }
        let found = input_ids
            .iter()
            .filter(|&&id| self.placeholder_modality(id).is_some())
            .count();
        if found != items.len() {
            return Err(MmError::invalid_input(format!(
                "glm5_next: prompt has {found} media placeholder(s) but {} media item(s)",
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
            if item.modality != modality {
                return Err(MmError::invalid_input(format!(
                    "glm5_next: media placeholder {next} is {modality:?} but its item is {:?}",
                    item.modality
                )));
            }
            if text_start < pos {
                segments.push(Segment::Text(text_start..pos));
            }
            let expansion = match &item.geometry {
                Some(Geometry::TimedGrid { grid, timestamps }) => {
                    let stage = self.video_stage().ok_or_else(|| {
                        MmError::invalid_input("glm5_next: video item for a spec without video")
                    })?;
                    video::expansion(&stage, (input_ids, pos), grid, timestamps, text)?
                }
                _ => vec![ExpansionPart::Feature {
                    id,
                    n: item.feature_token_count,
                }],
            };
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
        let retokenizes = (planner.video.as_ref())
            .is_some_and(|video| video.prompt == Glm5NextVideoPrompt::Retokenize);
        if retokenizes
            && items.iter().any(|item| item.modality == Modality::Video)
            && text.encode(&text.decode(input_ids)?)? != input_ids
        {
            return Err(MmError::unsupported(
                "glm5_next: the tokenizer does not give the decoded prompt of a video the same ids",
            ));
        }
        Ok(TokenLayout { segments })
    }

    /// `get_rope_index_glm4v`: an image is one grid, and each temporal group
    /// of a video is a `t = 1` grid with its timestamp text between groups.
    fn positions_with_features(
        &self,
        input_len: usize,
        _offsets: &[(u32, u32)],
        feature_ranges: &[Vec<std::ops::Range<u32>>],
        items: &[ProcessedItem],
    ) -> Result<PositionOutput, MmError> {
        if feature_ranges.len() != items.len() {
            return Err(MmError::invalid_input(
                "glm5_next: feature range and item counts differ",
            ));
        }
        let mut mrope_items = Vec::new();
        for (ranges, item) in feature_ranges.iter().zip(items) {
            let (grid, runs) = match &item.geometry {
                Some(Geometry::Grid(grid)) => (*grid, 1),
                Some(Geometry::TimedGrid { grid, .. }) => ([1, grid[1], grid[2]], grid[0] as usize),
                _ => return Err(MmError::invalid_input("glm5_next: item without its grid")),
            };
            if ranges.len() != runs || ranges.iter().any(|range| range.is_empty()) {
                return Err(MmError::invalid_input(format!(
                    "glm5_next: an item needs {runs} nonempty feature range(s), got {ranges:?}"
                )));
            }
            mrope_items.extend(ranges.iter().map(|range| MropeItem {
                start: range.start,
                end: range.end - 1,
                grid,
            }));
        }
        let merge_size = self.spec.planner.geometry.merge_size as usize;
        let (positions, delta) = mrope_image_only(input_len, &mrope_items, merge_size)?;
        Ok(PositionOutput::MRope { positions, delta })
    }

    fn positions(
        &self,
        input_len: usize,
        offsets: &[(u32, u32)],
        items: &[ProcessedItem],
    ) -> Result<PositionOutput, MmError> {
        if offsets.len() != items.len() {
            return Err(MmError::invalid_input(
                "glm5_next: offsets and items differ in length",
            ));
        }
        let ranges: Vec<_> = offsets
            .iter()
            .map(|&(start, end)| std::iter::once(start..end.saturating_add(1)).collect())
            .collect();
        self.positions_with_features(input_len, offsets, &ranges, items)
    }
}

impl Glm5NextImageProcessor {
    /// The video path's inputs; `None` for a spec without a video processor.
    fn video_stage(&self) -> Option<VideoStage<'_>> {
        Some(VideoStage {
            video: self.spec.planner.video.as_ref()?,
            lut: self.video_lut.as_ref()?,
            image_token_id: self.spec.planner.image_token_id,
        })
    }

    fn placeholder_modality(&self, id: i32) -> Option<Modality> {
        let planner = &self.spec.planner;
        if id == planner.image_token_id {
            Some(Modality::Image)
        } else if planner.video_token_id == Some(id) {
            Some(Modality::Video)
        } else {
            None
        }
    }

    /// `videos` counts the request's videos, which split the video budget.
    fn process_media(&self, media: &DecodedMedia, videos: usize) -> Result<ProcessedItem, MmError> {
        if let DecodedMedia::Video {
            rgb,
            height,
            width,
            frame_indices,
            fps,
        } = media
        {
            let stage = self.video_stage().ok_or_else(|| {
                MmError::unsupported("glm5_next: this spec has no video processor")
            })?;
            return video::process(&stage, rgb, (*height, *width), frame_indices, *fps, videos);
        }
        let DecodedMedia::Image { rgb, height, width } = media else {
            return Err(MmError::unsupported(
                "glm5_next: expects an RGB image or video",
            ));
        };
        let (h, w) = (*height, *width);
        let geometry = &self.spec.planner.geometry;
        let pixels = h.checked_mul(w).and_then(|n| n.checked_mul(3));
        if h == 0 || w == 0 || pixels != Some(rgb.len()) {
            return Err(MmError::invalid_input(
                "glm5_next: invalid RGB dimensions or buffer length",
            ));
        }
        let width = u32::try_from(w)
            .map_err(|_| MmError::limit_exceeded("glm5_next: width exceeds u32"))?;
        let height = u32::try_from(h)
            .map_err(|_| MmError::limit_exceeded("glm5_next: height exceeds u32"))?;
        let plan = self.planner.plan_image(width, height)?;
        let (canvas_h, canvas_w) = (plan.resized_height as usize, plan.resized_width as usize);

        // `Glm5NextImageProcessor.resize`: images above the token minimum are never upscaled.
        let factor =
            (geometry.patch_size * geometry.merge_size * geometry.patch_expand_factor) as u64;
        let never_upscale = (h as u128 * w as u128)
            >= u128::from(factor) * u128::from(factor) * u128::from(geometry.min_image_tokens);
        let canvas = pad_to_canvas(
            rgb,
            (h, w),
            (canvas_h, canvas_w),
            never_upscale,
            self.spec.resample.into(),
        )?;

        let features = self.patchify(&canvas, canvas_h, canvas_w)?;
        buffers::give_back(canvas);
        let grid = [1, plan.grid_h, plan.grid_w];
        let patch_dim = (geometry.patch_size as usize)
            .checked_mul(geometry.patch_size as usize)
            .and_then(|n| n.checked_mul(geometry.temporal_patch_size as usize))
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| MmError::limit_exceeded("glm5_next: patch dimension overflows usize"))?;
        Ok(ProcessedItem {
            modality: Modality::Image,
            feature_token_count: plan.num_image_tokens as usize,
            feature: Tensor {
                shape: try_vec([plan.grid_h as usize * plan.grid_w as usize, patch_dim])?,
                data: TensorData::F32(features),
            },
            aux: try_vec([grid_tensor("image_grid_thw", grid)?])?,
            geometry: Some(Geometry::Grid(grid)),
        })
    }
}

/// The encoder behind [`Glm5NextImageProcessor`]'s `layout`: only a video's
/// expansion needs one.
struct NoTextEncoder;

impl TextEncoder for NoTextEncoder {
    fn encode(&self, _text: &str) -> crate::Result<Vec<i32>> {
        Err(MmError::invalid_input(
            "glm5_next: video layout needs a text encoder (layout_with_text)",
        ))
    }
}

/// Transformers' GLM resize into a zero-padded canvas.
pub(super) fn pad_to_canvas(
    rgb: &[u8],
    (h, w): (usize, usize),
    (canvas_h, canvas_w): (usize, usize),
    never_upscale: bool,
    resample: Resample,
) -> Result<Vec<u8>, MmError> {
    let mut scale = (canvas_h as f64 / h as f64).min(canvas_w as f64 / w as f64);
    if never_upscale {
        scale = scale.min(1.0);
    }
    let content =
        |side: usize, canvas: usize| ((side as f64 * scale).floor() as usize).clamp(1, canvas);
    let (content_h, content_w) = (content(h, canvas_h), content(w, canvas_w));
    let resized = ((content_h, content_w) != (h, w))
        .then(|| try_resize_rgb(rgb, h, w, content_h, content_w, resample))
        .transpose()?;
    let resized = match resized {
        Some(resized) if (content_h, content_w) == (canvas_h, canvas_w) => return Ok(resized),
        resized => resized,
    };
    let content_rgb = resized.as_deref().unwrap_or(rgb);
    let canvas_len = canvas_h
        .checked_mul(canvas_w)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| MmError::limit_exceeded("glm5_next: canvas size overflows usize"))?;
    let mut canvas = buffers::try_dirty(canvas_len)
        .map_err(|_| MmError::allocation_failed("glm5_next: canvas allocation failed"))?;
    let mut lines = canvas.chunks_exact_mut(canvas_w * 3);
    for (row, line) in content_rgb.chunks_exact(content_w * 3).zip(lines.by_ref()) {
        let (content, pad) = line.split_at_mut(content_w * 3);
        content.copy_from_slice(row);
        pad.fill(0);
    }
    lines.for_each(|line| line.fill(0));
    if let Some(resized) = resized {
        buffers::give_back(resized);
    }
    Ok(canvas)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::glm5_next::Glm5NextGeometrySpec;

    #[test]
    fn patchify_refuses_a_feature_size_that_overflows() {
        let processor = Glm5NextImageProcessor::new(Glm5NextImageSpec {
            planner: Glm5NextSpec {
                image_token_id: 154854,
                video_token_id: None,
                image_start_token_id: None,
                image_end_token_id: None,
                geometry: Glm5NextGeometrySpec {
                    patch_size: 1,
                    merge_size: 40089,
                    temporal_patch_size: 3826026921,
                    patch_expand_factor: 1,
                    min_image_tokens: 0,
                    max_image_tokens: 8000,
                },
                video: None,
            },
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
            resample: Default::default(),
        })
        .unwrap();
        assert!(matches!(
            processor.patchify(&[], 40089, 40089),
            Err(MmError::LimitExceeded { .. })
        ));
    }
}
