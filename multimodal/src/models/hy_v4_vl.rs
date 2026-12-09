// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Sizing, patch order, expansion and positions adapted from transformers'
// image_processing_hy_v4_vl.py, video_processing_hy_v4_vl.py, processing_hy_v4_vl.py
// and modeling_hy_v4_vl.py (Apache-2.0), v5.27.0.

//! HY4-VL images and videos (`hy_v4_vl`) as transformers' `HYV4VLProcessor`
//! runs them. `load_image` decodes an image with the EXIF orientation applied.
//! An image resizes to Qwen2-VL's `smart_resize` size with bicubic. A video
//! keeps its frames as the host sampled them; each frame takes the largest grid
//! of whole cells inside the clip and frame budgets, and resizes with the
//! video processor's kernel. The pixels normalize into `[N, 3 * ps * ps]`
//! patches in row order. Every merged row ends with a newline token, so an
//! image takes `rows * (cols + 1)` placeholders and a video that count per
//! frame. In M-RoPE, each frame takes a block of `max(rows, cols + 1)`
//! positions, newline column included.

use std::borrow::Cow;

use crate::image::decode::{DecodeLimits, decode_rgb_transparency_on_white};
use crate::image::resize::{Resample, try_resize_rgb};
use crate::models::qwen_vl::{
    MropeItem, Resampler, mrope_image_only, normalize_lut, patchify, smart_resize,
};
use crate::processor::{
    Capabilities, DecodedMedia, ExpansionPart, Geometry, MediaMetadata, MmFamilyProcessor,
    Modality, PositionOutput, ProcessedItem, Segment, Tensor, TensorData, TokenLayout,
};
use crate::{MmError, Result};

/// Resolved processor params: the ids from `config.json`, the knobs from the
/// image processor.
#[derive(Clone, Debug, PartialEq, serde::Deserialize)]
pub struct HyV4VlSpec {
    /// `<｜hy_image▁pad:opensource｜>`: the prompt's placeholder and every
    /// feature position, newline positions included.
    pub image_token_id: i32,
    /// The ids that the chat template puts around each image placeholder.
    #[serde(default)]
    pub image_start_token_id: Option<i32>,
    #[serde(default)]
    pub image_end_token_id: Option<i32>,
    pub patch_size: usize,
    pub merge_size: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    #[serde(default)]
    pub resample: Resampler,
    /// Video input; `None` serves images only.
    #[serde(default)]
    pub video: Option<HyV4VlVideoSpec>,
}

/// The settings of `HYV4VLVideoProcessor`. Its patch and merge sizes are the
/// image processor's.
#[derive(Clone, Debug, PartialEq, serde::Deserialize)]
pub struct HyV4VlVideoSpec {
    /// `<｜hy_video▁pad:opensource｜>`.
    pub video_token_id: i32,
    /// The clip budget in pixels, `size.longest_edge`.
    pub max_pixels: u64,
    /// The pixels of one frame at most, `max_image_size.longest_edge`.
    pub max_image_size: u64,
    pub resample: VideoResample,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
}

/// The video processor's kernel: torchvision on the uint8 frames, on the CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoResample {
    /// `resample=1`.
    Lanczos,
    /// `resample=2`.
    Bilinear,
    /// `resample=3`, the class default.
    Bicubic,
}

impl From<VideoResample> for Resample {
    fn from(resample: VideoResample) -> Self {
        match resample {
            VideoResample::Lanczos => Resample::AtenU8Lanczos,
            VideoResample::Bilinear => Resample::AtenU8Bilinear,
            VideoResample::Bicubic => Resample::AtenU8,
        }
    }
}

/// HY4-VL processor: HF `HYV4VLProcessor` pixels, prompt layout and M-RoPE.
///
/// ```
/// use dynamo_multimodal::processor::MediaMetadata;
/// use dynamo_multimodal::{Result, registry};
/// # fn main() -> Result<()> {
/// // tencent/Hy4: config.json and processor_config.json.
/// let family = registry::processor_from_spec(r#"{
///     "family": "hy_v4_vl", "image_token_id": 120120, "patch_size": 16,
///     "merge_size": 2, "min_pixels": 4096, "max_pixels": 4194304,
///     "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]
/// }"#)?;
/// // 300x200 resizes to 288x192: 6 rows of 9 cells, and a newline per row.
/// let image = MediaMetadata::Image { width: 300, height: 200 };
/// assert_eq!(family.num_media_tokens(&image)?, 6 * (9 + 1));
/// # Ok(())
/// # }
/// ```
pub struct HyV4VlProcessor {
    spec: HyV4VlSpec,
    lut: [[f32; 256]; 3],
    video_lut: Option<[[f32; 256]; 3]>,
}

fn check_mean_std(mean: &[f32; 3], std: &[f32; 3]) -> Result<()> {
    if mean.iter().any(|mean| !mean.is_finite())
        || std.iter().any(|std| !std.is_finite() || *std <= 0.0)
    {
        return Err(MmError::invalid_input(
            "hy_v4_vl spec: image_mean must be finite and image_std finite and positive",
        ));
    }
    Ok(())
}

impl HyV4VlProcessor {
    pub fn new(spec: HyV4VlSpec) -> Result<Self> {
        let cell = (spec.patch_size.checked_mul(spec.merge_size))
            .filter(|cell| *cell > 0 && cell.checked_mul(*cell).is_some());
        let patch_dim =
            (spec.patch_size.checked_mul(spec.patch_size)).and_then(|n| n.checked_mul(3));
        if cell.is_none() || patch_dim.is_none() {
            return Err(MmError::invalid_input(
                "hy_v4_vl spec: patch_size and merge_size must be positive and fit in usize",
            ));
        }
        if spec.min_pixels == 0 || spec.min_pixels > spec.max_pixels {
            return Err(MmError::invalid_input(
                "hy_v4_vl spec: min_pixels must be positive and no greater than max_pixels",
            ));
        }
        check_mean_std(&spec.image_mean, &spec.image_std)?;
        let lut = core::array::from_fn(|c| {
            normalize_lut(spec.resample, spec.image_mean[c], spec.image_std[c])
        });
        let video_lut = match &spec.video {
            Some(video) => {
                if video.max_pixels == 0 || video.max_image_size == 0 {
                    return Err(MmError::invalid_input(
                        "hy_v4_vl spec: video max_pixels and max_image_size must be positive",
                    ));
                }
                check_mean_std(&video.image_mean, &video.image_std)?;
                // The video processor is torchvision's: it folds the rescale into mean and std.
                Some(core::array::from_fn(|c| {
                    normalize_lut(Resampler::AtenU8, video.image_mean[c], video.image_std[c])
                }))
            }
            None => None,
        };
        Ok(Self {
            spec,
            lut,
            video_lut,
        })
    }

    fn cell(&self) -> usize {
        self.spec.patch_size * self.spec.merge_size
    }

    /// The `(height, width)` that `HYV4VLVideoProcessor.smart_resize` gives a
    /// clip of `frames` frames: the most rows, then the most columns, whose
    /// `frames * rows * (cols + 1)` tokens fit the clip budget and whose
    /// frame fits `max_image_size`, keeping the aspect ratio. A frame under
    /// one cell grows to one; else no frame grows.
    pub fn video_frame_size(
        &self,
        height: usize,
        width: usize,
        frames: usize,
    ) -> Result<(usize, usize)> {
        let video = self
            .spec
            .video
            .as_ref()
            .ok_or_else(|| MmError::unsupported("hy_v4_vl: the spec takes no video"))?;
        if height == 0 || width == 0 || frames == 0 {
            return Err(MmError::invalid_input(
                "hy_v4_vl: video frames and sides must be positive",
            ));
        }
        let ratio = height.max(width) as f64 / height.min(width) as f64;
        if ratio > 200.0 {
            return Err(MmError::invalid_input(format!(
                "absolute aspect ratio must be smaller than 200, got {ratio}"
            )));
        }
        let cell = self.cell() as u128;
        let (h, w, t) = (height as u128, width as u128, frames as u128);
        let budget = u128::from(video.max_pixels) / (cell * cell);
        let max_cols = (w / cell).max(1);
        // A row count above these bounds leaves no column: the clip budget
        // needs `budget >= 2 * t * rows` and the frame cap one cell per row.
        let first = (h / cell)
            .max(1)
            .min(budget / (2 * t))
            .min(u128::from(video.max_image_size) / (cell * cell));
        for rows in (1..=first).rev() {
            let low = if rows == 1 { 1 } else { (w * rows / h).max(1) };
            let high = max_cols.min((w * (rows + 1)).div_ceil(h).saturating_sub(1).max(1));
            let cols = high
                .min(budget / (t * rows) - 1)
                .min(u128::from(video.max_image_size) / (cell * cell * rows));
            if cols >= low {
                let side = |n: u128| {
                    usize::try_from(n * cell)
                        .map_err(|_| MmError::invalid_input("hy_v4_vl: video size exceeds usize"))
                };
                return Ok((side(rows)?, side(cols)?));
            }
        }
        Ok((self.cell(), self.cell()))
    }

    fn frame_tokens(&self, height: usize, width: usize) -> Result<usize> {
        let cell = self.cell();
        (height / cell)
            .checked_mul(width / cell + 1)
            .ok_or_else(|| MmError::limit_exceeded("hy_v4_vl: token count exceeds usize"))
    }

    fn image_size(&self, height: usize, width: usize) -> Result<(usize, usize)> {
        smart_resize(
            height,
            width,
            self.cell(),
            self.spec.min_pixels,
            self.spec.max_pixels,
        )
    }

    /// Resize each `h` x `w` frame to `th` x `tw` and patchify the frames
    /// in order: `[frames * (th / ps) * (tw / ps), 3 * ps * ps]`.
    fn item(
        &self,
        modality: Modality,
        rgb: &[u8],
        (h, w): (usize, usize),
        (th, tw): (usize, usize),
        resample: Resample,
        lut: &[[f32; 256]; 3],
    ) -> Result<ProcessedItem> {
        let frame = h * w * 3;
        let resized = if (th, tw) == (h, w) {
            Cow::Borrowed(rgb)
        } else {
            let mut out = Vec::new();
            for frame in rgb.chunks_exact(frame) {
                out.extend(try_resize_rgb(frame, h, w, th, tw, resample)?);
            }
            Cow::Owned(out)
        };
        let frames: Vec<&[u8]> = resized.chunks_exact(th * tw * 3).collect();
        let ps = self.spec.patch_size;
        let grid = [frames.len(), th / ps, tw / ps].map(|side| side as u32);
        let patches = frames.len() * (th / ps) * (tw / ps);
        let name = match modality {
            Modality::Video => "video_grid_thw",
            _ => "image_grid_thw",
        };
        Ok(ProcessedItem {
            modality,
            feature_token_count: frames.len() * self.frame_tokens(th, tw)?,
            feature: Tensor {
                shape: vec![patches, 3 * ps * ps],
                // One-pixel merge blocks give HF's row-major patch order.
                data: TensorData::F32(patchify(&frames, (th, tw), (ps, 1, 1), lut)),
            },
            aux: vec![(
                name.to_string(),
                Tensor {
                    shape: vec![3],
                    data: TensorData::I64(grid.map(i64::from).to_vec()),
                },
            )],
            geometry: Some(Geometry::Grid(grid)),
        })
    }

    fn placeholder_modality(&self, id: i32) -> Option<Modality> {
        if id == self.spec.image_token_id {
            Some(Modality::Image)
        } else if self.spec.video.as_ref().map(|video| video.video_token_id) == Some(id) {
            Some(Modality::Video)
        } else {
            None
        }
    }

    /// Each placeholder becomes `n` copies of itself, for the item of its
    /// modality in prompt order.
    fn expand(&self, input_ids: &[i32], items: &[(Modality, usize)]) -> Result<TokenLayout> {
        let placeholders: Vec<(usize, i32, Modality)> = (input_ids.iter().enumerate())
            .filter_map(|(pos, &id)| Some((pos, id, self.placeholder_modality(id)?)))
            .collect();
        if placeholders.len() != items.len() {
            return Err(MmError::invalid_input(format!(
                "prompt has {} media placeholder(s) but {} media item(s)",
                placeholders.len(),
                items.len()
            )));
        }
        let mut segments = Vec::new();
        let mut text_start = 0;
        for (item, (&(pos, id, modality), &(item_modality, n))) in
            placeholders.iter().zip(items).enumerate()
        {
            if modality != item_modality {
                return Err(MmError::invalid_input(format!(
                    "media placeholder {item} is {modality:?} but its item is {item_modality:?}"
                )));
            }
            // `get_rope_index` reads adjacent placeholders of one modality as one item.
            if item > 0 && placeholders[item - 1] == (pos - 1, id, modality) {
                return Err(MmError::invalid_input(format!(
                    "media placeholders {} and {item} are adjacent",
                    item - 1
                )));
            }
            if text_start < pos {
                segments.push(Segment::Text(text_start..pos));
            }
            segments.push(Segment::Media {
                item,
                src: pos..pos + 1,
                expansion: vec![ExpansionPart::Feature { id, n }],
            });
            text_start = pos + 1;
        }
        if text_start < input_ids.len() {
            segments.push(Segment::Text(text_start..input_ids.len()));
        }
        Ok(TokenLayout { segments })
    }
}

impl MmFamilyProcessor for HyV4VlProcessor {
    fn capabilities(&self) -> Capabilities {
        Capabilities::new(true, self.spec.video.is_some(), false)
    }

    /// `load_image`, then the image processor's `convert_to_rgb`.
    fn decode_image(&self, data: &[u8], limits: &DecodeLimits) -> Result<DecodedMedia> {
        let (rgb, height, width) = decode_rgb_transparency_on_white(data, limits)?;
        Ok(DecodedMedia::Image { rgb, height, width })
    }

    fn num_media_tokens(&self, media: &MediaMetadata) -> Result<usize> {
        match *media {
            MediaMetadata::Image { width, height } => {
                let (th, tw) = self.image_size(height as usize, width as usize)?;
                self.frame_tokens(th, tw)
            }
            MediaMetadata::Video {
                width,
                height,
                num_frames,
            } => {
                let frames = num_frames as usize;
                let (th, tw) = self.video_frame_size(height as usize, width as usize, frames)?;
                (self.frame_tokens(th, tw)?)
                    .checked_mul(frames)
                    .ok_or_else(|| MmError::limit_exceeded("hy_v4_vl: token count exceeds usize"))
            }
            _ => Err(MmError::unsupported("hy_v4_vl: takes images and videos")),
        }
    }

    fn layout_from_metadata(
        &self,
        input_ids: &[i32],
        media: &[MediaMetadata],
    ) -> Result<TokenLayout> {
        let items = (media.iter())
            .map(|item| {
                let modality = match item {
                    MediaMetadata::Video { .. } => Modality::Video,
                    _ => Modality::Image,
                };
                Ok((modality, self.num_media_tokens(item)?))
            })
            .collect::<Result<Vec<_>>>()?;
        self.expand(input_ids, &items)
    }

    fn process_item(&self, media: &DecodedMedia) -> Result<ProcessedItem> {
        match media {
            DecodedMedia::Image { rgb, height, width } => {
                let (h, w) = (*height, *width);
                if h.checked_mul(w).and_then(|n| n.checked_mul(3)) != Some(rgb.len()) {
                    return Err(MmError::invalid_input(
                        "hy_v4_vl: rgb length does not match height * width * 3",
                    ));
                }
                let size = self.image_size(h, w)?;
                let resample = self.spec.resample.into();
                self.item(Modality::Image, rgb, (h, w), size, resample, &self.lut)
            }
            DecodedMedia::Video {
                rgb, height, width, ..
            } => {
                let (Some(video), Some(lut)) = (&self.spec.video, &self.video_lut) else {
                    return Err(MmError::unsupported("hy_v4_vl: the spec takes no video"));
                };
                let (h, w) = (*height, *width);
                let frame = h.checked_mul(w).and_then(|n| n.checked_mul(3));
                let Some(frames) = frame
                    .filter(|frame| *frame > 0 && !rgb.is_empty() && rgb.len() % frame == 0)
                    .map(|frame| rgb.len() / frame)
                else {
                    return Err(MmError::invalid_input(
                        "hy_v4_vl: video rgb length is not a whole number of height * width * 3 frames",
                    ));
                };
                let size = self.video_frame_size(h, w, frames)?;
                self.item(
                    Modality::Video,
                    rgb,
                    (h, w),
                    size,
                    video.resample.into(),
                    lut,
                )
            }
            DecodedMedia::ImageRgba { .. } | DecodedMedia::Audio { .. } => Err(
                MmError::unsupported("hy_v4_vl: expects an RGB image or video"),
            ),
        }
    }

    fn layout(&self, input_ids: &[i32], items: &[ProcessedItem]) -> Result<TokenLayout> {
        let items: Vec<_> = (items.iter())
            .map(|item| (item.modality, item.feature_token_count))
            .collect();
        self.expand(input_ids, &items)
    }

    fn placeholder_modalities(&self, input_ids: &[i32]) -> Result<Vec<Modality>> {
        Ok(input_ids
            .iter()
            .filter_map(|&id| self.placeholder_modality(id))
            .collect())
    }

    /// `HYV4VLModel.get_rope_index`: each frame is an image of `rows` x
    /// `(cols + 1)` cells, newline column included.
    fn positions(
        &self,
        input_len: usize,
        offsets: &[(u32, u32)],
        items: &[ProcessedItem],
    ) -> Result<PositionOutput> {
        if offsets.len() != items.len() {
            return Err(MmError::invalid_input(
                "hy_v4_vl: offset and item counts differ",
            ));
        }
        let mut frames = Vec::new();
        for (&(start, end), item) in offsets.iter().zip(items) {
            let Some(Geometry::Grid([t, grid_h, grid_w])) = item.geometry else {
                return Err(MmError::invalid_input("hy_v4_vl: item is missing its grid"));
            };
            let tokens = || {
                let m = u32::try_from(self.spec.merge_size).ok()?;
                let cols = (grid_w / m).checked_add(1)?;
                let n = (grid_h / m).checked_mul(cols)?;
                let count = t.checked_mul(n).filter(|&count| count > 0)?;
                let fits = end.checked_sub(start) == Some(count - 1) && (end as usize) < input_len;
                fits.then_some((n, cols.checked_mul(m)?))
            };
            let Some((n, width)) = tokens() else {
                return Err(MmError::invalid_input(format!(
                    "hy_v4_vl: the span {start}..={end} of {input_len} tokens does not hold the {t}x{grid_h}x{grid_w} grid"
                )));
            };
            frames.extend((0..t).map(|f| MropeItem {
                start: start + f * n,
                end: start + f * n + (n - 1),
                grid: [1, grid_h, width],
            }));
        }
        let (positions, delta) = mrope_image_only(input_len, &frames, self.spec.merge_size)?;
        Ok(PositionOutput::MRope { positions, delta })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(max_pixels: u64, max_image_size: u64) -> HyV4VlSpec {
        HyV4VlSpec {
            image_token_id: 120120,
            image_start_token_id: Some(120118),
            image_end_token_id: Some(120119),
            patch_size: 16,
            merge_size: 2,
            min_pixels: 4096,
            max_pixels: 4_194_304,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
            resample: Resampler::AtenU8,
            video: Some(HyV4VlVideoSpec {
                video_token_id: 120124,
                max_pixels,
                max_image_size,
                resample: VideoResample::Lanczos,
                image_mean: [0.5; 3],
                image_std: [0.5; 3],
            }),
        }
    }

    fn hy4() -> HyV4VlProcessor {
        HyV4VlProcessor::new(spec(4_194_304, 1_048_576)).unwrap()
    }

    /// `HYV4VLVideoProcessor.smart_resize(h, w, t, factor=32, ...)` in
    /// transformers 5.27.0.
    #[test]
    fn video_frame_size_matches_the_video_processor() {
        for ((h, w, t), (max_pixels, max_image_size), want) in [
            ((1, 1, 1), (4_194_304, 1_048_576), (32, 32)),
            ((20, 50, 3), (4_194_304, 1_048_576), (32, 32)),
            ((64, 96, 1), (4_194_304, 1_048_576), (64, 96)),
            ((300, 20, 3), (4_194_304, 1_048_576), (288, 32)),
            ((720, 1280, 64), (4_194_304, 1_048_576), (160, 320)),
            ((1080, 1920, 300), (61_440_000, 1_048_576), (320, 608)),
            ((100_000, 80_000, 2), (4_194_304, 1_048_576), (1152, 896)),
            ((128, 128, 2), (4_194_304, 4096), (64, 64)),
        ] {
            let family = HyV4VlProcessor::new(spec(max_pixels, max_image_size)).unwrap();
            assert_eq!(
                family.video_frame_size(h, w, t).unwrap(),
                want,
                "{h}x{w}x{t}"
            );
        }
        for (h, w, t) in [(0, 10, 1), (10, 10, 0), (10, 2010, 1)] {
            assert!(matches!(
                hy4().video_frame_size(h, w, t),
                Err(MmError::InvalidInput { .. })
            ));
        }
        // The largest square of at most 1024 cells, found from a bounded first row count.
        let side = usize::MAX / 4;
        assert_eq!(hy4().video_frame_size(side, side, 1).unwrap(), (1024, 1024));
    }

    /// `HYV4VLModel.get_rope_index` in transformers 5.27.0 on 3 text ids, an
    /// image of grid [1, 4, 6], 2 text ids, a video of grid [2, 2, 2] and 1 text id.
    #[test]
    fn positions_match_get_rope_index() {
        let item = |modality, grid| ProcessedItem {
            modality,
            feature_token_count: 0,
            feature: Tensor {
                shape: vec![0],
                data: TensorData::F32(Vec::new()),
            },
            aux: Vec::new(),
            geometry: Some(Geometry::Grid(grid)),
        };
        let items = [
            item(Modality::Image, [1, 4, 6]),
            item(Modality::Video, [2, 2, 2]),
        ];
        let PositionOutput::MRope { positions, delta } =
            hy4().positions(18, &[(3, 10), (13, 16)], &items).unwrap()
        else {
            panic!("expected M-RoPE");
        };
        let want: [[i64; 18]; 3] = [
            [0, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 7, 8, 9, 9, 11, 11, 13],
            [0, 1, 2, 3, 3, 3, 3, 4, 4, 4, 4, 7, 8, 9, 9, 11, 11, 13],
            [0, 1, 2, 3, 4, 5, 6, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
        ];
        assert_eq!(positions, want.concat());
        assert_eq!(delta, -4);
        for (len, offset, grid) in [
            (18, (3, 9), [1, 4, 6]),
            (18, (10, 3), [1, 4, 6]),
            (8, (u32::MAX - 7, u32::MAX), [1, 4, 6]),
            (1, (0, 0), [1, 131072, 131070]),
            (1 << 31, (0, (1 << 31) - 1), [1, 2, u32::MAX - 1]),
            (8, (0, 199_999_999), [100_000_000, 2, 2]),
        ] {
            assert!(matches!(
                hy4().positions(len, &[offset], &[item(Modality::Video, grid)]),
                Err(MmError::InvalidInput { message, .. }) if message.starts_with("hy_v4_vl")
            ));
        }
    }

    #[test]
    fn layout_pairs_each_placeholder_with_an_item_of_its_modality() {
        let image = MediaMetadata::Image {
            width: 64,
            height: 64,
        };
        let video = MediaMetadata::Video {
            width: 64,
            height: 64,
            num_frames: 2,
        };
        for (ids, media) in [
            (vec![1, 120124, 2], vec![image]),
            (vec![1, 120120, 120120], vec![image]),
            (vec![1, 120120, 120120], vec![image, image]),
        ] {
            assert!(matches!(
                hy4().layout_from_metadata(&ids, &media),
                Err(MmError::InvalidInput { .. })
            ));
        }
        let images_only = HyV4VlProcessor::new(HyV4VlSpec {
            video: None,
            ..spec(4_194_304, 1_048_576)
        })
        .unwrap();
        assert!(matches!(
            images_only.num_media_tokens(&video),
            Err(MmError::Unsupported { .. })
        ));
        assert_eq!(
            images_only
                .placeholder_modalities(&[120124, 120120])
                .unwrap(),
            [Modality::Image]
        );
    }

    #[test]
    fn new_refuses_an_invalid_spec() {
        let base = spec(4_194_304, 1_048_576);
        let video = base.video.clone().unwrap();
        for spec in [
            HyV4VlSpec {
                patch_size: 0,
                ..base.clone()
            },
            HyV4VlSpec {
                min_pixels: 0,
                ..base.clone()
            },
            HyV4VlSpec {
                min_pixels: base.max_pixels + 1,
                ..base.clone()
            },
            HyV4VlSpec {
                image_std: [0.5, 0.0, 0.5],
                ..base.clone()
            },
            HyV4VlSpec {
                video: Some(HyV4VlVideoSpec {
                    max_image_size: 0,
                    ..video
                }),
                ..base.clone()
            },
        ] {
            assert!(matches!(
                HyV4VlProcessor::new(spec),
                Err(MmError::InvalidInput { .. })
            ));
        }
    }
}
