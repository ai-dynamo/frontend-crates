// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Sizing, patch order, expansion and positions adapted from transformers'
// image_processing_hy_v4_vl.py, processing_hy_v4_vl.py and modeling_hy_v4_vl.py
// (Apache-2.0), v5.27.0.

//! HY4-VL images (`hy_v4_vl`) as transformers' `HYV4VLProcessor` runs them.
//! `load_image` decodes an image with the EXIF orientation applied. An image
//! resizes to Qwen2-VL's `smart_resize` size with bicubic. The pixels
//! normalize into `[N, 3 * ps * ps]` patches in row order. Every merged row
//! ends with a newline token, so an image takes `rows * (cols + 1)`
//! placeholders. In M-RoPE, an image takes a block of `max(rows, cols + 1)`
//! positions, newline column included.
//!
//! A video follows vLLM 0.35.0, the engine that serves Hy4: every frame of a
//! clip resizes to one `adaptive_resize` size under the clip's budget and
//! patchifies as an image. Each frame expands to its `<t seconds>` label, the
//! image start token, `rows * (cols + 1)` video tokens and the image end
//! token, and takes an image's block of M-RoPE positions.

use std::borrow::Cow;
use std::ops::Range;

use crate::engine_fields::EngineField;
use crate::image::decode::{DecodeLimits, decode_rgb_on_white};
use crate::image::resize::try_resize_rgb;
use crate::models::qwen_vl::{
    MropeItem, Resampler, bf16_bits, mrope_image_only, normalize_lut, patchify, smart_resize,
};
use crate::processor::{
    Capabilities, DecodedMedia, ExpansionPart, Geometry, MediaMetadata, MmFamilyProcessor,
    Modality, PositionOutput, ProcessedItem, Segment, Tensor, TensorData, TextEncoder, TokenLayout,
};
use crate::{MmError, Result};

/// Resolved processor params: the ids from `config.json`, the knobs from the
/// image processor.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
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
    /// The video processor, which vLLM builds from the image processor's
    /// settings. `None` takes images only.
    #[serde(default)]
    pub video: Option<HyV4VlVideoSpec>,
}

/// The knobs of vLLM's `HYV4VLVideoProcessor`. A frame takes the image's
/// patch size, merge size, mean and std.
#[derive(Clone, Debug, PartialEq, serde::Deserialize)]
pub struct HyV4VlVideoSpec {
    /// `<｜hy_video▁pad:opensource｜>`: the prompt's video placeholder and
    /// every feature position of a frame.
    pub video_token_id: i32,
    /// The rate at which the frame rule samples a clip that vLLM's loader
    /// keeps whole.
    pub fps: f64,
    pub min_frames: u64,
    /// A clip with more frames is `InvalidInput`.
    pub max_frames: u64,
    /// The label tokens that the clip's budget reserves per frame and in all.
    pub timestamp_token_per_frame: usize,
    pub timestamp_token_reserve: usize,
    /// The largest frame area within the budget is this side squared.
    pub video_max_image_size: usize,
    /// The pixel budget of the whole clip.
    pub max_pixels: usize,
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
        if spec.image_mean.iter().any(|mean| !mean.is_finite())
            || (spec.image_std.iter()).any(|std| !std.is_finite() || *std <= 0.0)
        {
            return Err(MmError::invalid_input(
                "hy_v4_vl spec: image_mean must be finite and image_std finite and positive",
            ));
        }
        if spec.resample != Resampler::AtenU8 {
            return Err(MmError::invalid_input(
                "hy_v4_vl spec: resample must be aten_u8, the torchvision kernel of vLLM",
            ));
        }
        if let Some(video) = &spec.video
            && (spec.image_start_token_id.is_none()
                || spec.image_end_token_id.is_none()
                || !(video.fps.is_finite() && video.fps > 0.0)
                || video.min_frames == 0
                || video.max_frames == 0
                || video.max_pixels == 0)
        {
            return Err(MmError::invalid_input(
                "hy_v4_vl spec: video needs the image start and end ids, and a positive fps, \
                 min_frames, max_frames and max_pixels",
            ));
        }
        let lut = core::array::from_fn(|c| {
            normalize_lut(spec.resample, spec.image_mean[c], spec.image_std[c])
        });
        Ok(Self { spec, lut })
    }

    fn cell(&self) -> usize {
        self.spec.patch_size * self.spec.merge_size
    }

    fn image_tokens(&self, height: usize, width: usize) -> Result<usize> {
        let cell = self.cell();
        (height / cell)
            .checked_mul(width / cell + 1)
            .ok_or_else(|| MmError::limit_exceeded("hy_v4_vl: token count exceeds usize"))
    }

    fn image_size(&self, height: usize, width: usize) -> Result<(usize, usize)> {
        let (th, tw) = smart_resize(
            height,
            width,
            self.cell(),
            self.spec.min_pixels,
            self.spec.max_pixels,
        )?;
        if th
            .checked_mul(tw)
            .is_none_or(|pixels| pixels > self.spec.max_pixels)
        {
            return Err(MmError::invalid_input(
                "hy_v4_vl: image aspect ratio and patch rounding exceed max_pixels",
            ));
        }
        Ok((th, tw))
    }

    fn resized<'a>(
        &self,
        rgb: &'a [u8],
        (h, w): (usize, usize),
        (th, tw): (usize, usize),
    ) -> Result<Cow<'a, [u8]>> {
        Ok(if (th, tw) == (h, w) {
            Cow::Borrowed(rgb)
        } else {
            Cow::Owned(try_resize_rgb(
                rgb,
                h,
                w,
                th,
                tw,
                self.spec.resample.into(),
            )?)
        })
    }

    fn item(
        &self,
        rgb: &[u8],
        (h, w): (usize, usize),
        (th, tw): (usize, usize),
    ) -> Result<ProcessedItem> {
        let resized = self.resized(rgb, (h, w), (th, tw))?;
        let ps = self.spec.patch_size;
        let grid = [1, th / ps, tw / ps].map(|side| side as u32);
        Ok(ProcessedItem {
            modality: Modality::Image,
            feature_token_count: self.image_tokens(th, tw)?,
            feature: Tensor {
                shape: vec![(th / ps) * (tw / ps), 3 * ps * ps],
                // One-pixel merge blocks give HF's row-major patch order.
                data: TensorData::F32(patchify(&[&resized], (th, tw), (ps, 1, 1), &self.lut)),
            },
            aux: vec![(
                "image_grid_thw".to_string(),
                Tensor {
                    shape: vec![3],
                    data: TensorData::I64(grid.map(i64::from).to_vec()),
                },
            )],
            geometry: Some(Geometry::Grid(grid)),
        })
    }

    fn image_expansion(&self, n: usize) -> (Modality, Vec<ExpansionPart>) {
        let id = self.spec.image_token_id;
        (Modality::Image, vec![ExpansionPart::Feature { id, n }])
    }

    fn placeholder_modality(&self, id: i32) -> Option<Modality> {
        if id == self.spec.image_token_id {
            return Some(Modality::Image);
        }
        (self.spec.video.as_ref()?.video_token_id == id).then_some(Modality::Video)
    }

    /// Replaces each placeholder, in prompt order, with its item's expansion.
    fn expand(
        &self,
        input_ids: &[i32],
        items: Vec<(Modality, Vec<ExpansionPart>)>,
    ) -> Result<TokenLayout> {
        let placeholders: Vec<(usize, Modality)> = (input_ids.iter().enumerate())
            .filter_map(|(pos, &token)| Some((pos, self.placeholder_modality(token)?)))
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
        for (item, (&(pos, modality), (kind, expansion))) in
            placeholders.iter().zip(items).enumerate()
        {
            // `get_rope_index` reads adjacent placeholders as one item.
            if item > 0 && placeholders[item - 1].0 == pos - 1 {
                return Err(MmError::invalid_input(format!(
                    "media placeholders {} and {item} are adjacent",
                    item - 1
                )));
            }
            if modality != kind {
                return Err(MmError::invalid_input(format!(
                    "hy_v4_vl: media placeholder {item} is {modality:?} but its item is {kind:?}"
                )));
            }
            if text_start < pos {
                segments.push(Segment::Text(text_start..pos));
            }
            segments.push(Segment::Media {
                item,
                src: pos..pos + 1,
                expansion,
            });
            text_start = pos + 1;
        }
        if text_start < input_ids.len() {
            segments.push(Segment::Text(text_start..input_ids.len()));
        }
        Ok(TokenLayout { segments })
    }

    /// vLLM's `adaptive_resize`: one size for every frame of a clip. The
    /// clip's budget is `max_pixels` in cells, less the label tokens, and
    /// counts `max(h, w) / cell` newline tokens per frame. Within the budget, a
    /// frame keeps its size up to `video_max_image_size` squared pixels. Each
    /// side then floors to a whole cell, at least one.
    fn video_size(
        &self,
        video: &HyV4VlVideoSpec,
        (h, w): (usize, usize),
        frames: usize,
    ) -> (usize, usize) {
        let cell = self.cell();
        let frame_tokens = (h * w / (cell * cell) + h.max(w) / cell) as u128;
        let budget = (video.max_pixels / (cell * cell))
            .saturating_sub(video.timestamp_token_reserve)
            .saturating_sub(video.timestamp_token_per_frame.saturating_mul(frames))
            .max(1) as u128;
        let tokens = frame_tokens * frames as u128;
        let area = h as u128 * w as u128;
        let scale = if tokens > budget {
            (budget as f64 / tokens as f64).sqrt()
        } else if area > (video.video_max_image_size as u128).pow(2) {
            video.video_max_image_size as f64 / (area as f64).sqrt()
        } else {
            1.0
        };
        let side = |n: usize| ((n as f64 * scale) as usize / cell * cell).max(cell);
        (side(h), side(w))
    }

    fn video_item(
        &self,
        video: &HyV4VlVideoSpec,
        rgb: &[u8],
        (h, w): (usize, usize),
        frame_indices: &[u64],
        fps: f64,
    ) -> Result<ProcessedItem> {
        let frames = frame_indices.len();
        let frame_len = (h.checked_mul(w))
            .and_then(|n| n.checked_mul(3))
            .filter(|&n| n > 0);
        let Some(frame_len) = frame_len.filter(|n| n.checked_mul(frames) == Some(rgb.len())) else {
            return Err(MmError::invalid_input(
                "hy_v4_vl: video rgb length does not match frames * height * width * 3",
            ));
        };
        if frames == 0 || !(fps.is_finite() && fps > 0.0) {
            return Err(MmError::invalid_input(
                "hy_v4_vl: a video needs a frame and a positive finite fps",
            ));
        }
        if frames as u64 > video.max_frames {
            return Err(MmError::invalid_input(format!(
                "hy_v4_vl: {frames} video frames exceed max_frames {}",
                video.max_frames
            )));
        }
        let (th, tw) = self.video_size(video, (h, w), frames);
        if frames as u128 * th as u128 * tw as u128 > video.max_pixels as u128 {
            return Err(MmError::invalid_input(format!(
                "hy_v4_vl: {frames} video frames of {tw}x{th} exceed max_pixels {}",
                video.max_pixels
            )));
        }
        let resized = (rgb.chunks_exact(frame_len))
            .map(|frame| self.resized(frame, (h, w), (th, tw)))
            .collect::<Result<Vec<_>>>()?;
        let resized: Vec<&[u8]> = resized.iter().map(|frame| &**frame).collect();
        let t = u32::try_from(frames)
            .map_err(|_| MmError::limit_exceeded("hy_v4_vl: frame count exceeds u32"))?;
        let ps = self.spec.patch_size;
        let grid = [t, (th / ps) as u32, (tw / ps) as u32];
        let feature_token_count = (self.image_tokens(th, tw)?.checked_mul(frames))
            .ok_or_else(|| MmError::limit_exceeded("hy_v4_vl: token count exceeds usize"))?;
        // vLLM casts the timestamps to the model dtype, bfloat16 for Hy4, before it
        // writes the labels.
        let timestamps: Vec<f32> = (frame_indices.iter())
            .map(|&index| f32::from_bits(u32::from(bf16_bits((index as f64 / fps) as f32)) << 16))
            .collect();
        Ok(ProcessedItem {
            modality: Modality::Video,
            feature_token_count,
            feature: Tensor {
                shape: vec![frames * (th / ps) * (tw / ps), 3 * ps * ps],
                data: TensorData::F32(patchify(&resized, (th, tw), (ps, 1, 1), &self.lut)),
            },
            aux: vec![
                (
                    "video_grid_thw".to_string(),
                    Tensor {
                        shape: vec![3],
                        data: TensorData::I64(grid.map(i64::from).to_vec()),
                    },
                ),
                (
                    "video_timestamps".to_string(),
                    Tensor {
                        shape: vec![frames],
                        data: TensorData::F32(timestamps.clone()),
                    },
                ),
            ],
            geometry: Some(Geometry::TimedGrid {
                grid,
                timestamps: timestamps.into_iter().map(f64::from).collect(),
            }),
        })
    }

    /// Per frame: the `<t seconds>` label, which vLLM also encodes alone, the
    /// image start token, the frame's video tokens and the image end token.
    fn video_expansion(
        &self,
        video: &HyV4VlVideoSpec,
        [t, grid_h, grid_w]: [u32; 3],
        timestamps: &[f64],
        text: &dyn TextEncoder,
    ) -> Result<Vec<ExpansionPart>> {
        let ids = self
            .spec
            .image_start_token_id
            .zip(self.spec.image_end_token_id);
        let Some((start, end)) = ids.filter(|_| timestamps.len() == t as usize) else {
            return Err(MmError::invalid_input(
                "hy_v4_vl: a video needs one timestamp per frame and the image start and end ids",
            ));
        };
        let m = self.spec.merge_size;
        let n = (grid_h as usize / m) * (grid_w as usize / m + 1);
        let mut parts = Vec::with_capacity(4 * timestamps.len());
        for seconds in timestamps {
            parts.push(ExpansionPart::Literal(
                text.encode(&format!("<{seconds:.1} seconds>"))?,
            ));
            parts.push(ExpansionPart::Literal(vec![start]));
            parts.push(ExpansionPart::Feature {
                id: video.video_token_id,
                n,
            });
            parts.push(ExpansionPart::Literal(vec![end]));
        }
        Ok(parts)
    }

    /// The M-RoPE block of one image or video frame: `rows` x `(cols + 1)`
    /// cells at `range`, newline column included.
    fn block(&self, range: &Range<u32>, grid: [u32; 3], input_len: usize) -> Result<MropeItem> {
        let [t, grid_h, grid_w] = grid;
        let (start, end) = (range.start, range.end.wrapping_sub(1));
        let width = || {
            let m = u32::try_from(self.spec.merge_size).ok()?;
            let cols = (grid_w / m).checked_add(1)?;
            let count = (grid_h / m).checked_mul(cols).filter(|&count| count > 0)?;
            let fits = t == 1
                && range.end > 0
                && end.checked_sub(start) == Some(count - 1)
                && (end as usize) < input_len;
            fits.then_some(cols.checked_mul(m)?)
        };
        let Some(width) = width() else {
            return Err(MmError::invalid_input(format!(
                "hy_v4_vl: the span {start}..={end} of {input_len} tokens does not hold the {t}x{grid_h}x{grid_w} grid"
            )));
        };
        Ok(MropeItem {
            start,
            end,
            grid: [1, grid_h, width],
        })
    }
}

/// The encoder behind [`HyV4VlProcessor::layout`], which has none to give:
/// only a video's expansion needs one.
struct NoTextEncoder;

impl TextEncoder for NoTextEncoder {
    fn encode(&self, _text: &str) -> Result<Vec<i32>> {
        Err(MmError::invalid_input(
            "hy_v4_vl: video layout needs a text encoder (layout_with_text)",
        ))
    }
}

impl MmFamilyProcessor for HyV4VlProcessor {
    fn engine_fields(&self, mut item: ProcessedItem) -> Result<Vec<EngineField>> {
        use crate::engine_fields::{batched, flat, rows, scalar, take_aux};
        if item.modality == Modality::Video {
            let patches = scalar(rows(&item.feature));
            let grid = take_aux(&mut item, "video_grid_thw")?;
            let timestamps = take_aux(&mut item, "video_timestamps")?;
            return Ok(vec![
                flat("pixel_values_videos", false, item.feature),
                batched("video_grid_thw", true, grid),
                batched("video_patch_counts", true, patches),
                batched("video_timestamp_counts", true, scalar(rows(&timestamps))),
                flat("video_timestamps", true, timestamps),
            ]);
        }
        Ok(vec![
            batched(
                "image_grid_thw",
                true,
                take_aux(&mut item, "image_grid_thw")?,
            ),
            batched("image_patch_counts", true, scalar(rows(&item.feature))),
            flat("pixel_values", false, item.feature),
        ])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities::new(true, self.spec.video.is_some(), false)
    }

    fn decode_image(&self, data: &[u8], limits: &DecodeLimits) -> Result<DecodedMedia> {
        let (rgb, height, width) = decode_rgb_on_white(data, limits)?;
        Ok(DecodedMedia::Image { rgb, height, width })
    }

    /// Images only: a video's expansion needs its frame times and a text
    /// encoder.
    fn num_media_tokens(&self, media: &MediaMetadata) -> Result<usize> {
        let MediaMetadata::Image { width, height } = *media else {
            return Err(MmError::unsupported(
                "hy_v4_vl: metadata covers images only",
            ));
        };
        let (th, tw) = self.image_size(height as usize, width as usize)?;
        self.image_tokens(th, tw)
    }

    fn layout_from_metadata(
        &self,
        input_ids: &[i32],
        media: &[MediaMetadata],
    ) -> Result<TokenLayout> {
        let items = (media.iter())
            .map(|item| Ok(self.image_expansion(self.num_media_tokens(item)?)))
            .collect::<Result<Vec<_>>>()?;
        self.expand(input_ids, items)
    }

    fn process_item(&self, media: &DecodedMedia) -> Result<ProcessedItem> {
        if let (
            Some(video),
            DecodedMedia::Video {
                rgb,
                height,
                width,
                frame_indices,
                fps,
            },
        ) = (&self.spec.video, media)
        {
            return self.video_item(video, rgb, (*height, *width), frame_indices, *fps);
        }
        let DecodedMedia::Image { rgb, height, width } = media else {
            return Err(MmError::unsupported("hy_v4_vl: expects an RGB image"));
        };
        let (h, w) = (*height, *width);
        if h.checked_mul(w).and_then(|n| n.checked_mul(3)) != Some(rgb.len()) {
            return Err(MmError::invalid_input(
                "hy_v4_vl: rgb length does not match height * width * 3",
            ));
        }
        let size = self.image_size(h, w)?;
        self.item(rgb, (h, w), size)
    }

    fn layout(&self, input_ids: &[i32], items: &[ProcessedItem]) -> Result<TokenLayout> {
        self.layout_with_text(input_ids, items, &NoTextEncoder)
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
        let mut expansions = Vec::with_capacity(items.len());
        for item in items {
            expansions.push(match (item.modality, &self.spec.video, &item.geometry) {
                (Modality::Image, ..) => self.image_expansion(item.feature_token_count),
                (Modality::Video, Some(video), Some(Geometry::TimedGrid { grid, timestamps })) => (
                    Modality::Video,
                    self.video_expansion(video, *grid, timestamps, text)?,
                ),
                (Modality::Video, Some(_), _) => {
                    return Err(MmError::invalid_input(
                        "hy_v4_vl: video item is missing its timed grid",
                    ));
                }
                _ => return Err(MmError::unsupported("hy_v4_vl supports only images")),
            });
        }
        self.expand(input_ids, expansions)
    }

    /// `HYV4VLModel.get_rope_index` and vLLM's `get_mrope_input_positions`:
    /// an image is one block of `rows` x `(cols + 1)` cells, newline column
    /// included, and so is each frame of a video, with the label between two
    /// frames as text.
    fn positions_with_features(
        &self,
        input_len: usize,
        _offsets: &[(u32, u32)],
        feature_ranges: &[Vec<Range<u32>>],
        items: &[ProcessedItem],
    ) -> Result<PositionOutput> {
        if feature_ranges.len() != items.len() {
            return Err(MmError::invalid_input(
                "hy_v4_vl: feature range and item counts differ",
            ));
        }
        let mut blocks = Vec::with_capacity(items.len());
        for (ranges, item) in feature_ranges.iter().zip(items) {
            let (grid, frames) = match (item.modality, &self.spec.video, &item.geometry) {
                (Modality::Image, _, Some(Geometry::Grid(grid))) => (*grid, 1),
                (Modality::Video, Some(_), Some(Geometry::TimedGrid { grid, .. })) => {
                    ([1, grid[1], grid[2]], grid[0] as usize)
                }
                (Modality::Image, ..) | (Modality::Video, Some(_), _) => {
                    return Err(MmError::invalid_input("hy_v4_vl: item is missing its grid"));
                }
                _ => return Err(MmError::unsupported("hy_v4_vl supports only images")),
            };
            if ranges.len() != frames {
                return Err(MmError::invalid_input(format!(
                    "hy_v4_vl: an item of {frames} frame(s) has {} feature range(s)",
                    ranges.len()
                )));
            }
            for range in ranges {
                blocks.push(self.block(range, grid, input_len)?);
            }
        }
        let (positions, delta) = mrope_image_only(input_len, &blocks, self.spec.merge_size)?;
        Ok(PositionOutput::MRope { positions, delta })
    }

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
        let ranges: Vec<_> = (offsets.iter())
            .map(|&(start, end)| std::iter::once(start..end.saturating_add(1)).collect())
            .collect();
        self.positions_with_features(input_len, offsets, &ranges, items)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> HyV4VlSpec {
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
            video: None,
        }
    }

    fn hy4() -> HyV4VlProcessor {
        HyV4VlProcessor::new(spec()).unwrap()
    }

    /// `HYV4VLModel.get_rope_index` in transformers 5.27.0 on 3 text ids, an
    /// image of grid [1, 4, 6], 2 text ids, an image of grid [1, 2, 2] and 1 text id.
    #[test]
    fn positions_match_get_rope_index() {
        let item = |grid| ProcessedItem {
            modality: Modality::Image,
            feature_token_count: 0,
            feature: Tensor {
                shape: vec![0],
                data: TensorData::F32(Vec::new()),
            },
            aux: Vec::new(),
            geometry: Some(Geometry::Grid(grid)),
        };
        let PositionOutput::MRope { positions, delta } = hy4()
            .positions(
                16,
                &[(3, 10), (13, 14)],
                &[item([1, 4, 6]), item([1, 2, 2])],
            )
            .unwrap()
        else {
            panic!("expected M-RoPE");
        };
        let want: [[i64; 16]; 3] = [
            [0, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 7, 8, 9, 9, 11],
            [0, 1, 2, 3, 3, 3, 3, 4, 4, 4, 4, 7, 8, 9, 9, 11],
            [0, 1, 2, 3, 4, 5, 6, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        ];
        assert_eq!(positions, want.concat());
        assert_eq!(delta, -4);
        for (len, offset, grid) in [
            (18, (3, 9), [1, 4, 6]),
            (18, (10, 3), [1, 4, 6]),
            (18, (3, 10), [2, 4, 6]),
            (8, (u32::MAX - 7, u32::MAX), [1, 4, 6]),
            (1, (0, 0), [1, 131072, 131070]),
            (1 << 31, (0, (1 << 31) - 1), [1, 2, u32::MAX - 1]),
        ] {
            assert!(matches!(
                hy4().positions(len, &[offset], &[item(grid)]),
                Err(MmError::InvalidInput { message, .. }) if message.starts_with("hy_v4_vl")
            ));
        }
    }

    #[test]
    fn layout_pairs_each_placeholder_with_an_image() {
        let image = MediaMetadata::Image {
            width: 64,
            height: 64,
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
        let video = MediaMetadata::Video {
            width: 64,
            height: 64,
            num_frames: 2,
        };
        assert!(matches!(
            hy4().layout_from_metadata(&[1, 120120, 2], &[video]),
            Err(MmError::Unsupported { .. })
        ));
        let frames = DecodedMedia::Video {
            rgb: vec![0; 2 * 64 * 64 * 3],
            height: 64,
            width: 64,
            frame_indices: vec![0, 1],
            fps: 2.0,
        };
        assert!(matches!(
            hy4().process_item(&frames),
            Err(MmError::Unsupported { .. })
        ));
        let processed = ProcessedItem {
            modality: Modality::Video,
            feature_token_count: 6,
            feature: Tensor {
                shape: vec![0],
                data: TensorData::F32(Vec::new()),
            },
            aux: Vec::new(),
            geometry: Some(Geometry::Grid([1, 4, 4])),
        };
        assert!(matches!(
            hy4().layout(&[120120], std::slice::from_ref(&processed)),
            Err(MmError::Unsupported { .. })
        ));
        assert!(matches!(
            hy4().positions(6, &[(0, 5)], &[processed]),
            Err(MmError::Unsupported { .. })
        ));
    }

    #[test]
    fn new_refuses_an_invalid_spec() {
        let base = spec();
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
                resample: Resampler::Pil,
                ..base.clone()
            },
        ] {
            assert!(matches!(
                HyV4VlProcessor::new(spec),
                Err(MmError::InvalidInput { .. })
            ));
        }
    }

    #[test]
    fn image_size_refuses_patch_rounding_past_max_pixels() {
        let processor = HyV4VlProcessor::new(HyV4VlSpec {
            min_pixels: 1024,
            max_pixels: 4096,
            ..spec()
        })
        .unwrap();
        assert_eq!(processor.image_size(64, 64).unwrap(), (64, 64));
        // vLLM's smart_resize scales 16x3000 up to min_pixels: 32 x 448 > 4096.
        assert!(matches!(
            processor.image_size(16, 3000),
            Err(MmError::InvalidInput { .. })
        ));
    }
}
