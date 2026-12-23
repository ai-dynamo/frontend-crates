// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Tiling and counts adapted from transformers' processing_llava_next.py,
// image_processing_llava_next.py and image_processing_utils.py (Apache-2.0), v5.19.0.

//! LLaVA-NeXT images as transformers' `LlavaNextProcessor` runs them, with
//! `LlavaNextImageProcessor` (torchvision) or `LlavaNextImageProcessorPil`:
//! `load_image` decodes with the EXIF orientation applied. The image resizes
//! into the best grid pinpoint with its aspect ratio kept, is centered in zeros,
//! and is cut into row-major tiles after the whole image squashed to one tile.
//! The CLIP pipeline ([`crate::models::clip`]) normalizes each tile. Each
//! `<image>` expands to one copy of itself per feature, the newline features
//! that the model inserts included.

use std::borrow::Cow;

use crate::buffers::zeroed;
use crate::engine_fields::EngineField;
use crate::image::decode::{DecodeLimits, decode_rgb_exif_transposed};
use crate::image::resize::try_resize_rgb;
use crate::models::clip::{ClipPipeline, MAX_RESIZED_PIXELS};
use crate::models::llava::FeatureSelect;
use crate::models::qwen_vl::Resampler;
use crate::processor::{
    DecodedMedia, MediaMetadata, MmFamilyProcessor, ProcessedItem, Tensor, TensorData, TokenLayout,
    try_name, try_vec,
};
use crate::token_layout::layout_by_placeholder;
use crate::{MmError, Result, error_text};

/// Resolved processor params: the ids, the vision tower and the pinpoints from
/// `config.json`, the knobs from `preprocessor_config.json`.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct LlavaNextSpec {
    /// `<image>`: the chat-template placeholder and every feature position.
    pub image_token_id: i32,
    pub patch_size: u32,
    /// Encoder tokens per tile beyond the patches (1 for CLIP's CLS).
    pub num_additional_image_tokens: u32,
    pub vision_feature_select_strategy: FeatureSelect,
    /// HF `size.shortest_edge`: the side of every tile.
    pub shortest_edge: u32,
    /// HF `crop_size` as `[height, width]`, which must be the tile.
    pub crop_size: [u32; 2],
    /// HF `image_grid_pinpoints`: `[height, width]` canvases of whole tiles.
    pub image_grid_pinpoints: Vec<[u32; 2]>,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    #[serde(default)]
    pub resample: Resampler,
}

/// LLaVA-NeXT image processor: HF `LlavaNextProcessor` pixels and prompt layout.
///
/// ```
/// use dynamo_multimodal::{Result, registry, token_layout};
/// use dynamo_multimodal::processor::MediaMetadata;
/// # fn main() -> Result<()> {
/// // llava-hf/llava-v1.6-mistral-7b-hf: config.json and preprocessor_config.json.
/// let family = registry::processor_from_spec(r#"{
///     "family": "llava_next", "image_token_id": 32000, "patch_size": 14,
///     "num_additional_image_tokens": 1, "vision_feature_select_strategy": "default",
///     "shortest_edge": 336, "crop_size": [336, 336],
///     "image_grid_pinpoints": [[336, 672], [672, 336], [672, 672], [1008, 336], [336, 1008]],
///     "image_mean": [0.48145466, 0.4578275, 0.40821073],
///     "image_std": [0.26862954, 0.26130258, 0.27577711]
/// }"#)?;
/// // 800x600 fits the 672x672 pinpoint: 576 base features, then 36 rows of
/// // 48 unpadded features and one newline each.
/// let media = [MediaMetadata::Image { width: 800, height: 600 }];
/// assert_eq!(family.num_media_tokens(&media[0])?, 2340);
/// // [INST] <image>\nDescribe. [/INST]
/// let ids = [
///     1, 733, 16289, 28793, 28705, 32000, 28705, 13, 22836, 28723, 733, 28748, 16289, 28793,
/// ];
/// let layout = family.layout_from_metadata(&ids, &media)?;
/// // 32768: the context length of the Mistral-7B text model.
/// let expanded = token_layout::apply_layout(&ids, &layout, &[2340], 32768)?;
/// assert_eq!(expanded.input_ids.len(), ids.len() + 2339);
/// assert_eq!(expanded.offsets, [(5, 2344)]);
/// # Ok(())
/// # }
/// ```
pub struct LlavaNextProcessor {
    spec: LlavaNextSpec,
    clip: ClipPipeline,
    /// Features per tile side: `shortest_edge / patch_size`.
    side: usize,
    /// Features of the base tile, after the strategy.
    base: usize,
}

impl LlavaNextProcessor {
    pub fn new(spec: LlavaNextSpec) -> Result<Self> {
        let tile = spec.shortest_edge;
        if spec.image_token_id < 0 || spec.patch_size == 0 || spec.patch_size > tile {
            return Err(MmError::invalid_input(
                "llava_next spec: image_token_id must be nonnegative and patch_size in 1..=shortest_edge",
            ));
        }
        if spec.crop_size != [tile, tile] {
            return Err(MmError::invalid_input(
                "llava_next spec: crop_size must be [shortest_edge, shortest_edge]",
            ));
        }
        let clip = ClipPipeline::new(
            tile,
            spec.crop_size,
            spec.image_mean,
            spec.image_std,
            spec.resample,
        )?;
        if spec.image_grid_pinpoints.is_empty()
            || spec.image_grid_pinpoints.iter().any(|&[h, w]| {
                h == 0
                    || w == 0
                    || h % tile != 0
                    || w % tile != 0
                    || h as usize * w as usize > MAX_RESIZED_PIXELS
            })
        {
            return Err(MmError::invalid_input(format!(
                "llava_next spec: image_grid_pinpoints must be positive multiples of shortest_edge \
                 of at most {MAX_RESIZED_PIXELS} pixels"
            )));
        }
        // LlavaNextModel.pack_image_features reshapes each tile into the patch grid,
        // which the CLS that `full` keeps breaks.
        if spec.vision_feature_select_strategy == FeatureSelect::Full {
            return Err(MmError::unsupported(
                "llava_next spec: vision_feature_select_strategy must be default",
            ));
        }
        let side = (tile / spec.patch_size) as usize;
        let dropped = usize::from(spec.vision_feature_select_strategy == FeatureSelect::Default);
        let base = (side * side)
            .checked_add(spec.num_additional_image_tokens as usize)
            .and_then(|n| n.checked_sub(dropped))
            .filter(|base| *base > 0)
            .ok_or_else(|| {
                MmError::invalid_input(
                    "llava_next spec: an image must have at least one feature token",
                )
            })?;
        Ok(Self {
            spec,
            clip,
            side,
            base,
        })
    }

    /// HF `select_best_resolution`: the pinpoint that keeps the most of the
    /// image, then wastes the least, the first one on a tie. `[height, width]`.
    fn best_resolution(&self, height: usize, width: usize) -> [usize; 2] {
        let (h, w) = (height as f64, width as f64);
        let mut best = [0, 0];
        let (mut max_effective, mut min_wasted) = (0, u64::MAX);
        for &[ph, pw] in &self.spec.image_grid_pinpoints {
            let scale = (pw as f64 / w).min(ph as f64 / h);
            let effective =
                ((w * scale) as u64 * (h * scale) as u64).min(height as u64 * width as u64);
            let wasted = (ph as u64 * pw as u64).saturating_sub(effective);
            if effective > max_effective || (effective == max_effective && wasted < min_wasted) {
                (max_effective, min_wasted) = (effective, wasted);
                best = [ph as usize, pw as usize];
            }
        }
        best
    }

    /// `LlavaNextProcessor._get_number_of_features` after the strategy: the
    /// base tile, the grid without its padding rows or columns, and one newline
    /// per grid row.
    fn count(&self, height: usize, width: usize) -> Result<usize> {
        if height == 0 || width == 0 {
            return Err(MmError::invalid_input(error_text(format_args!(
                "llava_next: image sides must be positive"
            ))));
        }
        let tile = self.spec.shortest_edge as usize;
        let [best_h, best_w] = self.best_resolution(height, width);
        let (mut rows, mut cols) = (self.side * (best_h / tile), self.side * (best_w / tile));
        let (h, w) = (height as f64, width as f64);
        if w / h > cols as f64 / rows as f64 {
            rows -= rows.saturating_sub(int_round7(h * (cols as f64 / w))) / 2 * 2;
        } else {
            cols -= cols.saturating_sub(int_round7(w * (rows as f64 / h))) / 2 * 2;
        }
        Ok(self.base + rows * cols + rows)
    }

    fn image_count(&self, media: &MediaMetadata) -> Result<usize> {
        match media {
            MediaMetadata::Image { width, height } => self.count(*height as usize, *width as usize),
            _ => Err(MmError::unsupported("llava_next supports only images")),
        }
    }
}

/// Python's `int(round(x, 7))` for a finite `x >= 0`: truncate, but round up
/// a fraction above the decimal 0.99999995. That decimal's nearest f64 lies
/// below it with no f64 in between, so `>` against it is exact.
fn int_round7(x: f64) -> usize {
    let whole = x.trunc();
    whole as usize + usize::from(x - whole > 0.999_999_95)
}

/// HF `get_patch_output_size`: `(height, width)` that fits the pinpoint with
/// the aspect ratio kept.
fn fit_into(height: usize, width: usize, [target_h, target_w]: [usize; 2]) -> (usize, usize) {
    let scale_w = target_w as f64 / width as f64;
    let scale_h = target_h as f64 / height as f64;
    if scale_w < scale_h {
        (
            ((height as f64 * scale_w).ceil() as usize).min(target_h),
            target_w,
        )
    } else {
        (
            target_h,
            ((width as f64 * scale_h).ceil() as usize).min(target_w),
        )
    }
}

impl MmFamilyProcessor for LlavaNextProcessor {
    /// Each image keeps its own tiles: the HF processor pads them to the batch's
    /// most (`do_pad`), but the model drops that padding by `image_sizes`.
    fn engine_fields(&self, item: ProcessedItem) -> Result<Vec<EngineField>> {
        crate::engine_fields::sized_image(item)
    }

    /// `transformers.image_utils.load_image`: the EXIF orientation applied,
    /// then `convert("RGB")`.
    fn decode_image(&self, data: &[u8], limits: &DecodeLimits) -> Result<DecodedMedia> {
        let (rgb, height, width) = decode_rgb_exif_transposed(data, limits)?;
        Ok(DecodedMedia::Image { rgb, height, width })
    }

    fn num_media_tokens(&self, media: &MediaMetadata) -> Result<usize> {
        self.image_count(media)
    }

    fn layout_from_metadata(
        &self,
        input_ids: &[i32],
        media: &[MediaMetadata],
    ) -> Result<TokenLayout> {
        let counts = media
            .iter()
            .map(|item| self.image_count(item))
            .collect::<Result<Vec<_>>>()?;
        layout_by_placeholder(input_ids, self.spec.image_token_id, &counts)
    }

    fn process_item(&self, media: &DecodedMedia) -> Result<ProcessedItem> {
        let DecodedMedia::Image { rgb, height, width } = media else {
            return Err(MmError::unsupported(error_text(format_args!(
                "llava_next: expects an RGB image"
            ))));
        };
        let (height, width) = (*height, *width);
        if height.checked_mul(width).and_then(|n| n.checked_mul(3)) != Some(rgb.len()) {
            return Err(MmError::invalid_input(error_text(format_args!(
                "llava_next: rgb length does not match height * width * 3"
            ))));
        }
        let count = self.count(height, width)?;
        let tile = self.spec.shortest_edge as usize;
        let resize = |out_h, out_w| -> Result<Cow<'_, [u8]>> {
            Ok(if (out_h, out_w) == (height, width) {
                Cow::Borrowed(&rgb[..])
            } else {
                Cow::Owned(try_resize_rgb(
                    rgb,
                    height,
                    width,
                    out_h,
                    out_w,
                    self.spec.resample.into(),
                )?)
            })
        };
        let [best_h, best_w] = self.best_resolution(height, width);
        let (fit_h, fit_w) = fit_into(height, width, [best_h, best_w]);
        let fitted = resize(fit_h, fit_w)?;
        let mut canvas = zeroed::<u8>(best_h * best_w * 3)
            .map_err(|_| MmError::allocation_failed("llava_next: canvas allocation failed"))?;
        let (top, left) = ((best_h - fit_h) / 2, (best_w - fit_w) / 2);
        for (y, row) in fitted.chunks_exact(fit_w * 3).enumerate() {
            let start = ((top + y) * best_w + left) * 3;
            canvas[start..start + fit_w * 3].copy_from_slice(row);
        }
        let cols = best_w / tile;
        let tiles = 1 + (best_h / tile) * cols;
        let plane = 3 * tile * tile;
        let mut pixel_values = Vec::new();
        pixel_values
            .try_reserve_exact(tiles * plane)
            .map_err(|_| MmError::allocation_failed("llava_next: feature allocation failed"))?;
        pixel_values.resize(tiles * plane, 0.0f32);
        let (base, grid) = pixel_values.split_at_mut(plane);
        self.clip
            .pixel_values_into(&resize(tile, tile)?, tile, tile, base)?;
        let mut cut = zeroed::<u8>(tile * tile * 3)
            .map_err(|_| MmError::allocation_failed("llava_next: tile allocation failed"))?;
        for (index, out) in grid.chunks_exact_mut(plane).enumerate() {
            let (y0, x0) = (index / cols * tile, index % cols * tile);
            for (y, row) in cut.chunks_exact_mut(tile * 3).enumerate() {
                let start = ((y0 + y) * best_w + x0) * 3;
                row.copy_from_slice(&canvas[start..start + tile * 3]);
            }
            self.clip.pixel_values_into(&cut, tile, tile, out)?;
        }
        Ok(ProcessedItem {
            modality: media.modality(),
            feature_token_count: count,
            feature: Tensor {
                shape: try_vec([tiles, 3, tile, tile])?,
                data: TensorData::F32(pixel_values),
            },
            aux: try_vec([(
                try_name("image_sizes")?,
                Tensor {
                    shape: try_vec([1, 2])?,
                    data: TensorData::I64(try_vec([height as i64, width as i64])?),
                },
            )])?,
            geometry: None,
        })
    }

    fn layout(&self, input_ids: &[i32], items: &[ProcessedItem]) -> Result<TokenLayout> {
        let counts: Vec<usize> = items.iter().map(|item| item.feature_token_count).collect();
        layout_by_placeholder(input_ids, self.spec.image_token_id, &counts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// llava-hf/llava-v1.6-mistral-7b-hf.
    fn spec() -> LlavaNextSpec {
        LlavaNextSpec {
            image_token_id: 32000,
            patch_size: 14,
            num_additional_image_tokens: 1,
            vision_feature_select_strategy: FeatureSelect::Default,
            shortest_edge: 336,
            crop_size: [336, 336],
            image_grid_pinpoints: vec![
                [336, 672],
                [672, 336],
                [672, 672],
                [1008, 336],
                [336, 1008],
            ],
            image_mean: [0.481_454_66, 0.457_827_5, 0.408_210_73],
            image_std: [0.268_629_54, 0.261_302_6, 0.275_777_1],
            resample: Resampler::AtenU8,
        }
    }

    #[test]
    fn counts_follow_the_pinpoint_and_the_unpadded_grid() {
        let processor = LlavaNextProcessor::new(spec()).unwrap();
        let count = |width, height| processor.image_count(&MediaMetadata::Image { width, height });
        // (width, height) -> HF `_get_num_multimodal_tokens` (transformers 5.19.0).
        for (width, height, expected) in [
            (800, 600, 2340),
            (1, 1, 1176),
            (3080, 1, 576),
            (10, 1100, 648),
        ] {
            assert_eq!(count(width, height).unwrap(), expected, "{width}x{height}");
        }
        assert!(count(0, 5).is_err());
        assert_eq!(processor.best_resolution(1100, 10), [1008, 336]);
        assert_eq!(fit_into(1100, 10, [1008, 336]), (1008, 10));
    }

    #[test]
    fn rejects_specs_it_cannot_tile() {
        let new = |edit: fn(&mut LlavaNextSpec)| {
            let mut spec = spec();
            edit(&mut spec);
            LlavaNextProcessor::new(spec).map(|processor| processor.base)
        };
        assert!(matches!(
            new(|spec| spec.vision_feature_select_strategy = FeatureSelect::Full),
            Err(MmError::Unsupported { message, .. })
                if message == "llava_next spec: vision_feature_select_strategy must be default"
        ));
        assert!(new(|spec| spec.crop_size = [336, 224]).is_err());
        assert!(new(|spec| spec.image_grid_pinpoints = Vec::new()).is_err());
        assert!(new(|spec| spec.image_grid_pinpoints.push([336, 500])).is_err());
        assert!(new(|spec| spec.image_grid_pinpoints.push([336_000, 336_000])).is_err());
        assert!(new(|spec| spec.patch_size = 0).is_err());
        assert!(new(|spec| spec.image_token_id = -1).is_err());
    }
}
