// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Sizing adapted from sgl-project/sglang
// `python/sglang/srt/multimodal/processors/muse_spark_omni.py` (Apache-2.0).

//! Muse Spark Omni images (`muse_spark`) as SGLang's
//! `MuseSpark1xOmniMultimodalProcessor` runs them on the CPU. Fit the image
//! to a grid of `patch_size * merge_size` pixel cells, one token per cell,
//! within `[min_image_tokens, max_image_tokens]`; resize with Pillow's
//! Lanczos; normalize to planar `[3, H, W]`; and expand each `<|patch|>` into
//! `<|image_start|>`, one `<|patch|>` per cell, `<|image_end|>`.
//!
//! Transformers has no `MuseSparkProcessor`. Its `MuseGlimmerImageProcessor`,
//! which the checkpoint names, fits without the token minimum and with another
//! fallback, so SGLang's processor is the reference. A prompt with an
//! expanded `<|image_start|>` span or SGLang's raw `<image>` text
//! placeholder, both of which SGLang accepts, is refused.

use crate::image::resize::{Filter, Resample, resize_rgb};
use crate::models::qwen_vl::{Resampler, normalize_lut};
use crate::processor::{
    DecodedMedia, ExpansionPart, Geometry, MediaMetadata, MmFamilyProcessor, ProcessedItem,
    Segment, Tensor, TensorData, TokenLayout,
};
use crate::token_layout::layout_by_placeholder;
use crate::{MmError, Result, execution};

/// Resolved processor params: the ids from `tokenizer.json`, the cell size
/// from `config.json` `vision_config`, and the bounds and normalization of
/// SGLang's `PreprocessConfig`.
#[derive(Clone, Debug, PartialEq, serde::Deserialize)]
pub struct MuseSparkSpec {
    /// `<|patch|>`: the chat-template placeholder and every feature position.
    pub image_token_id: i32,
    /// `<|image_start|>`: opens each expanded image.
    pub image_start_token_id: i32,
    /// `<|image_end|>`: closes each expanded image.
    pub image_end_token_id: i32,
    pub patch_size: u32,
    pub merge_size: u32,
    pub min_image_tokens: u32,
    pub max_image_tokens: u32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
}

/// Muse Spark Omni image processor: SGLang's pixels and prompt layout.
///
/// ```
/// use dynamo_multimodal::{Result, registry, token_layout};
/// use dynamo_multimodal::processor::MediaMetadata;
/// # fn main() -> Result<()> {
/// let family = registry::processor_from_spec(r#"{
///     "family": "muse_spark", "image_token_id": 200092, "image_start_token_id": 200080,
///     "image_end_token_id": 200081, "patch_size": 14, "merge_size": 2,
///     "min_image_tokens": 1, "max_image_tokens": 4096,
///     "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]
/// }"#)?;
/// // 100x76 pixels: a 3x4 grid of 28-pixel cells, 12 tokens.
/// let media = [MediaMetadata::Image { width: 100, height: 76 }];
/// // The chat template writes one <|patch|> per image.
/// let ids = [9, 200092, 10];
/// assert_eq!(family.num_media_tokens(&media[0])?, 14);
/// let layout = family.layout_from_metadata(&ids, &media)?;
/// let expanded = token_layout::apply_layout(&ids, &layout, &[12], 64)?;
/// assert_eq!(expanded.input_ids.len(), 2 + 14);
/// assert_eq!(expanded.input_ids[1], 200080);
/// assert_eq!(expanded.input_ids[14], 200081);
/// assert_eq!(expanded.feature_ranges[0], [2..14]);
/// # Ok(())
/// # }
/// ```
pub struct MuseSparkProcessor {
    spec: MuseSparkSpec,
    /// `patch_size * merge_size`: pixels per token side.
    cell: u32,
    lut: [[f32; 256]; 3],
}

impl MuseSparkProcessor {
    pub fn new(spec: MuseSparkSpec) -> Result<Self> {
        let cell = spec
            .patch_size
            .checked_mul(spec.merge_size)
            .filter(|cell| *cell > 0)
            .ok_or_else(|| {
                MmError::invalid_input(
                    "muse_spark spec: patch_size and merge_size must be positive, and their \
                     product must fit u32",
                )
            })?;
        if spec.min_image_tokens == 0 || spec.min_image_tokens > spec.max_image_tokens {
            return Err(MmError::invalid_input(
                "muse_spark spec: needs 1 <= min_image_tokens <= max_image_tokens",
            ));
        }
        let ids = [
            spec.image_token_id,
            spec.image_start_token_id,
            spec.image_end_token_id,
        ];
        if ids.iter().any(|id| *id < 0) || ids[0] == ids[1] || ids[0] == ids[2] || ids[1] == ids[2]
        {
            return Err(MmError::invalid_input(
                "muse_spark spec: the three image token ids must be nonnegative and distinct",
            ));
        }
        if (spec.image_std.iter()).any(|std| !std.is_finite() || *std <= 0.0) {
            return Err(MmError::invalid_input(
                "muse_spark spec: image_std values must be finite and positive",
            ));
        }
        if spec.image_mean.iter().any(|mean| !mean.is_finite()) {
            return Err(MmError::invalid_input(
                "muse_spark spec: image_mean values must be finite",
            ));
        }
        // SGLang's lookup: `(v / 255 - mean) / std` in float32.
        let lut = core::array::from_fn(|c| {
            normalize_lut(Resampler::Pil, spec.image_mean[c], spec.image_std[c])
        });
        Ok(Self { spec, cell, lut })
    }

    /// `(rows, cols)` of tokens: SGLang's `find_resize_target` in units of
    /// `patch_size * merge_size` pixels.
    pub fn grid(&self, width: u32, height: u32) -> Result<(u32, u32)> {
        if width == 0 || height == 0 {
            return Err(MmError::invalid_input(format!(
                "muse_spark: a {width}x{height} image has no pixels"
            )));
        }
        let (min, max) = (
            f64::from(self.spec.min_image_tokens),
            f64::from(self.spec.max_image_tokens),
        );
        let cell = f64::from(self.cell);
        let (mut ideal_h, mut ideal_w) = (f64::from(height) / cell, f64::from(width) / cell);
        let aspect = ideal_w / ideal_h;
        if ideal_h * ideal_w > max {
            ideal_h = (max / aspect).sqrt();
            ideal_w = ideal_h * aspect;
        } else if ideal_h * ideal_w < min {
            ideal_h = (min / aspect).sqrt();
            ideal_w = ideal_h * aspect;
        }
        let image_aspect = f64::from(height) / f64::from(width);
        let distortion =
            |&(rows, cols): &(u64, u64)| (rows as f64 / cols as f64 - image_aspect).abs();
        let (floor_h, floor_w) = (ideal_h.floor() as u64, ideal_w.floor() as u64);
        let (ceil_h, ceil_w) = (ideal_h.ceil() as u64, ideal_w.ceil() as u64);
        let fit = cpython_set_order([
            (floor_h, floor_w),
            (floor_h, ceil_w),
            (ceil_h, floor_w),
            (ceil_h, ceil_w),
        ])
        .into_iter()
        .filter(|&(rows, cols)| {
            rows > 0 && cols > 0 && (min..=max).contains(&((rows * cols) as f64))
        })
        // `min_by` keeps the first of equal elements, as Python's `min` does.
        .min_by(|a, b| distortion(a).total_cmp(&distortion(b)));
        let (rows, cols) = match fit {
            Some(fit) => fit,
            None => self.least_distance_fit(ideal_h, ideal_w),
        };
        Ok((rows as u32, cols as u32))
    }

    /// SGLang's `_least_distance_fit`: the grid within the bounds nearest to
    /// the ideal one, for when no rounding of it fits.
    fn least_distance_fit(&self, ideal_h: f64, ideal_w: f64) -> (u64, u64) {
        let (min, max) = (self.spec.min_image_tokens, self.spec.max_image_tokens);
        let mut best: Option<(f64, u64, u64)> = None;
        for rows in 1..=max {
            let lower = (f64::from(min) / f64::from(rows)).ceil();
            let upper = (f64::from(max) / f64::from(rows)).floor();
            if lower > upper {
                continue;
            }
            let cols = ideal_w.round_ties_even().max(lower).min(upper);
            let distance = (f64::from(rows) - ideal_h).powi(2) + (cols - ideal_w).powi(2);
            if best.is_none_or(|(least, ..)| distance < least) {
                best = Some((distance, u64::from(rows), cols as u64));
            }
        }
        // `new` checks min <= max, so one row always fits.
        let (_, rows, cols) = best.expect("one row fits the token bounds");
        (rows, cols)
    }

    fn image_grid(&self, media: &MediaMetadata) -> Result<(u32, u32)> {
        let MediaMetadata::Image { width, height } = *media else {
            return Err(MmError::unsupported("muse_spark supports only images"));
        };
        self.grid(width, height)
    }

    fn expand(&self, input_ids: &[i32], tokens: &[usize]) -> Result<TokenLayout> {
        let (start, end) = (self.spec.image_start_token_id, self.spec.image_end_token_id);
        if input_ids.iter().any(|id| *id == start || *id == end) {
            return Err(MmError::invalid_input(
                "muse_spark: the prompt holds an expanded image span; send one <|patch|> per image",
            ));
        }
        let image = self.spec.image_token_id;
        let mut layout = layout_by_placeholder(input_ids, image, tokens)?;
        for segment in &mut layout.segments {
            if let Segment::Media {
                item, expansion, ..
            } = segment
            {
                *expansion = vec![
                    ExpansionPart::Literal(vec![start]),
                    ExpansionPart::Feature {
                        id: image,
                        n: tokens[*item],
                    },
                    ExpansionPart::Literal(vec![end]),
                ];
            }
        }
        Ok(layout)
    }
}

/// The iteration order of `set(items)` in CPython 3.8 and later, for small
/// nonnegative int pairs: SGLang picks the first of equally distorted grids in
/// this order, and `(n, n)` ties `(n + 1, n + 1)` whenever both fit.
fn cpython_set_order(items: [(u64, u64); 4]) -> Vec<(u64, u64)> {
    const PRIME_1: u64 = 11_400_714_785_074_694_791;
    const PRIME_2: u64 = 14_029_467_366_897_019_727;
    const PRIME_5: u64 = 2_870_177_450_012_600_261;
    // `tuplehash` over two ints, whose hash is the int itself below 2**61 - 1.
    let hash = |(a, b): (u64, u64)| {
        let mut acc = PRIME_5;
        for lane in [a, b] {
            acc = acc.wrapping_add(lane.wrapping_mul(PRIME_2)).rotate_left(31);
            acc = acc.wrapping_mul(PRIME_1);
        }
        match acc.wrapping_add(2 ^ PRIME_5 ^ 3_527_539) {
            u64::MAX => 1_546_275_796,
            acc => acc,
        }
    };
    // A fresh set has 8 slots; 4 keys stay below its resize threshold. With
    // 8 slots `set_add_entry` never probes linearly, only by perturbation.
    let mut table: [Option<(u64, u64)>; 8] = [None; 8];
    for item in items {
        if table.contains(&Some(item)) {
            continue;
        }
        let mut perturb = hash(item);
        let mut slot = (perturb & 7) as usize;
        while table[slot].is_some() {
            perturb >>= 5;
            slot = (slot
                .wrapping_mul(5)
                .wrapping_add(1)
                .wrapping_add(perturb as usize))
                & 7;
        }
        table[slot] = Some(item);
    }
    table.into_iter().flatten().collect()
}

impl MmFamilyProcessor for MuseSparkProcessor {
    /// The span `tokens + 2`: the `<|image_start|>` and `<|image_end|>`
    /// around one `<|patch|>` per cell.
    fn num_media_tokens(&self, media: &MediaMetadata) -> Result<usize> {
        let (rows, cols) = self.image_grid(media)?;
        Ok(rows as usize * cols as usize + 2)
    }

    fn layout_from_metadata(
        &self,
        input_ids: &[i32],
        media: &[MediaMetadata],
    ) -> Result<TokenLayout> {
        let tokens = (media.iter())
            .map(|item| {
                let (rows, cols) = self.image_grid(item)?;
                Ok(rows as usize * cols as usize)
            })
            .collect::<Result<Vec<_>>>()?;
        self.expand(input_ids, &tokens)
    }

    fn process_item(&self, media: &DecodedMedia) -> Result<ProcessedItem> {
        let DecodedMedia::Image { rgb, height, width } = media else {
            return Err(MmError::unsupported("muse_spark: expects an RGB image"));
        };
        let (h, w) = (*height, *width);
        if h.checked_mul(w).and_then(|n| n.checked_mul(3)) != Some(rgb.len()) {
            return Err(MmError::invalid_input(
                "muse_spark: rgb length does not match height * width * 3",
            ));
        }
        let side = |n: usize| {
            u32::try_from(n).map_err(|_| MmError::limit_exceeded("muse_spark: side exceeds u32"))
        };
        let (rows, cols) = self.grid(side(w)?, side(h)?)?;
        let cell = self.cell as usize;
        let (th, tw) = (rows as usize * cell, cols as usize * cell);
        let plane = th
            .checked_mul(tw)
            .filter(|plane| plane.checked_mul(3).is_some())
            .ok_or_else(|| MmError::limit_exceeded("muse_spark: feature size overflows usize"))?;
        let mut pixel_values = Vec::new();
        pixel_values
            .try_reserve_exact(3 * plane)
            .map_err(|_| MmError::limit_exceeded("muse_spark: feature allocation failed"))?;
        pixel_values.resize(3 * plane, 0.0f32);
        let resized;
        let data = if (th, tw) != (h, w) {
            resized = resize_rgb(rgb, h, w, th, tw, Resample::Pil(Filter::Lanczos));
            &resized
        } else {
            rgb.as_slice()
        };
        execution::for_chunks_mut(&mut pixel_values, plane, |c, channel| {
            for (value, pixel) in channel.iter_mut().zip(data.chunks_exact(3)) {
                *value = self.lut[c][pixel[c] as usize];
            }
        });
        Ok(ProcessedItem {
            modality: media.modality(),
            feature_token_count: rows as usize * cols as usize,
            feature: Tensor {
                shape: vec![3, th, tw],
                data: TensorData::F32(pixel_values),
            },
            aux: Vec::new(),
            geometry: Some(Geometry::Grid([1, rows, cols])),
        })
    }

    fn layout(&self, input_ids: &[i32], items: &[ProcessedItem]) -> Result<TokenLayout> {
        let tokens: Vec<usize> = items.iter().map(|item| item.feature_token_count).collect();
        self.expand(input_ids, &tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4, as SGLang resolves it.
    fn spec() -> MuseSparkSpec {
        MuseSparkSpec {
            image_token_id: 200_092,
            image_start_token_id: 200_080,
            image_end_token_id: 200_081,
            patch_size: 14,
            merge_size: 2,
            min_image_tokens: 1,
            max_image_tokens: 4096,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
        }
    }

    #[test]
    fn rejects_invalid_specs() {
        let invalid = |edit: fn(&mut MuseSparkSpec)| {
            let mut spec = spec();
            edit(&mut spec);
            assert!(matches!(
                MuseSparkProcessor::new(spec),
                Err(MmError::InvalidInput { .. })
            ));
        };
        invalid(|spec| spec.patch_size = 0);
        invalid(|spec| spec.merge_size = u32::MAX);
        invalid(|spec| spec.min_image_tokens = 0);
        invalid(|spec| spec.min_image_tokens = 4097);
        invalid(|spec| spec.image_token_id = -1);
        invalid(|spec| spec.image_start_token_id = 200_092);
        invalid(|spec| spec.image_end_token_id = 200_080);
        invalid(|spec| spec.image_std[1] = 0.0);
        invalid(|spec| spec.image_mean[0] = f32::NAN);
    }

    /// `list(set(itertools.product((fh, fh + 1), (fw, fw + 1))))` in CPython 3.12.
    #[test]
    fn set_order_matches_cpython() {
        let product = |h: u64, w: u64| [(h, w), (h, w + 1), (h + 1, w), (h + 1, w + 1)];
        assert_eq!(
            cpython_set_order(product(1, 1)),
            [(1, 1), (1, 2), (2, 1), (2, 2)]
        );
        assert_eq!(
            cpython_set_order(product(2, 2)),
            [(2, 3), (3, 2), (3, 3), (2, 2)]
        );
        assert_eq!(cpython_set_order([(5, 7); 4]), [(5, 7)]);
    }

    #[test]
    fn refuses_an_expanded_span() {
        let family = MuseSparkProcessor::new(spec()).unwrap();
        let image = MediaMetadata::Image {
            width: 28,
            height: 28,
        };
        let ids = [200_080, 200_092, 200_081];
        assert!(matches!(
            family.layout_from_metadata(&ids, &[image]),
            Err(MmError::InvalidInput { .. })
        ));
    }
}
