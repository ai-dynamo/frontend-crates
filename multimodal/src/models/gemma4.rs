// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Resize, patch layout and expansion adapted from transformers' image_processing_gemma4.py,
// image_processing_gemma4_unified.py and processing_gemma4.py (Apache-2.0), v5.19.0.

//! Gemma 4 images as transformers' `Gemma4Processor` and `Gemma4UnifiedProcessor`
//! run them. `load_image` decodes with the EXIF orientation applied. The image
//! keeps its aspect ratio and resizes to the largest size within the patch
//! budget whose sides are whole pooling windows. The values rescale to
//! `[0, 1]` with no normalize. The patches follow in row order, zero-padded to
//! a fixed count, and `image_position_ids` holds the `(x, y)` of each patch,
//! padded with -1. Each `<|image|>` expands to `<|image>`, one `<|image|>` per
//! pooling window, and `<image|>`.

use std::borrow::Cow;

use crate::image::decode::{DecodeLimits, decode_rgb_exif_transposed};
use crate::image::resize::try_resize_rgb;
use crate::image::try_filled;
use crate::models::qwen_vl::Resampler;
use crate::processor::{
    DecodedMedia, ExpansionPart, MediaMetadata, MmFamilyProcessor, ProcessedItem, Tensor,
    TensorData, TokenLayout,
};
use crate::token_layout::layout_by_placeholder_with;
use crate::{MmError, Result};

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
    /// pooling windows, the largest within `max_soft_tokens` windows. A side
    /// that rounds to no window gets one, and the other side the ratio of the
    /// sides in whole windows, capped at `max_soft_tokens` windows.
    fn target(&self, height: usize, width: usize) -> Result<(usize, usize)> {
        if height == 0 || width == 0 {
            return Err(MmError::invalid_input(
                "gemma4: image sides must be positive",
            ));
        }
        let (window, windows) = (self.window, self.spec.max_soft_tokens as usize);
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
            return Err(MmError::unsupported("gemma4 supports only images"));
        };
        let (th, tw) = self.target(height as usize, width as usize)?;
        Ok(th / self.window * (tw / self.window))
    }

    fn expand(
        &self,
        input_ids: &[i32],
        items: usize,
        tokens: impl Fn(usize) -> Result<usize>,
    ) -> Result<TokenLayout> {
        let spec = &self.spec;
        layout_by_placeholder_with(input_ids, spec.image_token_id, items, |item| {
            Ok(vec![
                ExpansionPart::Literal(vec![spec.boi_token_id]),
                ExpansionPart::Feature {
                    id: spec.image_token_id,
                    n: tokens(item)?,
                },
                ExpansionPart::Literal(vec![spec.eoi_token_id]),
            ])
        })
    }
}

impl MmFamilyProcessor for Gemma4Processor {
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

    fn layout_from_metadata(
        &self,
        input_ids: &[i32],
        media: &[MediaMetadata],
    ) -> Result<TokenLayout> {
        self.expand(input_ids, media.len(), |item| {
            self.soft_tokens(&media[item])
        })
    }

    fn process_item(&self, media: &DecodedMedia) -> Result<ProcessedItem> {
        let DecodedMedia::Image { rgb, height, width } = media else {
            return Err(MmError::unsupported("gemma4: expects an RGB image"));
        };
        let (h, w) = (*height, *width);
        if h.checked_mul(w).and_then(|n| n.checked_mul(3)) != Some(rgb.len()) {
            return Err(MmError::invalid_input(
                "gemma4: rgb length does not match height * width * 3",
            ));
        }
        let (th, tw) = self.target(h, w)?;
        // `patches_merge` packs each window's patches in pixel order, which is
        // the window patchified whole.
        let patch = if self.spec.merge_patches {
            self.window
        } else {
            self.spec.patch_size as usize
        };
        let rows = self.spec.max_soft_tokens as usize * (self.window / patch).pow(2);
        let line = patch * 3;
        // Before the resize: a spec, not an image, sets these sizes.
        let failed = "gemma4: feature allocation failed";
        let mut values = try_filled(rows.checked_mul(patch * line), 0f32, failed)?;
        let mut positions = try_filled(rows.checked_mul(2), -1i64, failed)?;
        let resized = if (th, tw) == (h, w) {
            Cow::Borrowed(&rgb[..])
        } else {
            Cow::Owned(try_resize_rgb(
                rgb,
                h,
                w,
                th,
                tw,
                self.spec.resample.into(),
            )?)
        };
        let (grid_h, grid_w) = (th / patch, tw / patch);
        for (row, (out, xy)) in (values.chunks_exact_mut(patch * line))
            .zip(positions.chunks_exact_mut(2))
            .take(grid_h * grid_w)
            .enumerate()
        {
            let (y, x) = (row / grid_w, row % grid_w);
            for (dy, out) in out.chunks_exact_mut(line).enumerate() {
                let start = ((y * patch + dy) * tw + x * patch) * 3;
                for (value, byte) in out.iter_mut().zip(&resized[start..start + line]) {
                    *value = self.lut[*byte as usize];
                }
            }
            xy.copy_from_slice(&[x as i64, y as i64]);
        }
        let windows = th / self.window * (tw / self.window);
        Ok(ProcessedItem {
            modality: media.modality(),
            feature_token_count: windows,
            feature: Tensor {
                shape: vec![1, rows, patch * line],
                data: TensorData::F32(values),
            },
            aux: vec![(
                "image_position_ids".to_string(),
                Tensor {
                    shape: vec![1, rows, 2],
                    data: TensorData::I64(positions),
                },
            )],
            geometry: None,
        })
    }

    fn layout(&self, input_ids: &[i32], items: &[ProcessedItem]) -> Result<TokenLayout> {
        self.expand(input_ids, items.len(), |item| {
            Ok(items[item].feature_token_count)
        })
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
}
