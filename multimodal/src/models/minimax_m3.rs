// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Sizing and expansion adapted from image_processor.py and processing_minimax.py of
// MiniMaxAI/MiniMax-M3@8f110167 (Apache-2.0).

//! MiniMax-M3 images (`minimax_m3_vl`: MiniMax-M3, MiniMax-M3.1-Flash) as the
//! checkpoint's remote-code `MiniMaxVLProcessor` counts them. `load_image`
//! decodes an image with the EXIF orientation applied. The image resizes to the
//! checkpoint's `smart_resize` size on a `patch_size * merge_size` grid, and each
//! grid cell is one `]<]image[>[` token between the start and end of image tokens.
//! The family plans token counts and layout only; it has no pixel path.

use crate::image::decode::{DecodeLimits, decode_rgb_exif_transposed};
use crate::processor::{
    Capabilities, DecodedMedia, ExpansionPart, MediaMetadata, MmFamilyProcessor, ProcessedItem,
    TokenLayout,
};
use crate::token_layout::layout_by_placeholder_with;
use crate::{MmError, Result};

/// `smart_resize`'s `min_pixels`: `_preprocess` passes no value, so the
/// default `4 * 28 * 28` holds for every factor.
const MIN_PIXELS: u64 = 4 * 28 * 28;
const MAX_RATIO: f64 = 200.0;

/// Resolved processor params; [`crate::registry::spec_from_model_dir`] fills
/// them from the checkpoint as `MiniMaxVLProcessor` does.
#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct MiniMaxM3Spec {
    /// `]<]image[>[`: the placeholder of each image and of every feature position.
    pub image_token_id: i32,
    /// `]<]start of image[>[`, before each image's feature positions.
    pub image_start_token_id: i32,
    /// `]<]end of image[>[`, after each image's feature positions.
    pub image_end_token_id: i32,
    pub patch_size: u32,
    pub merge_size: u32,
    /// The area bound of `smart_resize`.
    pub max_pixels: u64,
}

/// ```
/// use dynamo_multimodal::{Result, registry, token_layout};
/// use dynamo_multimodal::processor::MediaMetadata;
/// # fn main() -> Result<()> {
/// let family = registry::processor_from_spec(r#"{
///     "family": "minimax_m3", "image_token_id": 200025, "image_start_token_id": 200029,
///     "image_end_token_id": 200030, "patch_size": 14, "merge_size": 2, "max_pixels": 451584
/// }"#)?;
/// // 300x200 resizes to 308x196: 11 by 7 cells, and the start and end tokens.
/// let media = [MediaMetadata::Image { width: 300, height: 200 }];
/// assert_eq!(family.num_media_tokens(&media[0])?, 77 + 2);
/// let ids = [1, 200025, 2];
/// let layout = family.layout_from_metadata(&ids, &media)?;
/// let expanded = token_layout::apply_layout(&ids, &layout, &[77], 128)?;
/// assert_eq!(expanded.input_ids[..3], [1, 200029, 200025]);
/// assert_eq!(expanded.input_ids[78..], [200025, 200030, 2]);
/// # Ok(())
/// # }
/// ```
pub struct MiniMaxM3Processor {
    spec: MiniMaxM3Spec,
}

impl MiniMaxM3Processor {
    pub fn new(spec: MiniMaxM3Spec) -> Result<Self> {
        let ids = [
            spec.image_token_id,
            spec.image_start_token_id,
            spec.image_end_token_id,
        ];
        if ids.iter().any(|id| *id < 0) || ids[0] == ids[1] || ids[0] == ids[2] || ids[1] == ids[2]
        {
            return Err(MmError::invalid_input(
                "minimax_m3 spec: token ids must be nonnegative and distinct",
            ));
        }
        if spec.patch_size == 0
            || spec.merge_size == 0
            || spec.patch_size.checked_mul(spec.merge_size).is_none()
        {
            return Err(MmError::invalid_input(
                "minimax_m3 spec: patch_size and merge_size must be positive and fit in u32",
            ));
        }
        if spec.max_pixels == 0 {
            return Err(MmError::invalid_input(
                "minimax_m3 spec: max_pixels must be positive",
            ));
        }
        Ok(Self { spec })
    }

    /// The image's grid `(rows, columns)` of `patch_size * merge_size` cells at the
    /// size that the checkpoint's `smart_resize` gives it.
    fn grid(&self, height: u32, width: u32) -> Result<(u64, u64)> {
        if height == 0 || width == 0 {
            return Err(MmError::invalid_input(
                "minimax_m3: image has a side of 0 pixels",
            ));
        }
        // Python divides the exact integer area; an f64 holds it exactly only up to 2^53.
        let area = u64::from(height) * u64::from(width);
        if area > 1 << f64::MANTISSA_DIGITS {
            return Err(MmError::limit_exceeded(
                "minimax_m3: image area exceeds 2^53 pixels",
            ));
        }
        let (h, w) = (f64::from(height), f64::from(width));
        let ratio = h.max(w) / h.min(w);
        if ratio > MAX_RATIO {
            return Err(MmError::invalid_input(format!(
                "minimax_m3: absolute aspect ratio must be smaller than 200, got {ratio}"
            )));
        }
        let factor = u64::from(self.spec.patch_size * self.spec.merge_size);
        let f = factor as f64;
        // Unlike transformers' Qwen2-VL rule, the first rounding keeps at least one
        // cell and the area-bound branch does not.
        let mut h_bar = factor.max((h / f).round_ties_even() as u64 * factor);
        let mut w_bar = factor.max((w / f).round_ties_even() as u64 * factor);
        let pixels = u128::from(h_bar) * u128::from(w_bar);
        if pixels > u128::from(self.spec.max_pixels) {
            let beta = (area as f64 / self.spec.max_pixels as f64).sqrt();
            h_bar = (h / beta / f).floor() as u64 * factor;
            w_bar = (w / beta / f).floor() as u64 * factor;
        } else if pixels < u128::from(MIN_PIXELS) {
            let beta = (MIN_PIXELS as f64 / area as f64).sqrt();
            h_bar = (h * beta / f).ceil() as u64 * factor;
            w_bar = (w * beta / f).ceil() as u64 * factor;
        }
        if h_bar == 0 || w_bar == 0 {
            return Err(MmError::invalid_input(format!(
                "minimax_m3: max_pixels {} resizes {width}x{height} to a side of 0 pixels",
                self.spec.max_pixels
            )));
        }
        Ok((h_bar / factor, w_bar / factor))
    }

    /// The image's `]<]image[>[` tokens: one per grid cell.
    fn features(&self, media: &MediaMetadata) -> Result<usize> {
        let MediaMetadata::Image { width, height } = *media else {
            return Err(MmError::unsupported("minimax_m3 supports only images"));
        };
        let (rows, columns) = self.grid(height, width)?;
        usize::try_from(rows * columns)
            .ok()
            .filter(|cells| cells.checked_add(2).is_some())
            .ok_or_else(|| MmError::limit_exceeded("minimax_m3: token count exceeds usize"))
    }
}

impl MmFamilyProcessor for MiniMaxM3Processor {
    fn capabilities(&self) -> Capabilities {
        Capabilities::default().counts_only()
    }

    /// `transformers.image_utils.load_image`: the EXIF orientation applied,
    /// then `convert("RGB")`.
    fn decode_image(&self, data: &[u8], limits: &DecodeLimits) -> Result<DecodedMedia> {
        let (rgb, height, width) = decode_rgb_exif_transposed(data, limits)?;
        Ok(DecodedMedia::Image { rgb, height, width })
    }

    fn num_media_tokens(&self, media: &MediaMetadata) -> Result<usize> {
        Ok(self.features(media)? + 2)
    }

    fn layout_from_metadata(
        &self,
        input_ids: &[i32],
        media: &[MediaMetadata],
    ) -> Result<TokenLayout> {
        let spec = &self.spec;
        layout_by_placeholder_with(input_ids, spec.image_token_id, media.len(), |item| {
            Ok(vec![
                ExpansionPart::Literal(vec![spec.image_start_token_id]),
                ExpansionPart::Feature {
                    id: spec.image_token_id,
                    n: self.features(&media[item])?,
                },
                ExpansionPart::Literal(vec![spec.image_end_token_id]),
            ])
        })
    }

    fn process_item(&self, _media: &DecodedMedia) -> Result<ProcessedItem> {
        Err(MmError::unsupported(
            "minimax_m3 pixel preprocessing is not implemented; use metadata-only planning",
        ))
    }

    fn layout(&self, _input_ids: &[i32], _items: &[ProcessedItem]) -> Result<TokenLayout> {
        Err(MmError::unsupported(
            "minimax_m3 processed-item layout is not implemented; use layout_from_metadata",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn family(max_pixels: u64) -> MiniMaxM3Processor {
        MiniMaxM3Processor::new(MiniMaxM3Spec {
            image_token_id: 200025,
            image_start_token_id: 200029,
            image_end_token_id: 200030,
            patch_size: 14,
            merge_size: 2,
            max_pixels,
        })
        .unwrap()
    }

    fn grid(max_pixels: u64, width: u32, height: u32) -> Result<(u64, u64)> {
        family(max_pixels).grid(height, width)
    }

    #[test]
    fn refuses_empty_sides_and_huge_areas() {
        for (width, height) in [(0, 40), (40, 0)] {
            assert!(matches!(
                grid(451584, width, height),
                Err(MmError::InvalidInput { .. })
            ));
        }
        assert!(matches!(
            grid(451584, 100_000_000, 100_000_000),
            Err(MmError::LimitExceeded { .. })
        ));
    }

    #[test]
    fn refuses_bad_specs() {
        let spec = family(1).spec;
        for bad in [
            MiniMaxM3Spec {
                image_start_token_id: -1,
                ..spec.clone()
            },
            MiniMaxM3Spec {
                image_start_token_id: spec.image_token_id,
                ..spec.clone()
            },
            MiniMaxM3Spec {
                merge_size: 0,
                ..spec.clone()
            },
            MiniMaxM3Spec {
                patch_size: u32::MAX,
                ..spec.clone()
            },
            MiniMaxM3Spec {
                max_pixels: 0,
                ..spec.clone()
            },
        ] {
            assert!(matches!(
                MiniMaxM3Processor::new(bad),
                Err(MmError::InvalidInput { .. })
            ));
        }
    }
}
