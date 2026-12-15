// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Kimi-K2.5 and K2.6 (MoonViT) images, as the checkpoint's
//! `kimi_k25_vision_processing.py` and `media_utils.py` give them on Pillow
//! 12.3: PIL decode with `convert("RGB")` and no EXIF transpose, NaViT sizing,
//! PIL bicubic resize, zero pad, numpy's f64-through normalize, and patchify
//! to `(n_patches, 3, ps, ps)`. K2.6 ships the same processor files.
//!
//! The chat template writes `<|media_begin|>image<|media_content|>`, one
//! `<|media_pad|>` and `<|media_end|>` per image, and the model repeats the
//! pad once per feature token, so the expansion is the pad run alone.

use crate::engine_fields::EngineField;
use crate::image::decode::{DecodeLimits, decode_native, decode_native_exif_transposed};
use crate::image::resize::{self, Filter, Resample};
use crate::models::moonvit::{Navit, NavitPlan};
use crate::processor::{
    DecodedMedia, Geometry, MediaMetadata, MmFamilyProcessor, ProcessedItem, TokenLayout,
};
use crate::{MmError, Result, token_layout};

/// The `media_proc_cfg` image knobs and the pad token id.
#[derive(Clone, Debug, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct KimiK25Spec {
    pub image_token_id: i32,
    pub patch_size: u32,
    pub merge_kernel_size: u32,
    pub in_patch_limit: u64,
    pub patch_limit_on_one_side: u32,
    pub image_mean: [f64; 3],
    pub image_std: [f64; 3],
    /// Must be null: a fixed token count is not mirrored.
    #[serde(default)]
    pub fixed_output_tokens: Option<u64>,
    /// Decode with the EXIF orientation applied before `convert("RGB")`, as a
    /// loader that transposes before the processor runs.
    #[serde(default)]
    pub exif_transpose: bool,
}

impl KimiK25Spec {
    pub(crate) fn validate(&self) -> Result<()> {
        self.navit().map(drop)
    }

    fn navit(&self) -> Result<Navit> {
        if self.fixed_output_tokens.is_some() {
            return Err(MmError::unsupported(
                "kimi_k25 spec: fixed_output_tokens is not mirrored",
            ));
        }
        Navit::new(
            "kimi_k25",
            self.patch_size,
            self.merge_kernel_size,
            self.in_patch_limit,
            self.patch_limit_on_one_side,
            self.image_mean,
            self.image_std,
        )
    }
}

pub struct KimiK25Processor {
    image_token_id: i32,
    exif_transpose: bool,
    navit: Navit,
}

impl KimiK25Processor {
    pub fn new(spec: KimiK25Spec) -> Result<Self> {
        Ok(Self {
            navit: spec.navit()?,
            image_token_id: spec.image_token_id,
            exif_transpose: spec.exif_transpose,
        })
    }

    /// `navit_resize_image` from the source size alone.
    pub fn plan(&self, width: u32, height: u32) -> Result<NavitPlan> {
        self.navit.plan(width, height)
    }

    fn expand(&self, input_ids: &[i32], counts: &[usize]) -> Result<TokenLayout> {
        token_layout::layout_by_placeholder(input_ids, self.image_token_id, counts)
    }
}

impl MmFamilyProcessor for KimiK25Processor {
    fn engine_fields(&self, item: ProcessedItem) -> Result<Vec<EngineField>> {
        super::moonvit::engine_fields(item, "grid_thws")
    }

    /// `Image.open(...).convert("RGB")`: the native decode with its alpha
    /// dropped, so the forms known to decode otherwise than Pillow are refused.
    fn decode_image(&self, data: &[u8], limits: &DecodeLimits) -> Result<DecodedMedia> {
        let image = if self.exif_transpose {
            decode_native_exif_transposed(data, limits)?
        } else {
            decode_native(data, limits)?
        };
        let rgb = if image.alpha {
            image
                .pixels
                .chunks_exact(4)
                .flat_map(|pixel| [pixel[0], pixel[1], pixel[2]])
                .collect()
        } else {
            image.pixels
        };
        Ok(DecodedMedia::Image {
            rgb,
            height: image.height,
            width: image.width,
        })
    }

    fn num_media_tokens(&self, media: &MediaMetadata) -> Result<usize> {
        let MediaMetadata::Image { width, height } = *media else {
            return Err(MmError::unsupported("kimi_k25 supports only images"));
        };
        Ok(self.plan(width, height)?.num_tokens)
    }

    fn layout_from_metadata(
        &self,
        input_ids: &[i32],
        media: &[MediaMetadata],
    ) -> Result<TokenLayout> {
        let counts = media
            .iter()
            .map(|item| self.num_media_tokens(item))
            .collect::<Result<Vec<_>>>()?;
        self.expand(input_ids, &counts)
    }

    fn process_item(&self, media: &DecodedMedia) -> Result<ProcessedItem> {
        let DecodedMedia::Image { rgb, height, width } = media else {
            return Err(MmError::unsupported("kimi_k25 supports only RGB images"));
        };
        let (h, w) = (*height, *width);
        if h.checked_mul(w).and_then(|n| n.checked_mul(3)) != Some(rgb.len()) {
            return Err(MmError::invalid_input(
                "kimi_k25: pixel length does not match height * width * 3",
            ));
        }
        let (width, height) = (self.navit.side(w)?, self.navit.side(h)?);
        let plan = self.plan(width, height)?;
        let (nh, nw) = (plan.new_height as usize, plan.new_width as usize);
        if (nh, nw) == (h, w) {
            return self.navit.item(rgb, &plan, width, height, "grid_thws");
        }
        let resized = resize::try_resize_rgb(rgb, h, w, nh, nw, Resample::Pil(Filter::Bicubic))?;
        self.navit.item(&resized, &plan, width, height, "grid_thws")
    }

    fn layout(&self, input_ids: &[i32], items: &[ProcessedItem]) -> Result<TokenLayout> {
        let counts = items
            .iter()
            .map(|item| match item.geometry {
                Some(Geometry::SourceSize { .. }) => Ok(item.feature_token_count),
                _ => Err(MmError::invalid_input(
                    "kimi_k25: item is not a Kimi-K2.5 image",
                )),
            })
            .collect::<Result<Vec<_>>>()?;
        self.expand(input_ids, &counts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::processor::Segment;

    fn spec() -> KimiK25Spec {
        KimiK25Spec {
            image_token_id: 163605,
            patch_size: 14,
            merge_kernel_size: 2,
            in_patch_limit: 16384,
            patch_limit_on_one_side: 512,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
            fixed_output_tokens: None,
            exif_transpose: false,
        }
    }

    /// `media_utils.navit_resize_image` of the checkpoint at its 16384-patch
    /// budget, as `(new_width, new_height, pad_width, pad_height, num_tokens)`.
    #[test]
    fn plan_matches_navit_resize_image() {
        for (width, height, expected) in [
            (1, 1, (1, 1, 27, 27, 1)),
            (300, 200, (300, 200, 8, 24, 88)),
            (1792, 1792, (1792, 1792, 0, 0, 4096)),
            (4000, 3000, (2073, 1554, 27, 14, 4200)),
            (7300, 64, (7168, 62, 0, 22, 768)),
        ] {
            let plan = KimiK25Processor::new(spec())
                .unwrap()
                .plan(width, height)
                .unwrap();
            assert_eq!(
                (
                    plan.new_width,
                    plan.new_height,
                    plan.pad_width,
                    plan.pad_height,
                    plan.num_tokens
                ),
                expected,
                "{width}x{height}"
            );
        }
    }

    /// The pad run alone: the template writes the markers around one pad.
    #[test]
    fn expansion_is_the_pad_run() {
        let family = KimiK25Processor::new(spec()).unwrap();
        let image = MediaMetadata::Image {
            width: 300,
            height: 200,
        };
        assert_eq!(family.num_media_tokens(&image).unwrap(), 88);
        let layout = family
            .layout_from_metadata(&[7, 163605, 8], &[image])
            .unwrap();
        let spans: Vec<_> = layout
            .segments
            .iter()
            .filter_map(|segment| match segment {
                Segment::Media { item, .. } => Some(*item),
                _ => None,
            })
            .collect();
        assert_eq!(spans, [0]);
        assert!(matches!(
            family.layout_from_metadata(&[163605, 163605], &[image]),
            Err(MmError::InvalidInput { .. })
        ));
        assert!(matches!(
            family.num_media_tokens(&MediaMetadata::Video {
                width: 28,
                height: 28,
                num_frames: 4,
            }),
            Err(MmError::Unsupported { .. })
        ));
    }

    /// With `exif_transpose`, the forms known to decode otherwise than Pillow
    /// stay refused.
    #[test]
    fn exif_transpose_keeps_the_refusals() {
        let spec = KimiK25Spec {
            exif_transpose: true,
            ..spec()
        };
        let family = KimiK25Processor::new(spec).unwrap();
        let images = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/mm_parity/images");
        for name in [
            "rle8_gap_40x30.bmp",
            "bmp16_565_50x40.bmp",
            "two_color_8bit_40x30.bmp",
            "interlace_text_1x32.png",
            "local_ramp_table_40x30.gif",
            "palette_64x48.bmp",
        ] {
            let bytes = std::fs::read(images.join(name)).unwrap();
            assert!(
                matches!(
                    family.decode_image(&bytes, &DecodeLimits::default()),
                    Err(MmError::Unsupported { .. })
                ),
                "{name}"
            );
        }
    }

    #[test]
    fn process_item_refuses_rgba_and_a_wrong_buffer_length() {
        let family = KimiK25Processor::new(spec()).unwrap();
        let short = DecodedMedia::Image {
            rgb: vec![0; 11],
            height: 2,
            width: 2,
        };
        assert!(matches!(
            family.process_item(&short),
            Err(MmError::InvalidInput { .. })
        ));
        let rgba = DecodedMedia::ImageRgba {
            rgba: vec![0; 16],
            height: 2,
            width: 2,
        };
        assert!(matches!(
            family.process_item(&rgba),
            Err(MmError::Unsupported { .. })
        ));
    }
}
