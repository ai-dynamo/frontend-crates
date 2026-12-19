// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Inkling 2 images (`inkling2`, `inkling2_loop`: Inkling-2-Mini, Inkling-2-Small)
//! as transformers' `Inkling2Processor` counts them: the image is padded to a grid
//! of `size` cells, `ceil(h / size.height)` rows by `ceil(w / size.width)`
//! columns, and each cell is one placeholder token. The family plans token
//! counts and layout only; it has no pixel path.

use crate::image::decode::{DecodeLimits, decode_rgb_exif_transposed};
use crate::processor::{
    Capabilities, DecodedMedia, ExpansionPart, MediaMetadata, MmFamilyProcessor, ProcessedItem,
    TokenLayout,
};
use crate::token_layout::layout_by_placeholder_with;
use crate::{MmError, Result};

/// Resolved processor params; [`crate::registry::spec_from_model_dir`] fills
/// them from the checkpoint as `Inkling2Processor` does.
#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct Inkling2Spec {
    /// The placeholder of each image and of every feature position.
    pub image_token_id: i32,
    /// `size.height` of the image processor.
    pub patch_height: u32,
    /// `size.width` of the image processor.
    pub patch_width: u32,
}

/// ```
/// use dynamo_multimodal::{Result, registry, token_layout};
/// use dynamo_multimodal::processor::MediaMetadata;
/// # fn main() -> Result<()> {
/// let family = registry::processor_from_spec(r#"{
///     "family": "inkling2", "image_token_id": 200054, "patch_height": 40, "patch_width": 40
/// }"#)?;
/// // 81x40: 1 row of 3 columns.
/// let media = [MediaMetadata::Image { width: 81, height: 40 }];
/// assert_eq!(family.num_media_tokens(&media[0])?, 3);
/// let ids = [200005, 200054, 1000];
/// let layout = family.layout_from_metadata(&ids, &media)?;
/// let expanded = token_layout::apply_layout(&ids, &layout, &[3], 64)?;
/// assert_eq!(expanded.input_ids, [200005, 200054, 200054, 200054, 1000]);
/// # Ok(())
/// # }
/// ```
pub struct Inkling2Processor {
    spec: Inkling2Spec,
}

impl Inkling2Processor {
    pub fn new(spec: Inkling2Spec) -> Result<Self> {
        if spec.image_token_id < 0 {
            return Err(MmError::invalid_input(
                "inkling2 spec: image_token_id must be nonnegative",
            ));
        }
        if spec.patch_height == 0 || spec.patch_width == 0 {
            return Err(MmError::invalid_input(
                "inkling2 spec: patch_height and patch_width must be positive",
            ));
        }
        Ok(Self { spec })
    }
}

impl MmFamilyProcessor for Inkling2Processor {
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
        let MediaMetadata::Image { width, height } = *media else {
            return Err(MmError::unsupported("inkling2 supports only images"));
        };
        if width == 0 || height == 0 {
            return Err(MmError::invalid_input(
                "inkling2: image has a side of 0 pixels",
            ));
        }
        let rows = height.div_ceil(self.spec.patch_height) as usize;
        let cols = width.div_ceil(self.spec.patch_width) as usize;
        rows.checked_mul(cols)
            .ok_or_else(|| MmError::limit_exceeded("inkling2: patch count exceeds usize"))
    }

    fn layout_from_metadata(
        &self,
        input_ids: &[i32],
        media: &[MediaMetadata],
    ) -> Result<TokenLayout> {
        let id = self.spec.image_token_id;
        layout_by_placeholder_with(input_ids, id, media.len(), |item| {
            let n = self.num_media_tokens(&media[item])?;
            Ok(vec![ExpansionPart::Feature { id, n }])
        })
    }

    fn process_item(&self, _media: &DecodedMedia) -> Result<ProcessedItem> {
        Err(MmError::unsupported(
            "inkling2 pixel preprocessing is not implemented; use metadata-only planning",
        ))
    }

    fn layout(&self, _input_ids: &[i32], _items: &[ProcessedItem]) -> Result<TokenLayout> {
        Err(MmError::unsupported(
            "inkling2 processed-item layout is not implemented; use layout_from_metadata",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn family(patch_height: u32, patch_width: u32) -> Result<Inkling2Processor> {
        Inkling2Processor::new(Inkling2Spec {
            image_token_id: 200054,
            patch_height,
            patch_width,
        })
    }

    fn count(family: &Inkling2Processor, width: u32, height: u32) -> Result<usize> {
        family.num_media_tokens(&MediaMetadata::Image { width, height })
    }

    /// No corpus image reaches the u32 limit of a side.
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn the_largest_sides_do_not_overflow() {
        let square = family(40, 40).unwrap();
        let tokens = count(&square, u32::MAX, u32::MAX).unwrap();
        assert_eq!(tokens, 107_374_183 * 107_374_183);
    }

    #[test]
    fn refuses_empty_sides_and_patches() {
        let square = family(40, 40).unwrap();
        for (width, height) in [(0, 40), (40, 0)] {
            assert!(matches!(
                count(&square, width, height),
                Err(MmError::InvalidInput { .. })
            ));
        }
        for (patch_height, patch_width) in [(0, 40), (40, 0)] {
            assert!(matches!(
                family(patch_height, patch_width),
                Err(MmError::InvalidInput { .. })
            ));
        }
    }

    #[test]
    fn refuses_a_negative_image_token_id() {
        let spec = Inkling2Spec {
            image_token_id: -1,
            patch_height: 40,
            patch_width: 40,
        };
        assert!(matches!(
            Inkling2Processor::new(spec),
            Err(MmError::InvalidInput { .. })
        ));
    }

    /// The placeholder check runs before any count, so the empty image is never
    /// counted.
    #[test]
    fn counts_wait_for_the_placeholder_check() {
        let square = family(40, 40).unwrap();
        let empty = MediaMetadata::Image {
            width: 0,
            height: 0,
        };
        assert!(matches!(
            square.layout_from_metadata(&[1], &[empty]),
            Err(MmError::InvalidInput { message, .. })
                if message == "prompt has 0 media placeholder(s) but 1 media item(s)"
        ));
    }
}
