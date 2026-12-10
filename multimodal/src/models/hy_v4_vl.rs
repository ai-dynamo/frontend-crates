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

use std::borrow::Cow;

use crate::image::decode::{DecodeLimits, decode_rgb_on_white};
use crate::image::resize::try_resize_rgb;
use crate::models::qwen_vl::{
    MropeItem, Resampler, mrope_image_only, normalize_lut, patchify, smart_resize,
};
use crate::processor::{
    DecodedMedia, ExpansionPart, Geometry, MediaMetadata, MmFamilyProcessor, Modality,
    PositionOutput, ProcessedItem, Segment, Tensor, TensorData, TokenLayout,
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

    fn item(
        &self,
        rgb: &[u8],
        (h, w): (usize, usize),
        (th, tw): (usize, usize),
    ) -> Result<ProcessedItem> {
        let resized = if (th, tw) == (h, w) {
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
        };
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

    /// Each image placeholder becomes `n` copies of itself, for the item in
    /// prompt order.
    fn expand(&self, input_ids: &[i32], counts: &[usize]) -> Result<TokenLayout> {
        let id = self.spec.image_token_id;
        let placeholders: Vec<usize> = (input_ids.iter().enumerate())
            .filter_map(|(pos, &token)| (token == id).then_some(pos))
            .collect();
        if placeholders.len() != counts.len() {
            return Err(MmError::invalid_input(format!(
                "prompt has {} media placeholder(s) but {} media item(s)",
                placeholders.len(),
                counts.len()
            )));
        }
        let mut segments = Vec::new();
        let mut text_start = 0;
        for (item, (&pos, &n)) in placeholders.iter().zip(counts).enumerate() {
            // `get_rope_index` reads adjacent placeholders as one item.
            if item > 0 && placeholders[item - 1] == pos - 1 {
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
    fn decode_image(&self, data: &[u8], limits: &DecodeLimits) -> Result<DecodedMedia> {
        let (rgb, height, width) = decode_rgb_on_white(data, limits)?;
        Ok(DecodedMedia::Image { rgb, height, width })
    }

    fn num_media_tokens(&self, media: &MediaMetadata) -> Result<usize> {
        let MediaMetadata::Image { width, height } = *media else {
            return Err(MmError::unsupported("hy_v4_vl supports only images"));
        };
        let (th, tw) = self.image_size(height as usize, width as usize)?;
        self.image_tokens(th, tw)
    }

    fn layout_from_metadata(
        &self,
        input_ids: &[i32],
        media: &[MediaMetadata],
    ) -> Result<TokenLayout> {
        let counts = (media.iter())
            .map(|item| self.num_media_tokens(item))
            .collect::<Result<Vec<_>>>()?;
        self.expand(input_ids, &counts)
    }

    fn process_item(&self, media: &DecodedMedia) -> Result<ProcessedItem> {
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
        let counts = (items.iter())
            .map(|item| match item.modality {
                Modality::Image => Ok(item.feature_token_count),
                _ => Err(MmError::unsupported("hy_v4_vl supports only images")),
            })
            .collect::<Result<Vec<_>>>()?;
        self.expand(input_ids, &counts)
    }

    /// `HYV4VLModel.get_rope_index`: an image of `rows` x `(cols + 1)` cells,
    /// newline column included.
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
        let mut images = Vec::with_capacity(items.len());
        for (&(start, end), item) in offsets.iter().zip(items) {
            if item.modality != Modality::Image {
                return Err(MmError::unsupported("hy_v4_vl supports only images"));
            }
            let Some(Geometry::Grid([t, grid_h, grid_w])) = item.geometry else {
                return Err(MmError::invalid_input("hy_v4_vl: item is missing its grid"));
            };
            let width = || {
                let m = u32::try_from(self.spec.merge_size).ok()?;
                let cols = (grid_w / m).checked_add(1)?;
                let count = (grid_h / m).checked_mul(cols).filter(|&count| count > 0)?;
                let fits = t == 1
                    && end.checked_sub(start) == Some(count - 1)
                    && (end as usize) < input_len;
                fits.then_some(cols.checked_mul(m)?)
            };
            let Some(width) = width() else {
                return Err(MmError::invalid_input(format!(
                    "hy_v4_vl: the span {start}..={end} of {input_len} tokens does not hold the {t}x{grid_h}x{grid_w} grid"
                )));
            };
            images.push(MropeItem {
                start,
                end,
                grid: [1, grid_h, width],
            });
        }
        let (positions, delta) = mrope_image_only(input_len, &images, self.spec.merge_size)?;
        Ok(PositionOutput::MRope { positions, delta })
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
