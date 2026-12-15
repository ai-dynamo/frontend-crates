// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Inkling 2 images (`inkling2`, `inkling2_loop`: Inkling-2-Mini, Inkling-2-Small)
//! as vLLM's `Inkling2ImageProcessor` runs them: the image is not resized, and
//! it is padded with -1 to a grid of `size` cells, `ceil(h / size.height)` rows
//! by `ceil(w / size.width)` columns. Each cell is one patch of raw 0..255
//! values and one placeholder token.

use crate::engine_fields::EngineField;
use crate::image::decode::{DecodeLimits, decode_with_transparency};
use crate::image::try_filled;
use crate::models::qwen_vl::bf16_bits;
use crate::processor::{
    DecodedMedia, ExpansionPart, MediaMetadata, MmFamilyProcessor, Modality, ProcessedItem, Tensor,
    TensorData, TextEncoder, TokenLayout,
};
use crate::token_layout::{layout_by_placeholder, layout_by_placeholder_with};
use crate::{MmError, Result};

/// Resolved processor params; [`crate::registry::spec_from_model_dir`] fills
/// them from the checkpoint as `Inkling2Processor` does.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct Inkling2Spec {
    /// The placeholder of each image and of every feature position.
    pub image_token_id: i32,
    /// The id of `<|content_image|>`, which the chat template writes before
    /// each placeholder. vLLM's renderer writes it alone, and
    /// [`MmFamilyProcessor::rewrite_prompt`] adds the placeholder after it.
    /// `None` when the tokenizer has no such token.
    #[serde(default)]
    pub content_image_id: Option<i32>,
    /// `size.height` of the image processor.
    pub patch_height: u32,
    /// `size.width` of the image processor.
    pub patch_width: u32,
    /// With both set, each value `v` becomes `(v / 255 - mean) / std`, the -1
    /// padding too.
    #[serde(default)]
    pub image_mean: Option<[f32; 3]>,
    #[serde(default)]
    pub image_std: Option<[f32; 3]>,
    #[serde(default)]
    pub bfloat16: bool,
    /// Above 1, each patch repeats this many times on an axis after the patch
    /// axis.
    #[serde(default = "one")]
    pub temporal_patch_size: u32,
}

fn one() -> u32 {
    1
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
        if spec.content_image_id.is_some_and(|id| id < 0) {
            return Err(MmError::invalid_input(
                "inkling2 spec: content_image_id must be nonnegative",
            ));
        }
        if spec.patch_height == 0 || spec.patch_width == 0 || spec.temporal_patch_size == 0 {
            return Err(MmError::invalid_input(
                "inkling2 spec: patch_height, patch_width and temporal_patch_size must be positive",
            ));
        }
        if spec.image_mean.is_some() != spec.image_std.is_some() {
            return Err(MmError::invalid_input(
                "inkling2 spec: image_mean and image_std go together",
            ));
        }
        if (spec.image_std.iter().flatten()).any(|std| !std.is_finite() || *std <= 0.0)
            || (spec.image_mean.iter().flatten()).any(|mean| !mean.is_finite())
        {
            return Err(MmError::invalid_input(
                "inkling2 spec: image_mean must be finite and image_std finite and positive",
            ));
        }
        Ok(Self { spec })
    }

    /// The rows and columns of cells.
    fn grid(&self, height: usize, width: usize) -> Result<(usize, usize)> {
        if width == 0 || height == 0 {
            return Err(MmError::invalid_input(
                "inkling2: image has a side of 0 pixels",
            ));
        }
        Ok((
            height.div_ceil(self.spec.patch_height as usize),
            width.div_ceil(self.spec.patch_width as usize),
        ))
    }
}

/// `feature` mapped by `value(channel, v)`, with each run of `cell` values
/// written `repeat` times.
fn repeat_cells<T: Copy>(
    feature: &[f32],
    cell: usize,
    repeat: usize,
    value: impl Fn(usize, f32) -> T,
) -> Result<Vec<T>> {
    let mut out = Vec::new();
    (feature.len().checked_mul(repeat))
        .and_then(|len| out.try_reserve_exact(len).ok())
        .ok_or_else(|| MmError::limit_exceeded("inkling2: patch values exceed memory"))?;
    for values in feature.chunks_exact(cell) {
        let start = out.len();
        out.extend(values.iter().enumerate().map(|(i, &v)| value(i % 3, v)));
        for _ in 1..repeat {
            out.extend_from_within(start..start + cell);
        }
    }
    Ok(out)
}

/// vLLM's `_composite_on_checkerboard`: straight alpha over squares of 8
/// pixels, 204 where `x / 8 + y / 8` is even and 153 where it is odd.
fn over_checkerboard(rgba: &[u8], width: usize) -> Vec<u8> {
    (rgba.chunks_exact(4).enumerate())
        .flat_map(|(i, pixel)| {
            let (x, y) = (i % width, i / width);
            let background = if (x / 8 + y / 8) % 2 == 0 { 204 } else { 153 };
            let alpha = u32::from(pixel[3]);
            [0, 1, 2].map(|c| {
                ((u32::from(pixel[c]) * alpha + background * (255 - alpha) + 127) / 255) as u8
            })
        })
        .collect()
}

impl MmFamilyProcessor for Inkling2Processor {
    fn engine_fields(&self, mut item: ProcessedItem) -> Result<Vec<EngineField>> {
        use crate::engine_fields::{batched, flat, take_aux};
        Ok(vec![
            batched(
                "vision_grid_thw",
                true,
                take_aux(&mut item, "image_grid_thw")?,
            ),
            batched(
                "vision_original_thw",
                true,
                take_aux(&mut item, "vision_original_thw")?,
            ),
            flat("vision_pixels", false, item.feature),
        ])
    }

    /// vLLM's `decode_image`: no EXIF orientation, and an image with
    /// transparency data over the checkerboard.
    fn decode_image(&self, data: &[u8], limits: &DecodeLimits) -> Result<DecodedMedia> {
        Ok(match decode_with_transparency(data, limits)? {
            DecodedMedia::ImageRgba {
                rgba,
                height,
                width,
            } => DecodedMedia::Image {
                rgb: over_checkerboard(&rgba, width),
                height,
                width,
            },
            image => image,
        })
    }

    fn num_media_tokens(&self, media: &MediaMetadata) -> Result<usize> {
        let MediaMetadata::Image { width, height } = *media else {
            return Err(MmError::unsupported("inkling2 supports only images"));
        };
        let (rows, cols) = self.grid(height as usize, width as usize)?;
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

    /// The cells in row order, each `[size.height, size.width, 3]` values of
    /// the image, and -1 past its edge.
    fn process_item(&self, media: &DecodedMedia) -> Result<ProcessedItem> {
        let DecodedMedia::Image { rgb, height, width } = media else {
            return Err(MmError::unsupported("inkling2: expects an RGB image"));
        };
        let (h, w) = (*height, *width);
        if h.checked_mul(w).and_then(|n| n.checked_mul(3)) != Some(rgb.len()) {
            return Err(MmError::invalid_input(
                "inkling2: rgb length does not match height * width * 3",
            ));
        }
        let (rows, cols) = self.grid(h, w)?;
        let (ph, pw) = (
            self.spec.patch_height as usize,
            self.spec.patch_width as usize,
        );
        let len = (rows.checked_mul(cols))
            .and_then(|n| n.checked_mul(ph))
            .and_then(|n| n.checked_mul(pw))
            .and_then(|n| n.checked_mul(3));
        let mut feature = try_filled(len, -1.0f32, "inkling2: patch values exceed memory")?;
        for (y, line) in rgb.chunks_exact(w * 3).enumerate() {
            for (col, run) in line.chunks(pw * 3).enumerate() {
                let at = (((y / ph * cols + col) * ph + y % ph) * pw) * 3;
                for (out, &value) in feature[at..at + run.len()].iter_mut().zip(run) {
                    *out = f32::from(value);
                }
            }
        }
        let count = rows * cols;
        let mut shape = vec![count, ph, pw, 3];
        let repeat = self.spec.temporal_patch_size as usize;
        if repeat > 1 {
            shape.insert(1, repeat);
        }
        let scale = self.spec.image_mean.zip(self.spec.image_std);
        let normalize = |c: usize, value: f32| match scale {
            Some((mean, std)) => (value / 255.0 - mean[c]) / std[c],
            None => value,
        };
        let cell = ph * pw * 3;
        let data = if self.spec.bfloat16 {
            TensorData::Bf16(repeat_cells(&feature, cell, repeat, |c, value| {
                bf16_bits(normalize(c, value))
            })?)
        } else if repeat > 1 || scale.is_some() {
            TensorData::F32(repeat_cells(&feature, cell, repeat, normalize)?)
        } else {
            TensorData::F32(feature)
        };
        let ints = crate::engine_fields::ints;
        Ok(ProcessedItem {
            modality: Modality::Image,
            feature_token_count: count,
            feature: Tensor { shape, data },
            aux: vec![
                (
                    "image_grid_thw".to_string(),
                    ints(vec![1, rows as i64, cols as i64]),
                ),
                (
                    "vision_original_thw".to_string(),
                    ints(vec![1, h as i64, w as i64]),
                ),
            ],
            geometry: None,
        })
    }

    /// The chat template's form: `image_token_id` after each
    /// `content_image_id` that lacks it. vLLM's renderer writes
    /// `<|content_image|>` alone, and vLLM's processor adds the run after it.
    fn rewrite_prompt(
        &self,
        input_ids: &[i32],
        modalities: &[Modality],
        _text: &dyn TextEncoder,
    ) -> Result<Option<Vec<i32>>> {
        let seed = self.spec.image_token_id;
        let Some(marker) = self.spec.content_image_id.filter(|id| *id != seed) else {
            return Ok(None);
        };
        let bare = |at: usize| input_ids[at] == marker && input_ids.get(at + 1) != Some(&seed);
        if !modalities.contains(&Modality::Image) || !(0..input_ids.len()).any(bare) {
            return Ok(None);
        }
        let mut ids = Vec::with_capacity(input_ids.len() + modalities.len());
        for (at, &id) in input_ids.iter().enumerate() {
            ids.push(id);
            if bare(at) {
                ids.push(seed);
            }
        }
        Ok(Some(ids))
    }

    fn layout(&self, input_ids: &[i32], items: &[ProcessedItem]) -> Result<TokenLayout> {
        let counts: Vec<usize> = items.iter().map(|item| item.feature_token_count).collect();
        layout_by_placeholder(input_ids, self.spec.image_token_id, &counts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::qwen_vl::NoTextEncoder;

    fn family(patch_height: u32, patch_width: u32) -> Result<Inkling2Processor> {
        Inkling2Processor::new(Inkling2Spec {
            image_token_id: 200054,
            content_image_id: Some(200005),
            patch_height,
            patch_width,
            image_mean: None,
            image_std: None,
            bfloat16: false,
            temporal_patch_size: 1,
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
    fn refuses_a_negative_content_image_id() {
        let spec = Inkling2Spec {
            content_image_id: Some(-1),
            ..family(40, 40).unwrap().spec
        };
        assert!(matches!(
            Inkling2Processor::new(spec),
            Err(MmError::InvalidInput { .. })
        ));
    }

    /// As Inkling v1: each std finite and positive, and each mean finite.
    #[test]
    fn refuses_a_bad_image_std_or_mean() {
        for (mean, std) in [
            (0.5, 0.0),
            (0.5, -0.5),
            (0.5, f32::NAN),
            (0.5, f32::INFINITY),
            (f32::NAN, 0.5),
        ] {
            let spec = Inkling2Spec {
                image_mean: Some([mean; 3]),
                image_std: Some([std; 3]),
                ..family(40, 40).unwrap().spec
            };
            assert!(
                matches!(
                    Inkling2Processor::new(spec),
                    Err(MmError::InvalidInput { .. })
                ),
                "{mean} {std}"
            );
        }
    }

    /// With `temporal_patch_size` 2, each cell repeats in place after the
    /// normalize, and the bfloat16 rounding applies to each copy.
    #[test]
    fn cells_repeat_on_the_temporal_axis() {
        let spec = Inkling2Spec {
            image_mean: Some([0.5; 3]),
            image_std: Some([0.5; 3]),
            bfloat16: true,
            temporal_patch_size: 2,
            ..family(1, 1).unwrap().spec
        };
        let image = DecodedMedia::Image {
            rgb: vec![0, 255, 0, 255, 0, 255],
            height: 1,
            width: 2,
        };
        let item = (Inkling2Processor::new(spec).unwrap())
            .process_item(&image)
            .unwrap();
        assert_eq!(item.feature.shape, [2, 2, 1, 1, 3]);
        let TensorData::Bf16(values) = item.feature.data else {
            panic!("expected bf16 values");
        };
        let (minus_one, one) = (0xBF80u16, 0x3F80u16);
        assert_eq!(
            values,
            [
                minus_one, one, minus_one, minus_one, one, minus_one, //
                one, minus_one, one, one, minus_one, one,
            ]
        );
    }

    /// Only a bare `<|content_image|>` of a request with images takes the
    /// placeholder, and only when it is not the placeholder itself.
    #[test]
    fn rewrite_seeds_each_bare_content_image() {
        let square = family(40, 40).unwrap();
        let rewrite = |family: &Inkling2Processor, ids: &[i32], media: &[Modality]| {
            family.rewrite_prompt(ids, media, &NoTextEncoder).unwrap()
        };
        let image = [Modality::Image];
        assert_eq!(
            rewrite(&square, &[200005, 1, 200005, 200054, 200005], &image),
            Some(vec![200005, 200054, 1, 200005, 200054, 200005, 200054])
        );
        assert_eq!(rewrite(&square, &[200005, 200054, 1], &image), None);
        assert_eq!(rewrite(&square, &[200005, 1], &[]), None);
        for content_image_id in [None, Some(200054)] {
            let spec = Inkling2Spec {
                content_image_id,
                ..square.spec.clone()
            };
            let family = Inkling2Processor::new(spec).unwrap();
            assert_eq!(rewrite(&family, &[200005, 1, 200054, 1], &image), None);
        }
    }

    /// A 3 x 2 image in cells of 2 x 2: one row of two cells, and -1 past the
    /// right edge.
    #[test]
    fn cells_hold_the_image_in_row_order() {
        let image = DecodedMedia::Image {
            rgb: (0..18).collect(),
            height: 2,
            width: 3,
        };
        let item = family(2, 2).unwrap().process_item(&image).unwrap();
        assert_eq!(item.feature_token_count, 2);
        assert_eq!(item.feature.shape, [2, 2, 2, 3]);
        let TensorData::F32(values) = item.feature.data else {
            panic!("expected f32 values");
        };
        let cells: [i8; 24] = [
            0, 1, 2, 3, 4, 5, 9, 10, 11, 12, 13, 14, //
            6, 7, 8, -1, -1, -1, 15, 16, 17, -1, -1, -1,
        ];
        assert_eq!(values, cells.map(f32::from));
        assert!(matches!(
            &item.aux[..],
            [(name, Tensor { data: TensorData::I64(grid), .. }), _]
                if name == "image_grid_thw" && grid == &[1, 1, 2]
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
