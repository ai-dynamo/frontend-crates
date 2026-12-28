// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Adapted from SGLang's python/sglang/srt/multimodal/inkling/image_processing.py and
// rust/sglang-mm/src/inkling/mod.rs (Apache-2.0).

//! Inkling images (`inkling_mm_model`: Inkling, Inkling-Small): scale the long
//! edge by `rescale_image_frac` with PIL Lanczos, growing it to at most
//! `rescale_image_max_upscaled_long_edge` pixels, then cut the image into
//! `patch_size` squares, `ceil(h / patch_size)` rows by `w / patch_size + 1`
//! columns, and pad what lies outside the image with `-1/255`. Each patch is
//! normalized in f32, rounded to bfloat16, and repeated on a time axis of 2, so
//! an image is one `[patches, 2, patch_size, patch_size, 3]` tensor and one
//! token per patch. Parity reference: SGLang a8f2d96a8f, `InklingImageProcessor`.
//! README section 11 compares it with transformers' `InklingImageProcessor`.

use crate::engine_fields::EngineField;
use crate::image::decode::DecodeLimits;
use crate::image::resize::{scaled_dims, try_resize_lanczos_rgb};
use crate::models::qwen_vl::bf16_bits;
use crate::processor::{
    DecodedMedia, MediaMetadata, MmFamilyProcessor, ProcessedItem, Tensor, TensorData, TokenLayout,
    decode_rgb_image, try_vec,
};
use crate::token_layout::layout_by_placeholder;
use crate::{MmError, Result, buffers, execution};

/// SGLang's `vision_patches_bthwc` repeats each patch on this time axis.
const TIME: usize = 2;

/// Resolved processor params; [`crate::registry::spec_from_hf_configs`]
/// fills them as SGLang's `InklingMultimodalProcessor` does.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct InklingSpec {
    /// The placeholder of each image and of every feature position.
    pub image_token_id: i32,
    pub patch_size: u32,
    /// Scale of the long edge; `None` keeps the decoded size.
    pub rescale_image_frac: Option<f64>,
    /// Upscaling stops at this long edge; a longer image keeps its size.
    pub rescale_image_max_upscaled_long_edge: Option<u32>,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    /// Apply the EXIF orientation before `convert("RGB")`.
    #[serde(default)]
    pub exif_transpose: bool,
}

/// Inkling image processor: SGLang's `InklingImageProcessor` pixels and
/// one placeholder run per image.
///
/// ```
/// use dynamo_multimodal::{Result, registry, token_layout};
/// use dynamo_multimodal::processor::MediaMetadata;
/// # fn main() -> Result<()> {
/// let family = registry::processor_from_spec(r#"{
///     "family": "inkling", "image_token_id": -101, "patch_size": 40,
///     "rescale_image_frac": 2.0, "rescale_image_max_upscaled_long_edge": 2048,
///     "image_mean": [0.48145466, 0.4578275, 0.40821073],
///     "image_std": [0.26862954, 0.2613026, 0.2757771]
/// }"#)?;
/// // 100x60 grows to 200x120: 3 rows of 200 / 40 + 1 = 6 patches.
/// let media = [MediaMetadata::Image { width: 100, height: 60 }];
/// assert_eq!(family.num_media_tokens(&media[0])?, 18);
/// let ids = [200005, -101, 1000];
/// let layout = family.layout_from_metadata(&ids, &media)?;
/// let expanded = token_layout::apply_layout(&ids, &layout, &[18], 64)?;
/// assert_eq!(expanded.input_ids.len(), 20);
/// assert_eq!(expanded.offsets, [(1, 18)]);
/// # Ok(())
/// # }
/// ```
pub struct InklingProcessor {
    spec: InklingSpec,
    /// `patch_size` in pixels, and the bfloat16 values of one patch frame.
    patch: usize,
    frame: usize,
    /// bfloat16 bits of each channel's normalized u8 value.
    lut: [[u16; 256]; 3],
    /// bfloat16 bits of each channel's normalized pad value.
    pad: [u16; 3],
}

impl InklingProcessor {
    pub fn new(spec: InklingSpec) -> Result<Self> {
        let invalid =
            |message: &str| Err(MmError::invalid_input(format!("inkling spec: {message}")));
        let patch = spec.patch_size as usize;
        // A patch's values, and its slot on the time axis, must fit usize.
        let frame = (patch.checked_mul(patch))
            .and_then(|n| n.checked_mul(3))
            .filter(|n| *n > 0 && n.checked_mul(TIME).is_some());
        let Some(frame) = frame else {
            return invalid("patch_size must be positive, and a patch must fit usize");
        };
        // SGLang's `_validate_image_rescale`.
        match (
            spec.rescale_image_frac,
            spec.rescale_image_max_upscaled_long_edge,
        ) {
            (Some(frac), _) if !frac.is_finite() || frac <= 0.0 => {
                return invalid("rescale_image_frac must be positive and finite");
            }
            (_, Some(0)) => {
                return invalid("rescale_image_max_upscaled_long_edge must be positive");
            }
            (frac, Some(_)) if frac.is_none_or(|frac| frac <= 1.0) => {
                return invalid(
                    "rescale_image_max_upscaled_long_edge needs rescale_image_frac > 1",
                );
            }
            _ => {}
        }
        if (spec.image_std.iter()).any(|std| !std.is_finite() || *std <= 0.0)
            || spec.image_mean.iter().any(|mean| !mean.is_finite())
        {
            return invalid("image_mean must be finite and image_std finite and positive");
        }
        // NumPy's float32 `1 / 255` and `-1 / 255`, rounded from f64.
        let inv255 = (1.0f64 / 255.0) as f32;
        let pad_raw = (-1.0f64 / 255.0) as f32;
        let normalize =
            |c: usize, raw: f32| bf16_bits((raw - spec.image_mean[c]) / spec.image_std[c]);
        let lut =
            core::array::from_fn(|c| core::array::from_fn(|v| normalize(c, v as f32 * inv255)));
        let pad = core::array::from_fn(|c| normalize(c, pad_raw));
        Ok(Self {
            spec,
            patch,
            frame,
            lut,
            pad,
        })
    }

    /// The `(width, height)` SGLang resizes a decoded image to.
    fn scaled_size(&self, width: usize, height: usize) -> Result<(usize, usize)> {
        // PIL never decodes an image with a side of 0 pixels.
        if width == 0 || height == 0 {
            return Err(MmError::invalid_input(
                "inkling: image has a side of 0 pixels",
            ));
        }
        Ok(scaled_dims(
            width,
            height,
            self.spec.rescale_image_frac,
            self.spec
                .rescale_image_max_upscaled_long_edge
                .map(i64::from),
        ))
    }

    /// `(rows, cols)` of patches of an image of the scaled size.
    fn grid(&self, width: usize, height: usize) -> (usize, usize) {
        (height.div_ceil(self.patch), width / self.patch + 1)
    }

    fn patches(&self, media: &MediaMetadata) -> Result<usize> {
        let MediaMetadata::Image { width, height } = *media else {
            return Err(MmError::unsupported("inkling supports only images"));
        };
        let (width, height) = self.scaled_size(width as usize, height as usize)?;
        let (rows, cols) = self.grid(width, height);
        rows.checked_mul(cols)
            .ok_or_else(|| MmError::limit_exceeded("inkling: patch count exceeds usize"))
    }
}

impl MmFamilyProcessor for InklingProcessor {
    fn decode_image(&self, data: &[u8], limits: &DecodeLimits) -> Result<DecodedMedia> {
        decode_rgb_image(data, limits, self.spec.exif_transpose)
    }

    fn engine_fields(&self, item: ProcessedItem) -> Result<Vec<EngineField>> {
        use crate::engine_fields::{batched, flat, rows, scalar};
        Ok(vec![
            batched("num_patches", true, scalar(rows(&item.feature))),
            flat("pixel_values", false, item.feature),
        ])
    }

    fn num_media_tokens(&self, media: &MediaMetadata) -> Result<usize> {
        self.patches(media)
    }

    fn layout_from_metadata(
        &self,
        input_ids: &[i32],
        media: &[MediaMetadata],
    ) -> Result<TokenLayout> {
        let counts = (media.iter())
            .map(|item| self.patches(item))
            .collect::<Result<Vec<_>>>()?;
        layout_by_placeholder(input_ids, self.spec.image_token_id, &counts)
    }

    fn process_item(&self, media: &DecodedMedia) -> Result<ProcessedItem> {
        let DecodedMedia::Image { rgb, height, width } = media else {
            return Err(MmError::unsupported("inkling: expects an RGB image"));
        };
        let (h, w) = (*height, *width);
        if h.checked_mul(w).and_then(|n| n.checked_mul(3)) != Some(rgb.len()) {
            return Err(MmError::invalid_input(
                "inkling: rgb length does not match height * width * 3",
            ));
        }
        let (sw, sh) = self.scaled_size(w, h)?;
        let (patch, frame) = (self.patch, self.frame);
        let (rows, cols) = self.grid(sw, sh);
        let row_len = (cols.checked_mul(TIME * frame))
            .ok_or_else(|| MmError::limit_exceeded("inkling: feature size overflows usize"))?;
        let len = (rows.checked_mul(row_len))
            .ok_or_else(|| MmError::limit_exceeded("inkling: feature size overflows usize"))?;
        let mut feature = buffers::try_empty::<u16>(len)
            .map_err(|_| MmError::allocation_failed("inkling: feature allocation failed"))?;
        let resized = if (sw, sh) != (w, h) {
            Some(try_resize_lanczos_rgb(rgb, h, w, sh, sw)?)
        } else {
            None
        };
        let pixels = resized.as_deref().unwrap_or(rgb);
        // Every value is written below, so the feature skips a serial zero fill.
        execution::for_chunks_mut(
            &mut feature.spare_capacity_mut()[..len],
            row_len,
            |row, out| {
                for (col, slot) in out.chunks_exact_mut(TIME * frame).enumerate() {
                    let (first, rest) = slot.split_at_mut(frame);
                    for (y, line) in first.chunks_exact_mut(patch * 3).enumerate() {
                        let (iy, x0) = (row * patch + y, col * patch);
                        let inside = if iy < sh {
                            sw.saturating_sub(x0).min(patch)
                        } else {
                            0
                        };
                        let (body, tail) = line.split_at_mut(inside * 3);
                        if inside > 0 {
                            let src = &pixels[(iy * sw + x0) * 3..][..inside * 3];
                            for (out, pixel) in body.chunks_exact_mut(3).zip(src.chunks_exact(3)) {
                                for ((out, value), lut) in out.iter_mut().zip(pixel).zip(&self.lut)
                                {
                                    out.write(lut[*value as usize]);
                                }
                            }
                        }
                        for out in tail.chunks_exact_mut(3) {
                            for (out, &pad) in out.iter_mut().zip(&self.pad) {
                                out.write(pad);
                            }
                        }
                    }
                    for copy in rest.chunks_exact_mut(frame) {
                        copy.copy_from_slice(first);
                    }
                }
            },
        );
        // SAFETY: the rows tile all `len` values, and each slot writes all of its own.
        unsafe { feature.set_len(len) };
        if let Some(resized) = resized {
            buffers::give_back(resized);
        }
        let count = rows * cols;
        Ok(ProcessedItem {
            modality: media.modality(),
            feature_token_count: count,
            feature: Tensor {
                shape: try_vec([count, TIME, patch, patch, 3])?,
                data: TensorData::Bf16(feature),
            },
            aux: Vec::new(),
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

    /// thinkingmachines/Inkling-Small as SGLang serves it.
    fn spec() -> InklingSpec {
        InklingSpec {
            image_token_id: -101,
            patch_size: 40,
            rescale_image_frac: Some(2.0),
            rescale_image_max_upscaled_long_edge: Some(2048),
            image_mean: [0.481_454_66, 0.457_827_5, 0.408_210_73],
            image_std: [0.268_629_54, 0.261_302_6, 0.275_777_1],
            exif_transpose: false,
        }
    }

    #[test]
    fn rejects_what_sglang_rejects() {
        let invalid = |edit: fn(&mut InklingSpec)| {
            let mut spec = spec();
            edit(&mut spec);
            assert!(matches!(
                InklingProcessor::new(spec),
                Err(MmError::InvalidInput { .. })
            ));
        };
        invalid(|spec| spec.patch_size = 0);
        invalid(|spec| spec.patch_size = u32::MAX);
        invalid(|spec| spec.rescale_image_frac = Some(0.0));
        invalid(|spec| spec.rescale_image_frac = Some(f64::INFINITY));
        invalid(|spec| spec.rescale_image_max_upscaled_long_edge = Some(0));
        invalid(|spec| spec.rescale_image_frac = Some(1.0));
        invalid(|spec| spec.rescale_image_frac = None);
        invalid(|spec| spec.image_std[0] = 0.0);
        invalid(|spec| spec.image_mean[2] = f32::NAN);
        let mut spec = spec();
        spec.rescale_image_frac = Some(0.5);
        spec.rescale_image_max_upscaled_long_edge = None;
        assert!(InklingProcessor::new(spec).is_ok());
    }

    /// PIL never decodes an image with a side of 0 pixels.
    #[test]
    fn refuses_an_empty_image() {
        let family = InklingProcessor::new(spec()).unwrap();
        for (height, width) in [(0, 1), (1, 0), (0, 100), (40, 0)] {
            let media = DecodedMedia::Image {
                rgb: Vec::new(),
                height,
                width,
            };
            assert!(matches!(
                family.process_item(&media),
                Err(MmError::InvalidInput { .. })
            ));
            let media = MediaMetadata::Image {
                width: width as u32,
                height: height as u32,
            };
            assert!(matches!(
                family.num_media_tokens(&media),
                Err(MmError::InvalidInput { .. })
            ));
        }
    }

    #[test]
    fn refuses_a_scale_that_no_buffer_holds() {
        let mut spec = spec();
        spec.rescale_image_frac = Some(1e30);
        spec.rescale_image_max_upscaled_long_edge = None;
        let family = InklingProcessor::new(spec).unwrap();
        let media = DecodedMedia::Image {
            rgb: vec![0; 3],
            height: 1,
            width: 1,
        };
        assert!(matches!(
            family.process_item(&media),
            Err(MmError::LimitExceeded { .. })
        ));
    }
}
