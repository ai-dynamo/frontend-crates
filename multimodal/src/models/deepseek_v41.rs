// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Geometry and pixel steps adapted from SGLang's deepseek_v41_image_processing.py (Apache-2.0).
// Pinned source: sgl-project/sglang@ffac53d779c08dcdab2d07e5e2a41dba83f0e65c.

//! DSV4.1 image geometry and pixel preprocessing, shared by routers and encoders.
//!
//! Counting and prompt layout need only the image size. `process_item` turns
//! decoded RGB into the bfloat16 ViT patches of the checkpoint's
//! `inference/image_processor.py`; it does not produce vision embeddings.
//! Configuration is supplied explicitly so both consumers use the same model
//! revision's rules.

use crate::engine_fields::EngineField;
use crate::image::decode::DecodeLimits;
use crate::image::resize::{self, Filter, Resample};
use crate::image::transforms;
#[cfg(target_arch = "x86_64")]
use crate::models::qwen_vl::avx2;
use crate::models::qwen_vl::{Resampler, bf16_bits, has_avx2, normalize_lut};
use crate::processor::{
    DecodedMedia, MediaMetadata, MmFamilyProcessor, Modality, ProcessedItem, Tensor, TensorData,
    TokenLayout, decode_rgb_image, try_name, try_vec,
};
use crate::{MmError, Result, buffers};

/// Resolved vision configuration, with the same field names as SGLang/HF.
#[derive(Clone, Debug, serde::Deserialize, serde::Serialize)]
pub struct DeepseekV41GeometrySpec {
    #[serde(alias = "patch_size")]
    pub vision_patch_size: u32,
    #[serde(alias = "downsample_ratio")]
    pub vision_downsample_ratio: u32,
    #[serde(alias = "min_pixels")]
    pub vision_min_pixels: u32,
    #[serde(alias = "max_image_tokens")]
    pub vision_max_n_token: u32,
    #[serde(alias = "max_wh_ratio")]
    pub vision_max_wh_ratio: Option<f64>,
}

/// Planning parameters resolved from the checkpoint, without serving defaults.
#[derive(Clone, Debug, serde::Deserialize, serde::Serialize)]
pub struct DeepseekV41Spec {
    pub image_token_id: i32,
    #[serde(flatten)]
    pub geometry: DeepseekV41GeometrySpec,
    /// Apply the EXIF orientation before `convert("RGB")`.
    #[serde(default)]
    pub exif_transpose: bool,
}

/// DSV4.1 images: metadata-only planning, and the pixel path of the checkpoint's
/// `inference/image_processor.py`.
///
/// ```
/// use dynamo_multimodal::{Result, registry, token_layout};
/// use dynamo_multimodal::processor::MediaMetadata;
/// # fn main() -> Result<()> {
/// // Synthetic settings: callers supply their checkpoint's resolved values.
/// let family = registry::processor_from_spec(r#"{
///     "family": "deepseek_v41", "image_token_id": 100,
///     "vision_patch_size": 14, "vision_downsample_ratio": 3,
///     "vision_min_pixels": 0, "vision_max_n_token": 1024
/// }"#)?;
/// let media = [MediaMetadata::Image { width: 84, height: 126 }];
/// let ids = [7, 100, 9];
/// let counts = media.iter().map(|item| family.num_media_tokens(item))
///     .collect::<Result<Vec<_>>>()?;
/// let layout = family.layout_from_metadata(&ids, &media)?;
/// let expanded = token_layout::apply_layout(&ids, &layout, &counts, 13)?;
/// assert_eq!(expanded.offsets, [(1, 11)]); // inclusive full spans
/// assert_eq!(expanded.feature_ranges[0][0], 1..12);
/// # Ok(())
/// # }
/// ```
pub struct DeepseekV41Processor {
    spec: DeepseekV41Spec,
    lut: [u16; 256],
    /// `(offset, divisor)` when the CPU has AVX2 and `bf16((v - offset) / divisor)`
    /// gives every `lut` value.
    affine: Option<(f32, f32)>,
}

impl DeepseekV41Processor {
    pub fn new(spec: DeepseekV41Spec) -> Result<Self> {
        spec.geometry.validate()?;
        if spec.image_token_id < 0 {
            return Err(MmError::invalid_input(
                "deepseek_v41: image_token_id must be nonnegative",
            ));
        }
        let lut = normalize_lut(Resampler::Pil, 0.5, 0.5).map(bf16_bits);
        let affine = (127.5, 127.5);
        let exact = (lut.iter().enumerate())
            .all(|(v, &x)| bf16_bits((v as f32 - affine.0) / affine.1) == x);
        Ok(Self {
            spec,
            lut,
            affine: (has_avx2() && exact).then_some(affine),
        })
    }

    pub fn plan_image(&self, width: u32, height: u32) -> Result<DeepseekV41ImagePlan> {
        self.plan_and_place(width, height).map(|(plan, _)| plan)
    }

    fn plan_and_place(&self, width: u32, height: u32) -> Result<(DeepseekV41ImagePlan, Placement)> {
        let plan = plan_image_grid(width, height, &self.spec.geometry)?;
        let max_wh_ratio = self.spec.geometry.vision_max_wh_ratio;
        let at = place(width as usize, height as usize, &plan, max_wh_ratio)?;
        Ok((plan, at))
    }
}

impl MmFamilyProcessor for DeepseekV41Processor {
    fn decode_image(&self, data: &[u8], limits: &DecodeLimits) -> Result<DecodedMedia> {
        decode_rgb_image(data, limits, self.spec.exif_transpose)
    }

    /// Patches, the ViT and LLM grids, and the role of each span position
    /// (start, image, row end, end).
    fn engine_fields(&self, mut item: ProcessedItem) -> Result<Vec<EngineField>> {
        use crate::engine_fields::{batched, flat, int_scalar, ints, rows, scalar, take_aux};
        let ratio = i64::from(self.spec.geometry.vision_downsample_ratio);
        let vit_h = int_scalar(&take_aux(&mut item, "n_vit_h")?)?;
        let vit_w = int_scalar(&take_aux(&mut item, "n_vit_w")?)?;
        let llm = |vit: i64| {
            u32::try_from((vit + ratio - 1) / ratio)
                .map_err(|_| MmError::internal("deepseek_v41 grid is out of range"))
        };
        let (llm_h, llm_w) = (llm(vit_h)?, llm(vit_w)?);
        let types = token_types(llm_h, llm_w).map(i64::from).collect();
        Ok(vec![
            batched("llm_grid", true, ints(vec![llm_h.into(), llm_w.into()])),
            batched("patches_per_image", false, scalar(rows(&item.feature))),
            flat("patches", false, item.feature),
            flat("types", true, ints(types)),
            batched("types_per_image", false, scalar(item.feature_token_count)),
            batched("vit_grid", true, ints(vec![vit_h, vit_w])),
        ])
    }

    fn num_media_tokens(&self, media: &MediaMetadata) -> Result<usize> {
        match media {
            MediaMetadata::Image { width, height } => {
                usize::try_from(self.plan_image(*width, *height)?.num_image_tokens)
                    .map_err(|_| MmError::limit_exceeded("deepseek_v41: token count exceeds usize"))
            }
            _ => Err(MmError::unsupported("deepseek_v41 supports only images")),
        }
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
        // All positions, including boundaries and row separators, use the same
        // vocabulary id. The encoder supplies embeddings for the entire span.
        crate::token_layout::layout_by_placeholder(input_ids, self.spec.image_token_id, &counts)
    }

    /// SGLang's `patchify_image`.
    fn process_item(&self, media: &DecodedMedia) -> Result<ProcessedItem> {
        let DecodedMedia::Image { rgb, height, width } = media else {
            return Err(MmError::unsupported(
                "deepseek_v41 supports only RGB images",
            ));
        };
        let (height, width) = (*height, *width);
        if height.checked_mul(width).and_then(|n| n.checked_mul(3)) != Some(rgb.len()) {
            return Err(MmError::invalid_input(
                "deepseek_v41: RGB buffer does not match the image size",
            ));
        }
        let side = |value: usize| {
            u32::try_from(value)
                .map_err(|_| MmError::limit_exceeded("deepseek_v41: image side exceeds u32"))
        };
        let (plan, at) = self.plan_and_place(side(width)?, side(height)?)?;
        let p = self.spec.geometry.vision_patch_size as usize;
        let patches = plan.vit_height as usize * plan.vit_width as usize;
        // Before the resize: a spec, not an image, can plan a canvas that no buffer holds.
        let len = [3, p, p]
            .iter()
            .try_fold(patches, |len, &n| len.checked_mul(n))
            .ok_or_else(|| MmError::limit_exceeded("deepseek_v41: feature size overflows usize"))?;
        let mut feature = buffers::try_dirty(len)
            .map_err(|_| MmError::allocation_failed("deepseek_v41: feature allocation failed"))?;
        let resized = ((at.height, at.width) != (height, width))
            .then(|| {
                resize::try_resize_rgb(
                    rgb,
                    height,
                    width,
                    at.height,
                    at.width,
                    Resample::Pil(Filter::Bicubic),
                )
            })
            .transpose()?;
        self.patchify(
            resized.as_deref().unwrap_or(rgb),
            &at,
            plan.vit_width,
            &mut feature,
        );
        if let Some(resized) = resized {
            buffers::give_back(resized);
        }
        let scalar = |name, value: u32| -> Result<_> {
            let data = TensorData::I64(try_vec([i64::from(value)])?);
            let shape = Vec::new();
            Ok((try_name(name)?, Tensor { shape, data }))
        };
        Ok(ProcessedItem {
            modality: Modality::Image,
            feature_token_count: plan.num_image_tokens as usize,
            feature: Tensor {
                shape: try_vec([patches, 3, p, p])?,
                data: TensorData::Bf16(feature),
            },
            aux: try_vec([
                scalar("n_vit_h", plan.vit_height)?,
                scalar("n_vit_w", plan.vit_width)?,
            ])?,
            geometry: None,
        })
    }

    fn layout(&self, input_ids: &[i32], items: &[ProcessedItem]) -> Result<TokenLayout> {
        let counts: Vec<usize> = items.iter().map(|item| item.feature_token_count).collect();
        crate::token_layout::layout_by_placeholder(input_ids, self.spec.image_token_id, &counts)
    }
}

impl DeepseekV41Processor {
    fn patchify(&self, resized: &[u8], at: &Placement, grid_w: u32, out: &mut [u16]) {
        let lut = &self.lut;
        let ps = self.spec.geometry.vision_patch_size as usize;
        let affine = self.affine.filter(|_| ps >= 8);
        transforms::lut_patches_with(
            resized,
            (at.height, at.width),
            (at.top, at.left),
            ps,
            grid_w as usize,
            [lut, lut, lut],
            127,
            out,
            |patch, src, width| {
                let Some(affine) = affine else {
                    return false;
                };
                #[cfg(target_arch = "x86_64")]
                // SAFETY: `affine` is set only on a CPU with AVX2.
                unsafe {
                    avx2::bf16_patch(src.as_flattened(), width * 3, ps, patch, affine)
                };
                #[cfg(not(target_arch = "x86_64"))]
                let _ = (patch, src, width, affine);
                true
            },
        );
    }
}

struct Placement {
    height: usize,
    width: usize,
    top: usize,
    left: usize,
}

/// SGLang's `prepare_image`: Pillow's `ImageOps.pad` (`contain`, then a
/// centered paste), or a stretch to the canvas for an image at least
/// `max_wh_ratio` times as wide as it is tall. Python's `round` is half to even.
fn place(
    width: usize,
    height: usize,
    plan: &DeepseekV41ImagePlan,
    max_wh_ratio: Option<f64>,
) -> Result<Placement> {
    let (w, h) = (width as f64, height as f64);
    let (canvas_h, canvas_w) = (plan.resized_height as usize, plan.resized_width as usize);
    let (mut resize_h, mut resize_w) = (canvas_h, canvas_w);
    if !max_wh_ratio.is_some_and(|ratio| w >= ratio * h) {
        let canvas_ratio = canvas_w as f64 / canvas_h as f64;
        if w / h > canvas_ratio {
            resize_h = (h / w * canvas_w as f64).round_ties_even() as usize;
        } else if w / h < canvas_ratio {
            resize_w = (w / h * canvas_h as f64).round_ties_even() as usize;
        }
    }
    if resize_h == 0 || resize_w == 0 {
        // Pillow refuses to resize to an empty side.
        return Err(MmError::invalid_input(
            "deepseek_v41: the image is too narrow to fit its canvas",
        ));
    }
    let center = |free: usize| (free as f64 / 2.0).round_ties_even() as usize;
    Ok(Placement {
        height: resize_h,
        width: resize_w,
        top: center(canvas_h - resize_h),
        left: center(canvas_w - resize_w),
    })
}

/// Grids and full placeholder span for one image; all dimensions are height/width.
#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize)]
pub struct DeepseekV41ImagePlan {
    pub resized_height: u32,
    pub resized_width: u32,
    pub vit_height: u32,
    pub vit_width: u32,
    pub llm_height: u32,
    pub llm_width: u32,
    /// Includes a separator per row and two boundary positions, not just image features.
    pub num_image_tokens: u32,
}

impl DeepseekV41ImagePlan {
    /// SGLang's separate token types: START=0, IMAGE=1, ROW_SEPARATOR=2, END=3.
    /// These are not vocabulary ids: every expanded id is `image_token_id`.
    /// Iteration does not allocate; consumers choose whether to materialize it.
    pub fn token_types(&self) -> impl Iterator<Item = u8> + '_ {
        token_types(self.llm_height, self.llm_width)
    }
}

fn token_types(height: u32, width: u32) -> impl Iterator<Item = u8> {
    std::iter::once(0)
        .chain(
            (0..height).flat_map(move |_| {
                std::iter::repeat_n(1, width as usize).chain(std::iter::once(2))
            }),
        )
        .chain(std::iter::once(3))
}

impl DeepseekV41GeometrySpec {
    pub(crate) fn validate(&self) -> Result<()> {
        if self.vision_patch_size == 0 || self.vision_downsample_ratio == 0 {
            return Err(MmError::invalid_input(
                "deepseek_v41 geometry: patch size and downsample ratio must be positive",
            ));
        }
        // One grid cell, one row separator, and two boundaries is the smallest span.
        if self.vision_max_n_token < 4 {
            return Err(MmError::invalid_input(
                "deepseek_v41 geometry: token budget must be at least 4",
            ));
        }
        if let Some(ratio) = self.vision_max_wh_ratio
            && (!ratio.is_finite() || ratio <= 0.0)
        {
            return Err(MmError::invalid_input(
                "deepseek_v41 geometry: width/height cap must be finite and positive",
            ));
        }
        Ok(())
    }
}

/// Mirror SGLang's `plan_image_grid` from original dimensions, without reading pixels.
///
/// The width/height cap is intentionally asymmetric: it only caps wide images.
/// Minimum-pixel upscaling truncates each dimension before patch alignment, as
/// Python does. The returned span fits `vision_max_n_token` or planning fails.
pub fn plan_image_grid(
    width: u32,
    height: u32,
    spec: &DeepseekV41GeometrySpec,
) -> Result<DeepseekV41ImagePlan> {
    spec.validate()?;
    if width == 0 || height == 0 {
        return Err(MmError::invalid_input(
            "deepseek_v41 geometry: image dimensions must be positive",
        ));
    }
    let (mut width, mut height) = (f64::from(width), f64::from(height));
    if let Some(ratio) = spec.vision_max_wh_ratio
        && width > height * ratio
    {
        width = height * ratio;
    }
    let pixels = width * height;
    if pixels > 0.0 && pixels < f64::from(spec.vision_min_pixels) {
        let ratio = (f64::from(spec.vision_min_pixels) / pixels).sqrt();
        width = (width * ratio).trunc();
        height = (height * ratio).trunc();
    }
    if width <= 0.0 || height <= 0.0 || !width.is_finite() || !height.is_finite() {
        return Err(MmError::invalid_input(
            "deepseek_v41 geometry: minimum-pixel scaling produced invalid dimensions",
        ));
    }

    let p = f64::from(spec.vision_patch_size);
    let mut best_width = (width / p).ceil() * p;
    let mut best_height = (height / p).ceil() * p;
    let grid = |h: f64, w: f64| {
        let downsample = f64::from(spec.vision_downsample_ratio);
        (
            ((h / p).floor() / downsample).ceil(),
            ((w / p).floor() / downsample).ceil(),
        )
    };
    let token_count = |h: f64, w: f64| h * (w + 1.0) + 2.0;
    let (lh, lw) = grid(best_height, best_width);
    let budget = f64::from(spec.vision_max_n_token);
    if token_count(lh, lw) > budget {
        let r = height / width;
        let max_w = ((budget - 2.0) / r + 0.25).sqrt() - 0.5;
        let max_h = max_w * r;
        let cell = p * f64::from(spec.vision_downsample_ratio);
        (best_height, best_width) = if max_w < 1.0 {
            (((budget - 2.0) / 2.0).floor() * cell, cell)
        } else if max_h < 1.0 {
            (cell, (budget - 3.0) * cell)
        } else {
            let beta = (max_w.floor() * cell / width).min(max_h.floor() * cell / height);
            (
                (height * beta / p).floor() * p,
                (width * beta / p).floor() * p,
            )
        };
    }
    let (lh, lw) = grid(best_height, best_width);
    let count = token_count(lh, lw);
    if lh < 1.0 || lw < 1.0 || !count.is_finite() || count > budget {
        return Err(MmError::invalid_input(
            "deepseek_v41 geometry: resize plan cannot satisfy the token budget",
        ));
    }
    let dimension = |value: f64| -> Result<u32> {
        if !value.is_finite() || value < 1.0 || value > f64::from(u32::MAX) {
            return Err(MmError::limit_exceeded(
                "deepseek_v41 geometry: planned dimension exceeds u32 range",
            ));
        }
        Ok(value as u32)
    };
    Ok(DeepseekV41ImagePlan {
        resized_height: dimension(best_height)?,
        resized_width: dimension(best_width)?,
        vit_height: dimension((best_height / p).floor())?,
        vit_width: dimension((best_width / p).floor())?,
        llm_height: dimension(lh)?,
        llm_width: dimension(lw)?,
        num_image_tokens: dimension(count)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The AVX2 writer gives the table's bits on the patches inside the image,
    /// and the table writes the patches that hold canvas pixels.
    #[test]
    fn patchify_formula_matches_table() {
        let spec: DeepseekV41Spec = serde_json::from_value(serde_json::json!({
            "image_token_id": 100, "vision_patch_size": 14, "vision_downsample_ratio": 3,
            "vision_min_pixels": 0, "vision_max_n_token": 1024
        }))
        .unwrap();
        let formula = DeepseekV41Processor::new(spec.clone()).unwrap();
        assert_eq!(formula.affine.is_some(), has_avx2());
        let table = DeepseekV41Processor {
            affine: None,
            ..DeepseekV41Processor::new(spec).unwrap()
        };
        let at = Placement {
            height: 40,
            width: 50,
            top: 9,
            left: 3,
        };
        let rgb: Vec<u8> = (0..at.height * at.width * 3)
            .map(|i| (i * 7) as u8)
            .collect();
        let len = 4 * 4 * 3 * 14 * 14;
        let (mut fast, mut slow) = (vec![0; len], vec![0; len]);
        formula.patchify(&rgb, &at, 4, &mut fast);
        table.patchify(&rgb, &at, 4, &mut slow);
        assert_eq!(fast, slow);
    }
}
