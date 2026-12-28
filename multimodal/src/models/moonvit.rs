// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Normalize and patchify code adapted from sgl-project/sglang PR
// #34188 (`rust/sglang-mm/src/kimi_k3/mod.rs` at bd09a3d36c, Apache-2.0), by Kan Wu.

//! The MoonViT image steps that Kimi-K2.5 and Kimi-K3 share, as their
//! checkpoints' `media_utils.py` gives them: `navit_resize_image` sizing,
//! zero pad, numpy's f64-through normalize, and patchify to
//! `(n_patches, 3, ps, ps)`.

use crate::engine_fields::EngineField;
use crate::processor::{Geometry, Modality, ProcessedItem, Tensor, TensorData};
use crate::{MmError, Result, execution};

/// f64 holds every integer below this exactly.
const EXACT_F64: u64 = 1 << 53;

/// `navit_resize_image`'s result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NavitPlan {
    pub new_width: u64,
    pub new_height: u64,
    pub pad_width: u64,
    pub pad_height: u64,
    /// The feature tokens: the length of the pad run.
    pub num_tokens: usize,
}

/// The `media_proc_cfg` knobs that size and normalize an image.
pub(crate) struct Navit {
    /// The family name that prefixes each error.
    family: &'static str,
    patch_size: u32,
    merge_kernel_size: u32,
    in_patch_limit: u64,
    patch_limit_on_one_side: u32,
    lut: [[f32; 256]; 3],
}

/// Kimi images: MoonViT patches flat, sized by their grid, which the item
/// names `grid` and the model reads as `grid_thws`.
pub(crate) fn engine_fields(mut item: ProcessedItem, grid: &str) -> Result<Vec<EngineField>> {
    use crate::engine_fields::{batched, flat, rows, scalar, take_aux};
    Ok(vec![
        batched("grid_thws", true, take_aux(&mut item, grid)?),
        batched("patches_per_image", false, scalar(rows(&item.feature))),
        flat("pixel_values", false, item.feature),
    ])
}

/// `media_utils.normalize`: numpy runs each in-place f32 op against the f64
/// mean and inverse std in f64, then casts back.
pub(crate) fn normalize_lut(mean: f64, std: f64) -> [f32; 256] {
    let std_inv = 1.0 / std;
    core::array::from_fn(|v| {
        let x = (v as f64 / 255.0) as f32;
        let x = (f64::from(x) - mean) as f32;
        (f64::from(x) * std_inv) as f32
    })
}

impl Navit {
    pub(crate) fn new(
        family: &'static str,
        patch_size: u32,
        merge_kernel_size: u32,
        in_patch_limit: u64,
        patch_limit_on_one_side: u32,
        image_mean: [f64; 3],
        image_std: [f64; 3],
    ) -> Result<Self> {
        let max_side = u64::from(patch_limit_on_one_side) * u64::from(patch_size);
        if patch_size == 0
            || merge_kernel_size == 0
            || !(1..=EXACT_F64).contains(&in_patch_limit)
            || !(1..=EXACT_F64).contains(&max_side)
        {
            return Err(MmError::invalid_input(format!(
                "{family} spec: sizes and limits must be positive and below 2^53"
            )));
        }
        if image_std.iter().any(|s| !s.is_finite() || *s == 0.0)
            || image_mean.iter().any(|m| !m.is_finite())
        {
            return Err(MmError::invalid_input(format!(
                "{family} spec: image_mean must be finite and image_std finite and nonzero"
            )));
        }
        Ok(Self {
            family,
            patch_size,
            merge_kernel_size,
            in_patch_limit,
            patch_limit_on_one_side,
            lut: core::array::from_fn(|c| normalize_lut(image_mean[c], image_std[c])),
        })
    }

    pub(crate) fn side(&self, value: usize) -> Result<u32> {
        u32::try_from(value).map_err(|_| {
            MmError::limit_exceeded(format!("{}: image side exceeds u32", self.family))
        })
    }

    /// `navit_resize_image` from the source size alone.
    pub(crate) fn plan(&self, width: u32, height: u32) -> Result<NavitPlan> {
        if width == 0 || height == 0 {
            return Err(MmError::invalid_input(format!(
                "{}: image dimensions must be positive",
                self.family
            )));
        }
        let (w, h, ps) = (
            u64::from(width),
            u64::from(height),
            u64::from(self.patch_size),
        );
        let max_side = u64::from(self.patch_limit_on_one_side) * ps;
        // Python divides by the exact int product; an f64 product rounds first.
        let cells = (w / ps).max(1) * (h / ps).max(1);
        if cells > EXACT_F64 {
            return Err(MmError::limit_exceeded(format!(
                "{}: image is too large for exact resize planning",
                self.family
            )));
        }
        let scale = 1f64
            .min((self.in_patch_limit as f64 / cells as f64).sqrt())
            .min(max_side as f64 / w as f64)
            .min(max_side as f64 / h as f64);
        let fit = |v: u64| ((v as f64 * scale) as u64).clamp(1, max_side);
        let (new_width, new_height) = (fit(w), fit(h));
        let factor = u64::from(self.merge_kernel_size) * ps;
        let pad = |v: u64| (factor - v % factor) % factor;
        let (pad_width, pad_height) = (pad(new_width), pad(new_height));
        let rows = (new_height + pad_height) / factor;
        let cols = (new_width + pad_width) / factor;
        let limit = u64::from(self.patch_limit_on_one_side);
        let merge = u64::from(self.merge_kernel_size);
        if rows * merge > limit || cols * merge > limit {
            return Err(MmError::invalid_input(format!(
                "{}: token grid exceeds patch_limit_on_one_side",
                self.family
            )));
        }
        Ok(NavitPlan {
            new_width,
            new_height,
            pad_width,
            pad_height,
            num_tokens: usize::try_from(rows * cols).map_err(|_| {
                MmError::limit_exceeded(format!("{}: token count exceeds usize", self.family))
            })?,
        })
    }

    /// Zero-pad `rgb`, which has the plan's size, to the grid, normalize, and
    /// emit patches in row-major order with the image's grid, named
    /// `grid_name`, and source size.
    pub(crate) fn item(
        &self,
        rgb: &[u8],
        plan: &NavitPlan,
        width: u32,
        height: u32,
        grid_name: &str,
    ) -> Result<ProcessedItem> {
        let ps = self.patch_size as usize;
        let (nh, nw) = (plan.new_height as usize, plan.new_width as usize);
        let gh = (nh + plan.pad_height as usize) / ps;
        let gw = (nw + plan.pad_width as usize) / ps;
        let grid = [1, gh as u32, gw as u32];
        Ok(ProcessedItem {
            modality: Modality::Image,
            feature_token_count: plan.num_tokens,
            feature: Tensor {
                shape: vec![gh * gw, 3, ps, ps],
                data: TensorData::F32(self.patchify(rgb, nh, nw, gh, gw)?),
            },
            aux: vec![(
                grid_name.to_string(),
                Tensor {
                    shape: vec![3],
                    data: TensorData::I64(grid.iter().map(|&g| i64::from(g)).collect()),
                },
            )],
            geometry: Some(Geometry::SourceSize { width, height }),
        })
    }

    fn patchify(&self, rgb: &[u8], nh: usize, nw: usize, gh: usize, gw: usize) -> Result<Vec<f32>> {
        let ps = self.patch_size as usize;
        let len = [gw, 3, ps, ps]
            .iter()
            .try_fold(gh, |len, &n| len.checked_mul(n))
            .ok_or_else(|| {
                MmError::limit_exceeded(format!("{}: feature size overflows usize", self.family))
            })?;
        let mut out = Vec::new();
        out.try_reserve_exact(len).map_err(|_| {
            MmError::limit_exceeded(format!("{}: feature allocation failed", self.family))
        })?;
        out.resize(len, 0f32);
        let elems = 3 * ps * ps;
        execution::for_chunks_mut(&mut out, gw * elems, |i, row| {
            for (j, patch) in row.chunks_exact_mut(elems).enumerate() {
                for (c, plane) in patch.chunks_exact_mut(ps * ps).enumerate() {
                    for py in 0..ps {
                        let y = i * ps + py;
                        for px in 0..ps {
                            let x = j * ps + px;
                            let v = if y < nh && x < nw {
                                rgb[(y * nw + x) * 3 + c]
                            } else {
                                0
                            };
                            plane[py * ps + px] = self.lut[c][usize::from(v)];
                        }
                    }
                }
            }
        });
        Ok(out)
    }
}
