// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Ported from OpenCV modules/imgproc/src/resize.cpp, 4.x and 5.x (OpenCV is Apache-2.0
// since 4.5); the file keeps a legacy 3-clause BSD notice, reproduced below.
//
//
//  IMPORTANT: READ BEFORE DOWNLOADING, COPYING, INSTALLING OR USING.
//
//  By downloading, copying, installing or using the software you agree to this license.
//  If you do not agree to this license, do not download, install,
//  copy or use the software.
//
//
//                           License Agreement
//                For Open Source Computer Vision Library
//
// Copyright (C) 2000-2008, 2017, Intel Corporation, all rights reserved.
// Copyright (C) 2009, Willow Garage Inc., all rights reserved.
// Copyright (C) 2014-2015, Itseez Inc., all rights reserved.
// Third party copyrights are property of their respective owners.
//
// Redistribution and use in source and binary forms, with or without modification,
// are permitted provided that the following conditions are met:
//
//   * Redistribution's of source code must retain the above copyright notice,
//     this list of conditions and the following disclaimer.
//
//   * Redistribution's in binary form must reproduce the above copyright notice,
//     this list of conditions and the following disclaimer in the documentation
//     and/or other materials provided with the distribution.
//
//   * The name of the copyright holders may not be used to endorse or promote products
//     derived from this software without specific prior written permission.
//
// This software is provided by the copyright holders and contributors "as is" and
// any express or implied warranties, including, but not limited to, the implied
// warranties of merchantability and fitness for a particular purpose are disclaimed.
// In no event shall the Intel Corporation or contributors be liable for any direct,
// indirect, incidental, special, exemplary, or consequential damages
// (including, but not limited to, procurement of substitute goods or services;
// loss of use, data, or profits; or business interruption) however caused
// and on any theory of liability, whether in contract, strict liability,
// or tort (including negligence or otherwise) arising in any way out of
// the use of this software, even if advised of the possibility of such damage.
//

//! `cv2.resize(image, (out_w, out_h), interpolation=cv2.INTER_AREA)` on a
//! float32 RGB image, with the arithmetic of OpenCV's x86-64 build (no fused
//! multiply-add). OpenCV takes one of three paths:
//!
//! - both sides shrink by whole factors: the mean of each block;
//! - both sides shrink, not both by whole factors: area weights per axis;
//! - a side grows: bilinear interpolation with OpenCV's area-style weights,
//!   on both axes.
//!
//! An aarch64 build of OpenCV fuses some multiply-adds and can differ in the
//! last bit.

use super::resize::ALLOCATION_FAILED;
use super::try_filled;
use crate::{MmError, Result};

/// The items of `iter`, or `LimitExceeded` when `len` of them cannot be allocated.
fn try_collect<T>(len: usize, iter: impl Iterator<Item = T>) -> Result<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| MmError::limit_exceeded(ALLOCATION_FAILED))?;
    out.extend(iter);
    Ok(out)
}

/// Resize interleaved RGB `f32` samples from `h` x `w` to `out_h` x `out_w`.
///
/// `LimitExceeded` when a buffer cannot be allocated.
///
/// # Panics
/// If `src.len() != h * w * 3` (or the product overflows) or a side is 0.
pub fn resize_area_rgb_f32(
    src: &[f32],
    h: usize,
    w: usize,
    out_h: usize,
    out_w: usize,
) -> Result<Vec<f32>> {
    assert!(
        h > 0 && w > 0 && out_h > 0 && out_w > 0,
        "resize_area: empty side"
    );
    assert_eq!(
        h.checked_mul(w).and_then(|n| n.checked_mul(CN)),
        Some(src.len()),
        "resize_area: src length"
    );
    if (h, w) == (out_h, out_w) {
        return try_collect(src.len(), src.iter().copied());
    }
    // cv::resize: `inv_scale = dsize / ssize`, then `scale = 1 / inv_scale`.
    let inv_x = out_w as f64 / w as f64;
    let inv_y = out_h as f64 / h as f64;
    let (scale_x, scale_y) = (1.0 / inv_x, 1.0 / inv_y);
    if scale_x >= 1.0 && scale_y >= 1.0 {
        // `saturate_cast<int>(double)` rounds half to even.
        let (ix, iy) = (scale_x.round_ties_even(), scale_y.round_ties_even());
        if (scale_x - ix).abs() < f64::EPSILON && (scale_y - iy).abs() < f64::EPSILON {
            return area_fast(src, w, out_h, out_w, ix as usize, iy as usize);
        }
        return area(src, h, w, out_h, out_w, scale_x, scale_y);
    }
    linear_area(src, h, w, out_h, out_w, (scale_x, inv_x), (scale_y, inv_y))
}

const CN: usize = 3;

/// `resizeAreaFast_Invoker`: block sums in `ofs` order (rows, then columns),
/// four at a time as `CV_ENABLE_UNROLLED` groups them, times `1 / area`.
fn area_fast(
    src: &[f32],
    w: usize,
    out_h: usize,
    out_w: usize,
    ix: usize,
    iy: usize,
) -> Result<Vec<f32>> {
    let area = ix * iy;
    let scale = 1.0f32 / area as f32;
    let ofs = try_collect(
        area,
        (0..iy).flat_map(|sy| (0..ix).map(move |sx| sy * w * CN + sx * CN)),
    )?;
    let size = out_h.checked_mul(out_w * CN);
    let mut out = try_filled(size, 0.0f32, ALLOCATION_FAILED)?;
    for (dy, row) in out.chunks_exact_mut(out_w * CN).enumerate() {
        let base = dy * iy * w * CN;
        for (dx, value) in row.iter_mut().enumerate() {
            let s = &src[base + ix * (dx - dx % CN) + dx % CN..];
            let mut sum = 0.0f32;
            let mut k = 0;
            while k + 4 <= area {
                sum += s[ofs[k]] + s[ofs[k + 1]] + s[ofs[k + 2]] + s[ofs[k + 3]];
                k += 4;
            }
            for &o in &ofs[k..] {
                sum += s[o];
            }
            *value = sum * scale;
        }
    }
    Ok(out)
}

/// One `computeResizeAreaTab` entry: output index, source index, weight.
struct Weight {
    di: usize,
    si: usize,
    alpha: f32,
}

/// `computeResizeAreaTab`, in pixel units.
fn area_tab(ssize: usize, dsize: usize, scale: f64) -> Result<Vec<Weight>> {
    let mut tab = Vec::new();
    tab.try_reserve_exact(ssize * 2)
        .map_err(|_| MmError::limit_exceeded(ALLOCATION_FAILED))?;
    for dx in 0..dsize {
        let fsx1 = dx as f64 * scale;
        let fsx2 = fsx1 + scale;
        let cell_width = scale.min(ssize as f64 - fsx1);
        let sx2 = (fsx2.floor() as usize).min(ssize - 1);
        let sx1 = (fsx1.ceil() as usize).min(sx2);
        if sx1 as f64 - fsx1 > 1e-3 {
            tab.push(Weight {
                di: dx,
                si: sx1 - 1,
                alpha: ((sx1 as f64 - fsx1) / cell_width) as f32,
            });
        }
        for sx in sx1..sx2 {
            tab.push(Weight {
                di: dx,
                si: sx,
                alpha: (1.0 / cell_width) as f32,
            });
        }
        if fsx2 - sx2 as f64 > 1e-3 {
            tab.push(Weight {
                di: dx,
                si: sx2,
                alpha: ((fsx2 - sx2 as f64).min(1.0).min(cell_width) / cell_width) as f32,
            });
        }
    }
    Ok(tab)
}

/// `ResizeArea_Invoker`: each source row is weighted along x into `buf`, and
/// the rows of one output row are summed in `ytab` order.
fn area(
    src: &[f32],
    h: usize,
    w: usize,
    out_h: usize,
    out_w: usize,
    sx: f64,
    sy: f64,
) -> Result<Vec<f32>> {
    let xtab = area_tab(w, out_w, sx)?;
    let ytab = area_tab(h, out_h, sy)?;
    let width = out_w * CN;
    let mut out = try_filled(out_h.checked_mul(width), 0.0f32, ALLOCATION_FAILED)?;
    let mut buf = try_filled(Some(width), 0.0f32, ALLOCATION_FAILED)?;
    let mut sum = try_filled(Some(width), 0.0f32, ALLOCATION_FAILED)?;
    let mut prev_dy = ytab[0].di;
    for y in &ytab {
        let row = &src[y.si * w * CN..(y.si + 1) * w * CN];
        buf.fill(0.0);
        for x in &xtab {
            let (d, s) = (x.di * CN, x.si * CN);
            for c in 0..CN {
                buf[d + c] += row[s + c] * x.alpha;
            }
        }
        let beta = y.alpha;
        if y.di != prev_dy {
            out[prev_dy * width..][..width].copy_from_slice(&sum);
            for (sum, value) in sum.iter_mut().zip(&buf) {
                *sum = beta * value;
            }
            prev_dy = y.di;
        } else {
            for (sum, value) in sum.iter_mut().zip(&buf) {
                *sum += beta * value;
            }
        }
    }
    out[prev_dy * width..][..width].copy_from_slice(&sum);
    Ok(out)
}

/// The source index and weights `[1 - f, f]` of one output index on the
/// `INTER_AREA` branch of OpenCV's generic linear resize.
fn linear_coeff(d: usize, scale: f64, inv_scale: f64) -> (usize, f32) {
    let s = (d as f64 * scale).floor() as usize;
    let f = ((d + 1) as f64 - (s + 1) as f64 * inv_scale) as f32;
    let f = if f <= 0.0 { 0.0 } else { f - f.floor() };
    (s, f)
}

/// `resizeGeneric_` with `HResizeLinear` / `VResizeLinear` on float, in area mode.
fn linear_area(
    src: &[f32],
    h: usize,
    w: usize,
    out_h: usize,
    out_w: usize,
    (scale_x, inv_x): (f64, f64),
    (scale_y, inv_y): (f64, f64),
) -> Result<Vec<f32>> {
    // Columns at or past `xmax` copy their source sample; their weight is unused.
    let mut xmax = out_w;
    let xs = try_collect(
        out_w,
        (0..out_w).map(|dx| {
            let (mut s, mut f) = linear_coeff(dx, scale_x, inv_x);
            if s + 1 >= w {
                xmax = xmax.min(dx);
                if s >= w - 1 {
                    (s, f) = (w - 1, 0.0);
                }
            }
            (s, 1.0 - f, f)
        }),
    )?;
    let hresize = |row: &[f32], dst: &mut [f32]| {
        for (dx, &(s, a0, a1)) in xs.iter().enumerate() {
            for c in 0..CN {
                let s = s * CN + c;
                dst[dx * CN + c] = if dx < xmax {
                    row[s] * a0 + row[s + CN] * a1
                } else {
                    row[s]
                };
            }
        }
    };
    let width = out_w * CN;
    let mut out = try_filled(out_h.checked_mul(width), 0.0f32, ALLOCATION_FAILED)?;
    let mut rows = [
        try_filled(Some(width), 0.0f32, ALLOCATION_FAILED)?,
        try_filled(Some(width), 0.0f32, ALLOCATION_FAILED)?,
    ];
    let mut cached = [usize::MAX; 2];
    for (dy, dst) in out.chunks_exact_mut(width).enumerate() {
        let (sy, fy) = linear_coeff(dy, scale_y, inv_y);
        let (b0, b1) = (1.0 - fy, fy);
        let wanted = [sy, (sy + 1).min(h - 1)];
        for k in 0..2 {
            if cached[k] != wanted[k] {
                hresize(
                    &src[wanted[k] * w * CN..(wanted[k] + 1) * w * CN],
                    &mut rows[k],
                );
                cached[k] = wanted[k];
            }
        }
        for ((d, s0), s1) in dst.iter_mut().zip(&rows[0]).zip(&rows[1]) {
            *d = s0 * b0 + s1 * b1;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_copies() {
        let src: Vec<f32> = (0..2 * 3 * 3).map(|v| v as f32).collect();
        assert_eq!(resize_area_rgb_f32(&src, 2, 3, 2, 3).unwrap(), src);
    }

    #[test]
    fn whole_factor_is_the_block_mean() {
        // 2x2 blocks: (0 + 3 + 6 + 9) / 4 per channel offset.
        let src: Vec<f32> = (0..2 * 2 * 3).map(|v| v as f32).collect();
        assert_eq!(
            resize_area_rgb_f32(&src, 2, 2, 1, 1).unwrap(),
            [4.5, 5.5, 6.5]
        );
        // `h * w * 3` wraps to 2 here.
        let h = usize::MAX / 3 + 1;
        let wrapped = std::panic::catch_unwind(|| resize_area_rgb_f32(&[0.0; 2], h, 1, h, 1));
        assert!(wrapped.is_err());
    }
}
