// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bit-exact resamplers: PIL's fixed-point kernels, torchvision's uint8
//! antialias path, and ATen's float32 antialias bilinear and bicubic. Which one a family
//! selects is part of its spec — they quantize or round differently, so their
//! outputs are NOT interchangeable at the byte level.

use super::try_filled;
use crate::{MmError, Result, execution};

/// PIL's `PRECISION_BITS` for 8-bit images: weights quantized to i32.
const PIL_PRECISION_BITS: u32 = 32 - 8 - 2;

/// Resampling filters, bit-exact clones of PIL's kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Filter {
    /// support 3.0 — PIL `LANCZOS`.
    Lanczos,
    /// support 2.0, a = -0.5 — PIL `BICUBIC`.
    Bicubic,
    /// support 1.0, a triangle — PIL `BILINEAR`.
    Bilinear,
}

/// A resampler reproduced bit-exactly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Resample {
    /// PIL `Image.resize`, i32 weights.
    Pil(Filter),
    /// ATen's uint8 antialias bicubic — torchvision `resize(antialias=True)` on
    /// a uint8 tensor. i16 weights, so it rounds unlike `Pil(Bicubic)`.
    AtenU8,
    /// ATen's uint8 antialias bilinear: torchvision v2 `resize(antialias=True)`
    /// on a uint8 tensor (the AVX2, AVX-512 and aarch64 dispatch). The weights
    /// of `AtenU8` with PIL's `BILINEAR` filter.
    AtenU8Bilinear,
    /// ATen's float32 antialias bilinear: torchvision v1 `resize` on a uint8
    /// tensor. Bitwise against torch's x86 DEFAULT CPU dispatch, which has no
    /// FMA, for outputs at least 2 pixels wide and downscales below
    /// 1,000,000x. Builds that fuse multiply-adds (x86 AVX2, and ARM even under
    /// DEFAULT) can move a pixel by one; `AtenF32BilinearAvx2` mirrors x86 AVX2
    /// and AVX-512. torchvision v2 keeps uint8 on AVX2, AVX-512 and aarch64, so
    /// it reaches this kernel only under x86 DEFAULT.
    AtenF32Bilinear,
    /// `AtenF32Bilinear` summed like torch's AVX2 and AVX-512 dispatch (taps
    /// in fours, the tail fused): bitwise against torch 2.14.1 on either for
    /// outputs at least 2 pixels wide and downscales below 1,000,000x.
    /// torchvision v1 only; v2 keeps uint8 there. The DEFAULT dispatch can
    /// move a pixel by one.
    AtenF32BilinearAvx2,
    /// ATen's float32 antialias bicubic: torchvision v1 `resize` on a uint8
    /// tensor, clamped and rounded back to u8. Bitwise against torch's AVX2
    /// and AVX-512 CPU dispatch for outputs at least 2 pixels wide; the
    /// DEFAULT dispatch fuses no multiply-add and can move a pixel by one.
    AtenF32Bicubic,
}

/// The fixed-point resamplers. They share PIL's geometry, kernels and
/// per-pass u8 rounding, and differ only in how the weights are quantized.
#[derive(Clone, Copy)]
enum FixedPoint {
    Pil(Filter),
    AtenU8(Filter),
}

impl FixedPoint {
    fn filter(self) -> Filter {
        match self {
            FixedPoint::Pil(filter) => filter,
            FixedPoint::AtenU8(filter) => filter,
        }
    }

    /// Whether a two-axis resize runs the vertical pass first. Each pass
    /// rounds to u8, so the order is visible in the output. ATen always goes
    /// horizontal first; Pillow's `Image.resize` (12.3) shrinks an image
    /// taller than 100× its width vertically first.
    fn vertical_first(self, h: usize, w: usize, out_h: usize) -> bool {
        matches!(self, FixedPoint::Pil(_)) && h > w * 100 && out_h < h
    }

    /// Fixed-point precision for one axis's already-normalized weights. ATen
    /// (`_compute_weights_precision`) takes the widest that stays inside i16.
    fn precision(self, weights: &[f64]) -> u32 {
        match self {
            FixedPoint::Pil(_) => PIL_PRECISION_BITS,
            FixedPoint::AtenU8(_) => {
                let wmax = weights.iter().fold(0.0f64, |m, w| m.max(w.abs()));
                (1..=PIL_PRECISION_BITS)
                    .take_while(|&p| (0.5 + wmax * (1u64 << p) as f64) < (1 << 15) as f64)
                    .last()
                    .unwrap_or(1)
            }
        }
    }
}

impl Filter {
    fn support(self) -> f64 {
        match self {
            Filter::Lanczos => 3.0,
            Filter::Bicubic => 2.0,
            Filter::Bilinear => 1.0,
        }
    }

    fn eval(self, x: f64) -> f64 {
        match self {
            Filter::Lanczos => lanczos(x),
            Filter::Bicubic => bicubic(x),
            Filter::Bilinear => (1.0 - x.abs()).max(0.0),
        }
    }
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    let x = x * std::f64::consts::PI;
    x.sin() / x
}

fn lanczos(x: f64) -> f64 {
    if (-3.0..3.0).contains(&x) {
        sinc(x) * sinc(x / 3.0)
    } else {
        0.0
    }
}

fn bicubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

struct Coeffs {
    bounds: Vec<(usize, usize)>,
    kk: Vec<i32>,
    ksize: usize,
    prec: u32,
}

const ALLOCATION_FAILED: &str = "resize: buffer allocation failed";

fn allocation_failed() -> MmError {
    MmError::limit_exceeded(ALLOCATION_FAILED)
}

fn precompute_coeffs(in_size: usize, out_size: usize, resample: FixedPoint) -> Result<Coeffs> {
    let filter = resample.filter();
    let scale = in_size as f64 / out_size as f64;
    let filterscale = if scale < 1.0 { 1.0 } else { scale };
    let support = filter.support() * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let ss = 1.0 / filterscale;

    let mut kkf = try_filled(out_size.checked_mul(ksize), 0.0f64, ALLOCATION_FAILED)?;
    let mut bounds = try_filled(Some(out_size), (0usize, 0usize), ALLOCATION_FAILED)?;
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let mut xmin = (center - support + 0.5) as i32;
        if xmin < 0 {
            xmin = 0;
        }
        let mut xmax = (center + support + 0.5) as i32;
        if xmax > in_size as i32 {
            xmax = in_size as i32;
        }
        let count = (xmax - xmin) as usize;
        let k = &mut kkf[xx * ksize..(xx + 1) * ksize];
        let mut ww = 0.0f64;
        for (x, kv) in k[..count].iter_mut().enumerate() {
            let w = filter.eval((x as f64 + xmin as f64 - center + 0.5) * ss);
            *kv = w;
            ww += w;
        }
        if ww != 0.0 {
            for kv in k[..count].iter_mut() {
                *kv /= ww;
            }
        }
        bounds[xx] = (xmin as usize, count);
    }

    let prec = resample.precision(&kkf);
    let factor = (1i64 << prec) as f64;
    let mut kk = try_filled(Some(kkf.len()), 0i32, ALLOCATION_FAILED)?;
    for (k, &v) in kk.iter_mut().zip(&kkf) {
        *k = if v < 0.0 {
            (-0.5 + v * factor) as i32
        } else {
            (0.5 + v * factor) as i32
        };
    }
    Ok(Coeffs {
        bounds,
        kk,
        ksize,
        prec,
    })
}

#[inline]
fn clip8(v: i32, prec: u32) -> u8 {
    if v >= 1 << (prec + 8) {
        255
    } else if v <= 0 {
        0
    } else {
        (v >> prec) as u8
    }
}

fn resample_horizontal<const C: usize>(
    src: &[u8],
    h: usize,
    w: usize,
    out_w: usize,
    c: &Coeffs,
) -> Result<Vec<u8>> {
    let mut out = try_filled(
        h.checked_mul(out_w).and_then(|n| n.checked_mul(C)),
        0u8,
        ALLOCATION_FAILED,
    )?;
    execution::for_chunks_mut(&mut out, out_w * C, |y, row| {
        let src_row = &src[y * w * C..(y + 1) * w * C];
        for xx in 0..out_w {
            let (xmin, count) = c.bounds[xx];
            let k = &c.kk[xx * c.ksize..xx * c.ksize + count];
            let mut s = [1i32 << (c.prec - 1); C];
            for (x, &coef) in k.iter().enumerate() {
                let p = (xmin + x) * C;
                for ch in 0..C {
                    s[ch] += src_row[p + ch] as i32 * coef;
                }
            }
            for ch in 0..C {
                row[xx * C + ch] = clip8(s[ch], c.prec);
            }
        }
    });
    Ok(out)
}

fn resample_vertical<const C: usize>(
    src: &[u8],
    w: usize,
    out_h: usize,
    c: &Coeffs,
) -> Result<Vec<u8>> {
    let mut out = try_filled(
        out_h.checked_mul(w).and_then(|n| n.checked_mul(C)),
        0u8,
        ALLOCATION_FAILED,
    )?;
    execution::for_chunks_mut(&mut out, w * C, |yy, row| {
        let (ymin, count) = c.bounds[yy];
        let k = &c.kk[yy * c.ksize..yy * c.ksize + count];
        for x in 0..w {
            let mut s = [1i32 << (c.prec - 1); C];
            for (y, &coef) in k.iter().enumerate() {
                let p = ((ymin + y) * w + x) * C;
                for ch in 0..C {
                    s[ch] += src[p + ch] as i32 * coef;
                }
            }
            for ch in 0..C {
                row[x * C + ch] = clip8(s[ch], c.prec);
            }
        }
    });
    Ok(out)
}

/// Separable resize of a flat HWC RGB buffer, bit-exact against `resample`.
pub fn resize_rgb(
    src: &[u8],
    h: usize,
    w: usize,
    out_h: usize,
    out_w: usize,
    resample: Resample,
) -> Vec<u8> {
    try_resize_rgb(src, h, w, out_h, out_w, resample).expect("the resize buffers fit in memory")
}

/// [`resize_rgb`], or `LimitExceeded` when a buffer of the resize cannot be
/// allocated.
pub(crate) fn try_resize_rgb(
    src: &[u8],
    h: usize,
    w: usize,
    out_h: usize,
    out_w: usize,
    resample: Resample,
) -> Result<Vec<u8>> {
    execution::in_pool(move || {
        let float = |filter, avx2| f32_resize(src, h, w, out_h, out_w, filter, avx2);
        let fixed = match resample {
            Resample::Pil(filter) => FixedPoint::Pil(filter),
            Resample::AtenU8 => FixedPoint::AtenU8(Filter::Bicubic),
            Resample::AtenU8Bilinear => FixedPoint::AtenU8(Filter::Bilinear),
            Resample::AtenF32Bilinear => return float(F32Filter::Bilinear, false),
            Resample::AtenF32BilinearAvx2 => return float(F32Filter::Bilinear, true),
            Resample::AtenF32Bicubic => return float(F32Filter::Bicubic, true),
        };
        resize_passes::<3>(src, h, w, out_h, out_w, fixed)
    })
}

/// PIL `Image.resize(..., BICUBIC)` of a flat HWC RGBA buffer. Pillow resizes
/// RGBA as premultiplied `RGBa` and divides back with truncation; an unchanged
/// size returns a plain copy.
pub fn resize_rgba(src: &[u8], h: usize, w: usize, out_h: usize, out_w: usize) -> Vec<u8> {
    try_resize_rgba(src, h, w, out_h, out_w).expect("the resize buffers fit in memory")
}

/// [`resize_rgba`], or `LimitExceeded` when a buffer of the resize cannot be
/// allocated.
pub(crate) fn try_resize_rgba(
    src: &[u8],
    h: usize,
    w: usize,
    out_h: usize,
    out_w: usize,
) -> Result<Vec<u8>> {
    if (out_h, out_w) == (h, w) {
        return try_copy(src);
    }
    execution::in_pool(move || {
        let mut premultiplied = try_copy(src)?;
        execution::for_chunks_mut(&mut premultiplied, w * 4, |_, row| {
            for px in row.chunks_exact_mut(4) {
                let alpha = u32::from(px[3]);
                for v in &mut px[..3] {
                    let t = u32::from(*v) * alpha + 128;
                    *v = (((t >> 8) + t) >> 8) as u8;
                }
            }
        });
        let bicubic = FixedPoint::Pil(Filter::Bicubic);
        let mut out = resize_passes::<4>(&premultiplied, h, w, out_h, out_w, bicubic)?;
        execution::for_chunks_mut(&mut out, out_w * 4, |_, row| {
            for px in row.chunks_exact_mut(4) {
                let alpha = u32::from(px[3]);
                if alpha != 0 && alpha != 255 {
                    for v in &mut px[..3] {
                        *v = (255 * u32::from(*v) / alpha).min(255) as u8;
                    }
                }
            }
        });
        Ok(out)
    })
}

fn resize_passes<const C: usize>(
    src: &[u8],
    h: usize,
    w: usize,
    out_h: usize,
    out_w: usize,
    fixed: FixedPoint,
) -> Result<Vec<u8>> {
    let coeffs = |in_size, out_size| precompute_coeffs(in_size, out_size, fixed);
    match (out_w != w, out_h != h) {
        (true, true) if fixed.vertical_first(h, w, out_h) => {
            let tmp = resample_vertical::<C>(src, w, out_h, &coeffs(h, out_h)?)?;
            resample_horizontal::<C>(&tmp, out_h, w, out_w, &coeffs(w, out_w)?)
        }
        (true, true) => {
            let tmp = resample_horizontal::<C>(src, h, w, out_w, &coeffs(w, out_w)?)?;
            resample_vertical::<C>(&tmp, out_w, out_h, &coeffs(h, out_h)?)
        }
        (true, false) => resample_horizontal::<C>(src, h, w, out_w, &coeffs(w, out_w)?),
        (false, true) => resample_vertical::<C>(src, w, out_h, &coeffs(h, out_h)?),
        (false, false) => try_copy(src),
    }
}

fn try_copy(src: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    out.try_reserve_exact(src.len())
        .map_err(|_| allocation_failed())?;
    out.extend_from_slice(src);
    Ok(out)
}

#[derive(Clone, Copy)]
enum F32Filter {
    Bilinear,
    Bicubic,
}

impl F32Filter {
    /// Half the interpolation size: the filter's support at scale 1.
    fn half_size(self) -> f32 {
        match self {
            Self::Bilinear => 1.0,
            Self::Bicubic => 2.0,
        }
    }

    /// ATen's `aa_filter`; bicubic is Keys' kernel with `a = -0.5` in f32.
    fn weight(self, x: f32) -> f32 {
        let x = x.abs();
        match self {
            Self::Bilinear => (1.0 - f64::from(x)).max(0.0) as f32,
            Self::Bicubic => {
                let a = -0.5f32;
                if x < 1.0 {
                    ((a + 2.0).mul_add(x, -(a + 3.0)) * x).mul_add(x, 1.0)
                } else if x < 2.0 {
                    a.mul_add(x, -5.0 * a)
                        .mul_add(x, 8.0 * a)
                        .mul_add(x, -4.0 * a)
                } else {
                    0.0
                }
            }
        }
    }
}

/// ATen's `_upsample_{bilinear,bicubic}2d_aa` on f32, then torchvision's
/// clamp and round to u8; each output sums its taps in order.
fn f32_resize(
    src: &[u8],
    h: usize,
    w: usize,
    out_h: usize,
    out_w: usize,
    filter: F32Filter,
    fused: bool,
) -> Result<Vec<u8>> {
    let plane = src.iter().map(|&v| f32::from(v)).collect();
    let plane = f32_passes(plane, (h, w), (out_h, out_w), filter, fused)?;
    Ok(plane.iter().map(|&v| v.round_ties_even() as u8).collect())
}

/// ATen's float32 antialias bilinear of a flat HWC f32 RGB buffer, with no
/// round to u8: torchvision v1 `resize` on a float tensor, summed as
/// [`Resample::AtenF32BilinearAvx2`] sums it.
pub(crate) fn resize_rgb_f32_bilinear(
    src: Vec<f32>,
    h: usize,
    w: usize,
    out_h: usize,
    out_w: usize,
) -> Result<Vec<f32>> {
    execution::in_pool(move || f32_passes(src, (h, w), (out_h, out_w), F32Filter::Bilinear, true))
}

/// [`Resample::AtenF32Bicubic`] with no clamp and round to u8: torch's float32
/// antialias bicubic `interpolate` of a uint8 image cast to float.
pub(crate) fn resize_rgb_f32_bicubic(
    src: &[u8],
    h: usize,
    w: usize,
    out_h: usize,
    out_w: usize,
) -> Result<Vec<f32>> {
    execution::in_pool(move || {
        let mut plane = try_filled(Some(src.len()), 0.0f32, ALLOCATION_FAILED)?;
        plane
            .iter_mut()
            .zip(src)
            .for_each(|(p, &v)| *p = f32::from(v));
        f32_passes(plane, (h, w), (out_h, out_w), F32Filter::Bicubic, true)
    })
}

fn f32_passes(
    mut plane: Vec<f32>,
    (h, w): (usize, usize),
    (out_h, out_w): (usize, usize),
    filter: F32Filter,
    fused: bool,
) -> Result<Vec<f32>> {
    if out_w != w {
        plane = f32_horizontal(&plane, (h, w, out_w), &f32_taps(w, out_w, filter)?, fused)?;
    }
    if out_h != h {
        plane = f32_vertical(&plane, (out_w, out_h), &f32_taps(h, out_h, filter)?, fused)?;
    }
    Ok(plane)
}

/// The f32/f64 mix mirrors ATen's promotions in
/// `_compute_indices_min_size_weights_aa` and `aa_filter`.
fn f32_taps(in_size: usize, out_size: usize, filter: F32Filter) -> Result<Vec<(usize, Vec<f32>)>> {
    let scale = in_size as f32 / out_size as f32;
    let (support, invscale) = if scale >= 1.0 {
        (filter.half_size() * scale, (1.0 / f64::from(scale)) as f32)
    } else {
        (filter.half_size(), 1.0)
    };
    let max_taps = f64::from(support).ceil() as i64 * 2 + 1;
    let mut taps = try_filled(Some(out_size), (0, Vec::new()), ALLOCATION_FAILED)?;
    for (i, tap) in taps.iter_mut().enumerate() {
        let center = (f64::from(scale) * (i as f64 + 0.5)) as f32;
        let xmin = ((f64::from(center - support) + 0.5) as i64).max(0);
        let xmax = ((f64::from(center + support) + 0.5) as i64).min(in_size as i64);
        let len = (xmax - xmin).clamp(0, max_taps) as usize;
        let mut weights = try_filled(Some(len), 0.0f32, ALLOCATION_FAILED)?;
        for (x, weight) in (xmin..).zip(&mut weights) {
            let d = ((f64::from(x as f32 - center) + 0.5) * f64::from(invscale)) as f32;
            *weight = filter.weight(d);
        }
        let total = weights.iter().fold(0.0f32, |sum, &w| sum + w);
        weights.iter_mut().for_each(|w| *w /= total);
        *tap = (xmin as usize, weights);
    }
    Ok(taps)
}

#[inline(always)]
fn weighted_sum(weights: &[f32], fused: bool, value: impl Fn(usize) -> f32) -> f32 {
    // torch's AVX2 and AVX-512 builds multiply taps 1.. four at a time,
    // unfused, and fuse only the leftover (len - 1) % 4 taps.
    let tail = if fused { (weights.len() - 1) % 4 } else { 0 };
    let split = weights.len() - tail;
    let head = (1..split).fold(value(0) * weights[0], |sum, j| sum + value(j) * weights[j]);
    (split..weights.len()).fold(head, |sum, j| value(j).mul_add(weights[j], sum))
}

fn f32_horizontal(
    src: &[f32],
    (h, w, out_w): (usize, usize, usize),
    taps: &[(usize, Vec<f32>)],
    fused: bool,
) -> Result<Vec<f32>> {
    let mut out = try_filled(h.checked_mul(out_w * 3), 0.0f32, ALLOCATION_FAILED)?;
    #[cfg(target_arch = "x86_64")]
    if fused && std::arch::is_x86_feature_detected!("fma") {
        execution::for_chunks_mut(&mut out, out_w * 3, |y, row| {
            // SAFETY: this CPU has FMA.
            unsafe { horizontal_row_fma(row, &src[y * w * 3..(y + 1) * w * 3], taps) }
        });
        return Ok(out);
    }
    execution::for_chunks_mut(&mut out, out_w * 3, |y, row| {
        horizontal_row(row, &src[y * w * 3..(y + 1) * w * 3], taps, fused);
    });
    Ok(out)
}

#[inline(always)]
fn horizontal_row(row: &mut [f32], src_row: &[f32], taps: &[(usize, Vec<f32>)], fused: bool) {
    for (xx, (xmin, weights)) in taps.iter().enumerate() {
        for c in 0..3 {
            row[xx * 3 + c] = weighted_sum(weights, fused, |j| src_row[(xmin + j) * 3 + c]);
        }
    }
}

/// The fused row with `mul_add` as one instruction: a baseline x86-64 build
/// calls libm's `fmaf` for each fused tap. Both round alike.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
fn horizontal_row_fma(row: &mut [f32], src_row: &[f32], taps: &[(usize, Vec<f32>)]) {
    horizontal_row(row, src_row, taps, true);
}

fn f32_vertical(
    src: &[f32],
    (w, out_h): (usize, usize),
    taps: &[(usize, Vec<f32>)],
    fused: bool,
) -> Result<Vec<f32>> {
    let mut out = try_filled(out_h.checked_mul(w * 3), 0.0f32, ALLOCATION_FAILED)?;
    #[cfg(target_arch = "x86_64")]
    if fused && std::arch::is_x86_feature_detected!("fma") {
        execution::for_chunks_mut(&mut out, w * 3, |yy, row| {
            // SAFETY: this CPU has FMA.
            unsafe { vertical_row_fma(row, src, w, &taps[yy]) }
        });
        return Ok(out);
    }
    execution::for_chunks_mut(&mut out, w * 3, |yy, row| {
        vertical_row(row, src, w, &taps[yy], fused);
    });
    Ok(out)
}

#[inline(always)]
fn vertical_row(
    row: &mut [f32],
    src: &[f32],
    w: usize,
    (ymin, weights): &(usize, Vec<f32>),
    fused: bool,
) {
    for (i, v) in row.iter_mut().enumerate() {
        *v = weighted_sum(weights, fused, |j| src[(ymin + j) * w * 3 + i]);
    }
}

/// [`horizontal_row_fma`] for the vertical pass.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
fn vertical_row_fma(row: &mut [f32], src: &[f32], w: usize, taps: &(usize, Vec<f32>)) {
    vertical_row(row, src, w, taps, true);
}

pub fn resize_lanczos_rgb(src: &[u8], h: usize, w: usize, out_h: usize, out_w: usize) -> Vec<u8> {
    resize_rgb(src, h, w, out_h, out_w, Resample::Pil(Filter::Lanczos))
}

/// [`resize_lanczos_rgb`], or `LimitExceeded` when a buffer of the resize cannot
/// be allocated.
pub(crate) fn try_resize_lanczos_rgb(
    src: &[u8],
    h: usize,
    w: usize,
    out_h: usize,
    out_w: usize,
) -> Result<Vec<u8>> {
    try_resize_rgb(src, h, w, out_h, out_w, Resample::Pil(Filter::Lanczos))
}

/// Long-edge rescale targeting `frac` of the long edge, optionally capped;
/// `(w, h)` in, `(w, h)` out.
pub fn scaled_dims(w: usize, h: usize, frac: Option<f64>, cap: Option<i64>) -> (usize, usize) {
    let Some(frac) = frac else {
        return (w, h);
    };
    let long_edge = w.max(h);
    if long_edge == 0 {
        return (w, h);
    }
    let mut target = long_edge as f64 * frac;
    if let Some(cap) = cap {
        let effective_cap = cap.max(long_edge as i64);
        target = target.min(effective_cap as f64);
    }
    let ratio = target / long_edge as f64;
    if ratio == 1.0 {
        return (w, h);
    }
    let scale = |v: usize| ((v as f64 * ratio + 0.5).floor() as i64).max(1) as usize;
    (scale(w), scale(h))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pillow resizes an image taller than 100× its width in two separate
    /// calls, vertical first; ATen keeps horizontal first. Both orders round
    /// to u8 in between, so on noise they disagree and the fused result must
    /// equal the matching two-step composition.
    #[test]
    fn pass_order_follows_the_mirrored_library() {
        let (h, w, oh, ow) = (303, 3, 150, 7);
        let src: Vec<u8> = (0..h * w * 3)
            .map(|i| (i as u32).wrapping_mul(2654435761).to_le_bytes()[3])
            .collect();
        let two_step = |first_vertical: bool, resample| {
            if first_vertical {
                let tmp = resize_rgb(&src, h, w, oh, w, resample);
                resize_rgb(&tmp, oh, w, oh, ow, resample)
            } else {
                let tmp = resize_rgb(&src, h, w, h, ow, resample);
                resize_rgb(&tmp, h, ow, oh, ow, resample)
            }
        };
        for resample in [Resample::Pil(Filter::Bicubic), Resample::AtenU8] {
            let vertical_first = matches!(resample, Resample::Pil(_));
            assert_ne!(two_step(true, resample), two_step(false, resample));
            assert_eq!(
                resize_rgb(&src, h, w, oh, ow, resample),
                two_step(vertical_first, resample),
                "{resample:?}"
            );
        }
        // Not shrinking, or not tall enough: horizontal first for both.
        for (h2, oh2) in [(303, 400), (299, 150)] {
            let src2 = &src[..h2.min(h) * w * 3];
            let h2 = h2.min(h);
            let tmp = resize_rgb(src2, h2, w, h2, ow, Resample::Pil(Filter::Bicubic));
            assert_eq!(
                resize_rgb(src2, h2, w, oh2, ow, Resample::Pil(Filter::Bicubic)),
                resize_rgb(&tmp, h2, ow, oh2, ow, Resample::Pil(Filter::Bicubic))
            );
        }
    }

    // A 6x8 RGB noise source and the outputs PIL and torchvision produce for
    // it, captured from the Python implementations this module mirrors. Noise
    // rather than a gradient: on a smooth ramp the two quantizations agree, so
    // a gradient fixture would pass even with the wrong weight precision.
    const H: usize = 6;
    const W: usize = 8;
    const OH: usize = 4;
    const OW: usize = 5;

    const SRC: [u8; 144] = [
        190, 59, 63, 127, 17, 131, 195, 223, 131, 117, 197, 23, 180, 231, 134, 169, 170, 223, 116,
        136, 248, 146, 177, 33, 145, 56, 122, 216, 106, 202, 86, 216, 83, 28, 146, 123, 147, 31,
        232, 241, 110, 121, 91, 155, 51, 23, 103, 231, 18, 219, 232, 245, 51, 29, 217, 145, 127, 1,
        230, 71, 16, 221, 60, 37, 244, 210, 22, 144, 160, 73, 69, 49, 53, 85, 14, 192, 25, 58, 139,
        237, 23, 131, 213, 62, 201, 68, 101, 141, 29, 40, 150, 12, 68, 176, 56, 46, 147, 67, 142,
        96, 120, 141, 81, 226, 121, 161, 49, 248, 19, 11, 62, 164, 189, 47, 93, 149, 229, 123, 215,
        145, 67, 109, 132, 15, 78, 102, 84, 96, 129, 53, 187, 251, 136, 93, 52, 105, 89, 164, 155,
        54, 64, 42, 79, 61,
    ];
    /// `Image.resize((5, 4), Image.BICUBIC)`.
    const PIL_BICUBIC: [u8; 60] = [
        173, 45, 116, 139, 174, 116, 132, 171, 116, 180, 144, 189, 101, 149, 136, 134, 119, 145,
        168, 150, 90, 41, 181, 107, 94, 164, 148, 54, 95, 108, 115, 72, 74, 144, 180, 77, 129, 115,
        98, 129, 81, 76, 143, 95, 102, 74, 92, 129, 69, 132, 154, 91, 98, 157, 125, 106, 106, 94,
        118, 110,
    ];
    /// `Image.resize((5, 4), Image.LANCZOS)`.
    const PIL_LANCZOS: [u8; 60] = [
        178, 39, 122, 130, 177, 119, 135, 168, 116, 189, 141, 196, 96, 154, 137, 138, 115, 146,
        172, 148, 81, 34, 187, 111, 100, 157, 146, 50, 88, 101, 116, 67, 71, 152, 183, 78, 128,
        123, 90, 121, 80, 78, 147, 100, 105, 73, 90, 126, 63, 136, 166, 92, 92, 163, 129, 103, 98,
        93, 124, 120,
    ];
    /// `torchvision resize([4, 5], BICUBIC, antialias=True)` on the uint8 tensor.
    const ATEN_U8: [u8; 60] = [
        173, 45, 116, 139, 174, 116, 132, 171, 116, 180, 144, 189, 101, 149, 136, 134, 119, 145,
        168, 150, 90, 41, 181, 107, 94, 164, 148, 54, 95, 108, 115, 72, 74, 143, 180, 77, 129, 115,
        98, 129, 81, 76, 143, 95, 102, 74, 92, 129, 69, 132, 154, 91, 98, 157, 125, 106, 106, 94,
        118, 110,
    ];
    /// `Image.resize((5, 6), Image.BICUBIC)` — the horizontal pass alone.
    const PIL_WIDTH_ONLY: [u8; 90] = [
        165, 35, 92, 162, 164, 113, 152, 223, 76, 159, 170, 230, 132, 158, 120, 179, 73, 157, 108,
        185, 117, 87, 89, 177, 198, 107, 117, 45, 127, 156, 112, 148, 150, 202, 127, 87, 6, 233,
        69, 29, 218, 180, 53, 95, 93, 109, 54, 32, 153, 184, 37, 164, 148, 80, 154, 22, 58, 165,
        37, 54, 126, 87, 140, 101, 178, 153, 91, 32, 149, 118, 149, 90, 112, 192, 185, 45, 94, 117,
        56, 107, 147, 95, 143, 156, 130, 76, 114, 87, 68, 61,
    ];
    /// `Image.resize((8, 4), Image.BICUBIC)` — the vertical pass alone.
    const PIL_HEIGHT_ONLY: [u8; 96] = [
        180, 51, 80, 157, 51, 164, 152, 223, 113, 87, 175, 60, 173, 154, 176, 203, 145, 185, 110,
        144, 176, 100, 153, 110, 56, 159, 182, 240, 68, 87, 168, 173, 102, 11, 206, 84, 74, 145,
        125, 112, 180, 168, 52, 137, 105, 59, 70, 113, 81, 90, 72, 167, 57, 79, 129, 231, 62, 138,
        157, 122, 122, 61, 79, 138, 102, 49, 120, 67, 137, 159, 113, 75, 99, 93, 140, 38, 97, 120,
        80, 141, 130, 93, 131, 255, 88, 61, 54, 127, 129, 123, 132, 92, 128, 68, 133, 95,
    ];

    /// torchvision v1 `resize([4, 5], BILINEAR)` on the CHW uint8 tensor under
    /// `ATEN_CPU_CAPABILITY=default` (torch 2.14.1, x86), like the next three.
    const F32_BILINEAR: [u8; 60] = [
        168, 55, 115, 143, 168, 115, 130, 168, 118, 168, 148, 179, 103, 147, 135, 132, 116, 138,
        155, 154, 95, 60, 171, 107, 95, 158, 142, 64, 101, 111, 115, 80, 82, 138, 169, 82, 124,
        117, 101, 129, 90, 84, 135, 95, 101, 76, 93, 128, 75, 130, 147, 94, 102, 150, 122, 105,
        110, 97, 113, 106,
    ];
    /// `resize([6, 5], BILINEAR)`: the horizontal pass alone.
    const F32_WIDTH_ONLY: [u8; 90] = [
        164, 42, 91, 163, 165, 111, 151, 213, 87, 157, 172, 213, 134, 160, 121, 174, 76, 155, 109,
        175, 121, 94, 95, 171, 185, 107, 123, 51, 124, 157, 111, 150, 149, 184, 136, 91, 18, 223,
        74, 29, 214, 169, 52, 100, 94, 110, 60, 32, 151, 178, 39, 164, 140, 77, 154, 32, 59, 165,
        38, 55, 126, 89, 142, 100, 166, 150, 93, 45, 149, 119, 146, 97, 111, 188, 179, 46, 96, 120,
        60, 108, 145, 94, 136, 151, 124, 81, 117, 88, 69, 62,
    ];
    /// `resize([4, 8], BILINEAR)`: the vertical pass alone.
    const F32_HEIGHT_ONLY: [u8; 96] = [
        173, 58, 85, 160, 50, 158, 154, 220, 113, 84, 178, 61, 168, 156, 171, 196, 148, 185, 107,
        143, 174, 100, 149, 107, 64, 150, 171, 229, 66, 90, 165, 179, 101, 24, 200, 87, 80, 141,
        122, 117, 175, 161, 59, 133, 113, 68, 79, 109, 80, 94, 81, 166, 60, 82, 128, 223, 67, 127,
        160, 125, 120, 66, 83, 137, 106, 61, 117, 72, 132, 147, 110, 79, 97, 93, 136, 45, 94, 117,
        83, 145, 126, 94, 135, 250, 92, 62, 56, 127, 127, 120, 132, 90, 126, 72, 130, 92,
    ];
    /// `resize([7, 11], BILINEAR)`, one byte away from an all-FMA sum.
    const F32_UPSCALE: [u8; 231] = [
        190, 59, 63, 153, 34, 103, 149, 83, 131, 191, 222, 126, 135, 203, 48, 148, 214, 78, 178,
        217, 154, 170, 173, 219, 133, 147, 240, 128, 153, 160, 146, 177, 33, 155, 57, 109, 180, 75,
        155, 169, 128, 157, 107, 215, 94, 61, 171, 100, 101, 115, 156, 170, 85, 196, 222, 121, 146,
        137, 142, 109, 77, 138, 132, 49, 119, 189, 63, 161, 193, 165, 108, 132, 214, 102, 97, 163,
        172, 110, 47, 193, 95, 37, 177, 106, 73, 163, 134, 108, 194, 176, 67, 163, 139, 50, 121,
        118, 55, 81, 114, 36, 152, 123, 144, 85, 76, 206, 87, 54, 173, 192, 75, 91, 215, 68, 87,
        183, 74, 104, 143, 91, 90, 137, 123, 87, 97, 117, 102, 72, 87, 124, 62, 48, 87, 79, 60,
        129, 67, 76, 145, 114, 78, 119, 229, 61, 136, 172, 112, 139, 101, 108, 139, 56, 77, 149,
        84, 45, 136, 69, 99, 141, 82, 107, 157, 113, 81, 130, 76, 140, 100, 97, 136, 80, 139, 129,
        84, 193, 128, 125, 106, 220, 91, 54, 154, 68, 60, 63, 146, 161, 72, 121, 141, 155, 106,
        152, 166, 106, 186, 127, 67, 109, 132, 36, 91, 114, 37, 84, 111, 83, 100, 135, 60, 166,
        223, 94, 140, 152, 129, 92, 77, 106, 89, 159, 139, 65, 96, 109, 64, 63, 42, 79, 61,
    ];

    #[test]
    fn matches_pil_and_torchvision_byte_for_byte() {
        let cases: [(Resample, usize, usize, &[u8]); 9] = [
            (Resample::Pil(Filter::Bicubic), OH, OW, &PIL_BICUBIC),
            (Resample::Pil(Filter::Lanczos), OH, OW, &PIL_LANCZOS),
            (Resample::AtenU8, OH, OW, &ATEN_U8),
            (Resample::Pil(Filter::Bicubic), H, OW, &PIL_WIDTH_ONLY),
            (Resample::Pil(Filter::Bicubic), OH, W, &PIL_HEIGHT_ONLY),
            (Resample::AtenF32Bilinear, OH, OW, &F32_BILINEAR),
            (Resample::AtenF32Bilinear, H, OW, &F32_WIDTH_ONLY),
            (Resample::AtenF32Bilinear, OH, W, &F32_HEIGHT_ONLY),
            (Resample::AtenF32Bilinear, 7, 11, &F32_UPSCALE),
        ];
        for (resample, out_h, out_w, expected) in cases {
            let out = resize_rgb(&SRC, H, W, out_h, out_w, resample);
            assert_eq!(out, expected, "{resample:?} to {out_h}x{out_w}");
        }
        assert_eq!(
            resize_lanczos_rgb(&SRC, H, W, OH, OW),
            PIL_LANCZOS,
            "lanczos convenience wrapper"
        );
    }

    fn noise(len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| (((i as u64 + 134_623) * 2_654_435_761 + 1649) >> 20) as u8)
            .collect()
    }

    /// A 256x downscale drives ATen's weight precision to its 22-bit ceiling,
    /// one bit past where a `< 22` search stops; byte 6 tells the two apart.
    /// `torch.nn.functional.interpolate(u8, (1, 4), "bicubic", antialias=True)`,
    /// then torchvision v1 `resize(u8, [1, 4], BILINEAR)` under x86 DEFAULT.
    #[test]
    fn extreme_downscale_reaches_atens_top_precision() {
        let src = noise(1024 * 3);
        assert_eq!(
            resize_rgb(&src, 1, 1024, 1, 4, Resample::AtenU8),
            [130, 131, 123, 127, 128, 128, 126, 128, 128, 128, 124, 131]
        );
        assert_eq!(
            resize_rgb(&src, 1, 1024, 1, 4, Resample::AtenF32Bilinear),
            [131, 130, 123, 126, 129, 127, 126, 128, 128, 128, 123, 131]
        );
    }

    /// 1080x1920 to 576x1024, a size SGLang's Qwen3-VL video pre-resize picks.
    /// On a noisy gradient, an f64 weight total changes 23 bytes; the small
    /// goldens miss it. BLAKE3 of torchvision v1 `resize(BILINEAR)` on the CHW
    /// tensor under x86 DEFAULT.
    #[test]
    fn f32_bilinear_matches_torch_on_a_video_frame() {
        let (h, w) = (1080, 1920);
        let src: Vec<u8> = noise(h * w * 3)
            .into_iter()
            .enumerate()
            .map(|(i, n)| {
                let (y, x) = (i / 3 / w, i / 3 % w);
                let base = [x * 255 / w, y * 255 / h, (x + y) * 127 / (h + w)][i % 3];
                (base as i32 + i32::from(n & 15) - 8).clamp(0, 255) as u8
            })
            .collect();
        let out = resize_rgb(&src, h, w, 576, 1024, Resample::AtenF32Bilinear);
        assert_eq!(
            blake3::hash(&out).to_hex().as_str(),
            "c040d72c2c1d859c609951961303ccd433f1d8211580c10e91709a40e98bf66a"
        );
    }

    /// 40x40 to 84x84 noise (seed 7, the video fixtures' `noise`): BLAKE3 of
    /// torchvision v1 `resize(BICUBIC, antialias=True)` on the CHW uint8
    /// tensor, torch 2.14.1 on AVX-512. Unfused filter weights move 2 bytes.
    #[test]
    fn f32_bicubic_matches_torch_on_an_upscale() {
        let src: Vec<u8> = (0..40 * 40 * 3u64)
            .map(|i| ((i + 7).wrapping_mul(2_654_435_761) >> 20) as u8)
            .collect();
        let out = resize_rgb(&src, 40, 40, 84, 84, Resample::AtenF32Bicubic);
        assert_eq!(
            blake3::hash(&out).to_hex().as_str(),
            "5316374e6f9df6980190192e96eb90a820d1dbf75448717beca7f2cd1866c208"
        );
    }

    /// 300x400 to 75x100 noise (seed 7): an exact 4x downscale, where only
    /// the edge taps round. Fusing every tap moves 13 bytes. BLAKE3 as above.
    #[test]
    fn f32_bicubic_matches_torch_on_a_4x_downscale() {
        let src: Vec<u8> = (0..300 * 400 * 3u64)
            .map(|i| ((i + 7).wrapping_mul(2_654_435_761) >> 20) as u8)
            .collect();
        let out = resize_rgb(&src, 300, 400, 75, 100, Resample::AtenF32Bicubic);
        assert_eq!(
            blake3::hash(&out).to_hex().as_str(),
            "b044e906d89f8ee9693bd06549867a391e5b7463cbb2fa71906910935e3a9b64"
        );
    }

    /// The FMA build of a fused row rounds like the portable build, on taps
    /// of every tail length (0 to 3 fused taps).
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fma_rows_round_like_the_portable_rows() {
        if !std::arch::is_x86_feature_detected!("fma") {
            return;
        }
        let (h, w) = (37, 53);
        let src: Vec<f32> = noise(h * w * 3).into_iter().map(f32::from).collect();
        let bits = |row: &[f32]| row.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
        let mut tails = [false; 4];
        for (out_h, out_w) in [(11, 17), (9, 13), (30, 41), (5, 7)] {
            let taps = f32_taps(w, out_w, F32Filter::Bicubic).unwrap();
            taps.iter()
                .for_each(|(_, weights)| tails[(weights.len() - 1) % 4] = true);
            let (mut portable, mut fma) = (vec![0.0; out_w * 3], vec![0.0; out_w * 3]);
            horizontal_row(&mut portable, &src[..w * 3], &taps, true);
            // SAFETY: FMA was detected above.
            unsafe { horizontal_row_fma(&mut fma, &src[..w * 3], &taps) };
            assert_eq!(bits(&portable), bits(&fma), "horizontal to {out_w}");

            let taps = f32_taps(h, out_h, F32Filter::Bicubic).unwrap();
            let (mut portable, mut fma) = (vec![0.0; w * 3], vec![0.0; w * 3]);
            vertical_row(&mut portable, &src, w, &taps[out_h / 2], true);
            // SAFETY: FMA was detected above.
            unsafe { vertical_row_fma(&mut fma, &src, w, &taps[out_h / 2]) };
            assert_eq!(bits(&portable), bits(&fma), "vertical to {out_h}");
        }
        assert_eq!(tails, [true; 4]);
    }

    /// Noise (seed 7) at sizes where torch's AVX2 and AVX-512 dispatch
    /// differ from DEFAULT: BLAKE3 of torchvision v1 `resize(BILINEAR)` on
    /// the CHW uint8 tensor, torch 2.14.1 on AVX-512 (AVX2 gives the same).
    /// The 3x downscale also fails if the taps group by other than four.
    #[test]
    fn f32_bilinear_avx2_matches_torchs_vector_dispatch() {
        let cases = [
            (
                90,
                90,
                30,
                30,
                "4766af4a51e40b1af547f609545f0b578cbc4270dd7ba10b4f13c43885e0fbfd",
            ),
            (
                1080,
                1920,
                576,
                1024,
                "00c22a470e2d109ceae160b4169dcb459b719f72f0f4d956fed81fccc29c35e3",
            ),
            (
                40,
                40,
                84,
                84,
                "af9157e5f324eee556c889ee070b1c87959e20e0c95b38d8970f51590ef4b0be",
            ),
        ];
        for (h, w, out_h, out_w, digest) in cases {
            let src: Vec<u8> = (0..(h * w * 3) as u64)
                .map(|i| ((i + 7).wrapping_mul(2_654_435_761) >> 20) as u8)
                .collect();
            let out = resize_rgb(&src, h, w, out_h, out_w, Resample::AtenF32BilinearAvx2);
            assert_eq!(
                blake3::hash(&out).to_hex().as_str(),
                digest,
                "{h}x{w} to {out_h}x{out_w}"
            );
        }
    }

    #[test]
    fn identity_resize_copies_the_source() {
        assert_eq!(resize_rgb(&SRC, H, W, H, W, Resample::AtenU8), SRC);
    }

    /// A 6x8 RGBA source with fully transparent, fully opaque and partial
    /// alpha, and `Image.resize((5, 4), Image.BICUBIC)` of it. Pillow resizes
    /// it premultiplied: 58 of the 80 bytes differ from a per-channel resize.
    const SRC_RGBA: [u8; 192] = [
        150, 52, 211, 0, 15, 173, 75, 0, 136, 38, 196, 255, 1, 159, 61, 255, 122, 24, 182, 84, 243,
        145, 47, 205, 107, 10, 168, 0, 228, 130, 33, 0, 93, 251, 154, 0, 214, 116, 18, 0, 79, 237,
        139, 255, 200, 102, 4, 255, 65, 223, 125, 27, 185, 88, 246, 148, 50, 209, 111, 0, 171, 73,
        232, 0, 36, 194, 96, 255, 157, 59, 217, 255, 22, 180, 82, 240, 143, 45, 203, 105, 8, 166,
        68, 0, 128, 31, 189, 0, 249, 151, 54, 255, 114, 16, 175, 255, 235, 137, 39, 255, 100, 2,
        160, 255, 221, 123, 25, 183, 86, 244, 146, 48, 206, 109, 11, 0, 71, 230, 132, 0, 192, 94,
        253, 255, 57, 215, 117, 255, 178, 80, 238, 141, 43, 201, 103, 5, 164, 66, 224, 0, 29, 187,
        89, 0, 149, 52, 210, 255, 14, 172, 75, 255, 135, 37, 196, 98, 0, 158, 60, 219, 121, 23,
        181, 84, 242, 144, 46, 204, 107, 9, 167, 0, 227, 130, 32, 0, 92, 251, 153, 255, 213, 115,
        18, 255, 78, 236, 138, 41, 199, 101, 3, 162,
    ];
    const PIL_RGBA_BICUBIC: [u8; 80] = [
        0, 0, 0, 0, 106, 119, 142, 198, 88, 122, 69, 179, 225, 118, 123, 114, 0, 0, 0, 0, 97, 133,
        139, 177, 91, 152, 120, 226, 166, 99, 74, 72, 255, 138, 159, 59, 174, 85, 137, 174, 170,
        88, 121, 208, 154, 78, 92, 124, 124, 93, 202, 49, 110, 110, 168, 115, 98, 153, 154, 238,
        194, 94, 139, 113, 255, 140, 0, 20, 109, 175, 171, 135, 129, 144, 79, 221, 108, 119, 39,
        122,
    ];

    #[test]
    fn rgba_resize_premultiplies_as_pillow_does() {
        assert_eq!(resize_rgba(&SRC_RGBA, H, W, OH, OW), PIL_RGBA_BICUBIC);
        assert_eq!(
            resize_rgba(&SRC_RGBA, H, W, H, W),
            SRC_RGBA,
            "an unchanged size skips the premultiply round trip"
        );
    }

    #[test]
    fn scaled_dims_takes_the_long_edge_with_an_optional_cap() {
        assert_eq!(scaled_dims(80, 60, None, None), (80, 60));
        assert_eq!(scaled_dims(80, 60, Some(0.5), None), (40, 30));
        assert_eq!(scaled_dims(3, 1, Some(0.1), None), (1, 1));
        assert_eq!(scaled_dims(0, 0, Some(0.5), None), (0, 0));
        // The cap is raised to the source's own long edge, so it bounds
        // upscaling without ever forcing a downscale.
        assert_eq!(scaled_dims(80, 60, Some(2.0), None), (160, 120));
        assert_eq!(scaled_dims(80, 60, Some(2.0), Some(120)), (120, 90));
        assert_eq!(scaled_dims(80, 60, Some(0.9), Some(40)), (72, 54));
    }
}
