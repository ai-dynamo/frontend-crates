// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bit-exact resamplers: PIL's fixed-point kernels, torchvision's uint8
//! antialias path, and ATen's float32 antialias bilinear and bicubic. Which one a family
//! selects is part of its spec — they quantize or round differently, so their
//! outputs are NOT interchangeable at the byte level.

use std::mem::MaybeUninit;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};

use super::try_filled;
use crate::buffers::{self, Pooled};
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
#[derive(Clone, Copy, PartialEq, Eq)]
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

impl Coeffs {
    /// The coefficients of outputs `at` alone.
    fn window(&self, at: Range<usize>) -> Result<Coeffs> {
        let kk = &self.kk[at.start * self.ksize..at.end * self.ksize];
        let mut window = Coeffs {
            kk: try_with_capacity(kk.len())?,
            bounds: try_with_capacity(at.len())?,
            ksize: self.ksize,
            prec: self.prec,
        };
        window.kk.extend_from_slice(kk);
        window.bounds.extend_from_slice(&self.bounds[at]);
        Ok(window)
    }
}

const ALLOCATION_FAILED: &str = "resize: buffer allocation failed";

fn allocation_failed() -> MmError {
    MmError::limit_exceeded(ALLOCATION_FAILED)
}

/// A short source would leave output rows unwritten, and a reused buffer keeps
/// a previous image there.
fn check_rgb_len(src: &[u8], h: usize, w: usize) -> Result<()> {
    match h.checked_mul(w).and_then(|n| n.checked_mul(3)) == Some(src.len()) {
        true => Ok(()),
        false => Err(MmError::invalid_input(
            "resize: the RGB buffer does not match its size",
        )),
    }
}

fn try_with_capacity<T>(len: usize) -> Result<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| allocation_failed())?;
    Ok(out)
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

/// [`precompute_coeffs`] of the axes resized last, most recent first: a
/// stream of same-sized images plans each axis once. Kept only while
/// [`buffers::keeps_idle`], so a caller that never recycles holds no tables.
type CoeffsKey = (usize, usize, FixedPoint);
static KEPT_COEFFS: Mutex<Vec<(CoeffsKey, Coeffs)>> = Mutex::new(Vec::new());

/// A table checked out of [`KEPT_COEFFS`]; dropping it puts the table back.
/// Moving the table in and out allocates nothing that could abort.
struct KeptCoeffs(CoeffsKey, Option<Coeffs>);

impl std::ops::Deref for KeptCoeffs {
    type Target = Coeffs;

    fn deref(&self) -> &Coeffs {
        self.1.as_ref().expect("the table stays until drop")
    }
}

impl Drop for KeptCoeffs {
    fn drop(&mut self) {
        const KEPT: usize = 8;
        const MAX_BYTES: usize = 1 << 20;
        let Some(coeffs) = self.1.take() else {
            return;
        };
        if size_of_val(&*coeffs.kk) + size_of_val(&*coeffs.bounds) > MAX_BYTES {
            return;
        }
        // Under the lock, so set_idle_limit(0) cannot run between the check and the insert.
        let mut kept = KEPT_COEFFS.lock().unwrap_or_else(PoisonError::into_inner);
        if !buffers::keeps_idle() || kept.iter().any(|(k, _)| *k == self.0) {
            return;
        }
        kept.truncate(KEPT - 1);
        if kept.try_reserve(1).is_ok() {
            kept.insert(0, (self.0, coeffs));
        }
    }
}

pub(crate) fn forget_kept_coeffs() {
    KEPT_COEFFS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clear();
}

fn kept_coeffs(in_size: usize, out_size: usize, resample: FixedPoint) -> Result<KeptCoeffs> {
    let key = (in_size, out_size, resample);
    let mut kept = KEPT_COEFFS.lock().unwrap_or_else(PoisonError::into_inner);
    let coeffs = match kept.iter().position(|(k, _)| *k == key) {
        Some(at) => kept.remove(at).1,
        None => {
            drop(kept);
            precompute_coeffs(in_size, out_size, resample)?
        }
    };
    Ok(KeptCoeffs(key, Some(coeffs)))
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

#[inline]
fn horizontal_pixel<const C: usize>(src_row: &[u8], xx: usize, c: &Coeffs) -> [u8; C] {
    let (xmin, count) = c.bounds[xx];
    let k = &c.kk[xx * c.ksize..xx * c.ksize + count];
    let mut s = [1i32 << (c.prec - 1); C];
    for (x, &coef) in k.iter().enumerate() {
        let p = (xmin + x) * C;
        for ch in 0..C {
            s[ch] += src_row[p + ch] as i32 * coef;
        }
    }
    s.map(|v| clip8(v, c.prec))
}

/// `len` values that `fill(index, chunk)` writes in full, in chunks of
/// `chunk` values on the pool. A kept buffer keeps its old values until the
/// fill; in a fresh one each thread clears its own chunks, so the buffer
/// skips a serial zero fill.
fn try_rows<T: Pooled>(
    len: Option<usize>,
    chunk: usize,
    fill: impl Fn(usize, &mut [T]) + Send + Sync,
) -> Result<Vec<T>> {
    let len = len.ok_or_else(allocation_failed)?;
    let mut out = buffers::try_kept(len).map_err(|_| allocation_failed())?;
    if !out.is_empty() {
        out.resize(len, T::default());
        execution::for_chunks_mut(&mut out, chunk, fill);
        return Ok(out);
    }
    execution::for_chunks_mut(&mut out.spare_capacity_mut()[..len], chunk, |i, part| {
        part.iter_mut().for_each(|v| {
            v.write(T::default());
        });
        // SAFETY: the loop above wrote every value of `part`.
        fill(i, unsafe {
            &mut *(part as *mut [MaybeUninit<T>] as *mut [T])
        });
    });
    // SAFETY: the chunks tile all `len` values, and each chunk was written.
    unsafe { out.set_len(len) };
    Ok(out)
}

fn resample_horizontal<const C: usize>(
    src: &[u8],
    h: usize,
    w: usize,
    out_w: usize,
    c: &Coeffs,
) -> Result<Vec<u8>> {
    #[cfg(target_arch = "x86_64")]
    if C == 3 && std::arch::is_x86_feature_detected!("avx2") {
        return avx2::horizontal(src, h, w, out_w, c);
    }
    #[cfg(target_arch = "aarch64")]
    if C == 3 && std::arch::is_aarch64_feature_detected!("neon") {
        return neon::horizontal(src, h, w, out_w, c);
    }
    let len = h.checked_mul(out_w).and_then(|n| n.checked_mul(C));
    try_rows(len, out_w * C, |y, row| {
        let src_row = &src[y * w * C..(y + 1) * w * C];
        for (xx, px) in row.chunks_exact_mut(C).enumerate() {
            px.copy_from_slice(&horizontal_pixel::<C>(src_row, xx, c));
        }
    })
}

fn resample_vertical<const C: usize>(
    src: &[u8],
    w: usize,
    out_h: usize,
    c: &Coeffs,
) -> Result<Vec<u8>> {
    let len = out_h.checked_mul(w).and_then(|n| n.checked_mul(C));
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        let pairs = VerticalPairs::new(c)?;
        return try_rows(len, w * C, |yy, row| {
            // SAFETY: this CPU has AVX2.
            unsafe { fixed_vertical_row_avx2(row, src, yy, c, &pairs) }
        });
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        let wide = neon::wide(c);
        return try_rows(len, w * C, |yy, row| {
            let first = c.bounds[yy].0;
            // SAFETY: this CPU has NEON.
            unsafe { neon::vertical_window(row, &src[first * w * C..], yy, c, wide) }
        });
    }
    try_rows(len, w * C, |yy, row| fixed_vertical_row(row, src, yy, c))
}

/// Each output row's taps as `[lo0, lo1]` and `[hi0, hi1]` i16 lane pairs
/// (see `avx2::Pairs`), made once per pass.
#[cfg(target_arch = "x86_64")]
struct VerticalPairs {
    pairs: Vec<(i32, i32)>,
    stride: usize,
    wide: bool,
}

#[cfg(target_arch = "x86_64")]
impl VerticalPairs {
    fn new(c: &Coeffs) -> Result<Self> {
        let wide = c.kk.iter().any(|&v| i16::try_from(v).is_err());
        let split = |v: i32| match wide {
            true => ((v & 0x7fff) as u32, (v >> 15) as u16 as u32),
            false => (v as u16 as u32, 0),
        };
        let stride = c.ksize.div_ceil(2);
        let mut pairs = try_with_capacity(c.bounds.len() * stride)?;
        for (yy, &(_, count)) in c.bounds.iter().enumerate() {
            let tap = |t: usize| match t < count {
                true => split(c.kk[yy * c.ksize + t]),
                false => (0, 0),
            };
            for p in 0..stride {
                let ((l0, h0), (l1, h1)) = (tap(2 * p), tap(2 * p + 1));
                pairs.push(((l0 | l1 << 16) as i32, (h0 | h1 << 16) as i32));
            }
        }
        Ok(VerticalPairs {
            pairs,
            stride,
            wide,
        })
    }
}

#[inline(always)]
fn fixed_vertical_row(row: &mut [u8], src: &[u8], yy: usize, c: &Coeffs) {
    let (ymin, count) = c.bounds[yy];
    let k = &c.kk[yy * c.ksize..yy * c.ksize + count];
    let n = row.len();
    let mut sums = [0i32; 256];
    for (at, out) in (0..).step_by(sums.len()).zip(row.chunks_mut(sums.len())) {
        let s = &mut sums[..out.len()];
        s.fill(1 << (c.prec - 1));
        for (y, &coef) in k.iter().enumerate() {
            let src_row = &src[(ymin + y) * n + at..][..out.len()];
            for (s, &v) in s.iter_mut().zip(src_row) {
                *s += v as i32 * coef;
            }
        }
        for (v, &s) in out.iter_mut().zip(&*s) {
            *v = clip8(s, c.prec);
        }
    }
}

/// [`fixed_vertical_row`] with two source rows per `madd`: the same integer
/// sums mod 2^32, so every byte is equal.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn fixed_vertical_row_avx2(row: &mut [u8], src: &[u8], yy: usize, c: &Coeffs, p: &VerticalPairs) {
    let ymin = c.bounds[yy].0;
    fixed_vertical_window_avx2(row, &src[ymin * row.len()..], yy, c, p);
}

/// Like the full-frame pass, but `src` starts at this output's first tap.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn fixed_vertical_window_avx2(
    row: &mut [u8],
    src: &[u8],
    yy: usize,
    c: &Coeffs,
    p: &VerticalPairs,
) {
    use std::arch::x86_64::*;
    let n = row.len();
    let count = c.bounds[yy].1;
    match (count.div_ceil(2), p.wide) {
        (1, true) => return vertical_pairs_avx2::<1, true>(row, src, yy, c, p),
        (2, true) => return vertical_pairs_avx2::<2, true>(row, src, yy, c, p),
        (3, true) => return vertical_pairs_avx2::<3, true>(row, src, yy, c, p),
        (4, true) => return vertical_pairs_avx2::<4, true>(row, src, yy, c, p),
        (1, false) => return vertical_pairs_avx2::<1, false>(row, src, yy, c, p),
        (2, false) => return vertical_pairs_avx2::<2, false>(row, src, yy, c, p),
        (3, false) => return vertical_pairs_avx2::<3, false>(row, src, yy, c, p),
        (4, false) => return vertical_pairs_avx2::<4, false>(row, src, yy, c, p),
        _ => {}
    }
    let k = &c.kk[yy * c.ksize..yy * c.ksize + count];
    let pairs = &p.pairs[yy * p.stride..][..count.div_ceil(2)];
    let wide = p.wide;
    let init = _mm256_set1_epi32(1 << (c.prec - 1));
    let shift = _mm_cvtsi32_si128(c.prec as i32);
    let clip = |v: __m256i| {
        _mm256_min_epi32(
            _mm256_max_epi32(_mm256_sra_epi32(v, shift), _mm256_setzero_si256()),
            _mm256_set1_epi32(255),
        )
    };
    let load = |y: usize, x: usize| {
        let at = &src[y * n + x..][..16];
        // SAFETY: `at` holds 16 bytes.
        _mm256_cvtepu8_epi16(unsafe { _mm_loadu_si128(at.as_ptr().cast()) })
    };
    let mut x = 0;
    while x + 16 <= n {
        let mut acc = [init, init, _mm256_setzero_si256(), _mm256_setzero_si256()];
        for (p, &(lo, hi)) in pairs.iter().enumerate() {
            let r0 = load(2 * p, x);
            let r1 = match 2 * p + 1 < count {
                true => load(2 * p + 1, x),
                false => _mm256_setzero_si256(),
            };
            let v = [_mm256_unpacklo_epi16(r0, r1), _mm256_unpackhi_epi16(r0, r1)];
            let lo = _mm256_set1_epi32(lo);
            acc[0] = _mm256_add_epi32(acc[0], _mm256_madd_epi16(v[0], lo));
            acc[1] = _mm256_add_epi32(acc[1], _mm256_madd_epi16(v[1], lo));
            if wide {
                let hi = _mm256_set1_epi32(hi);
                acc[2] = _mm256_add_epi32(acc[2], _mm256_madd_epi16(v[0], hi));
                acc[3] = _mm256_add_epi32(acc[3], _mm256_madd_epi16(v[1], hi));
            }
        }
        let [a, b] = [0, 1].map(|i| {
            clip(_mm256_add_epi32(
                acc[i],
                _mm256_slli_epi32::<15>(acc[i + 2]),
            ))
        });
        // Lanes hold outputs 0-3, 8-11 (a) and 4-7, 12-15 (b): packs puts them in order.
        let v = _mm256_packus_epi16(_mm256_packs_epi32(a, b), _mm256_setzero_si256());
        let v = _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0b1000>(v));
        // SAFETY: `x + 16 <= n`.
        unsafe { _mm_storeu_si128(row[x..x + 16].as_mut_ptr().cast(), v) };
        x += 16;
    }
    for (i, v) in row.iter_mut().enumerate().skip(x) {
        let s = (k.iter().enumerate()).fold(1i32 << (c.prec - 1), |s, (y, &coef)| {
            s.wrapping_add(src[y * n + i] as i32 * coef)
        });
        *v = clip8(s, c.prec);
    }
}

/// [`fixed_vertical_row_avx2`] for `P` tap pairs: the rows and the broadcast
/// taps are fixed before the loop. A pair with one tap reads its row twice
/// against a zero tap, which adds nothing.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn vertical_pairs_avx2<const P: usize, const WIDE: bool>(
    row: &mut [u8],
    src: &[u8],
    yy: usize,
    c: &Coeffs,
    p: &VerticalPairs,
) {
    use std::arch::x86_64::*;
    let n = row.len();
    let count = c.bounds[yy].1;
    let pairs: &[(i32, i32); P] = p.pairs[yy * p.stride..][..P].try_into().expect("P pairs");
    let rows: [[&[u8]; 2]; P] = std::array::from_fn(|p| {
        let y = |t: usize| (2 * p + t).min(count - 1);
        [0, 1].map(|t| &src[y(t) * n..][..n])
    });
    let lo = pairs.map(|(lo, _)| _mm256_set1_epi32(lo));
    let hi = pairs.map(|(_, hi)| _mm256_set1_epi32(hi));
    let init = _mm256_set1_epi32(1 << (c.prec - 1));
    let shift = _mm_cvtsi32_si128(c.prec as i32);
    let mut x = 0;
    while x + 16 <= n {
        // SAFETY: every row holds `n` bytes and `x + 16 <= n`.
        let load =
            |r: &[u8]| _mm256_cvtepu8_epi16(unsafe { _mm_loadu_si128(r.as_ptr().add(x).cast()) });
        let mut acc = [init, init, _mm256_setzero_si256(), _mm256_setzero_si256()];
        for p in 0..P {
            let (r0, r1) = (load(rows[p][0]), load(rows[p][1]));
            let v = [_mm256_unpacklo_epi16(r0, r1), _mm256_unpackhi_epi16(r0, r1)];
            acc[0] = _mm256_add_epi32(acc[0], _mm256_madd_epi16(v[0], lo[p]));
            acc[1] = _mm256_add_epi32(acc[1], _mm256_madd_epi16(v[1], lo[p]));
            if WIDE {
                acc[2] = _mm256_add_epi32(acc[2], _mm256_madd_epi16(v[0], hi[p]));
                acc[3] = _mm256_add_epi32(acc[3], _mm256_madd_epi16(v[1], hi[p]));
            }
        }
        let [a, b] = [0, 1].map(|i| {
            let v = match WIDE {
                true => _mm256_add_epi32(acc[i], _mm256_slli_epi32::<15>(acc[i + 2])),
                false => acc[i],
            };
            _mm256_min_epi32(
                _mm256_max_epi32(_mm256_sra_epi32(v, shift), _mm256_setzero_si256()),
                _mm256_set1_epi32(255),
            )
        });
        let v = _mm256_packus_epi16(_mm256_packs_epi32(a, b), _mm256_setzero_si256());
        let v = _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0b1000>(v));
        // SAFETY: `x + 16 <= n`.
        unsafe { _mm_storeu_si128(row.as_mut_ptr().add(x).cast(), v) };
        x += 16;
    }
    let k = &c.kk[yy * c.ksize..yy * c.ksize + count];
    for (i, v) in row.iter_mut().enumerate().skip(x) {
        let s = (k.iter().enumerate()).fold(1i32 << (c.prec - 1), |s, (y, &coef)| {
            s.wrapping_add(src[y * n + i] as i32 * coef)
        });
        *v = clip8(s, c.prec);
    }
}

/// The RGB horizontal pass on AVX2: the scalar pass's integer sums in i32
/// lanes, so every byte is equal.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{Coeffs, horizontal_pixel, try_rows, try_with_capacity};
    use std::arch::x86_64::*;

    /// PIL's 22-bit taps split as `hi << 15 | lo` into two sums that may wrap;
    /// `(hi << 15) + lo` still equals the scalar sum mod 2^32.
    struct Pairs {
        lo: Vec<i32>,
        hi: Vec<i32>,
        stride: usize,
    }

    impl Pairs {
        fn new(c: &Coeffs, groups: &[(usize, Option<usize>)]) -> crate::Result<Self> {
            let wide = c.kk.iter().any(|&v| i16::try_from(v).is_err());
            let split = |v: i32| -> (u16, u16) {
                if wide {
                    ((v & 0x7fff) as u16, (v >> 15) as u16)
                } else {
                    (v as u16, 0)
                }
            };
            let len = c.bounds.len() * groups.len();
            let mut lo = try_with_capacity(len)?;
            let mut hi = try_with_capacity(if wide { len } else { 0 })?;
            for (i, &(_, count)) in c.bounds.iter().enumerate() {
                let tap = |t: Option<usize>| match t {
                    Some(t) if t < count => split(c.kk[i * c.ksize + t]),
                    _ => (0, 0),
                };
                for &(t0, t1) in groups {
                    let ((l0, h0), (l1, h1)) = (tap(Some(t0)), tap(t1));
                    lo.push((l0 as u32 | (l1 as u32) << 16) as i32);
                    if wide {
                        hi.push((h0 as u32 | (h1 as u32) << 16) as i32);
                    }
                }
            }
            Ok(Pairs {
                lo,
                hi,
                stride: groups.len(),
            })
        }

        fn wide(&self) -> bool {
            !self.hi.is_empty()
        }

        fn at(&self, i: usize) -> (&[i32], &[i32]) {
            let lo = &self.lo[i * self.stride..(i + 1) * self.stride];
            match self.wide() {
                true => (lo, &self.hi[i * self.stride..(i + 1) * self.stride]),
                false => (lo, lo),
            }
        }
    }

    /// From five RGB pixels in 16 bytes, `[c0, c1]` i16 pairs per channel:
    /// taps 0-1, taps 2-3, tap 4 alone.
    const SHUFFLES: [[i8; 16]; 3] = [
        [0, -1, 3, -1, 1, -1, 4, -1, 2, -1, 5, -1, -1, -1, -1, -1],
        [6, -1, 9, -1, 7, -1, 10, -1, 8, -1, 11, -1, -1, -1, -1, -1],
        [
            12, -1, -1, -1, 13, -1, -1, -1, 14, -1, -1, -1, -1, -1, -1, -1,
        ],
    ];

    /// Four rows at a time, one per 128-bit lane of two vectors.
    struct Horizontal<'a> {
        c: &'a Coeffs,
        pairs: Pairs,
        full: usize,
        rest: usize,
        /// Pixels from here on would load past the row; they go scalar.
        simd_end: usize,
    }

    impl<'a> Horizontal<'a> {
        fn new(c: &'a Coeffs, w: usize) -> crate::Result<Self> {
            let taps = c.bounds.iter().map(|b| b.1).max().unwrap_or(0);
            let (full, rest) = (taps / 5, (taps % 5).div_ceil(2));
            let mut groups = try_with_capacity(3 * full + rest)?;
            for t in (0..full).map(|load| load * 5) {
                groups.extend([(t, Some(t + 1)), (t + 2, Some(t + 3)), (t + 4, None)]);
            }
            for t in (0..rest).map(|j| full * 5 + 2 * j) {
                groups.push((t, Some(t + 1)));
            }
            let loads = full + (rest > 0) as usize;
            let simd_end = c
                .bounds
                .iter()
                .take_while(|&&(xmin, _)| (xmin + 5 * loads) * 3 < w * 3)
                .count();
            Ok(Horizontal {
                c,
                pairs: Pairs::new(c, &groups)?,
                full,
                rest,
                simd_end,
            })
        }

        fn rows(&self, src: &[u8], row_in: usize, out: &mut [u8]) {
            let row_out = self.c.bounds.len() * 3;
            let n = out.len() / row_out;
            if n == 4 {
                // SAFETY: the dispatcher checked that the CPU has AVX2.
                return unsafe { self.rows4(&src[..4 * row_in], out) };
            }
            for (src_row, out_row) in src.chunks(row_in).zip(out.chunks_exact_mut(row_out)) {
                for (xx, pixel) in out_row.chunks_exact_mut(3).enumerate() {
                    pixel.copy_from_slice(&horizontal_pixel::<3>(src_row, xx, self.c));
                }
            }
        }

        #[target_feature(enable = "avx2")]
        fn rows4(&self, src: &[u8], out: &mut [u8]) {
            match (self.pairs.wide(), self.pairs.stride) {
                (false, 1) => self.rows4_impl::<false, 1>(src, out),
                (false, 2) => self.rows4_impl::<false, 2>(src, out),
                (false, 3) => self.rows4_impl::<false, 3>(src, out),
                (false, 4) => self.rows4_impl::<false, 4>(src, out),
                (false, 5) => self.rows4_impl::<false, 5>(src, out),
                (false, 6) => self.rows4_impl::<false, 6>(src, out),
                (false, 7) => self.rows4_impl::<false, 7>(src, out),
                (false, 8) => self.rows4_impl::<false, 8>(src, out),
                (false, 9) => self.rows4_impl::<false, 9>(src, out),
                (false, 10) => self.rows4_impl::<false, 10>(src, out),
                (false, 11) => self.rows4_impl::<false, 11>(src, out),
                (false, 12) => self.rows4_impl::<false, 12>(src, out),
                (false, _) => self.rows4_impl::<false, 0>(src, out),
                (true, 1) => self.rows4_impl::<true, 1>(src, out),
                (true, 2) => self.rows4_impl::<true, 2>(src, out),
                (true, 3) => self.rows4_impl::<true, 3>(src, out),
                (true, 4) => self.rows4_impl::<true, 4>(src, out),
                (true, 5) => self.rows4_impl::<true, 5>(src, out),
                (true, 6) => self.rows4_impl::<true, 6>(src, out),
                (true, 7) => self.rows4_impl::<true, 7>(src, out),
                (true, 8) => self.rows4_impl::<true, 8>(src, out),
                (true, 9) => self.rows4_impl::<true, 9>(src, out),
                (true, 10) => self.rows4_impl::<true, 10>(src, out),
                (true, 11) => self.rows4_impl::<true, 11>(src, out),
                (true, 12) => self.rows4_impl::<true, 12>(src, out),
                (true, _) => self.rows4_impl::<true, 0>(src, out),
            }
        }

        #[target_feature(enable = "avx2")]
        fn rows4_impl<const WIDE: bool, const G: usize>(&self, src: &[u8], out: &mut [u8]) {
            let c = self.c;
            let out_w = c.bounds.len();
            let (row_in, row_out) = (src.len() / 4, out_w * 3);
            assert!(src.len() == 4 * row_in && out.len() == 4 * row_out);
            // The last load of a pixel ends at `(xmin + 5 * loads) * 3 + 1`.
            if let Some(&(xmin, _)) = c.bounds[..self.simd_end].last() {
                assert!((xmin + 5 * (self.full + (self.rest > 0) as usize)) * 3 < row_in);
            }
            let k = Kernel {
                shuffles: SHUFFLES.map(|m| {
                    // SAFETY: `m` is 16 bytes.
                    _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(m.as_ptr().cast()) })
                }),
                init: _mm256_set1_epi32(1 << (c.prec - 1)),
                shift: _mm_cvtsi32_si128(c.prec as i32),
                full: self.full,
                src: src.as_ptr(),
                row_in,
            };
            let d = out.as_mut_ptr();
            let taps = |xx: usize| {
                let (lo, hi) = self.pairs.at(xx);
                (c.bounds[xx].0, lo, hi)
            };
            // Two pixels per step, 6 bytes per row stored as 8: the last two
            // spill into pixel `xx + 2`, written next.
            const COMPACT: [i8; 16] = [0, 1, 2, 4, 5, 6, -1, -1, 8, 9, 10, 12, 13, 14, -1, -1];
            // SAFETY: `COMPACT` is 16 bytes.
            let compact =
                _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(COMPACT.as_ptr().cast()) });
            let mut xx = 0;
            while xx + 1 < self.simd_end && xx + 2 < out_w {
                // SAFETY: `xx + 1 < simd_end`, so the loads stay inside the rows.
                let (a, b) = unsafe {
                    (
                        k.pixel::<WIDE, G>(taps(xx)),
                        k.pixel::<WIDE, G>(taps(xx + 1)),
                    )
                };
                let v01 = _mm256_packs_epi32(clip8(a[0], k.shift), clip8(b[0], k.shift));
                let v23 = _mm256_packs_epi32(clip8(a[1], k.shift), clip8(b[1], k.shift));
                let v = _mm256_shuffle_epi8(_mm256_packus_epi16(v01, v23), compact);
                let px = [
                    _mm256_extract_epi64::<0>(v),
                    _mm256_extract_epi64::<2>(v),
                    _mm256_extract_epi64::<1>(v),
                    _mm256_extract_epi64::<3>(v),
                ];
                for (r, p) in px.into_iter().enumerate() {
                    // SAFETY: `xx * 3 + 8 <= row_out` since `xx + 2 < out_w`.
                    unsafe { d.add(r * row_out + xx * 3).cast::<i64>().write_unaligned(p) };
                }
                xx += 2;
            }
            for xx in xx..self.simd_end {
                // SAFETY: as above.
                let a = unsafe { k.pixel::<WIDE, G>(taps(xx)) };
                let v = _mm256_packs_epi32(clip8(a[0], k.shift), clip8(a[1], k.shift));
                let v = _mm256_packus_epi16(v, v);
                let px = [
                    _mm256_cvtsi256_si32(v),
                    _mm256_extract_epi32::<4>(v),
                    _mm256_extract_epi32::<1>(v),
                    _mm256_extract_epi32::<5>(v),
                ];
                for (r, p) in px.into_iter().enumerate() {
                    out[r * row_out + xx * 3..][..3].copy_from_slice(&p.to_le_bytes()[..3]);
                }
            }
            for xx in self.simd_end..out_w {
                for r in 0..4 {
                    let px = horizontal_pixel::<3>(&src[r * row_in..(r + 1) * row_in], xx, c);
                    out[r * row_out + xx * 3..][..3].copy_from_slice(&px);
                }
            }
        }
    }

    struct Kernel {
        shuffles: [__m256i; 3],
        init: __m256i,
        shift: __m128i,
        full: usize,
        /// Four rows of `row_in` bytes.
        src: *const u8,
        row_in: usize,
    }

    impl Kernel {
        /// One pixel's `[R, G, B, 0]` sums for rows 0-1 and rows 2-3. `G > 0`
        /// fixes the tap groups (group `g` reads load `g / 3` through shuffle
        /// `g % 3`), so the loop unrolls; `G == 0` reads them from the taps.
        ///
        /// # Safety
        ///
        /// Every 16-byte load from `xmin * 3` on must stay inside the rows.
        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn pixel<const WIDE: bool, const G: usize>(
            &self,
            (xmin, lo, hi): (usize, &[i32], &[i32]),
        ) -> [__m256i; 2] {
            let (s, row_in) = (self.src, self.row_in);
            // SAFETY: the caller's contract.
            let load = |off: usize| unsafe {
                [
                    _mm256_loadu2_m128i(s.add(row_in + off).cast(), s.add(off).cast()),
                    _mm256_loadu2_m128i(
                        s.add(3 * row_in + off).cast(),
                        s.add(2 * row_in + off).cast(),
                    ),
                ]
            };
            let mut acc = [
                self.init,
                self.init,
                _mm256_setzero_si256(),
                _mm256_setzero_si256(),
            ];
            if G > 0 {
                let (lo, hi) = (&lo[..G], &hi[..G]);
                let mut v = load(xmin * 3);
                for g in 0..G {
                    if g > 0 && g % 3 == 0 {
                        v = load(xmin * 3 + 15 * (g / 3));
                    }
                    madd2::<WIDE>(&mut acc, v, self.shuffles[g % 3], lo[g], hi[g]);
                }
                return [0, 1].map(|i| match WIDE {
                    true => _mm256_add_epi32(acc[i], _mm256_slli_epi32::<15>(acc[i + 2])),
                    false => acc[i],
                });
            }
            let mut off = xmin * 3;
            let (lo3, lo_rest) = lo.split_at(3 * self.full);
            let (hi3, hi_rest) = hi.split_at(3 * self.full);
            for (k, kh) in lo3.chunks_exact(3).zip(hi3.chunks_exact(3)) {
                let v = load(off);
                for j in 0..3 {
                    madd2::<WIDE>(&mut acc, v, self.shuffles[j], k[j], kh[j]);
                }
                off += 15;
            }
            if !lo_rest.is_empty() {
                let v = load(off);
                for j in 0..lo_rest.len() {
                    madd2::<WIDE>(&mut acc, v, self.shuffles[j], lo_rest[j], hi_rest[j]);
                }
            }
            [0, 1].map(|i| match WIDE {
                true => _mm256_add_epi32(acc[i], _mm256_slli_epi32::<15>(acc[i + 2])),
                false => acc[i],
            })
        }
    }

    /// Clamping before the packs lets LLVM drop the clamps it otherwise emits
    /// for each pack.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn clip8(v: __m256i, shift: __m128i) -> __m256i {
        let v = _mm256_sra_epi32(v, shift);
        _mm256_min_epi32(
            _mm256_max_epi32(v, _mm256_setzero_si256()),
            _mm256_set1_epi32(255),
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn madd2<const WIDE: bool>(
        acc: &mut [__m256i; 4],
        v: [__m256i; 2],
        shuffle: __m256i,
        lo: i32,
        hi: i32,
    ) {
        let pix = v.map(|v| _mm256_shuffle_epi8(v, shuffle));
        let k = _mm256_set1_epi32(lo);
        acc[0] = _mm256_add_epi32(acc[0], _mm256_madd_epi16(pix[0], k));
        acc[1] = _mm256_add_epi32(acc[1], _mm256_madd_epi16(pix[1], k));
        if WIDE {
            let k = _mm256_set1_epi32(hi);
            acc[2] = _mm256_add_epi32(acc[2], _mm256_madd_epi16(pix[0], k));
            acc[3] = _mm256_add_epi32(acc[3], _mm256_madd_epi16(pix[1], k));
        }
    }

    pub(super) fn horizontal(
        src: &[u8],
        h: usize,
        w: usize,
        out_w: usize,
        c: &Coeffs,
    ) -> crate::Result<Vec<u8>> {
        let pass = Horizontal::new(c, w)?;
        let (row_in, row_out) = (w * 3, out_w * 3);
        try_rows(h.checked_mul(row_out), 4 * row_out, |i, rows| {
            pass.rows(&src[4 * i * row_in..], row_in, rows);
        })
    }
}

#[cfg(target_arch = "x86_64")]
mod bilinear_up;
#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod split_four;

/// The fixed-point resample of a resize that the one-thread split-four
/// bands take: both axes change, in the mirrored library's pass order, and
/// the output is taller than one band.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn banded_fixed(
    resample: Resample,
    h: usize,
    w: usize,
    out_h: usize,
    out_w: usize,
) -> Option<FixedPoint> {
    let fixed = match resample {
        Resample::Pil(filter) => FixedPoint::Pil(filter),
        Resample::AtenU8 if w.max(h) >= 2048 => FixedPoint::AtenU8(Filter::Bicubic),
        _ => return None,
    };
    let banded = h != out_h
        && w != out_w
        && !fixed.vertical_first(h, w, out_h)
        && out_w
            .checked_mul(3)
            .is_some_and(|n| n != 0 && h > split_four::BAND_BYTES / n)
        && execution::threads() == 1;
    banded.then_some(fixed)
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
    check_rgb_len(src, h, w)?;
    // Decide before entering the pool: inside a worker, `threads()` is 1
    // even when the usual two passes would fan out over multiple cores.
    #[cfg(target_arch = "x86_64")]
    if let Some(fixed) = banded_fixed(resample, h, w, out_h, out_w) {
        let dot = split_four::vnni::available();
        if dot
            || (fixed == FixedPoint::Pil(Filter::Lanczos)
                && std::arch::is_x86_feature_detected!("avx2"))
        {
            let ch = kept_coeffs(w, out_w, fixed)?;
            let cv = kept_coeffs(h, out_h, fixed)?;
            let out = if dot {
                // SAFETY: available() checked the required AVX-512 features.
                unsafe {
                    match fixed {
                        FixedPoint::Pil(_) => split_four::vnni::resize::<3>(
                            src,
                            w,
                            h,
                            &ch,
                            &cv,
                            split_four::BAND_BYTES,
                        ),
                        FixedPoint::AtenU8(_) => split_four::vnni::resize::<2>(
                            src,
                            w,
                            h,
                            &ch,
                            &cv,
                            split_four::BAND_BYTES,
                        ),
                    }
                }?
            } else {
                // SAFETY: the dispatcher checked AVX2.
                unsafe { split_four::resize(src, w, h, &ch, &cv, split_four::BAND_BYTES) }?
            };
            if let Some(out) = out {
                return Ok(out);
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(fixed) = banded_fixed(resample, h, w, out_h, out_w)
        && split_four::dot::available()
    {
        let ch = kept_coeffs(w, out_w, fixed)?;
        let cv = kept_coeffs(h, out_h, fixed)?;
        let band = split_four::BAND_BYTES;
        // SAFETY: available() checked the dot product feature.
        let out = unsafe {
            match fixed {
                FixedPoint::Pil(_) => split_four::dot::resize::<3>(src, w, h, &ch, &cv, band),
                FixedPoint::AtenU8(_) => split_four::dot::resize::<2>(src, w, h, &ch, &cv, band),
            }
        }?;
        if let Some(out) = out {
            return Ok(out);
        }
    }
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

/// Llama4's ATen u8 bilinear resize, with the one-thread dot product
/// specialization outside the shared resize dispatcher.
pub(crate) fn resize_rgb_aten_u8_bilinear(
    src: &[u8],
    h: usize,
    w: usize,
    out_h: usize,
    out_w: usize,
) -> Result<Vec<u8>> {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if w.max(h) >= 2048
        && h != out_h
        && w != out_w
        && out_w
            .checked_mul(3)
            .is_some_and(|n| n != 0 && h > split_four::BAND_BYTES / n)
        && execution::threads() == 1
        && split_four::dot::available()
    {
        let fixed = FixedPoint::AtenU8(Filter::Bilinear);
        let ch = kept_coeffs(w, out_w, fixed)?;
        let cv = kept_coeffs(h, out_h, fixed)?;
        // SAFETY: the feature check above covered the dot product kernels.
        let banded =
            unsafe { split_four::dot::resize::<2>(src, w, h, &ch, &cv, split_four::BAND_BYTES) }?;
        if let Some(out) = banded {
            return Ok(out);
        }
    }
    try_resize_rgb(src, h, w, out_h, out_w, Resample::AtenU8Bilinear)
}

/// The `rows x cols` window of [`try_resize_rgb`]'s `out_h x out_w` image.
/// A fixed-point resize of both axes computes only the outputs in the window.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_resize_rgb_window(
    src: &[u8],
    h: usize,
    w: usize,
    out_h: usize,
    out_w: usize,
    resample: Resample,
    rows: Range<usize>,
    cols: Range<usize>,
) -> Result<Vec<u8>> {
    check_rgb_len(src, h, w)?;
    let fixed = match resample {
        Resample::Pil(filter) => Some(FixedPoint::Pil(filter)),
        Resample::AtenU8 => Some(FixedPoint::AtenU8(Filter::Bicubic)),
        Resample::AtenU8Bilinear => Some(FixedPoint::AtenU8(Filter::Bilinear)),
        _ => None,
    };
    let Some(fixed) = fixed.filter(|_| out_h != h && out_w != w) else {
        let full = try_resize_rgb(src, h, w, out_h, out_w, resample)?;
        let mut out =
            buffers::try_empty(rows.len() * cols.len() * 3).map_err(|_| allocation_failed())?;
        for y in rows {
            out.extend_from_slice(&full[(y * out_w + cols.start) * 3..(y * out_w + cols.end) * 3]);
        }
        buffers::give_back(full);
        return Ok(out);
    };
    // Check the caller's thread budget before entering the pool.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let dot = fixed == FixedPoint::AtenU8(Filter::Bicubic)
        && w.max(h) >= 2048
        && execution::threads() == 1
        && split_four::dot::available();
    execution::in_pool(move || {
        let mut cv = kept_coeffs(h, out_h, fixed)?.window(rows)?;
        let ch = kept_coeffs(w, out_w, fixed)?.window(cols)?;
        let (rows, cols) = (cv.bounds.len(), ch.bounds.len());
        let (tmp, out) = if fixed.vertical_first(h, w, out_h) {
            let tmp = resample_vertical::<3>(src, w, rows, &cv)?;
            let out = resample_horizontal::<3>(&tmp, rows, w, cols, &ch);
            (tmp, out)
        } else {
            // The width pass runs only on the source rows the window's taps read.
            let first = cv.bounds.first().map_or(0, |&(y, _)| y);
            let end = cv.bounds.iter().map(|&(y, n)| y + n).max().unwrap_or(first);
            cv.bounds.iter_mut().for_each(|(y, _)| *y -= first);
            let src = &src[first * w * 3..end * w * 3];
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            if dot && cols != 0 && end - first > split_four::BAND_BYTES / (cols * 3) {
                // SAFETY: dot checked the dot product kernels; the input contains
                // full rows and the cropped height taps were rebased above.
                if let Some(out) = unsafe {
                    split_four::dot::resize::<2>(
                        src,
                        w,
                        end - first,
                        &ch,
                        &cv,
                        split_four::BAND_BYTES,
                    )
                }? {
                    return Ok(out);
                }
            }
            let tmp = resample_horizontal::<3>(src, end - first, w, cols, &ch)?;
            let out = resample_vertical::<3>(&tmp, cols, rows, &cv);
            (tmp, out)
        };
        buffers::give_back(tmp);
        out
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
    let coeffs = |in_size, out_size| kept_coeffs(in_size, out_size, fixed);
    match (out_w != w, out_h != h) {
        (true, true) if fixed.vertical_first(h, w, out_h) => {
            let tmp = resample_vertical::<C>(src, w, out_h, &*coeffs(h, out_h)?)?;
            let out = resample_horizontal::<C>(&tmp, out_h, w, out_w, &*coeffs(w, out_w)?);
            buffers::give_back(tmp);
            out
        }
        (true, true) => {
            let tmp = resample_horizontal::<C>(src, h, w, out_w, &*coeffs(w, out_w)?)?;
            let out = resample_vertical::<C>(&tmp, out_w, out_h, &*coeffs(h, out_h)?);
            buffers::give_back(tmp);
            out
        }
        (true, false) => resample_horizontal::<C>(src, h, w, out_w, &*coeffs(w, out_w)?),
        (false, true) => resample_vertical::<C>(src, w, out_h, &*coeffs(h, out_h)?),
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
    let plane = f32_passes(src, (h, w), (out_h, out_w), filter, fused)?;
    let row = (out_w * 3).max(1);
    let out = try_rows(Some(plane.len()), row, |y, out| {
        for (v, &p) in out.iter_mut().zip(&plane[y * row..]) {
            *v = p.round_ties_even() as u8;
        }
    });
    buffers::give_back(plane);
    out
}

/// ATen's float32 antialias bilinear, as [`Resample::AtenF32BilinearAvx2`]
/// sums it, of the bytes of `rgb` read through `table` per channel, with no
/// round: written to `out` as `[3, out_h, out_w]` planes.
pub(crate) fn resize_rgb_planes_f32_bilinear(
    rgb: &[u8],
    (h, w): (usize, usize),
    (out_h, out_w): (usize, usize),
    table: &[[f32; 256]; 3],
    out: &mut [f32],
) -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    // Eight outputs can use one contiguous input vector when seven
    // steps span at most six source pixels, plus the second tap.
    if w >= 8
        && w <= out_w - out_w.div_ceil(7)
        && h != 0
        && h < out_h
        && execution::threads() == 1
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        // SAFETY: this CPU has AVX2 and FMA.
        if unsafe { bilinear_up::resize(rgb, (h, w), (out_h, out_w), table, out) }? {
            return Ok(());
        }
    }
    // Streaming the width pass through a window of rows pays where the whole
    // width-pass image passes the core's cache and one thread does both passes.
    const STREAM_BYTES: usize = 6 << 20;
    if execution::threads() > 1 || h * out_w * 3 * size_of::<f32>() < STREAM_BYTES {
        return planes_f32_bilinear_whole(rgb, (h, w), (out_h, out_w), table, out);
    }
    const BAND: usize = 8;
    let sample = |c: usize, v: u8| table[c][usize::from(v)];
    let parts = execution::threads();
    execution::in_pool(|| {
        let htaps = (out_w != w)
            .then(|| f32_taps(w, out_w, F32Filter::Bilinear))
            .transpose()?;
        let vtaps = (out_h != h)
            .then(|| f32_taps(h, out_h, F32Filter::Bilinear))
            .transpose()?;
        let stride = out_w * 3;
        let (r, rest) = out.split_at_mut(out_h * out_w);
        let (g, b) = rest.split_at_mut(out_h * out_w);
        let band = out_w * BAND;
        let mut bands = try_with_capacity(out_h.div_ceil(BAND))?;
        bands.extend((r.chunks_mut(band).zip(g.chunks_mut(band))).zip(b.chunks_mut(band)));
        let per_part = bands.len().div_ceil(parts);
        let needs = |i: usize| {
            let ys = i * BAND..((i + 1) * BAND).min(out_h);
            match &vtaps {
                Some(taps) => (
                    taps[ys.start].0,
                    ys.map(|y| taps[y].0 + taps[y].1.len()).max().unwrap_or(0),
                ),
                None => (ys.start, ys.end),
            }
        };
        let span = (0..bands.len())
            .map(|i| needs(i).1 - needs(i).0)
            .max()
            .unwrap_or(0);
        // Room for the rows one band reads and some more, so that the rows still
        // needed move to the front once every few bands, not once a band.
        let rows = (span + 2 * BAND + 128).min(h);
        // Each part keeps only the width-pass rows its next bands read, computed
        // BAND source rows at a time, instead of the whole intermediate image.
        let mut parts = try_with_capacity(bands.len().div_ceil(per_part))?;
        for (part, bands) in bands.chunks_mut(per_part).enumerate() {
            let window =
                buffers::try_dirty::<f32>(rows * stride).map_err(|_| allocation_failed())?;
            let row = buffers::try_dirty::<f32>(stride).map_err(|_| allocation_failed())?;
            parts.push((window, row, part, bands));
        }
        execution::for_chunks_mut(&mut parts, 1, |_, part| {
            let (window, row, part, bands) = &mut part[0];
            // Rows [lo, hi) of the width pass sit in `window` from row `base` on.
            let (mut base, mut lo, mut hi) = (0, 0, 0);
            for (i, ((r, g), b)) in (*part * per_part..).zip(bands.iter_mut()) {
                let ys = i * BAND..((i + 1) * BAND).min(out_h);
                let (need_lo, need_hi) = needs(i);
                if need_lo >= hi {
                    let start = need_lo / BAND * BAND;
                    (base, lo, hi) = (start, start, start);
                } else {
                    lo = lo.max(need_lo);
                }
                if need_hi > hi {
                    let end = need_hi.next_multiple_of(BAND).min(h);
                    if end - base > rows {
                        window.copy_within((lo - base) * stride..(hi - base) * stride, 0);
                        base = lo;
                    }
                    let src = &rgb[hi * w * 3..end * w * 3];
                    let at = &mut window[(hi - base) * stride..(end - base) * stride];
                    width_rows(at, src, w, htaps.as_deref(), sample);
                    hi = end;
                }
                let planes = (r.chunks_exact_mut(out_w).zip(g.chunks_exact_mut(out_w)))
                    .zip(b.chunks_exact_mut(out_w));
                for (((r, g), b), yy) in planes.zip(ys) {
                    let row: &[f32] = match &vtaps {
                        Some(taps) => {
                            let (ymin, weights) = &taps[yy];
                            vertical_row_any(row, window, out_w, (ymin - base, weights));
                            row
                        }
                        None => &window[(yy - base) * stride..][..stride],
                    };
                    for (((r, g), b), p) in r
                        .iter_mut()
                        .zip(g.iter_mut())
                        .zip(b.iter_mut())
                        .zip(row.chunks_exact(3))
                    {
                        (*r, *g, *b) = (p[0], p[1], p[2]);
                    }
                }
            }
        });
        for (window, row, _, _) in parts {
            buffers::give_back(window);
            buffers::give_back(row);
        }
        Ok(())
    })
}

/// The width pass of the rows of `src` (`w` pixels each) into `out`, or
/// their samples when `taps` is `None`.
fn width_rows(
    out: &mut [f32],
    src: &[u8],
    w: usize,
    taps: Option<&[(usize, Vec<f32>)]>,
    sample: impl Fn(usize, u8) -> f32 + Copy,
) {
    let Some(taps) = taps else {
        for (i, (v, &s)) in out.iter_mut().zip(src).enumerate() {
            *v = sample(i % 3, s);
        }
        return;
    };
    let out_len = taps.len() * 3;
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("fma") {
        let blocks = out.chunks_mut(out_len * ROWS).zip(src.chunks(w * 3 * ROWS));
        for (rows, src) in blocks {
            // SAFETY: this CPU has FMA.
            unsafe { horizontal_rows_fma(rows, src, w * 3, taps, sample) };
        }
        return;
    }
    for (row, src) in out.chunks_exact_mut(out_len).zip(src.chunks_exact(w * 3)) {
        horizontal_row(row, src, taps, true, sample);
    }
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
    execution::in_pool(|| f32_passes(src, (h, w), (out_h, out_w), F32Filter::Bicubic, true))
}

fn planes_f32_bilinear_whole(
    rgb: &[u8],
    (h, w): (usize, usize),
    (out_h, out_w): (usize, usize),
    table: &[[f32; 256]; 3],
    out: &mut [f32],
) -> Result<()> {
    const BAND: usize = 8;
    let sample = |c: usize, v: u8| table[c][usize::from(v)];
    execution::in_pool(|| {
        let rows = if out_w == w {
            let mut rows = buffers::try_empty(rgb.len()).map_err(|_| allocation_failed())?;
            rows.extend(rgb.iter().enumerate().map(|(i, &v)| sample(i % 3, v)));
            rows
        } else {
            let taps = &f32_taps(w, out_w, F32Filter::Bilinear)?;
            f32_horizontal(rgb, (h, w, out_w), taps, true, sample)?
        };
        let taps = (out_h != h)
            .then(|| f32_taps(h, out_h, F32Filter::Bilinear))
            .transpose()?;
        let (r, rest) = out.split_at_mut(out_h * out_w);
        let (g, b) = rest.split_at_mut(out_h * out_w);
        let band = out_w * BAND;
        let mut bands = try_with_capacity(out_h.div_ceil(BAND))?;
        bands.extend((r.chunks_mut(band).zip(g.chunks_mut(band))).zip(b.chunks_mut(band)));
        let failed = AtomicBool::new(false);
        execution::for_chunks_mut(&mut bands, 1, |i, part| {
            let ((r, g), b) = &mut part[0];
            let Ok(mut row) = try_filled(Some(out_w * 3), 0.0, ALLOCATION_FAILED) else {
                failed.store(true, Ordering::Relaxed);
                return;
            };
            let planes = (r.chunks_exact_mut(out_w).zip(g.chunks_exact_mut(out_w)))
                .zip(b.chunks_exact_mut(out_w));
            for (((r, g), b), yy) in planes.zip(i * BAND..) {
                let row: &[f32] = match &taps {
                    Some(taps) => {
                        vertical_row_any(&mut row, &rows, out_w, (taps[yy].0, &taps[yy].1));
                        &row
                    }
                    None => &rows[yy * out_w * 3..][..out_w * 3],
                };
                for (((r, g), b), p) in r
                    .iter_mut()
                    .zip(g.iter_mut())
                    .zip(b.iter_mut())
                    .zip(row.chunks_exact(3))
                {
                    (*r, *g, *b) = (p[0], p[1], p[2]);
                }
            }
        });
        buffers::give_back(rows);
        if failed.load(Ordering::Relaxed) {
            return Err(allocation_failed());
        }
        Ok(())
    })
}

/// The passes read u8 or f32 samples; `f32::from` of a u8 is exact, so a u8
/// source needs no f32 plane.
fn f32_passes<S: Copy + Into<f32> + Sync>(
    src: &[S],
    (h, w): (usize, usize),
    (out_h, out_w): (usize, usize),
    filter: F32Filter,
    fused: bool,
) -> Result<Vec<f32>> {
    match (out_w != w, out_h != h) {
        (true, true) => {
            let taps = &f32_taps(w, out_w, filter)?;
            let tmp = f32_horizontal(src, (h, w, out_w), taps, fused, |_, s| s.into())?;
            let out = f32_vertical(&tmp, (out_w, out_h), &f32_taps(h, out_h, filter)?, fused);
            buffers::give_back(tmp);
            out
        }
        (true, false) => {
            let taps = &f32_taps(w, out_w, filter)?;
            f32_horizontal(src, (h, w, out_w), taps, fused, |_, s| s.into())
        }
        (false, true) => f32_vertical(src, (out_w, out_h), &f32_taps(h, out_h, filter)?, fused),
        (false, false) => {
            let mut out = try_with_capacity(src.len())?;
            out.extend(src.iter().map(|&v| v.into()));
            Ok(out)
        }
    }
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

/// `sample(channel, value)` reads a source value as the float the pass sums.
fn f32_horizontal<S: Copy + Sync>(
    src: &[S],
    (h, w, out_w): (usize, usize, usize),
    taps: &[(usize, Vec<f32>)],
    fused: bool,
    sample: impl Fn(usize, S) -> f32 + Copy + Send + Sync,
) -> Result<Vec<f32>> {
    let len = h.checked_mul(out_w * 3);
    #[cfg(target_arch = "x86_64")]
    if fused && std::arch::is_x86_feature_detected!("fma") {
        return try_rows(len, out_w * 3 * ROWS, |block, rows| {
            let src = &src[block * ROWS * w * 3..][..rows.len() / (out_w * 3) * w * 3];
            // SAFETY: this CPU has FMA.
            unsafe { horizontal_rows_fma(rows, src, w * 3, taps, sample) }
        });
    }
    try_rows(len, out_w * 3, |y, row| {
        horizontal_row(row, &src[y * w * 3..(y + 1) * w * 3], taps, fused, sample);
    })
}

#[inline(always)]
fn horizontal_row<S: Copy>(
    row: &mut [f32],
    src_row: &[S],
    taps: &[(usize, Vec<f32>)],
    fused: bool,
    sample: impl Fn(usize, S) -> f32,
) {
    for (xx, (xmin, weights)) in taps.iter().enumerate() {
        for c in 0..3 {
            row[xx * 3 + c] =
                weighted_sum(weights, fused, |j| sample(c, src_row[(xmin + j) * 3 + c]));
        }
    }
}

/// The fused row with `mul_add` as one instruction: a baseline x86-64 build
/// calls libm's `fmaf` for each fused tap. Both round alike.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
fn horizontal_row_fma<S: Copy>(
    row: &mut [f32],
    src_row: &[S],
    taps: &[(usize, Vec<f32>)],
    sample: impl Fn(usize, S) -> f32,
) {
    horizontal_row(row, src_row, taps, true, sample);
}

/// The rows that [`horizontal_rows_fma`] sums at once, one per f32 lane.
#[cfg(target_arch = "x86_64")]
const ROWS: usize = 8;

/// [`horizontal_row_fma`] of [`ROWS`] rows at once: the rows' values of each
/// source pixel lie side by side, four lanes a row (RGB and a zero), so a tap
/// is four vector steps and each lane still sums its own taps in order.
/// A block of fewer rows goes one row at a time.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
fn horizontal_rows_fma<S: Copy>(
    rows: &mut [f32],
    src: &[S],
    src_len: usize,
    taps: &[(usize, Vec<f32>)],
    sample: impl Fn(usize, S) -> f32 + Copy,
) {
    use std::arch::x86_64::*;
    let out_len = taps.len() * 3;
    if rows.len() < out_len * ROWS {
        for (row, src_row) in rows
            .chunks_exact_mut(out_len)
            .zip(src.chunks_exact(src_len))
        {
            horizontal_row_fma(row, src_row, taps, sample);
        }
        return;
    }
    let in_w = src_len / 3;
    let mut band = Vec::new();
    if band.try_reserve_exact(in_w * ROWS * 4).is_err() {
        for (row, src_row) in rows
            .chunks_exact_mut(out_len)
            .zip(src.chunks_exact(src_len))
        {
            horizontal_row_fma(row, src_row, taps, sample);
        }
        return;
    }
    for px in 0..in_w {
        for r in 0..ROWS {
            let pixel = &src[r * src_len + px * 3..][..3];
            band.extend([
                sample(0, pixel[0]),
                sample(1, pixel[1]),
                sample(2, pixel[2]),
                0.0,
            ]);
        }
    }
    let mut out = [0.0f32; ROWS * 4];
    for (xx, (xmin, weights)) in taps.iter().enumerate() {
        let pixels = &band[xmin * ROWS * 4..][..weights.len() * ROWS * 4];
        let split = weights.len() - (weights.len() - 1) % 4;
        let tap = |j: usize| {
            let weight = _mm256_set1_ps(weights[j]);
            let values: [__m256; 4] =
                std::array::from_fn(|q| load8(&pixels[(j * ROWS * 4) + q * 8..]));
            (weight, values)
        };
        let (weight, v) = tap(0);
        let mut sum = v.map(|v| _mm256_mul_ps(v, weight));
        for (weight, v) in (1..split).map(tap) {
            sum = std::array::from_fn(|q| _mm256_add_ps(sum[q], _mm256_mul_ps(v[q], weight)));
        }
        for (weight, v) in (split..weights.len()).map(tap) {
            sum = std::array::from_fn(|q| _mm256_fmadd_ps(v[q], weight, sum[q]));
        }
        for (q, v) in sum.into_iter().enumerate() {
            store8(&mut out[q * 8..], v);
        }
        for (row, value) in rows.chunks_exact_mut(out_len).zip(out.chunks_exact(4)) {
            row[xx * 3..xx * 3 + 3].copy_from_slice(&value[..3]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
fn load8(v: &[f32]) -> std::arch::x86_64::__m256 {
    let v = &v[..ROWS];
    // SAFETY: `v` holds 8 floats.
    unsafe { std::arch::x86_64::_mm256_loadu_ps(v.as_ptr()) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
fn store8(out: &mut [f32], v: std::arch::x86_64::__m256) {
    let out = &mut out[..ROWS];
    // SAFETY: `out` holds 8 floats.
    unsafe { std::arch::x86_64::_mm256_storeu_ps(out.as_mut_ptr(), v) }
}

fn f32_vertical<S: Copy + Into<f32> + Sync>(
    src: &[S],
    (w, out_h): (usize, usize),
    taps: &[(usize, Vec<f32>)],
    fused: bool,
) -> Result<Vec<f32>> {
    let len = out_h.checked_mul(w * 3);
    #[cfg(target_arch = "x86_64")]
    if fused && std::arch::is_x86_feature_detected!("fma") {
        return try_rows(len, w * 3, |yy, row| {
            // SAFETY: this CPU has FMA.
            unsafe { vertical_row_fma(row, src, w, (taps[yy].0, &taps[yy].1)) }
        });
    }
    try_rows(len, w * 3, |yy, row| {
        vertical_row(row, src, w, (taps[yy].0, &taps[yy].1), fused);
    })
}

fn vertical_row_any(row: &mut [f32], src: &[f32], w: usize, taps: (usize, &[f32])) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: this CPU has FMA.
        return unsafe { vertical_row_fma(row, src, w, taps) };
    }
    vertical_row(row, src, w, taps, true);
}

#[inline(always)]
fn vertical_row<S: Copy + Into<f32>>(
    row: &mut [f32],
    src: &[S],
    w: usize,
    (ymin, weights): (usize, &[f32]),
    fused: bool,
) {
    for (i, v) in row.iter_mut().enumerate() {
        *v = weighted_sum(weights, fused, |j| src[(ymin + j) * w * 3 + i].into());
    }
}

/// [`horizontal_row_fma`] for the vertical pass, [`ROWS`] adjacent outputs
/// per vector: lane `k` sums the taps of output `k` in the same order.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
fn vertical_row_fma<S: Copy + Into<f32>>(
    row: &mut [f32],
    src: &[S],
    w: usize,
    (ymin, weights): (usize, &[f32]),
) {
    use std::arch::x86_64::*;
    let stride = w * 3;
    let split = weights.len() - (weights.len() - 1) % 4;
    let blocks = row.len() / ROWS * ROWS;
    for (i, out) in (0..blocks).step_by(ROWS).zip(row.chunks_exact_mut(ROWS)) {
        let tap = |j: usize| {
            let at = (ymin + j) * stride + i;
            let v: &[S; ROWS] = src[at..at + ROWS].try_into().expect("ROWS values");
            (load8(&v.map(Into::into)), _mm256_set1_ps(weights[j]))
        };
        let (v, weight) = tap(0);
        let mut sum = _mm256_mul_ps(v, weight);
        for (v, weight) in (1..split).map(tap) {
            sum = _mm256_add_ps(sum, _mm256_mul_ps(v, weight));
        }
        for (v, weight) in (split..weights.len()).map(tap) {
            sum = _mm256_fmadd_ps(v, weight, sum);
        }
        store8(out, sum);
    }
    for (i, v) in row.iter_mut().enumerate().skip(blocks) {
        *v = weighted_sum(weights, true, |j| src[(ymin + j) * stride + i].into());
    }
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

    /// The AVX2 pass loads 16 bytes per 5 taps and runs 4 rows at a time, so
    /// widths, row counts and tap counts at every remainder must match scalar.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_horizontal_matches_scalar() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |n: usize| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as usize % n
        };
        for case in 0..3000 {
            let (h, w, out_w) = (1 + next(9), 1 + next(300), 1 + next(300));
            let fixed = [
                FixedPoint::AtenU8(Filter::Bicubic),
                FixedPoint::Pil(Filter::Bicubic),
            ][case % 2];
            let src: Vec<u8> = (0..h * w * 3).map(|_| next(256) as u8).collect();
            let c = precompute_coeffs(w, out_w, fixed).unwrap();
            let scalar: Vec<u8> = (0..h)
                .flat_map(|y| {
                    let row = &src[y * w * 3..(y + 1) * w * 3];
                    (0..out_w)
                        .flat_map(|xx| horizontal_pixel::<3>(row, xx, &c))
                        .collect::<Vec<_>>()
                })
                .collect();
            assert_eq!(
                avx2::horizontal(&src, h, w, out_w, &c).unwrap(),
                scalar,
                "case {case}: {h}x{w} -> {out_w}"
            );
        }
    }

    /// The AVX2 vertical pass sums 16 bytes and two taps at a time, so row
    /// widths, tap counts and wide (22-bit) taps at every remainder must match scalar.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_vertical_matches_scalar() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = |n: usize| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as usize % n
        };
        for case in 0..3000 {
            let (h, out_h, n) = (1 + next(40), 1 + next(40), 1 + next(100));
            let fixed = [
                FixedPoint::AtenU8(Filter::Bicubic),
                FixedPoint::Pil(Filter::Bicubic),
                FixedPoint::Pil(Filter::Lanczos),
                FixedPoint::AtenU8(Filter::Bilinear),
            ][case % 4];
            let src: Vec<u8> = (0..h * n).map(|_| next(256) as u8).collect();
            let c = precompute_coeffs(h, out_h, fixed).unwrap();
            for yy in 0..out_h {
                let (mut simd, mut scalar) = (vec![0u8; n], vec![0u8; n]);
                // SAFETY: this CPU has AVX2.
                unsafe {
                    fixed_vertical_row_avx2(
                        &mut simd,
                        &src,
                        yy,
                        &c,
                        &VerticalPairs::new(&c).unwrap(),
                    )
                };
                fixed_vertical_row(&mut scalar, &src, yy, &c);
                assert_eq!(simd, scalar, "case {case}: {h} -> {out_h}, row {yy} of {n}");
            }
        }
    }

    /// Pillow resizes an image taller than 100× its width in two separate
    /// calls, vertical first; ATen keeps horizontal first. Both orders round
    /// to u8 in between, so on noise they disagree and the fused result must
    /// equal the matching two-step composition.
    #[test]
    fn a_window_equals_the_crop_of_the_whole_resize() {
        let resamples = [
            Resample::Pil(Filter::Bicubic),
            Resample::AtenU8,
            Resample::AtenF32Bilinear,
        ];
        for (h, w, oh, ow) in [(768, 1024, 336, 448), (303, 41, 150, 77), (40, 300, 90, 20)] {
            let src = noise(h * w * 3);
            for resample in resamples {
                let full = resize_rgb(&src, h, w, oh, ow, resample);
                let (rows, cols) = (oh / 5..oh - oh / 7, ow / 3..ow - 1);
                let window =
                    try_resize_rgb_window(&src, h, w, oh, ow, resample, rows.clone(), cols.clone())
                        .unwrap();
                let crop: Vec<u8> = rows
                    .flat_map(|y| full[(y * ow + cols.start) * 3..(y * ow + cols.end) * 3].to_vec())
                    .collect();
                assert_eq!(window, crop, "{h}x{w} -> {oh}x{ow}");
            }
        }
    }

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
            horizontal_row(&mut portable, &src[..w * 3], &taps, true, |_, v| v);
            // SAFETY: FMA was detected above.
            unsafe { horizontal_row_fma(&mut fma, &src[..w * 3], &taps, |_, v| v) };
            assert_eq!(bits(&portable), bits(&fma), "horizontal to {out_w}");

            let taps = f32_taps(h, out_h, F32Filter::Bicubic).unwrap();
            let (mut portable, mut fma) = (vec![0.0; w * 3], vec![0.0; w * 3]);
            let (ymin, weights) = &taps[out_h / 2];
            vertical_row(&mut portable, &src, w, (*ymin, weights), true);
            // SAFETY: FMA was detected above.
            unsafe { vertical_row_fma(&mut fma, &src, w, (*ymin, weights)) };
            assert_eq!(bits(&portable), bits(&fma), "vertical to {out_h}");
        }
        assert_eq!(tails, [true; 4]);
    }

    #[test]
    fn planes_through_a_table_equal_the_passes_on_the_mapped_image() {
        let (h, w) = (37, 53);
        let table: [[f32; 256]; 3] = std::array::from_fn(|c| {
            std::array::from_fn(|v| (v as f32 / 255.0 - 0.4) / (0.2 + c as f32 / 10.0))
        });
        let src = noise(h * w * 3);
        let mapped: Vec<f32> = src
            .iter()
            .enumerate()
            .map(|(i, &v)| table[i % 3][usize::from(v)])
            .collect();
        for (out_h, out_w) in [(70, 90), (h, 20), (11, w), (8, 3)] {
            let hwc =
                f32_passes(&mapped, (h, w), (out_h, out_w), F32Filter::Bilinear, true).unwrap();
            let expected: Vec<u32> = (0..3)
                .flat_map(|c| {
                    hwc.iter()
                        .skip(c)
                        .step_by(3)
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                })
                .collect();
            let mut planes = vec![0.0; 3 * out_h * out_w];
            resize_rgb_planes_f32_bilinear(&src, (h, w), (out_h, out_w), &table, &mut planes)
                .unwrap();
            let bits: Vec<u32> = planes.iter().map(|v| v.to_bits()).collect();
            assert_eq!(bits, expected, "{out_h}x{out_w}");
        }
    }

    #[test]
    fn streamed_planes_equal_the_whole_width_pass() {
        let table: [[f32; 256]; 3] = std::array::from_fn(|c| {
            std::array::from_fn(|v| (v as f32 - 100.0) / (50.0 + c as f32))
        });
        for ((h, w), (out_h, out_w)) in [((1100, 1000), (728, 728)), ((900, 700), (1500, 1400))] {
            let src = noise(h * w * 3);
            let (mut streamed, mut whole) =
                (vec![0.0; 3 * out_h * out_w], vec![0.0; 3 * out_h * out_w]);
            resize_rgb_planes_f32_bilinear(&src, (h, w), (out_h, out_w), &table, &mut streamed)
                .unwrap();
            planes_f32_bilinear_whole(&src, (h, w), (out_h, out_w), &table, &mut whole).unwrap();
            let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&streamed), bits(&whole), "{h}x{w} to {out_h}x{out_w}");
        }
    }

    /// The FMA row blocks round like the portable rows, on full and partial
    /// blocks and on taps of every tail length.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fma_row_blocks_round_like_the_portable_rows() {
        if !std::arch::is_x86_feature_detected!("fma") {
            return;
        }
        let (h, w) = (2 * ROWS + 3, 53);
        let src: Vec<f32> = noise(h * w * 3).into_iter().map(f32::from).collect();
        let bits = |rows: &[f32]| rows.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
        for out_w in [17, 13, 41, 7, 80] {
            let taps = f32_taps(w, out_w, F32Filter::Bicubic).unwrap();
            let mut portable = vec![0.0; h * out_w * 3];
            for (row, src_row) in portable
                .chunks_exact_mut(out_w * 3)
                .zip(src.chunks_exact(w * 3))
            {
                horizontal_row(row, src_row, &taps, true, |_, v| v);
            }
            let blocks = f32_horizontal(&src, (h, w, out_w), &taps, true, |_, v| v).unwrap();
            assert_eq!(bits(&portable), bits(&blocks), "horizontal to {out_w}");
        }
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
    fn a_short_rgb_buffer_is_invalid_input() {
        let src = vec![0x11; 512 * 175 * 3];
        let result = try_resize_rgb(&src, 513, 175, 513, 176, Resample::AtenU8);
        assert!(matches!(result, Err(MmError::InvalidInput { .. })));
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
