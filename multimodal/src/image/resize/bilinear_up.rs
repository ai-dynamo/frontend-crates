// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Two-tap f32 bilinear upsample to planes. Keep the two horizontally
//! resized rows needed by the next vertical window, not a full HWC image.

use std::arch::x86_64::*;

use super::{ALLOCATION_FAILED, F32Filter, f32_taps, try_filled, try_with_capacity, weighted_sum};
use crate::Result;

const LANES: usize = 8;

struct Pack {
    start: usize,
    lo: [i32; LANES],
    hi: [i32; LANES],
    w0: [f32; LANES],
    w1: [f32; LANES],
    two: [i32; LANES],
}

impl Pack {
    fn new(taps: &[(usize, Vec<f32>); LANES], w: usize) -> Option<Self> {
        let start = taps[0].0.min(w - LANES);
        let mut p = Self {
            start,
            lo: [0; LANES],
            hi: [0; LANES],
            w0: [0.0; LANES],
            w1: [0.0; LANES],
            two: [0; LANES],
        };
        for (i, (x, weights)) in taps.iter().enumerate() {
            let x = x.checked_sub(start)?;
            let hi = x + weights.len().checked_sub(1)?;
            if weights.len() > 2 || hi >= LANES {
                return None;
            }
            p.lo[i] = x as i32;
            p.hi[i] = hi as i32;
            p.w0[i] = weights[0];
            if weights.len() == 2 {
                p.w1[i] = weights[1];
                p.two[i] = -1;
            }
        }
        Some(p)
    }

    #[target_feature(enable = "avx2,fma")]
    fn apply(&self, src: &[f32], dst: &mut [f32; LANES]) {
        let pixels = load(&src[self.start..]);
        let index = |ix: &[i32; LANES]| {
            // SAFETY: ix holds exactly eight i32s.
            unsafe { _mm256_loadu_si256(ix.as_ptr().cast()) }
        };
        let a = _mm256_permutevar8x32_ps(pixels, index(&self.lo));
        let b = _mm256_permutevar8x32_ps(pixels, index(&self.hi));
        let head = _mm256_mul_ps(a, load(&self.w0));
        let both = _mm256_fmadd_ps(b, load(&self.w1), head);
        // The one-tap edge does not add a second, zero-weight term. Preserve
        // its exact multiply result, including the sign of zero.
        let v = _mm256_blendv_ps(head, both, _mm256_castsi256_ps(index(&self.two)));
        store(dst, v);
    }
}

/// Returns false without writing output when a width pack needs more than
/// eight adjacent inputs. The original wider-window implementation handles
/// those ratios and all downscales.
#[target_feature(enable = "avx2,fma")]
pub(super) fn resize(
    rgb: &[u8],
    (h, w): (usize, usize),
    (out_h, out_w): (usize, usize),
    table: &[[f32; 256]; 3],
    out: &mut [f32],
) -> Result<bool> {
    if w < LANES || w >= out_w || h >= out_h || h == 0 {
        return Ok(false);
    }
    let xs = f32_taps(w, out_w, F32Filter::Bilinear)?;
    let ys = f32_taps(h, out_h, F32Filter::Bilinear)?;
    let (full, tail) = xs.as_chunks::<LANES>();
    let mut packs = try_with_capacity(full.len())?;
    for t in full {
        let Some(p) = Pack::new(t, w) else {
            return Ok(false);
        };
        packs.push(p);
    }
    if ys.iter().any(|(_, taps)| !(1..=2).contains(&taps.len())) {
        return Ok(false);
    }

    let mut normalized = try_filled(Some(w), 0.0, ALLOCATION_FAILED)?;
    let mut ring = try_filled(out_w.checked_mul(6), 0.0, ALLOCATION_FAILED)?;
    let stride = 3 * out_w;
    let plane = out_h * out_w;
    let mut present = [None, None];

    for (yy, (first, weights)) in ys.iter().enumerate() {
        for y in *first..*first + weights.len() {
            let slot = y % 2;
            if present[slot] == Some(y) {
                continue;
            }
            let src = &rgb[y * w * 3..][..w * 3];
            let rows = &mut ring[slot * stride..][..stride];
            for (c, (lut, row)) in table.iter().zip(rows.chunks_exact_mut(out_w)).enumerate() {
                for (dst, px) in normalized.iter_mut().zip(src.as_chunks::<3>().0) {
                    *dst = lut[usize::from(px[c])];
                }
                let (vectors, rest) = row.as_chunks_mut::<LANES>();
                for (v, p) in vectors.iter_mut().zip(&packs) {
                    p.apply(&normalized, v);
                }
                for (v, (first, weights)) in rest.iter_mut().zip(tail) {
                    *v = weighted_sum(weights, true, |i| normalized[first + i]);
                }
            }
            present[slot] = Some(y);
        }
        let a = first % 2 * stride;
        let b = (first + 1) % 2 * stride;
        for c in 0..3 {
            let x = c * out_w;
            let at = c * plane + yy * out_w;
            let out = &mut out[at..][..out_w];
            let a = &ring[a + x..][..out_w];
            let b = &ring[b + x..][..out_w];
            match *weights.as_slice() {
                [w0] => vertical::<false>(a, a, out, w0, 0.0),
                [w0, w1] => vertical::<true>(a, b, out, w0, w1),
                _ => unreachable!(),
            }
        }
    }
    Ok(true)
}

#[target_feature(enable = "avx2,fma")]
fn vertical<const TWO: bool>(a: &[f32], b: &[f32], out: &mut [f32], w0: f32, w1: f32) {
    let (aa, a_edge) = a.as_chunks::<LANES>();
    let (bb, b_edge) = b.as_chunks::<LANES>();
    let (vectors, tail) = out.as_chunks_mut::<LANES>();
    let k0 = _mm256_set1_ps(w0);
    let k1 = _mm256_set1_ps(w1);
    for ((a, b), out) in aa.iter().zip(bb).zip(vectors) {
        let v = _mm256_mul_ps(load(a), k0);
        let v = if TWO {
            _mm256_fmadd_ps(load(b), k1, v)
        } else {
            v
        };
        store(out, v);
    }
    for ((&a, &b), out) in a_edge.iter().zip(b_edge).zip(tail) {
        let v = a * w0;
        *out = if TWO { b.mul_add(w1, v) } else { v };
    }
}

#[target_feature(enable = "avx")]
#[inline]
fn load(v: &[f32]) -> __m256 {
    let v = &v[..LANES];
    // SAFETY: the slice has at least eight f32 values.
    unsafe { _mm256_loadu_ps(v.as_ptr()) }
}

#[target_feature(enable = "avx")]
#[inline]
fn store(v: &mut [f32; LANES], data: __m256) {
    // SAFETY: v has exactly eight f32 values.
    unsafe { _mm256_storeu_ps(v.as_mut_ptr(), data) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::resize::planes_f32_bilinear_whole;

    #[test]
    fn two_row_upsample_matches_whole_f32_bits() {
        if !std::arch::is_x86_feature_detected!("avx2")
            || !std::arch::is_x86_feature_detected!("fma")
        {
            return;
        }
        let table = std::array::from_fn(|c| {
            std::array::from_fn(|v| {
                if v % 19 == 0 {
                    -0.0
                } else {
                    (v as f32 - 100.0) / (43.0 + c as f32)
                }
            })
        });
        let mut state = 0xd86f_f02f_46fe_a45bu64;
        let mut byte = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 56) as u8
        };
        for ((h, w), (out_h, out_w)) in [
            ((448, 448), (728, 728)),
            ((448, 448), (600, 600)),
            ((1, 8), (19, 29)),
            ((19, 23), (41, 38)),
            ((18, 17), (23, 32)),
            ((17, 13), (31, 27)),
            ((3, 19), (11, 44)),
        ] {
            let rgb: Vec<_> = (0..h * w * 3).map(|_| byte()).collect();
            let mut cand = vec![f32::NAN; out_h * out_w * 3];
            let mut main = cand.clone();
            // SAFETY: this test checked AVX2 and FMA above.
            assert!(
                unsafe { resize(&rgb, (h, w), (out_h, out_w), &table, &mut cand) }.unwrap(),
                "{w}x{h} -> {out_w}x{out_h}"
            );
            planes_f32_bilinear_whole(&rgb, (h, w), (out_h, out_w), &table, &mut main).unwrap();
            for (i, (a, b)) in cand.iter().zip(main).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{w}x{h} -> {out_w}x{out_h}, i={i}"
                );
            }
        }
        let mut out = vec![123.0; 33 * 19 * 3];
        let src = vec![0u8; 32 * 18 * 3];
        // A near-identity pack can need nine adjacent inputs: do not write
        // partial output before falling back.
        assert!(!unsafe { resize(&src, (18, 32), (19, 33), &table, &mut out) }.unwrap());
        assert!(out.iter().all(|&v| v == 123.0));
    }
}
