// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The fixed-point width and height passes on NEON. They add the scalar
//! passes' integer products in i32 lanes, which wrap as the scalar sums do,
//! so every byte is equal.

use std::arch::aarch64::*;

use super::{Coeffs, clip8, horizontal_pixel, try_rows};

/// Whether a tap needs more than 16 bits. Such taps (PIL's 22-bit ones) go in
/// as `hi << 15 | lo` halves, and `lo + (hi << 15)` still equals the scalar
/// sum mod 2^32.
pub(super) fn wide(c: &Coeffs) -> bool {
    c.kk.iter().any(|&v| i16::try_from(v).is_err())
}

fn halves<const WIDE: bool>(v: i32) -> (i16, i16) {
    match WIDE {
        true => ((v & 0x7fff) as i16, (v >> 15) as i16),
        false => (v as i16, 0),
    }
}

/// Shifts each sum right by `-shift` bits and saturates it to u8, as
/// `clip8` does.
#[inline]
#[target_feature(enable = "neon")]
pub(in crate::image::resize) fn narrow(v: [int32x4_t; 4], shift: int32x4_t) -> uint8x16_t {
    let v = v.map(|v| vqmovun_s32(vshlq_s32(v, shift)));
    vcombine_u8(
        vqmovn_u16(vcombine_u16(v[0], v[1])),
        vqmovn_u16(vcombine_u16(v[2], v[3])),
    )
}

#[inline]
#[target_feature(enable = "neon")]
fn widen(v: uint8x16_t) -> [int16x8_t; 2] {
    [vmovl_u8(vget_low_u8(v)), vmovl_high_u8(v)].map(|v| vreinterpretq_s16_u16(v))
}

/// The height pass for output row `yy`; `src` starts at its first tap row.
#[target_feature(enable = "neon")]
pub(super) fn vertical_window(row: &mut [u8], src: &[u8], yy: usize, c: &Coeffs, wide: bool) {
    match wide {
        true => vertical::<true>(row, src, yy, c),
        false => vertical::<false>(row, src, yy, c),
    }
}

#[target_feature(enable = "neon")]
fn vertical<const WIDE: bool>(row: &mut [u8], src: &[u8], yy: usize, c: &Coeffs) {
    let n = row.len();
    let count = c.bounds[yy].1;
    let k = &c.kk[yy * c.ksize..][..count];
    assert!(count.checked_mul(n).is_some_and(|need| src.len() >= need));
    let half = vdupq_n_s32(1 << (c.prec - 1));
    let shift = vdupq_n_s32(-(c.prec as i32));
    let mut x = 0;
    while x + 16 <= n {
        let mut lo = [half; 4];
        let mut hi = [vdupq_n_s32(0); 4];
        for (t, &v) in k.iter().enumerate() {
            // SAFETY: tap row `t` holds `n` bytes from `t * n` and `x + 16 <= n`.
            let px = widen(unsafe { vld1q_u8(src.as_ptr().add(t * n + x)) });
            let (l, h) = halves::<WIDE>(v);
            lo[0] = vmlal_n_s16(lo[0], vget_low_s16(px[0]), l);
            lo[1] = vmlal_high_n_s16(lo[1], px[0], l);
            lo[2] = vmlal_n_s16(lo[2], vget_low_s16(px[1]), l);
            lo[3] = vmlal_high_n_s16(lo[3], px[1], l);
            if WIDE {
                hi[0] = vmlal_n_s16(hi[0], vget_low_s16(px[0]), h);
                hi[1] = vmlal_high_n_s16(hi[1], px[0], h);
                hi[2] = vmlal_n_s16(hi[2], vget_low_s16(px[1]), h);
                hi[3] = vmlal_high_n_s16(hi[3], px[1], h);
            }
        }
        if WIDE {
            lo = std::array::from_fn(|i| vaddq_s32(lo[i], vshlq_n_s32::<15>(hi[i])));
        }
        // SAFETY: `x + 16 <= n`.
        unsafe { vst1q_u8(row.as_mut_ptr().add(x), narrow(lo, shift)) };
        x += 16;
    }
    for (i, v) in row.iter_mut().enumerate().skip(x) {
        let s = (k.iter().enumerate()).fold(1i32 << (c.prec - 1), |s, (y, &coef)| {
            s.wrapping_add(i32::from(src[y * n + i]) * coef)
        });
        *v = clip8(s, c.prec);
    }
}

/// Table indices that take 3 bytes from `3 * j` of each of four 16-byte
/// registers into bytes `3 * r`; the last 4 indices are out of range and
/// read zero. Over four rows' loads they gather tap `j` of every row; over
/// four pixels' results they gather row `j` of every pixel.
const fn gather(j: usize) -> [u8; 16] {
    let mut idx = [255u8; 16];
    let mut r = 0;
    while r < 12 {
        idx[r] = (16 * (r / 3) + 3 * j + r % 3) as u8;
        r += 1;
    }
    idx
}

const GATHER: [[u8; 16]; 5] = [gather(0), gather(1), gather(2), gather(3), gather(4)];

/// The RGB width pass, four rows at a time. A 16-byte load per row holds
/// five taps; per tap, one table lookup gathers its RGB from every row into
/// i16 lanes.
struct Horizontal<'a> {
    c: &'a Coeffs,
    wide: bool,
    /// Outputs from here on would load past the row; they go scalar.
    simd_end: usize,
}

impl<'a> Horizontal<'a> {
    fn new(c: &'a Coeffs, row_in: usize) -> Self {
        let simd_end = c
            .bounds
            .iter()
            .take_while(|&&(xmin, count)| {
                (count.div_ceil(5).checked_sub(1))
                    .is_none_or(|last| (xmin + 5 * last) * 3 + 16 <= row_in)
            })
            .count();
        Horizontal {
            c,
            wide: wide(c),
            simd_end,
        }
    }

    fn rows(&self, src: &[u8], row_in: usize, out: &mut [u8]) {
        let row_out = self.c.bounds.len() * 3;
        let n = out.len() / row_out;
        if n == 4 {
            // SAFETY: the dispatcher checked that the CPU has NEON.
            return unsafe { self.rows4(&src[..4 * row_in], row_in, out) };
        }
        let mut src4 = Vec::with_capacity(4 * row_in);
        for r in 0..4 {
            src4.extend_from_slice(&src[r.min(n - 1) * row_in..][..row_in]);
        }
        let mut out4 = vec![0u8; 4 * row_out];
        // SAFETY: as above.
        unsafe { self.rows4(&src4, row_in, &mut out4) };
        out.copy_from_slice(&out4[..out.len()]);
    }

    #[target_feature(enable = "neon")]
    fn rows4(&self, src: &[u8], row_in: usize, out: &mut [u8]) {
        match self.wide {
            true => self.rows4_impl::<true>(src, row_in, out),
            false => self.rows4_impl::<false>(src, row_in, out),
        }
    }

    #[target_feature(enable = "neon")]
    fn rows4_impl<const WIDE: bool>(&self, src: &[u8], row_in: usize, out: &mut [u8]) {
        let c = self.c;
        let out_w = c.bounds.len();
        let row_out = out_w * 3;
        assert!(src.len() == 4 * row_in && out.len() == 4 * row_out);
        // SAFETY: each table holds 16 bytes.
        let gather = GATHER.map(|g| unsafe { vld1q_u8(g.as_ptr()) });
        let half = vdupq_n_s32(1 << (c.prec - 1));
        let shift = vdupq_n_s32(-(c.prec as i32));
        // Bytes 0-11: RGB of output `xx` in rows 0-3.
        let pixel = |xx: usize| {
            let (xmin, count) = c.bounds[xx];
            let k = &c.kk[xx * c.ksize..][..count];
            let mut lo = [half; 3];
            let mut hi = [vdupq_n_s32(0); 3];
            for (j, taps) in k.chunks(5).enumerate() {
                // SAFETY: `xx < simd_end`, so each 16-byte load stays inside its row.
                let rows = unsafe {
                    let p = src.as_ptr().add((xmin + 5 * j) * 3);
                    uint8x16x4_t(
                        vld1q_u8(p),
                        vld1q_u8(p.add(row_in)),
                        vld1q_u8(p.add(2 * row_in)),
                        vld1q_u8(p.add(3 * row_in)),
                    )
                };
                for (t, &v) in taps.iter().enumerate() {
                    let px = widen(vqtbl4q_u8(rows, gather[t]));
                    let (l, h) = halves::<WIDE>(v);
                    lo[0] = vmlal_n_s16(lo[0], vget_low_s16(px[0]), l);
                    lo[1] = vmlal_high_n_s16(lo[1], px[0], l);
                    lo[2] = vmlal_n_s16(lo[2], vget_low_s16(px[1]), l);
                    if WIDE {
                        hi[0] = vmlal_n_s16(hi[0], vget_low_s16(px[0]), h);
                        hi[1] = vmlal_high_n_s16(hi[1], px[0], h);
                        hi[2] = vmlal_n_s16(hi[2], vget_low_s16(px[1]), h);
                    }
                }
            }
            if WIDE {
                lo = std::array::from_fn(|i| vaddq_s32(lo[i], vshlq_n_s32::<15>(hi[i])));
            }
            narrow([lo[0], lo[1], lo[2], vdupq_n_s32(0)], shift)
        };
        let d = out.as_mut_ptr();
        let mut xx = 0;
        // Four outputs per step: 12 bytes per row, stored as 16. The next
        // step or the tail below overwrites the 4 spill bytes.
        while xx + 4 <= self.simd_end && xx * 3 + 16 <= row_out {
            let px = uint8x16x4_t(pixel(xx), pixel(xx + 1), pixel(xx + 2), pixel(xx + 3));
            for (r, &g) in gather[..4].iter().enumerate() {
                // SAFETY: `xx * 3 + 16 <= row_out`.
                unsafe { vst1q_u8(d.add(r * row_out + xx * 3), vqtbl4q_u8(px, g)) };
            }
            xx += 4;
        }
        for xx in xx..self.simd_end {
            let mut px = [0u8; 16];
            // SAFETY: `px` holds 16 bytes.
            unsafe { vst1q_u8(px.as_mut_ptr(), pixel(xx)) };
            for r in 0..4 {
                out[r * row_out + xx * 3..][..3].copy_from_slice(&px[3 * r..3 * r + 3]);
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

pub(super) fn horizontal(
    src: &[u8],
    h: usize,
    w: usize,
    out_w: usize,
    c: &Coeffs,
) -> crate::Result<Vec<u8>> {
    let (row_in, row_out) = (w * 3, out_w * 3);
    let pass = Horizontal::new(c, row_in);
    try_rows(h.checked_mul(row_out), 4 * row_out, |i, rows| {
        pass.rows(&src[4 * i * row_in..], row_in, rows);
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::resize::{Filter, FixedPoint, fixed_vertical_row, precompute_coeffs};

    const FIXED: [FixedPoint; 4] = [
        FixedPoint::AtenU8(Filter::Bicubic),
        FixedPoint::Pil(Filter::Bicubic),
        FixedPoint::Pil(Filter::Lanczos),
        FixedPoint::AtenU8(Filter::Bilinear),
    ];

    fn rng(mut state: u64) -> impl FnMut(usize) -> usize {
        move |n| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as usize % n
        }
    }

    /// The pass loads 16 bytes per 5 taps, runs 4 rows at a time and stores
    /// 4 outputs at a time, so widths, row counts and tap counts at every
    /// remainder must match scalar, with narrow and wide taps.
    #[test]
    fn neon_horizontal_matches_scalar() {
        let mut next = rng(0x9e37_79b9_7f4a_7c15);
        for case in 0..4000 {
            let (h, w, out_w) = (1 + next(9), 1 + next(300), 1 + next(300));
            let src: Vec<u8> = (0..h * w * 3).map(|_| next(256) as u8).collect();
            let c = precompute_coeffs(w, out_w, FIXED[case % 4]).unwrap();
            let scalar: Vec<u8> = src
                .chunks_exact(w * 3)
                .flat_map(|row| (0..out_w).flat_map(|xx| horizontal_pixel::<3>(row, xx, &c)))
                .collect();
            assert_eq!(
                horizontal(&src, h, w, out_w, &c).unwrap(),
                scalar,
                "case {case}: {h}x{w} -> {out_w}"
            );
        }
    }

    /// Row widths at every remainder of 16, tap counts, and wide (22-bit)
    /// taps must match scalar; so must sums that saturate at 0 and 255.
    #[test]
    fn neon_vertical_matches_scalar() {
        let mut next = rng(0x2545_f491_4f6c_dd1d);
        for case in 0..4000 {
            let (h, out_h, n) = (1 + next(40), 1 + next(40), 1 + next(100));
            let extreme = case % 8 == 7;
            let src: Vec<u8> = (0..h * n)
                .map(|_| match extreme {
                    true => u8::MAX * (next(2) as u8),
                    false => next(256) as u8,
                })
                .collect();
            let c = precompute_coeffs(h, out_h, FIXED[case % 4]).unwrap();
            for yy in 0..out_h {
                let (mut simd, mut scalar) = (vec![0u8; n], vec![0u8; n]);
                let first = c.bounds[yy].0;
                // SAFETY: every aarch64 test host has NEON.
                unsafe { vertical_window(&mut simd, &src[first * n..], yy, &c, wide(&c)) };
                fixed_vertical_row(&mut scalar, &src, yy, &c);
                assert_eq!(simd, scalar, "case {case}: {h} -> {out_h}, row {yy} of {n}");
            }
        }
    }
}
