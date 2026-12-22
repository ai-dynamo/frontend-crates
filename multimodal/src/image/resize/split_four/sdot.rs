// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The VNNI split-four kernels on Arm SDOT: four pixels by four signed i8 tap
//! digits per i32 lane. SDOT multiplies signed bytes, so each pixel enters as
//! `px - 128` and each sum starts with `128 * sum(taps)` added back.

use std::arch::aarch64::*;
use std::arch::asm;

use super::super::neon::narrow;
use super::{Coeffs, banded, horizontal_pixel, pack_starts, taps};
use crate::Result;

pub(in crate::image::resize) fn available() -> bool {
    std::arch::is_aarch64_feature_detected!("dotprod")
}

/// SDOT: each i32 lane of `acc` adds the dot product of its four byte pairs.
/// std's `vdotq_s32` is unstable.
#[inline]
#[target_feature(enable = "neon,dotprod")]
fn sdot(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    // SAFETY: SDOT reads and writes these registers only; this function
    // enables the dotprod feature that it needs.
    unsafe {
        asm!(
            "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    acc
}

/// Each output's first digit sum starts at the rounding half plus
/// `128 * sum(taps)`, which cancels the pixels' `-128` offset mod 2^32.
fn first_sums(c: &Coeffs) -> Option<Vec<i32>> {
    let mut sums = Vec::new();
    sums.try_reserve_exact(c.bounds.len()).ok()?;
    sums.extend((c.bounds.iter().enumerate()).map(|(x, &(_, count))| {
        (c.kk[x * c.ksize..][..count].iter()).fold(1i32 << (c.prec - 1), |s, &k| {
            s.wrapping_add(k.wrapping_mul(128))
        })
    }));
    Some(sums)
}

#[inline]
#[target_feature(enable = "neon")]
fn offset(v: uint8x16_t) -> int8x16_t {
    vreinterpretq_s8_u8(veorq_u8(v, vdupq_n_u8(0x80)))
}

#[inline]
#[target_feature(enable = "neon")]
fn round<const D: usize>(sum: [int32x4_t; D]) -> int32x4_t {
    let v = vaddq_s32(sum[0], vshlq_n_s32::<8>(sum[1]));
    if D == 3 {
        vaddq_s32(v, vshlq_n_s32::<16>(sum[2]))
    } else {
        v
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn initial<const D: usize>(start: i32) -> [int32x4_t; D] {
    std::array::from_fn(|d| vdupq_n_s32(if d == 0 { start } else { 0 }))
}

struct Width<'a, const D: usize> {
    c: &'a Coeffs,
    starts: Vec<[usize; 4]>,
    coeff: Vec<[i32; D]>,
    sums: Vec<i32>,
    groups: usize,
}

impl<'a, const D: usize> Width<'a, D> {
    fn new(c: &'a Coeffs, row_in: usize) -> Option<Self> {
        let groups = c.bounds.iter().map(|b| b.1).max()?.div_ceil(4);
        let max_groups = if D == 2 { 7 } else { 6 };
        if !(1..=max_groups).contains(&groups) {
            return None;
        }
        let starts = pack_starts(c, row_in, (groups - 1) * 12 + 16)?;
        if starts.is_empty() {
            return None;
        }
        let mut coeff = Vec::new();
        coeff.try_reserve_exact(starts.len() * 4 * groups).ok()?;
        for x in 0..starts.len() * 4 {
            for g in 0..groups {
                coeff.push(taps(c, x, g)?);
            }
        }
        Some(Self {
            c,
            starts,
            coeff,
            sums: first_sums(c)?,
            groups,
        })
    }

    #[target_feature(enable = "neon,dotprod")]
    fn rows(&self, src: &[u8], dst: &mut [u8], row_in: usize) {
        let row_out = self.c.bounds.len() * 3;
        for (src, dst) in src.chunks(4 * row_in).zip(dst.chunks_mut(4 * row_out)) {
            let n = src.len() / row_in;
            let src = [0, 1, 2, 3].map(|r| &src[r.min(n - 1) * row_in..][..row_in]);
            match self.groups {
                1 => self.four_rows::<1>(src, dst, row_out),
                2 => self.four_rows::<2>(src, dst, row_out),
                3 => self.four_rows::<3>(src, dst, row_out),
                4 => self.four_rows::<4>(src, dst, row_out),
                5 => self.four_rows::<5>(src, dst, row_out),
                6 => self.four_rows::<6>(src, dst, row_out),
                7 if D == 2 => self.four_rows::<7>(src, dst, row_out),
                _ => unreachable!(),
            }
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    fn four_rows<const G: usize>(&self, src: [&[u8]; 4], dst: &mut [u8], row_out: usize) {
        const CHANNELS: [u8; 16] = [0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11, 255, 255, 255, 255];
        const COMPACT: [u8; 16] = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 255, 255, 255, 255];
        // SAFETY: both tables hold 16 bytes.
        let (channels, compact) =
            unsafe { (vld1q_u8(CHANNELS.as_ptr()), vld1q_u8(COMPACT.as_ptr())) };
        let shift = vdupq_n_s32(-(self.c.prec as i32));
        let coeff = self.coeff.as_chunks::<G>().0.as_chunks::<4>().0;
        let sums = self.sums.as_chunks::<4>().0;
        for (i, ((starts, coeff), sums)) in self.starts.iter().zip(coeff).zip(sums).enumerate() {
            // Per output, per row: lanes R, G, B and an unused one.
            let px: [[int32x4_t; 4]; 4] = std::array::from_fn(|out| {
                let mut sum = [initial::<D>(sums[out]); 4];
                for (g, weight) in coeff[out].iter().enumerate() {
                    let at = starts[out] + 12 * g;
                    let k = weight.map(|w| vreinterpretq_s8_s32(vdupq_n_s32(w)));
                    for (sum, row) in sum.iter_mut().zip(src) {
                        // SAFETY: pack_starts checked every start plus the
                        // full load reach against these complete input rows.
                        let v = offset(vqtbl1q_u8(
                            unsafe { vld1q_u8(row.as_ptr().add(at)) },
                            channels,
                        ));
                        for (s, &k) in sum.iter_mut().zip(&k) {
                            *s = sdot(*s, v, k);
                        }
                    }
                }
                sum.map(|s| round(s))
            });
            for (r, dst) in dst.chunks_exact_mut(row_out).enumerate() {
                let v = vqtbl1q_u8(narrow(px.map(|out| out[r]), shift), compact);
                let block = &mut dst[i * 12..i * 12 + 16];
                // SAFETY: `block` holds 16 bytes. pack_starts reserves two output
                // pixels after the last pack; the next pack or tail overwrites the spill.
                unsafe { vst1q_u8(block.as_mut_ptr(), v) };
            }
        }
        let skip = self.starts.len() * 4;
        for (src, dst) in src.into_iter().zip(dst.chunks_exact_mut(row_out)) {
            for (i, out) in dst.chunks_exact_mut(3).enumerate().skip(skip) {
                out.copy_from_slice(&horizontal_pixel::<3>(src, i, self.c));
            }
        }
    }
}

struct Height<'a, const D: usize> {
    c: &'a Coeffs,
    coeff: Vec<[i32; D]>,
    sums: Vec<i32>,
    stride: usize,
}

impl<'a, const D: usize> Height<'a, D> {
    fn new(c: &'a Coeffs) -> Option<Self> {
        let stride = c.bounds.iter().map(|b| b.1).max()?.div_ceil(4);
        let mut coeff = Vec::new();
        coeff.try_reserve_exact(c.bounds.len() * stride).ok()?;
        for y in 0..c.bounds.len() {
            for g in 0..stride {
                coeff.push(taps(c, y, g)?);
            }
        }
        Some(Self {
            c,
            coeff,
            sums: first_sums(c)?,
            stride,
        })
    }

    #[target_feature(enable = "neon,dotprod")]
    fn row(&self, out: &mut [u8], src: &[u8], yy: usize) {
        let n = out.len();
        let count = self.c.bounds[yy].1;
        let weight = &self.coeff[yy * self.stride..][..count.div_ceil(4)];
        let shift = vdupq_n_s32(-(self.c.prec as i32));
        assert!(count.checked_mul(n).is_some_and(|need| src.len() >= need));
        let (chunks, tail) = out.as_chunks_mut::<16>();
        let tail_start = chunks.len() * 16;
        for (x, dst) in chunks.iter_mut().enumerate() {
            let mut sum = [initial::<D>(self.sums[yy]); 4];
            for (g, coeff) in weight.iter().enumerate() {
                let [a, b, c, d] = [0, 1, 2, 3].map(|i| {
                    let at = (4 * g + i).min(count - 1) * n + 16 * x;
                    // SAFETY: the assert above covers every tap row, and the
                    // chunk ends inside the row.
                    offset(unsafe { vld1q_u8(src.as_ptr().add(at)) })
                });
                // Lane i of px[q] holds byte 4q + i of rows a, b, c, d.
                let (ab, cd) = (
                    [vzip1q_s8(a, b), vzip2q_s8(a, b)],
                    [vzip1q_s8(c, d), vzip2q_s8(c, d)],
                );
                let [ab, cd] = [ab, cd].map(|v| v.map(|v| vreinterpretq_s16_s8(v)));
                let px = [
                    vzip1q_s16(ab[0], cd[0]),
                    vzip2q_s16(ab[0], cd[0]),
                    vzip1q_s16(ab[1], cd[1]),
                    vzip2q_s16(ab[1], cd[1]),
                ]
                .map(|v| vreinterpretq_s8_s16(v));
                let k = coeff.map(|v| vreinterpretq_s8_s32(vdupq_n_s32(v)));
                for (sum, px) in sum.iter_mut().zip(px) {
                    for (s, &k) in sum.iter_mut().zip(&k) {
                        *s = sdot(*s, px, k);
                    }
                }
            }
            // SAFETY: `dst` holds exactly 16 bytes.
            unsafe { vst1q_u8(dst.as_mut_ptr(), narrow(sum.map(|s| round(s)), shift)) };
        }
        let k = &self.c.kk[yy * self.c.ksize..][..count];
        for (i, out) in tail.iter_mut().enumerate() {
            let x = tail_start + i;
            let sum = k
                .iter()
                .enumerate()
                .fold(1i32 << (self.c.prec - 1), |s, (y, &k)| {
                    s.wrapping_add(i32::from(src[y * n + x]) * k)
                });
            *out = super::super::clip8(sum, self.c.prec);
        }
    }
}

#[target_feature(enable = "neon,dotprod")]
pub(in crate::image::resize) fn resize<const D: usize>(
    src: &[u8],
    w: usize,
    h: usize,
    ch: &Coeffs,
    cv: &Coeffs,
    band_bytes: usize,
) -> Result<Option<Vec<u8>>> {
    let (Some(width), Some(height)) = (Width::<D>::new(ch, w * 3), Height::<D>::new(cv)) else {
        return Ok(None);
    };
    banded::<4>(
        src,
        (w, h),
        (ch.bounds.len() * 3, band_bytes),
        cv,
        |src, out, row_in| width.rows(src, out, row_in),
        |out, src, yy| height.row(out, src, yy),
    )
    .map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::resize::split_four::BAND_BYTES;
    use crate::image::resize::{
        Filter, FixedPoint, Resample, fixed_vertical_row, precompute_coeffs, try_resize_rgb_window,
    };

    fn require() -> bool {
        let dot = available();
        if std::env::var_os("DMM_REQUIRE_DOT").is_some() {
            assert!(dot, "the test host must run the SDOT kernels");
        }
        dot
    }

    fn noise(len: usize, extreme: bool) -> Vec<u8> {
        let mut rng = 0x2523_5361_8ff9_51adu64 ^ len as u64;
        (0..len)
            .map(|_| {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                let v = (rng >> 56) as u8;
                if extreme { u8::MAX * (v >> 7) } else { v }
            })
            .collect()
    }

    /// The main crate's two scalar passes, width first.
    fn scalar(src: &[u8], w: usize, ch: &Coeffs, cv: &Coeffs) -> Vec<u8> {
        let out_w = ch.bounds.len();
        let mid: Vec<_> = src
            .chunks_exact(w * 3)
            .flat_map(|row| (0..out_w).flat_map(|x| horizontal_pixel::<3>(row, x, ch)))
            .collect();
        let mut expected = vec![0; cv.bounds.len() * out_w * 3];
        for (yy, row) in expected.chunks_exact_mut(out_w * 3).enumerate() {
            fixed_vertical_row(row, &mid, yy, cv);
        }
        expected
    }

    /// Three-digit PIL taps over tap groups 1 to 6, every RGB pack tail, odd
    /// input heights, overlapping and gapped vertical windows, band budgets
    /// from one row up, and pixels at 0 and 255.
    #[test]
    fn sdot_bands_match_main_scalar_passes() {
        if !require() {
            return;
        }
        let mut groups = [false; 6];
        for (filter, (w, out_w, h, out_h)) in (0..16)
            .flat_map(|i| [65, 100, 156, 194, 248].map(move |w| (w + i, 64 + i, 55 + i, 53 - i)))
            .chain([
                (19, 37, 31, 89),
                (123, 119, 43, 19),
                (66, 91, 41, 1),
                (1021, 479, 33, 127),
                (3840, 1596, 159, 67),
                (3840, 2380, 91, 59),
                (383, 123, 129, 47),
            ])
            .flat_map(|size| {
                [Filter::Lanczos, Filter::Bicubic, Filter::Bilinear].map(move |f| (f, size))
            })
        {
            let fixed = FixedPoint::Pil(filter);
            let ch = precompute_coeffs(w, out_w, fixed).unwrap();
            let cv = precompute_coeffs(h, out_h, fixed).unwrap();
            groups[Width::<3>::new(&ch, w * 3).unwrap().groups - 1] = true;
            for extreme in [false, true] {
                let src = noise(w * h * 3, extreme);
                let expected = scalar(&src, w, &ch, &cv);
                for budget in [1, out_w * 3 * 11, BAND_BYTES] {
                    // SAFETY: require() checked the dot product feature.
                    let actual = unsafe { resize::<3>(&src, w, h, &ch, &cv, budget) };
                    assert_eq!(
                        actual.unwrap().unwrap(),
                        expected,
                        "{filter:?} {w}x{h} -> {out_w}x{out_h}, budget {budget}"
                    );
                }
            }
        }
        assert_eq!(groups, [true; 6]);
    }

    /// Two-digit ATen taps, bicubic and bilinear.
    #[test]
    fn sdot_aten_matches_main_scalar_passes() {
        if !require() {
            return;
        }
        for (filter, w, h, tw, th) in [
            (Filter::Bicubic, 2048, 153, 913, 65),
            (Filter::Bicubic, 3840, 215, 1056, 55),
            (Filter::Bilinear, 3840, 215, 1680, 95),
            (Filter::Bilinear, 3840, 215, 336, 33),
            (Filter::Bicubic, 1023, 97, 251, 31),
        ] {
            let fixed = FixedPoint::AtenU8(filter);
            let ch = precompute_coeffs(w, tw, fixed).unwrap();
            let cv = precompute_coeffs(h, th, fixed).unwrap();
            let src = noise(3 * w * h, false);
            // SAFETY: require() checked the dot product feature.
            let actual = unsafe { resize::<2>(&src, w, h, &ch, &cv, BAND_BYTES) };
            assert_eq!(
                actual.unwrap().unwrap(),
                scalar(&src, w, &ch, &cv),
                "{w}x{h} to {tw}x{th}"
            );
        }
    }

    /// The window dispatcher takes the SDOT bands for a one-thread ATen crop
    /// whose width taps need the 7-group schedule.
    #[test]
    fn sdot_window_matches_full_bicubic_crop() {
        if !require() {
            return;
        }
        let (w, h, tw, th) = (3840, 641, 597, 97);
        let (rows, cols) = (5..91, 130..467);
        let fixed = FixedPoint::AtenU8(Filter::Bicubic);
        let ch = precompute_coeffs(w, tw, fixed).unwrap();
        let cv = precompute_coeffs(h, th, fixed).unwrap();
        let src = noise(3 * w * h, false);
        let full = scalar(&src, w, &ch, &cv);
        let expected: Vec<_> = rows
            .clone()
            .flat_map(|y| &full[(y * tw + cols.start) * 3..(y * tw + cols.end) * 3])
            .copied()
            .collect();
        let ch = ch.window(cols.clone()).unwrap();
        assert_eq!(ch.bounds.iter().map(|b| b.1).max().unwrap().div_ceil(4), 7);
        let mut cv = cv.window(rows.clone()).unwrap();
        let first = cv.bounds[0].0;
        let end = cv.bounds.iter().map(|(y, n)| y + n).max().unwrap();
        cv.bounds.iter_mut().for_each(|(y, _)| *y -= first);
        let window = &src[first * w * 3..end * w * 3];
        // SAFETY: require() checked the dot product feature; the source
        // window and its height taps were rebased above.
        let actual = unsafe { resize::<2>(window, w, end - first, &ch, &cv, BAND_BYTES) };
        assert_eq!(actual.unwrap().unwrap(), expected);
        let from_dispatch =
            try_resize_rgb_window(&src, h, w, th, tw, Resample::AtenU8, rows, cols).unwrap();
        assert_eq!(from_dispatch, expected);
    }
}
