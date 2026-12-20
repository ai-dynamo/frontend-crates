// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Four u8 pixels by signed i8 tap digits per VNNI dot product. Two digits
//! suffice for most ATen u8 taps; the full Pillow coefficients use three.
//! Each axis keeps its own shift and rounds to u8 before the next pass.

use std::arch::x86_64::*;

use super::{Coeffs, banded, horizontal_pixel, pack_starts};
use crate::Result;

pub(in crate::image::resize) fn available() -> bool {
    std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vnni")
}

fn digits(v: i32) -> Option<[i8; 3]> {
    let lo = v as i8;
    let rest = (i64::from(v) - i64::from(lo)) >> 8;
    let mid = rest as i8;
    let hi = i8::try_from((rest - i64::from(mid)) >> 8).ok()?;
    Some([lo, mid, hi])
}

/// Four signed digits in the order that VPDPBUSD reads the four pixels.
fn taps<const D: usize>(c: &Coeffs, x: usize, g: usize) -> Option<[i32; D]> {
    let count = c.bounds[x].1;
    let k = &c.kk[x * c.ksize..][..count];
    let mut packed = [0i32; D];
    for j in 0..4 {
        let weight = digits(k.get(4 * g + j).copied().unwrap_or(0))?;
        if D == 2 && weight[2] != 0 {
            return None;
        }
        for (p, v) in packed.iter_mut().zip(weight) {
            *p |= i32::from(v as u8) << (8 * j);
        }
    }
    Some(packed)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[inline]
fn round<const D: usize>(sum: [__m512i; D], shift: __m128i) -> __m512i {
    let v = _mm512_add_epi32(sum[0], _mm512_slli_epi32::<8>(sum[1]));
    let v = if D == 3 {
        _mm512_add_epi32(v, _mm512_slli_epi32::<16>(sum[2]))
    } else {
        v
    };
    _mm512_sra_epi32(v, shift)
}

struct Width<'a, const D: usize> {
    c: &'a Coeffs,
    starts: Vec<[usize; 4]>,
    coeff: Vec<[i32; D]>,
    groups: usize,
}

impl<'a, const D: usize> Width<'a, D> {
    fn new(c: &'a Coeffs, row_in: usize) -> Option<Self> {
        let groups = c.bounds.iter().map(|b| b.1).max()?.div_ceil(4);
        // The large ATen crop can have 26 taps; keep the wider schedule
        // confined to the two-digit kernel.
        let max_groups = if D == 2 { 7 } else { 6 };
        if !(1..=max_groups).contains(&groups) {
            return None;
        }
        let starts = pack_starts(c, row_in, (groups - 1) * 12 + 16);
        if starts.is_empty() {
            return None;
        }
        let mut coeff = Vec::with_capacity(starts.len() * 4 * groups);
        for x in 0..starts.len() * 4 {
            for g in 0..groups {
                coeff.push(taps(c, x, g)?);
            }
        }
        Some(Self {
            c,
            starts,
            coeff,
            groups,
        })
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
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

    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    fn four_rows<const G: usize>(&self, src: [&[u8]; 4], dst: &mut [u8], row_out: usize) {
        let channels = _mm512_broadcast_i32x4(_mm_setr_epi8(
            0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11, -1, -1, -1, -1,
        ));
        let compact = _mm512_broadcast_i32x4(_mm_setr_epi8(
            0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1,
        ));
        let half = _mm512_set1_epi32(1 << (self.c.prec - 1));
        let initial = std::array::from_fn(|i| if i == 0 { half } else { _mm512_setzero_si512() });
        let shift = _mm_cvtsi32_si128(self.c.prec as i32);
        let coeff = self.coeff.as_chunks::<G>().0.as_chunks::<4>().0;
        for (i, (starts, coeff)) in self.starts.iter().zip(coeff).enumerate() {
            let [r0, r1, r2, r3] = std::array::from_fn(|out| {
                let mut sum: [__m512i; D] = initial;
                for (g, weight) in coeff[out].iter().enumerate() {
                    let at = starts[out] + 12 * g;
                    // SAFETY: pack_starts checked every start plus the
                    // full load reach against these complete input rows.
                    let [a, b, c, d] =
                        src.map(|row| unsafe { _mm_loadu_si128(row.as_ptr().add(at).cast()) });
                    let ab = _mm256_set_m128i(b, a);
                    let cd = _mm256_set_m128i(d, c);
                    let v = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(ab), cd);
                    let px = _mm512_shuffle_epi8(v, channels);
                    for (s, &k) in sum.iter_mut().zip(weight) {
                        *s = _mm512_dpbusd_epi32(*s, px, _mm512_set1_epi32(k));
                    }
                }
                round(sum, shift)
            });
            let v = _mm512_packus_epi16(_mm512_packs_epi32(r0, r1), _mm512_packs_epi32(r2, r3));
            let v = _mm512_shuffle_epi8(v, compact);
            let rows = [
                _mm512_castsi512_si128(v),
                _mm512_extracti32x4_epi32::<1>(v),
                _mm512_extracti32x4_epi32::<2>(v),
                _mm512_extracti32x4_epi32::<3>(v),
            ];
            for (dst, row) in dst.chunks_exact_mut(row_out).zip(rows) {
                let at = i * 12;
                let block = &mut dst[at..at + 16];
                // SAFETY: pack_starts reserves two output pixels after the
                // last SIMD pack; the next pack or tail overwrites the spill.
                unsafe { _mm_storeu_si128(block.as_mut_ptr().cast(), row) };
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
    stride: usize,
}

impl<'a, const D: usize> Height<'a, D> {
    fn new(c: &'a Coeffs) -> Option<Self> {
        let stride = c.bounds.iter().map(|b| b.1).max()?.div_ceil(4);
        let mut coeff = Vec::with_capacity(c.bounds.len() * stride);
        for y in 0..c.bounds.len() {
            for g in 0..stride {
                coeff.push(taps(c, y, g)?);
            }
        }
        Some(Self { c, coeff, stride })
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    fn row(&self, out: &mut [u8], src: &[u8], yy: usize) {
        let n = out.len();
        let count = self.c.bounds[yy].1;
        let weight = &self.coeff[yy * self.stride..][..count.div_ceil(4)];
        let half = _mm512_set1_epi32(1 << (self.c.prec - 1));
        let initial = std::array::from_fn(|i| if i == 0 { half } else { _mm512_setzero_si512() });
        let shift = _mm_cvtsi32_si128(self.c.prec as i32);
        let (chunks, tail) = out.as_chunks_mut::<64>();
        let tail_start = chunks.len() * 64;
        for (x, dst) in chunks.iter_mut().enumerate() {
            let mut sum: [[__m512i; D]; 4] = [initial; 4];
            for (g, coeff) in weight.iter().enumerate() {
                let [a, b, c, d] = [0, 1, 2, 3].map(|i| {
                    let at = (4 * g + i).min(count - 1) * n + 64 * x;
                    let row = &src[at..at + 64];
                    // SAFETY: row holds 64 bytes.
                    unsafe { _mm512_loadu_si512(row.as_ptr().cast()) }
                });
                let ab0 = _mm512_unpacklo_epi8(a, b);
                let ab1 = _mm512_unpackhi_epi8(a, b);
                let cd0 = _mm512_unpacklo_epi8(c, d);
                let cd1 = _mm512_unpackhi_epi8(c, d);
                let px = [
                    _mm512_unpacklo_epi16(ab0, cd0),
                    _mm512_unpackhi_epi16(ab0, cd0),
                    _mm512_unpacklo_epi16(ab1, cd1),
                    _mm512_unpackhi_epi16(ab1, cd1),
                ];
                let k = coeff.map(|v| _mm512_set1_epi32(v));
                for (sum, px) in sum.iter_mut().zip(px) {
                    for (s, k) in sum.iter_mut().zip(k) {
                        *s = _mm512_dpbusd_epi32(*s, px, k);
                    }
                }
            }
            let [a, b, c, d] = sum.map(|s| round(s, shift));
            let v = _mm512_packus_epi16(_mm512_packs_epi32(a, b), _mm512_packs_epi32(c, d));
            // SAFETY: dst holds exactly 64 bytes.
            unsafe { _mm512_storeu_si512(dst.as_mut_ptr().cast(), v) };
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

#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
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

    #[test]
    fn two_digits_never_truncate_a_tap() {
        let mut c = Coeffs {
            bounds: vec![(0, 4)],
            kk: vec![-32768, -1, 256, 32639],
            ksize: 4,
            prec: 16,
        };
        let [lo, hi] = taps::<2>(&c, 0, 0).unwrap().map(i32::to_le_bytes);
        for (i, v) in c.kk.iter().enumerate() {
            assert_eq!(i32::from(lo[i] as i8) + (i32::from(hi[i] as i8) << 8), *v);
        }
        c.kk[3] = 32640;
        assert!(taps::<2>(&c, 0, 0).is_none());
        assert!(taps::<3>(&c, 0, 0).is_some());
    }

    #[test]
    fn signed_byte_digit_sums_equal_full_i32_sums() {
        for v in (-1 << 22..=1 << 22).step_by(107) {
            let [a, b, c] = digits(v).unwrap().map(i32::from);
            for u in [0, 1, 17, 128, 254, 255] {
                assert_eq!(u * v, u * a + ((u * b) << 8) + ((u * c) << 16));
            }
        }
        for boundary in [i32::MIN, i32::MAX] {
            assert_eq!(digits(boundary), None);
        }
    }
}
