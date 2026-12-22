// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cache-banded RGB Lanczos, using the split-four width strategy from
//! llm-multimodal 2.0.2 (smg-project/smg, Apache-2.0). Keep dmm's original
//! bounds, 22-bit coefficients, and the u8 rounding between the passes.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::{Coeffs, allocation_failed, horizontal_pixel};
#[cfg(target_arch = "x86_64")]
use super::{VerticalPairs, fixed_vertical_window_avx2};
use crate::{Result, buffers};

pub(super) const BAND_BYTES: usize = 512 * 1024;

#[cfg(target_arch = "aarch64")]
pub(super) mod sdot;
#[cfg(target_arch = "x86_64")]
pub(super) mod vnni;

#[cfg(target_arch = "aarch64")]
pub(super) use sdot as dot;
#[cfg(target_arch = "x86_64")]
pub(super) use vnni as dot;

fn digits(v: i32) -> Option<[i8; 3]> {
    let lo = v as i8;
    let rest = (i64::from(v) - i64::from(lo)) >> 8;
    let mid = rest as i8;
    let hi = i8::try_from((rest - i64::from(mid)) >> 8).ok()?;
    Some([lo, mid, hi])
}

/// Four signed digits in the order that a 4-byte dot product reads the four pixels.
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

fn pack_starts(c: &Coeffs, row_in: usize, reach: usize) -> Option<Vec<[usize; 4]>> {
    let packs = c.bounds[..c.bounds.len().saturating_sub(2)]
        .as_chunks::<4>()
        .0;
    let mut starts = Vec::new();
    starts.try_reserve_exact(packs.len()).ok()?;
    starts.extend(
        (packs.iter())
            .map(|bounds| bounds.map(|(x, _)| x * 3))
            .take_while(|at| at.iter().all(|&x| x + reach <= row_in)),
    );
    Some(starts)
}

#[cfg(target_arch = "x86_64")]
struct Width<'a> {
    c: &'a Coeffs,
    /// Four taps: [lo01, hi01, lo23, hi23], two i16 taps per word.
    taps: Vec<[i32; 4]>,
    /// Starting byte of each output's source window, four outputs per pack.
    starts: Vec<[usize; 4]>,
    groups: usize,
}

#[cfg(target_arch = "x86_64")]
impl<'a> Width<'a> {
    fn new(c: &'a Coeffs, row_in: usize) -> Option<Self> {
        let groups = c.bounds.iter().map(|b| b.1).max()?.div_ceil(4);
        if !(1..=6).contains(&groups) {
            return None;
        }
        let reach = (groups - 1) * 12 + 16;
        let starts = pack_starts(c, row_in, reach)?;
        if starts.is_empty() {
            return None;
        }
        let mut taps = Vec::new();
        taps.try_reserve_exact(starts.len() * 4 * groups).ok()?;
        for (x, &(_, count)) in c.bounds[..starts.len() * 4].iter().enumerate() {
            let weights = &c.kk[x * c.ksize..][..count];
            for g in 0..groups {
                let [a, b, c, d] =
                    [0, 1, 2, 3].map(|i| weights.get(g * 4 + i).copied().unwrap_or(0));
                let pair = |x: i32, y: i32| (x as u16 as u32 | ((y as u16 as u32) << 16)) as i32;
                taps.push([
                    pair(a & 0x7fff, b & 0x7fff),
                    pair(a >> 15, b >> 15),
                    pair(c & 0x7fff, d & 0x7fff),
                    pair(c >> 15, d >> 15),
                ]);
            }
        }
        Some(Self {
            c,
            taps,
            starts,
            groups,
        })
    }

    #[target_feature(enable = "avx2")]
    fn rows(&self, src: &[u8], out: &mut [u8], row_in: usize) {
        let row_out = self.c.bounds.len() * 3;
        for (src, out) in src.chunks(2 * row_in).zip(out.chunks_mut(2 * row_out)) {
            let (a, b) = src.split_at(row_in);
            let (oa, ob) = out.split_at_mut(row_out);
            let b = if b.is_empty() { a } else { b };
            match self.groups {
                1 => self.two_rows::<1>(a, b, oa, ob),
                2 => self.two_rows::<2>(a, b, oa, ob),
                3 => self.two_rows::<3>(a, b, oa, ob),
                4 => self.two_rows::<4>(a, b, oa, ob),
                5 => self.two_rows::<5>(a, b, oa, ob),
                6 => self.two_rows::<6>(a, b, oa, ob),
                _ => unreachable!(),
            }
        }
    }

    #[target_feature(enable = "avx2")]
    fn two_rows<const G: usize>(&self, a: &[u8], b: &[u8], oa: &mut [u8], ob: &mut [u8]) {
        let mask = |p: i8| {
            let m = _mm_setr_epi8(
                p,
                0x80u8 as i8,
                p + 3,
                -1,
                p + 1,
                -1,
                p + 4,
                -1,
                p + 2,
                -1,
                p + 5,
                -1,
                -1,
                -1,
                -1,
                -1,
            );
            _mm256_broadcastsi128_si256(m)
        };
        let masks = [mask(0), mask(6)];
        let pack = _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
        let pack = _mm256_broadcastsi128_si256(pack);
        let half = _mm256_set1_epi32(1 << (self.c.prec - 1));
        let shift = _mm_cvtsi32_si128(self.c.prec as i32);
        let taps = self.taps.as_chunks::<G>().0.as_chunks::<4>().0;
        for (i, (starts, taps)) in self.starts.iter().zip(taps).enumerate() {
            let [r0, r1, r2, r3] = std::array::from_fn(|j| {
                let mut lo = half;
                let mut hi = _mm256_setzero_si256();
                for (g, &[l01, h01, l23, h23]) in taps[j].iter().enumerate() {
                    let x = starts[j] + g * 12;
                    // SAFETY: Width::new checked every start plus the maximum
                    // load reach; both source slices are full input rows.
                    let v = unsafe {
                        _mm256_set_m128i(
                            _mm_loadu_si128(b.as_ptr().add(x).cast()),
                            _mm_loadu_si128(a.as_ptr().add(x).cast()),
                        )
                    };
                    let p01 = _mm256_shuffle_epi8(v, masks[0]);
                    let p23 = _mm256_shuffle_epi8(v, masks[1]);
                    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(p01, _mm256_set1_epi32(l01)));
                    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(p01, _mm256_set1_epi32(h01)));
                    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(p23, _mm256_set1_epi32(l23)));
                    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(p23, _mm256_set1_epi32(h23)));
                }
                // Rebuild the original integer sum modulo 2^32, then round
                // exactly once (the half unit was included in lo).
                _mm256_sra_epi32(_mm256_add_epi32(lo, _mm256_slli_epi32::<15>(hi)), shift)
            });
            let rgb = _mm256_shuffle_epi8(
                _mm256_packus_epi16(_mm256_packs_epi32(r0, r1), _mm256_packs_epi32(r2, r3)),
                pack,
            );
            // Width::new leaves at least two pixels after the last pack.
            // The next pack or scalar tail overwrites the four spill bytes.
            let x = i * 12;
            let a = &mut oa[x..x + 16];
            // SAFETY: both store slices are 16 bytes.
            unsafe { _mm_storeu_si128(a.as_mut_ptr().cast(), _mm256_castsi256_si128(rgb)) };
            if !ob.is_empty() {
                let b = &mut ob[x..x + 16];
                // SAFETY: as above.
                unsafe {
                    _mm_storeu_si128(b.as_mut_ptr().cast(), _mm256_extracti128_si256::<1>(rgb))
                };
            }
        }
        let start = self.starts.len() * 4;
        for (src, out) in [(a, oa), (b, ob)] {
            for (i, px) in out.chunks_exact_mut(3).enumerate().skip(start) {
                px.copy_from_slice(&horizontal_pixel::<3>(src, i, self.c));
            }
        }
    }
}

/// Each band renders the output rows whose vertical windows fit; retain the
/// overlap for the next band rather than computing those width rows twice.
/// A single vertical window can exceed the budget, so allow one at minimum.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) fn resize(
    src: &[u8],
    w: usize,
    h: usize,
    ch: &Coeffs,
    cv: &Coeffs,
    band_bytes: usize,
) -> Result<Option<Vec<u8>>> {
    let Some(width) = Width::new(ch, w * 3) else {
        return Ok(None);
    };
    let pairs = VerticalPairs::new(cv)?;
    banded::<2>(
        src,
        (w, h),
        (ch.bounds.len() * 3, band_bytes),
        cv,
        |src, out, row_in| width.rows(src, out, row_in),
        |row, src, yy| fixed_vertical_window_avx2(row, src, yy, cv, &pairs),
    )
    .map(Some)
}

fn banded<const BLOCK: usize>(
    src: &[u8],
    (w, h): (usize, usize),
    (row_out, band_bytes): (usize, usize),
    cv: &Coeffs,
    horizontal: impl Fn(&[u8], &mut [u8], usize),
    vertical: impl Fn(&mut [u8], &[u8], usize),
) -> Result<Vec<u8>> {
    let (row_in, out_h) = (w * 3, cv.bounds.len());
    let max_taps = cv.bounds.iter().map(|b| b.1).max().unwrap_or(0);
    let budget = (band_bytes / row_out).max(max_taps);
    let band_rows = h.min(budget.saturating_add(BLOCK - 1));
    let mut mid = buffers::try_dirty(band_rows * row_out).map_err(|_| allocation_failed())?;
    let len = out_h.checked_mul(row_out).ok_or_else(allocation_failed)?;
    let mut out = buffers::try_dirty(len).map_err(|_| allocation_failed())?;
    let (mut y, mut prev_start, mut prev_end) = (0, 0, 0);
    while y < out_h {
        let (start, count) = cv.bounds[y];
        let (mut end, mut next) = (start + count, y + 1);
        while next < out_h {
            let (s, n) = cv.bounds[next];
            let stop = end.max(s + n);
            if stop - start > budget {
                break;
            }
            (end, next) = (stop, next + 1);
        }
        // Keep the width pass in whole row blocks except at the bottom.
        // Prefetched rows roll over along with the overlapping window.
        let fill_start = prev_end.max(start);
        end = (fill_start + (end.max(fill_start) - fill_start).next_multiple_of(BLOCK)).min(h);
        if fill_start > start {
            mid.copy_within(
                (start - prev_start) * row_out..(fill_start - prev_start) * row_out,
                0,
            );
        }
        horizontal(
            &src[fill_start * row_in..end * row_in],
            &mut mid[(fill_start - start) * row_out..(end - start) * row_out],
            row_in,
        );
        for (yy, row) in out[y * row_out..next * row_out]
            .chunks_exact_mut(row_out)
            .enumerate()
        {
            let yy = y + yy;
            let (first, n) = cv.bounds[yy];
            let at = (first - start) * row_out;
            vertical(row, &mid[at..at + n * row_out], yy);
        }
        (y, prev_start, prev_end) = (next, start, end);
    }
    buffers::give_back(mid);
    Ok(out)
}

#[cfg(test)]
mod digit_tests {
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

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::image::resize::{Filter, FixedPoint, fixed_vertical_row, precompute_coeffs};

    #[test]
    fn narrow_dot_aten_matches_scalar() {
        if !vnni::available() {
            assert!(std::env::var_os("DMM_REQUIRE_VNNI").is_none());
            return;
        }
        for (filter, w, h, tw, th) in [
            (Filter::Bicubic, 2048, 153, 913, 65),
            (Filter::Bicubic, 3840, 215, 1056, 55),
            (Filter::Bilinear, 3840, 215, 1680, 95),
            (Filter::Bilinear, 3840, 215, 336, 33),
        ] {
            let fixed = FixedPoint::AtenU8(filter);
            let ch = precompute_coeffs(w, tw, fixed).unwrap();
            let cv = precompute_coeffs(h, th, fixed).unwrap();
            let mut rng = 1u32;
            let src: Vec<_> = (0..3 * w * h)
                .map(|_| {
                    rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                    (rng >> 24) as u8
                })
                .collect();
            let mid: Vec<_> = src
                .chunks_exact(w * 3)
                .flat_map(|row| (0..tw).flat_map(|x| horizontal_pixel::<3>(row, x, &ch)))
                .collect();
            let mut expected = vec![0; th * tw * 3];
            for (y, row) in expected.chunks_exact_mut(tw * 3).enumerate() {
                fixed_vertical_row(row, &mid, y, &cv);
            }
            // SAFETY: available() checked AVX-512BW and VNNI.
            let actual = unsafe { vnni::resize::<2>(&src, w, h, &ch, &cv, BAND_BYTES) }
                .unwrap()
                .unwrap();
            assert_eq!(actual, expected, "{w}x{h} to {tw}x{th}");
        }
    }

    #[test]
    fn narrow_dot_window_matches_full_bicubic_crop() {
        if !vnni::available() {
            assert!(std::env::var_os("DMM_REQUIRE_VNNI").is_none());
            return;
        }
        let (w, h, tw, th) = (3840, 641, 597, 97);
        let (rows, cols) = (5..91, 130..467);
        let fixed = FixedPoint::AtenU8(Filter::Bicubic);
        let ch = precompute_coeffs(w, tw, fixed).unwrap();
        let cv = precompute_coeffs(h, th, fixed).unwrap();
        let mut rng = 1u32;
        let src: Vec<_> = (0..3 * w * h)
            .map(|_| {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                (rng >> 24) as u8
            })
            .collect();
        let mid: Vec<_> = src
            .chunks_exact(w * 3)
            .flat_map(|row| (0..tw).flat_map(|x| horizontal_pixel::<3>(row, x, &ch)))
            .collect();
        let mut expected = Vec::with_capacity(rows.len() * cols.len() * 3);
        let mut row = vec![0; tw * 3];
        for y in rows.clone() {
            fixed_vertical_row(&mut row, &mid, y, &cv);
            expected.extend_from_slice(&row[cols.start * 3..cols.end * 3]);
        }

        let ch = ch.window(cols.clone()).unwrap();
        assert_eq!(ch.bounds.iter().map(|b| b.1).max().unwrap().div_ceil(4), 7);
        let mut cv = cv.window(rows.clone()).unwrap();
        let first = cv.bounds[0].0;
        let end = cv.bounds.iter().map(|(y, n)| y + n).max().unwrap();
        cv.bounds.iter_mut().for_each(|(y, _)| *y -= first);
        let window = &src[first * w * 3..end * w * 3];
        // SAFETY: the CPU feature check and the rebased source window above.
        let actual = unsafe { vnni::resize::<2>(window, w, end - first, &ch, &cv, BAND_BYTES) }
            .unwrap()
            .unwrap();
        assert_eq!(actual, expected);
        let from_dispatch = super::super::try_resize_rgb_window(
            &src,
            h,
            w,
            th,
            tw,
            super::super::Resample::AtenU8,
            rows,
            cols,
        )
        .unwrap();
        assert_eq!(from_dispatch, expected);
    }

    #[test]
    fn split_four_bands_match_main_scalar_passes() {
        let dot = vnni::available();
        if std::env::var_os("DMM_REQUIRE_VNNI").is_some() {
            assert!(dot, "the test host must run the VNNI kernels");
        }
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut rng = 0x2523_5361_8ff9_51adu64;
        let mut sample = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            (rng >> 56) as u8
        };
        // Tap groups 1 to 6, all RGB pack tails, odd input heights, overlap,
        // gaps between vertical windows, and a 3840-class resize.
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
            let plan = Width::new(&ch, w * 3).unwrap();
            groups[plan.groups - 1] = true;
            for extreme in [false, true] {
                let src: Vec<_> = (0..w * h * 3)
                    .map(|_| match (sample(), extreme) {
                        (v, false) => v,
                        (v, true) => u8::MAX * (v >> 7),
                    })
                    .collect();
                let mid: Vec<_> = src
                    .chunks_exact(w * 3)
                    .flat_map(|row| (0..out_w).flat_map(|x| horizontal_pixel::<3>(row, x, &ch)))
                    .collect();
                let mut expected = vec![0; out_h * out_w * 3];
                for (yy, row) in expected.chunks_exact_mut(out_w * 3).enumerate() {
                    fixed_vertical_row(row, &mid, yy, &cv);
                }
                for budget in [1, out_w * 3 * 11, BAND_BYTES] {
                    // SAFETY: the test checked AVX2 above.
                    let actual = unsafe { resize(&src, w, h, &ch, &cv, budget) }
                        .unwrap()
                        .unwrap();
                    assert_eq!(
                        actual, expected,
                        "{filter:?} {w}x{h} → {out_w}x{out_h}, budget {budget}"
                    );
                    if dot {
                        // SAFETY: available() checked AVX-512BW/VNNI.
                        let dot = unsafe { vnni::resize::<3>(&src, w, h, &ch, &cv, budget) }
                            .unwrap()
                            .unwrap();
                        assert_eq!(
                            dot, expected,
                            "VNNI {filter:?} {w}x{h} → {out_w}x{out_h}, budget {budget}"
                        );
                    }
                }
            }
        }
        assert_eq!(groups, [true; 6]);
    }
}
