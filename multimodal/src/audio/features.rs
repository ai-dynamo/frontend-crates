// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Mel scales/filterbank and NumPy-compatible FFT rounding follow transformers
// 5.12.1 audio_utils.py (Hugging Face, Apache-2.0).

//! Configurable CPU STFT/power/Slaney-or-HTK log-mel extraction. There is no
//! model window, tokenizer, convolution length or scheduler policy here.
//! Floating-point output is experimental, not qualified bit-exact to HF/torch.

use crate::{MmError, Result};
use realfft::{RealFftPlanner, RealToComplex};
use rustfft::num_complex::Complex;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CenterPadding {
    None,
    Reflect,
    Zero,
}

#[derive(Clone, Copy, Debug, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WindowFunction {
    HannPeriodic,
    HannSymmetric,
    Rectangular,
}

#[derive(Clone, Copy, Debug, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MelScale {
    Slaney,
    Htk,
}

/// HF's NumPy spectrogram stores the f64 FFT result as complex64 before
/// power/mel arithmetic. Other consumers may keep the full f64 result.
#[derive(Clone, Copy, Debug, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FftOutputPrecision {
    F32,
    F64,
}

/// All numerical policy is explicit. Extraction accepts a prepared waveform.
/// Truncation and resampling happen in `waveform`. Crate-internal callers can
/// specify right zero padding by length.
/// Power is magnitude squared; the logarithm is base 10. Dynamic range is in
/// log10 units; the final transform is `(log_mel + output_offset)*output_scale`.
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LogMelConfig {
    pub sample_rate: u32,
    pub n_fft: usize,
    pub hop_length: usize,
    pub n_mels: usize,
    pub min_frequency: f64,
    pub max_frequency: f64,
    pub mel_scale: MelScale,
    pub slaney_normalize: bool,
    pub window: WindowFunction,
    pub center: CenterPadding,
    pub fft_output: FftOutputPrecision,
    pub drop_last_frame: bool,
    pub log_floor: f64,
    pub dynamic_range: Option<f32>,
    pub output_offset: f32,
    pub output_scale: f32,
}

/// Validated numerical policy and filterbank. Planning with it needs neither
/// PCM nor an FFT plan.
pub struct ValidatedLogMelConfig {
    config: LogMelConfig,
    /// Per mel, its first FFT bin and the weights of the bins from there on.
    filters: Vec<(usize, Vec<f64>)>,
}

impl ValidatedLogMelConfig {
    /// Plan frame geometry using the same validated policy as extraction.
    pub fn plan(
        &self,
        samples: usize,
        valid_samples: usize,
        limits: &FeatureLimits,
    ) -> Result<FeaturePlan> {
        self.config.plan_validated(samples, valid_samples, limits)
    }
}

/// Bounds checked before constructing a plan, allocating or running the FFT.
#[derive(Clone, Copy, Debug)]
pub struct FeatureLimits {
    pub max_samples: usize,
    pub max_frames: usize,
    pub max_values: usize,
}

impl Default for FeatureLimits {
    fn default() -> Self {
        Self {
            max_samples: 192_000 * 60,
            max_frames: 100_000,
            max_values: 16_000_000,
        }
    }
}

/// Pure feature geometry; masks here refer to frame *anchors* (`i*hop`),
/// not to full-window validity or a model encoder's convolution mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FeaturePlan {
    pub num_frames: usize,
    pub valid_frames: usize,
    pub num_mels: usize,
}

impl FeaturePlan {
    pub fn frame_anchor_mask(&self) -> Vec<i64> {
        self.frame_anchors().collect()
    }

    pub(crate) fn frame_anchors(self) -> impl ExactSizeIterator<Item = i64> {
        (0..self.num_frames).map(move |i| i64::from(i < self.valid_frames))
    }
}

pub struct LogMelFeatures {
    /// Row-major `[num_mels, num_frames]`, without an implicit batch axis.
    pub data: Vec<f32>,
    pub plan: FeaturePlan,
}

/// Immutable FFT plan/window/filterbank, shareable between requests. Scratch
/// is local to an invocation; the extractor reads no environment or files.
pub struct LogMelExtractor {
    validated: ValidatedLogMelConfig,
    fft: PowerSpectrum,
    window: Vec<f64>,
}

/// The power of each bin of realfft 3.5's forward transform of `n_fft` real values.
/// An even length runs realfft's algorithm here: the complex FFT of half the length
/// from the same planner, then the same post-processing arithmetic, fused with the power.
enum PowerSpectrum {
    Even {
        fft: Arc<dyn rustfft::Fft<f64>>,
        twiddles: Vec<Complex<f64>>,
    },
    Odd(Arc<dyn RealToComplex<f64>>),
}

struct SpectrumScratch {
    packed: Vec<Complex<f64>>,
    spectrum: Vec<Complex<f64>>,
    fft: Vec<Complex<f64>>,
}

impl PowerSpectrum {
    fn new(n_fft: usize) -> Self {
        if n_fft % 2 == 1 {
            return Self::Odd(RealFftPlanner::<f64>::new().plan_fft_forward(n_fft));
        }
        let count = if n_fft.is_multiple_of(4) {
            n_fft / 4
        } else {
            n_fft / 4 + 1
        };
        let twiddles = (1..count)
            .map(|i| {
                let angle = -2f64 * std::f64::consts::PI / n_fft as f64 * i as f64;
                Complex::new(angle.cos(), angle.sin()) * 0.5
            })
            .collect();
        Self::Even {
            fft: rustfft::FftPlanner::new().plan_fft_forward(n_fft / 2),
            twiddles,
        }
    }

    fn scratch(&self) -> Result<SpectrumScratch> {
        let zeros = |len| filled(len, Complex::default());
        Ok(match self {
            Self::Even { fft, .. } => SpectrumScratch {
                packed: zeros(fft.len())?,
                spectrum: zeros(fft.len())?,
                fft: zeros(fft.get_outofplace_scratch_len())?,
            },
            Self::Odd(fft) => SpectrumScratch {
                packed: Vec::new(),
                spectrum: zeros(fft.complex_len())?,
                fft: zeros(fft.get_scratch_len())?,
            },
        })
    }

    /// The power of each bin of the transform of `signal` into lane `lane` of `power`,
    /// with each part rounded to f32 first when `round`.
    fn power(
        &self,
        signal: &mut [f64],
        scratch: &mut SpectrumScratch,
        round: bool,
        power: &mut [[f64; LANES]],
        lane: usize,
    ) -> Result<()> {
        let bin = |re: f64, im: f64| {
            let (re, im) = if round {
                (f64::from(re as f32), f64::from(im as f32))
            } else {
                (re, im)
            };
            re * re + im * im
        };
        let (fft, twiddles) = match self {
            Self::Odd(fft) => {
                fft.process_with_scratch(signal, &mut scratch.spectrum, &mut scratch.fft)
                    .map_err(|e| MmError::internal_with_source("audio: real FFT failed", e))?;
                for (dst, value) in power.iter_mut().zip(&scratch.spectrum) {
                    dst[lane] = bin(value.re, value.im);
                }
                return Ok(());
            }
            Self::Even { fft, twiddles } => (fft, twiddles),
        };
        for (dst, pair) in scratch.packed.iter_mut().zip(signal.chunks_exact(2)) {
            *dst = Complex::new(pair[0], pair[1]);
        }
        fft.process_outofplace_with_scratch(
            &mut scratch.packed,
            &mut scratch.spectrum,
            &mut scratch.fft,
        );
        let x = &scratch.spectrum;
        let m = x.len();
        power[0][lane] = bin(x[0].re + x[0].im, 0.0);
        power[m][lane] = bin(x[0].re - x[0].im, 0.0);
        #[cfg(target_arch = "x86_64")]
        let done = if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: this CPU has AVX2.
            unsafe { avx2::post_power(x, twiddles, round, power, lane) }
        } else {
            0
        };
        #[cfg(not(target_arch = "x86_64"))]
        let done = 0;
        for (k, twiddle) in twiddles.iter().enumerate().skip(done) {
            let (i, j) = (k + 1, m - k - 1);
            let (sum, diff) = (x[i] + x[j], x[i] - x[j]);
            let twiddled_re = sum.im * twiddle.re + diff.re * twiddle.im;
            let twiddled_im = sum.im * twiddle.im - diff.re * twiddle.re;
            let (half_sum_re, half_diff_im) = (0.5 * sum.re, 0.5 * diff.im);
            power[i][lane] = bin(half_sum_re + twiddled_re, half_diff_im + twiddled_im);
            power[j][lane] = bin(half_sum_re - twiddled_re, twiddled_im - half_diff_im);
        }
        if m.is_multiple_of(2) {
            power[m / 2][lane] = bin(x[m / 2].re, -x[m / 2].im);
        }
        Ok(())
    }
}

impl LogMelConfig {
    /// Validate settings and construct the mel filterbank without planning an
    /// FFT. A router and engine can both validate when resolving their policy.
    pub fn validate(self) -> Result<ValidatedLogMelConfig> {
        self.validate_parameters()?;
        let filters = build_mel_filters(&self)?;
        Ok(ValidatedLogMelConfig {
            config: self,
            filters,
        })
    }

    fn validate_parameters(&self) -> Result<()> {
        if self.sample_rate == 0
            || self.n_fft < 2
            || self.n_fft > 8192
            || self.hop_length == 0
            || self.n_mels == 0
            || self.n_mels > 512
        {
            return Err(MmError::invalid_input(
                "audio: invalid rate, FFT size (2..8192), hop or mel count (1..512)",
            ));
        }
        if !self.min_frequency.is_finite()
            || !self.max_frequency.is_finite()
            || self.min_frequency < 0.0
            || self.min_frequency >= self.max_frequency
            || self.max_frequency > f64::from(self.sample_rate) / 2.0
            || !self.log_floor.is_finite()
            || self.log_floor <= 0.0
            || !self.output_offset.is_finite()
            || !self.output_scale.is_finite()
            || self
                .dynamic_range
                .is_some_and(|r| !r.is_finite() || r <= 0.0)
        {
            return Err(MmError::invalid_input(
                "audio: invalid mel frequency, logarithm or output transform settings",
            ));
        }
        Ok(())
    }

    /// The same frame geometry used by extraction, available without samples.
    /// `valid_samples` excludes right-padding and must not exceed `samples`.
    /// For repeated planning, validate once and reuse [`ValidatedLogMelConfig`].
    pub fn plan(
        &self,
        samples: usize,
        valid_samples: usize,
        limits: &FeatureLimits,
    ) -> Result<FeaturePlan> {
        self.clone()
            .validate()?
            .plan(samples, valid_samples, limits)
    }

    fn plan_validated(
        &self,
        samples: usize,
        valid_samples: usize,
        limits: &FeatureLimits,
    ) -> Result<FeaturePlan> {
        if samples == 0 || valid_samples == 0 || valid_samples > samples {
            return Err(MmError::invalid_input(
                "audio: invalid waveform/valid sample counts",
            ));
        }
        if samples > limits.max_samples {
            return Err(MmError::limit_exceeded(
                "audio: feature sample limit exceeded",
            ));
        }
        let padding = match self.center {
            CenterPadding::None => 0,
            _ => 2 * (self.n_fft / 2),
        };
        let padded = samples
            .checked_add(padding)
            .ok_or_else(|| MmError::limit_exceeded("audio: centered sample count overflow"))?;
        let mut frames = padded
            .checked_sub(self.n_fft)
            .map(|n| n / self.hop_length + 1)
            .ok_or_else(|| {
                MmError::invalid_input("audio: waveform shorter than uncentered FFT window")
            })?;
        if self.drop_last_frame {
            frames -= 1;
        }
        if frames == 0 {
            return Err(MmError::invalid_input(
                "audio: feature policy produces no frames",
            ));
        }
        if frames > limits.max_frames
            || frames
                .checked_mul(self.n_mels)
                .is_none_or(|n| n > limits.max_values)
        {
            return Err(MmError::limit_exceeded(
                "audio: feature frame/value limit exceeded",
            ));
        }
        Ok(FeaturePlan {
            num_frames: frames,
            valid_frames: frames.min(valid_samples.div_ceil(self.hop_length)),
            num_mels: self.n_mels,
        })
    }
}

/// `len` copies of `value` for the extractor's scratch; `LimitExceeded` when the allocation fails.
fn filled<T: Clone>(len: usize, value: T) -> Result<Vec<T>> {
    let mut out = Vec::new();
    if out.try_reserve_exact(len).is_err() {
        crate::buffers::release();
        out.try_reserve_exact(len)
            .map_err(|_| MmError::allocation_failed("audio: cannot allocate log-mel scratch"))?;
    }
    out.resize(len, value);
    Ok(out)
}

fn hz_to_mel(hz: f64, scale: MelScale) -> f64 {
    match scale {
        MelScale::Htk => 2595.0 * (1.0 + hz / 700.0).log10(),
        MelScale::Slaney if hz < 1000.0 => hz / (200.0 / 3.0),
        MelScale::Slaney => 15.0 + (hz / 1000.0).ln() / (6.4f64.ln() / 27.0),
    }
}

fn mel_to_hz(mel: f64, scale: MelScale) -> f64 {
    match scale {
        MelScale::Htk => 700.0 * (10.0f64.powf(mel / 2595.0) - 1.0),
        MelScale::Slaney if mel < 15.0 => mel * (200.0 / 3.0),
        MelScale::Slaney => 1000.0 * ((6.4f64.ln() / 27.0) * (mel - 15.0)).exp(),
    }
}

/// `x.log10() as f32` through the faster `ln`, bit for bit while libm `ln` and `log10` stay
/// within 2^-48 relative error: near an f32 rounding edge (a 2^-46 band) it calls `log10`.
fn log10_f32(x: f64) -> f32 {
    let y = x.ln() * std::f64::consts::LOG10_E;
    let tolerance = y.abs() * f64::powi(2.0, -46);
    let (low, high) = ((y - tolerance) as f32, (y + tolerance) as f32);
    if low == high { low } else { x.log10() as f32 }
}

fn log10_f32_all(xs: &[f64], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    let done = if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        // SAFETY: this CPU has AVX2 and FMA.
        unsafe { avx2::log10_f32_all(xs, out) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    for (out, &x) in out[done..].iter_mut().zip(&xs[done..]) {
        *out = log10_f32(x);
    }
}

/// [`log10_f32`] four values at a time through a vector `ln` within 2^-50
/// relative error (`vector_log10_matches_log10_f32` sweeps it). As in
/// [`log10_f32`], a value whose band of 2^-44 relative error crosses an f32
/// rounding edge, or a value outside the normal range, goes through [`log10_f32`].
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use rustfft::num_complex::Complex;
    use std::arch::x86_64::*;

    /// `ln(2)` split so that `e * LN2_HI` is exact for any f64 exponent.
    const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
    const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);

    /// `ln(x)` of four positive normal finite lanes: `x = 2^e * m` with `m` in
    /// `[sqrt(1/2), sqrt(2))`, `ln(m) = 2s(1 + s^2/3 + ... + s^18/19)` with
    /// `s = (m - 1) / (m + 1)`; the truncated terms stay under 2^-55 of `ln(m)`.
    #[target_feature(enable = "avx2,fma")]
    pub(super) fn ln4(x: __m256d) -> __m256d {
        let bits = _mm256_castpd_si256(x);
        let mantissa = _mm256_or_si256(
            _mm256_and_si256(bits, _mm256_set1_epi64x(0x000f_ffff_ffff_ffff)),
            _mm256_set1_epi64x(0x3ff0_0000_0000_0000),
        );
        let m = _mm256_castsi256_pd(mantissa);
        let big = _mm256_cmp_pd::<_CMP_GT_OQ>(m, _mm256_set1_pd(std::f64::consts::SQRT_2));
        let m = _mm256_blendv_pd(m, _mm256_mul_pd(m, _mm256_set1_pd(0.5)), big);
        // The biased exponent as an f64: its 11 bits under 2^52, then minus 2^52 + 1023.
        let biased = _mm256_or_si256(
            _mm256_srli_epi64::<52>(bits),
            _mm256_set1_epi64x(0x4330_0000_0000_0000),
        );
        let e = _mm256_sub_pd(
            _mm256_castsi256_pd(biased),
            _mm256_set1_pd(4503599627370496.0 + 1023.0),
        );
        let e = _mm256_add_pd(e, _mm256_and_pd(big, _mm256_set1_pd(1.0)));
        let one = _mm256_set1_pd(1.0);
        let s = _mm256_div_pd(_mm256_sub_pd(m, one), _mm256_add_pd(m, one));
        let z = _mm256_mul_pd(s, s);
        let mut p = _mm256_set1_pd(1.0 / 19.0);
        for k in (0..9).rev() {
            p = _mm256_fmadd_pd(p, z, _mm256_set1_pd(1.0 / (2 * k + 1) as f64));
        }
        let ln_m = _mm256_mul_pd(_mm256_add_pd(s, s), p);
        _mm256_fmadd_pd(
            e,
            _mm256_set1_pd(LN2_HI),
            _mm256_fmadd_pd(e, _mm256_set1_pd(LN2_LO), ln_m),
        )
    }

    #[target_feature(enable = "avx2")]
    fn pair(values: &[Complex<f64>], index: usize) -> __m256d {
        let pair = &values[index..index + 2];
        // SAFETY: `pair` holds four f64 values.
        unsafe { _mm256_loadu_pd(pair.as_ptr().cast()) }
    }

    /// [`super::PowerSpectrum::power`]'s post-processing and power for the
    /// twiddles in whole blocks of four, the same operations on each value in
    /// vector lanes; returns how many twiddles it took.
    #[target_feature(enable = "avx2")]
    pub(super) fn post_power(
        x: &[Complex<f64>],
        twiddles: &[Complex<f64>],
        round: bool,
        power: &mut [[f64; super::LANES]],
        lane: usize,
    ) -> usize {
        let m = x.len();
        let half = _mm256_set1_pd(0.5);
        let blocks = twiddles.len() / 4;
        for block in 0..blocks {
            let i = 1 + 4 * block;
            // Lanes hold bins i, i + 2, i + 1, i + 3 and their mirrors m - i, m - i - 2, ...
            let (a0, a1) = (pair(x, i), pair(x, i + 2));
            let (b0, b1) = (pair(x, m - i - 1), pair(x, m - i - 3));
            let (b0, b1) = (
                _mm256_permute2f128_pd::<1>(b0, b0),
                _mm256_permute2f128_pd::<1>(b1, b1),
            );
            let (t0, t1) = (pair(twiddles, i - 1), pair(twiddles, i + 1));
            let (a_re, a_im) = (_mm256_unpacklo_pd(a0, a1), _mm256_unpackhi_pd(a0, a1));
            let (b_re, b_im) = (_mm256_unpacklo_pd(b0, b1), _mm256_unpackhi_pd(b0, b1));
            let (t_re, t_im) = (_mm256_unpacklo_pd(t0, t1), _mm256_unpackhi_pd(t0, t1));
            let (sum_re, sum_im) = (_mm256_add_pd(a_re, b_re), _mm256_add_pd(a_im, b_im));
            let (diff_re, diff_im) = (_mm256_sub_pd(a_re, b_re), _mm256_sub_pd(a_im, b_im));
            let twiddled_re =
                _mm256_add_pd(_mm256_mul_pd(sum_im, t_re), _mm256_mul_pd(diff_re, t_im));
            let twiddled_im =
                _mm256_sub_pd(_mm256_mul_pd(sum_im, t_im), _mm256_mul_pd(diff_re, t_re));
            let half_sum_re = _mm256_mul_pd(half, sum_re);
            let half_diff_im = _mm256_mul_pd(half, diff_im);
            let parts = [
                _mm256_add_pd(half_sum_re, twiddled_re),
                _mm256_add_pd(half_diff_im, twiddled_im),
                _mm256_sub_pd(half_sum_re, twiddled_re),
                _mm256_sub_pd(twiddled_im, half_diff_im),
            ]
            .map(|part| {
                if round {
                    _mm256_cvtps_pd(_mm256_cvtpd_ps(part))
                } else {
                    part
                }
            });
            let squares = |re: __m256d, im: __m256d| {
                _mm256_add_pd(_mm256_mul_pd(re, re), _mm256_mul_pd(im, im))
            };
            let mut values = [[0.0; 4]; 2];
            // SAFETY: each row of `values` holds four values.
            unsafe {
                _mm256_storeu_pd(values[0].as_mut_ptr(), squares(parts[0], parts[1]));
                _mm256_storeu_pd(values[1].as_mut_ptr(), squares(parts[2], parts[3]));
            }
            for (offset, (left, right)) in [0, 2, 1, 3]
                .into_iter()
                .zip(values[0].into_iter().zip(values[1]))
            {
                power[i + offset][lane] = left;
                power[m - i - offset][lane] = right;
            }
        }
        blocks * 4
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) fn log10_f32_all(xs: &[f64], out: &mut [f32]) -> usize {
        let blocks = xs.len().min(out.len()) / 4;
        for i in 0..blocks {
            let at = &xs[i * 4..][..4];
            // SAFETY: `at` holds four values.
            let x = unsafe { _mm256_loadu_pd(at.as_ptr()) };
            let normal = _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_GE_OQ>(x, _mm256_set1_pd(f64::MIN_POSITIVE)),
                _mm256_cmp_pd::<_CMP_LE_OQ>(x, _mm256_set1_pd(f64::MAX)),
            );
            let y = _mm256_mul_pd(ln4(x), _mm256_set1_pd(std::f64::consts::LOG10_E));
            let abs = _mm256_andnot_pd(_mm256_set1_pd(-0.0), y);
            let tolerance = _mm256_mul_pd(abs, _mm256_set1_pd(f64::powi(2.0, -44)));
            let low = _mm256_cvtpd_ps(_mm256_sub_pd(y, tolerance));
            let high = _mm256_cvtpd_ps(_mm256_add_pd(y, tolerance));
            let same = _mm_movemask_ps(_mm_cmpeq_ps(low, high)) & _mm256_movemask_pd(normal);
            let mut values = [0.0f32; 4];
            // SAFETY: `values` holds four values.
            unsafe { _mm_storeu_ps(values.as_mut_ptr(), low) };
            for (j, (out, value)) in out[i * 4..][..4].iter_mut().zip(values).enumerate() {
                *out = if same >> j & 1 == 1 {
                    value
                } else {
                    super::log10_f32(at[j])
                };
            }
        }
        blocks * 4
    }
}

/// Frames whose mel sums run together. Sixteen f32 values fill one cache
/// line of a mel row, so each line of the features is written once.
const LANES: usize = 16;

fn build_mel_filters(config: &LogMelConfig) -> Result<Vec<(usize, Vec<f64>)>> {
    let mel_min = hz_to_mel(config.min_frequency, config.mel_scale);
    let mel_max = hz_to_mel(config.max_frequency, config.mel_scale);
    let edges = (0..config.n_mels + 2)
        .map(|i| {
            mel_to_hz(
                mel_min + i as f64 * ((mel_max - mel_min) / (config.n_mels + 1) as f64),
                config.mel_scale,
            )
        })
        .collect::<Vec<_>>();
    let filters = (0..config.n_mels)
        .map(|m| {
            let (left, center, right) = (edges[m], edges[m + 1], edges[m + 2]);
            (0..config.n_fft / 2 + 1)
                .filter_map(|bin| {
                    let hz = bin as f64 * f64::from(config.sample_rate) / config.n_fft as f64;
                    let mut weight = ((hz - left) / (center - left))
                        .min((right - hz) / (right - center))
                        .max(0.0);
                    if config.slaney_normalize {
                        weight *= 2.0 / (right - left);
                    }
                    (weight > 0.0).then_some((bin, weight))
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    if filters.iter().any(Vec::is_empty) {
        return Err(MmError::invalid_input(
            "audio: mel filter has no FFT bins; reduce mel count or increase FFT size",
        ));
    }
    // A triangle is positive on one run of consecutive bins.
    debug_assert!(
        filters
            .iter()
            .all(|f| f.windows(2).all(|w| w[1].0 == w[0].0 + 1))
    );
    Ok(filters
        .into_iter()
        .map(|f| (f[0].0, f.into_iter().map(|(_, weight)| weight).collect()))
        .collect())
}

impl LogMelExtractor {
    pub fn new(config: LogMelConfig) -> Result<Self> {
        Ok(Self::from_validated(config.validate()?))
    }

    /// Build the FFT and window once from a previously validated policy.
    pub fn from_validated(validated: ValidatedLogMelConfig) -> Self {
        crate::buffers::limit();
        let config = &validated.config;
        let fft = PowerSpectrum::new(config.n_fft);
        let denominator = match config.window {
            WindowFunction::HannSymmetric => config.n_fft - 1,
            _ => config.n_fft,
        };
        let window = (0..config.n_fft)
            .map(|n| match config.window {
                WindowFunction::Rectangular => 1.0,
                _ => 0.5 - 0.5 * (std::f64::consts::TAU * n as f64 / denominator as f64).cos(),
            })
            .collect();
        Self {
            validated,
            fft,
            window,
        }
    }

    pub fn config(&self) -> &LogMelConfig {
        &self.validated.config
    }

    pub fn extract(
        &self,
        mono: &[f32],
        sample_rate: u32,
        valid_samples: usize,
        limits: &FeatureLimits,
    ) -> Result<LogMelFeatures> {
        self.extract_with_right_padding(mono, sample_rate, valid_samples, mono.len(), limits)
    }

    /// Treat samples between the PCM slice and `padded_samples` as zeros. STFT
    /// centering still reflects at the boundary of the padded waveform.
    pub(crate) fn extract_with_right_padding(
        &self,
        mono: &[f32],
        sample_rate: u32,
        valid_samples: usize,
        padded_samples: usize,
        limits: &FeatureLimits,
    ) -> Result<LogMelFeatures> {
        if padded_samples < mono.len() {
            return Err(MmError::invalid_input(
                "audio: padded length is shorter than the PCM",
            ));
        }
        let plan = self.validated.plan(padded_samples, valid_samples, limits)?;
        let cfg = self.config();
        if sample_rate != cfg.sample_rate {
            return Err(MmError::invalid_input(
                "audio: feature input sample rate does not match config",
            ));
        }
        super::validate_pcm(mono, sample_rate, 1)?;
        let mut buffer = filled(cfg.n_fft, 0.0)?;
        let mut scratch = self.fft.scratch()?;
        let mut power = filled(cfg.n_fft / 2 + 1, [0.0; LANES])?;
        let floor = cfg.log_floor.log10() as f32;
        // Every value is written below: computed frames here, skipped ones in the padding fill.
        let mut features = crate::buffers::try_dirty(cfg.n_mels * plan.num_frames)
            .map_err(|_| MmError::allocation_failed("audio: cannot allocate features"))?;
        let mut energies = filled(self.validated.filters.len(), [0.0f64; LANES])?;
        let mut logs = filled(energies.len() * LANES, 0.0f32)?;
        let mut lanes = [0; LANES];
        let mut filled = 0;
        let mut max = f32::NEG_INFINITY;
        // One running max per lane keeps the max chains independent.
        let mut lane_max = [f32::NEG_INFINITY; LANES];
        let mut skipped = 0..0;
        let left = match cfg.center {
            CenterPadding::None => 0,
            _ => cfg.n_fft / 2,
        };
        for frame in 0..plan.num_frames {
            let start = (frame * cfg.hop_length) as i128 - left as i128;
            let end = start + cfg.n_fft as i128;
            if start >= mono.len() as i128 && end <= padded_samples as i128 {
                // Every bin of a window wholly inside right padding is at the log floor.
                max = max.max(floor);
                if skipped.is_empty() {
                    skipped = frame..frame;
                }
                skipped.end = frame + 1;
                continue;
            }
            if start >= 0 && end <= mono.len() as i128 {
                for ((dst, &value), &window) in buffer
                    .iter_mut()
                    .zip(&mono[start as usize..end as usize])
                    .zip(&self.window)
                {
                    *dst = f64::from(value) * window;
                }
            } else {
                for (i, (dst, &window)) in buffer.iter_mut().zip(&self.window).enumerate() {
                    let index = start + i as i128;
                    let index = if index >= 0 && index < padded_samples as i128 {
                        Some(index as usize)
                    } else {
                        match cfg.center {
                            CenterPadding::Reflect if padded_samples > 1 => {
                                let period = 2 * (padded_samples as i128 - 1);
                                let folded = index.rem_euclid(period);
                                Some(folded.min(period - folded) as usize)
                            }
                            CenterPadding::Reflect => Some(0),
                            _ => None,
                        }
                    };
                    let value = index.and_then(|i| mono.get(i)).copied().unwrap_or(0.0);
                    *dst = f64::from(value) * window;
                }
            }
            let round = matches!(cfg.fft_output, FftOutputPrecision::F32);
            self.fft
                .power(&mut buffer, &mut scratch, round, &mut power, filled)?;
            lanes[filled] = frame;
            filled += 1;
            if filled == LANES {
                self.log_mel_lanes(
                    &power,
                    &mut energies,
                    &mut logs,
                    &lanes,
                    &mut features,
                    &mut lane_max,
                );
                filled = 0;
            }
        }
        if filled > 0 {
            self.log_mel_lanes(
                &power,
                &mut energies,
                &mut logs,
                &lanes[..filled],
                &mut features,
                &mut lane_max,
            );
        }
        let max = lane_max.into_iter().fold(max, f32::max);
        let lower = cfg
            .dynamic_range
            .map_or(f32::NEG_INFINITY, |range| max - range);
        let transform = |value: f32| (value.max(lower) + cfg.output_offset) * cfg.output_scale;
        let padding = transform(floor);
        let mut finite = skipped.is_empty() || padding.is_finite();
        // Skipped frames form one contiguous run; each mel row holds it at one constant.
        for row in features.chunks_exact_mut(plan.num_frames) {
            let (head, rest) = row.split_at_mut(skipped.start);
            let (run, tail) = rest.split_at_mut(skipped.len());
            run.fill(padding);
            for part in [head, tail] {
                for feature in part {
                    *feature = transform(*feature);
                    finite &= feature.is_finite();
                }
            }
        }
        if !finite {
            // The error message needs heap; `power` holds at least 128 bytes.
            drop(power);
            return Err(MmError::invalid_input("audio: non-finite log-mel output"));
        }
        Ok(LogMelFeatures {
            data: features,
            plan,
        })
    }

    /// The log-mel values of the frames `frames` (lane `i` of `power` holds the
    /// power spectrum of `frames[i]`) into their feature columns. Each lane sums
    /// its filter products in bin order from zero, as a scalar sum would.
    fn log_mel_lanes(
        &self,
        power: &[[f64; LANES]],
        energies: &mut [[f64; LANES]],
        logs: &mut [f32],
        frames: &[usize],
        features: &mut [f32],
        max: &mut [f32; LANES],
    ) {
        let floor = self.validated.config.log_floor;
        for (energy, (first, weights)) in energies.iter_mut().zip(&self.validated.filters) {
            let mut sum = [0.0f64; LANES];
            for (&weight, power) in weights.iter().zip(&power[*first..]) {
                for (sum, &power) in sum.iter_mut().zip(power) {
                    *sum += power * weight;
                }
            }
            for (energy, sum) in energy.iter_mut().zip(sum) {
                *energy = sum.max(floor);
            }
        }
        log10_f32_all(energies.as_flattened(), logs);
        let num_frames = features.len() / energies.len();
        let (first, count) = (frames[0], frames.len());
        let consecutive = frames[count - 1] - first == count - 1;
        for (row, values) in features
            .chunks_exact_mut(num_frames)
            .zip(logs.chunks_exact(LANES))
        {
            let values = &values[..count];
            for (max, &value) in max.iter_mut().zip(values) {
                *max = max.max(value);
            }
            if consecutive {
                row[first..first + count].copy_from_slice(values);
            } else {
                for (&frame, &value) in frames.iter().zip(values) {
                    row[frame] = value;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    pub fn config() -> LogMelConfig {
        LogMelConfig {
            sample_rate: 16000,
            n_fft: 400,
            hop_length: 160,
            n_mels: 80,
            min_frequency: 0.,
            max_frequency: 8000.,
            mel_scale: MelScale::Slaney,
            slaney_normalize: true,
            window: WindowFunction::HannPeriodic,
            center: CenterPadding::Reflect,
            fft_output: FftOutputPrecision::F32,
            drop_last_frame: true,
            log_floor: 1e-10,
            dynamic_range: Some(8.),
            output_offset: 4.,
            output_scale: 0.25,
        }
    }

    #[test]
    fn silence_floor_and_frame_anchor_mask() {
        let extractor = LogMelExtractor::new(config()).unwrap();
        let output = extractor
            .extract(&[0.; 1600], 16000, 321, &FeatureLimits::default())
            .unwrap();
        assert_eq!(
            output.plan,
            FeaturePlan {
                num_frames: 10,
                valid_frames: 3,
                num_mels: 80
            }
        );
        assert_eq!(
            output.plan.frame_anchor_mask(),
            [1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
        );
        assert!(output.data.iter().all(|&v| v == -1.5));
    }

    #[test]
    fn virtual_right_padding_matches_explicit_pcm_at_centering_boundaries() {
        for center in [
            CenterPadding::None,
            CenterPadding::Zero,
            CenterPadding::Reflect,
        ] {
            for n_fft in [63, 64] {
                let extractor = LogMelExtractor::new(LogMelConfig {
                    n_fft,
                    n_mels: 5,
                    hop_length: 16,
                    center,
                    drop_last_frame: false,
                    ..config()
                })
                .unwrap();
                for valid in [1, 31, 32, 33, 127, 128, 129, 222, 223, 224, 225, 255] {
                    let pcm: Vec<_> = (0..valid)
                        .map(|i| ((i as f32 + 1.0) * 0.15).cos())
                        .collect();
                    let mut padded = pcm.clone();
                    padded.resize(256, 0.0);
                    let limits = FeatureLimits::default();
                    let explicit = extractor.extract(&padded, 16000, valid, &limits).unwrap();
                    let virtual_pad = extractor
                        .extract_with_right_padding(&pcm, 16000, valid, padded.len(), &limits)
                        .unwrap();
                    assert_eq!(explicit.plan, virtual_pad.plan);
                    assert_eq!(explicit.data, virtual_pad.data);
                }
            }
        }
    }

    #[test]
    fn policies_change_geometry_without_model_assumptions() {
        let mut cfg = config();
        cfg.n_mels = 32;
        cfg.n_fft = 256;
        cfg.hop_length = 64;
        cfg.drop_last_frame = false;
        cfg.center = CenterPadding::None;
        let output = LogMelExtractor::new(cfg.clone())
            .unwrap()
            .extract(&[0.; 1024], 16000, 1024, &FeatureLimits::default())
            .unwrap();
        assert_eq!(output.plan.num_frames, 13);
        cfg.center = CenterPadding::Zero;
        assert_eq!(
            cfg.plan(1024, 1024, &FeatureLimits::default())
                .unwrap()
                .num_frames,
            17
        );
        assert!(cfg.plan(1024, 1025, &FeatureLimits::default()).is_err());
    }

    #[test]
    fn virtual_right_padding_rejects_pcm_longer_than_padded_length() {
        let extractor = LogMelExtractor::new(config()).unwrap();
        let limits = FeatureLimits::default();
        assert!(matches!(
            extractor.extract_with_right_padding(&[0.; 400], 16000, 320, 320, &limits),
            Err(MmError::InvalidInput { .. })
        ));
    }

    #[test]
    fn rejects_config_rate_and_allocation_limits() {
        let extractor = LogMelExtractor::new(config()).unwrap();
        assert!(
            extractor
                .extract(&[0.; 1600], 8000, 1600, &FeatureLimits::default())
                .is_err()
        );
        let limits = FeatureLimits {
            max_values: 1,
            ..FeatureLimits::default()
        };
        assert!(matches!(
            extractor.extract(&[0.; 1600], 16000, 1600, &limits),
            Err(MmError::LimitExceeded { .. })
        ));
        for value in [0., -1., f64::NAN, f64::INFINITY] {
            let mut cfg = config();
            cfg.log_floor = value;
            assert!(LogMelExtractor::new(cfg).is_err());
        }
    }

    #[test]
    fn planning_and_extraction_reject_empty_mel_filters() {
        let config = LogMelConfig {
            n_fft: 32,
            hop_length: 16,
            ..config()
        };
        assert!(matches!(
            config.plan(16000, 16000, &FeatureLimits::default()),
            Err(MmError::InvalidInput { .. })
        ));
        assert!(matches!(
            LogMelExtractor::new(config),
            Err(MmError::InvalidInput { .. })
        ));
    }

    #[test]
    fn odd_fft_single_sample_reflection_and_f64_are_well_defined() {
        let mut cfg = config();
        cfg.n_fft = 255;
        cfg.n_mels = 16;
        cfg.hop_length = 1;
        cfg.drop_last_frame = false;
        cfg.fft_output = FftOutputPrecision::F64;
        let output = LogMelExtractor::new(cfg)
            .unwrap()
            .extract(&[0.5], 16000, 1, &FeatureLimits::default())
            .unwrap();
        assert_eq!(output.plan.num_frames, 1);
        assert!(output.data.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn power_spectrum_matches_realfft_bit_for_bit() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for n_fft in [2, 4, 6, 14, 16, 30, 400, 402, 512] {
            let realfft = RealFftPlanner::<f64>::new().plan_fft_forward(n_fft);
            let spectrum = PowerSpectrum::new(n_fft);
            let mut scratch = spectrum.scratch().unwrap();
            for round in [false, true] {
                let signal: Vec<f64> = (0..n_fft)
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        (state >> 11) as f64 / (1u64 << 52) as f64 - 1.0
                    })
                    .collect();
                let mut expected = realfft.make_output_vec();
                realfft.process(&mut signal.clone(), &mut expected).unwrap();
                let mut power = vec![[f64::NAN; LANES]; n_fft / 2 + 1];
                spectrum
                    .power(&mut signal.clone(), &mut scratch, round, &mut power, 2)
                    .unwrap();
                for (value, power) in expected.iter().zip(&power) {
                    let (re, im) = if round {
                        (f64::from(value.re as f32), f64::from(value.im as f32))
                    } else {
                        (value.re, value.im)
                    };
                    assert_eq!(
                        power[2].to_bits(),
                        (re * re + im * im).to_bits(),
                        "n_fft {n_fft}"
                    );
                }
            }
        }
    }

    #[test]
    fn log10_f32_matches_log10_at_f32_rounding_edges() {
        let mut shortcut_misses = 0;
        for i in 0..1400 {
            let below = -10.0 + i as f32 / 100.0;
            let x = 10f64.powf((f64::from(below) + f64::from(below.next_up())) / 2.0);
            let expected = x.log10() as f32;
            assert_eq!(log10_f32(x).to_bits(), expected.to_bits(), "x = {x:e}");
            shortcut_misses += usize::from((x.ln() * std::f64::consts::LOG10_E) as f32 != expected);
        }
        assert!(shortcut_misses > 0);
    }

    /// The vector path equals [`log10_f32`] bit for bit on 10^7 random energies
    /// (log-uniform over 1e-10..1e10, and around 1), the f32 rounding edges and the
    /// values it must route to the scalar path; its `ln` stays within 2^-50.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn vector_log10_matches_log10_f32() {
        if !(std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma"))
        {
            return;
        }
        let mut state = 0x853c_49e6_748f_ea9bu64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut xs: Vec<f64> = (0..10_000_000)
            .map(|i| match i % 4 {
                0 => 0.5 + 1.5 * next(),
                _ => 10f64.powf(-10.0 + 20.0 * next()),
            })
            .collect();
        xs.extend((0..1400).map(|i| {
            let below = -10.0 + i as f32 / 100.0;
            10f64.powf((f64::from(below) + f64::from(below.next_up())) / 2.0)
        }));
        xs.extend([
            1.0,
            2.0,
            1e-10,
            f64::MIN_POSITIVE,
            1e-310,
            f64::MAX,
            f64::INFINITY,
            0.0,
        ]);
        assert_eq!(xs.len() % 4, 0);
        let mut out = vec![0.0f32; xs.len()];
        log10_f32_all(&xs, &mut out);
        let mut worst = 0.0f64;
        for (chunk, out) in xs.chunks_exact(4).zip(out.chunks_exact(4)) {
            // SAFETY: this CPU has AVX2 and FMA, and `chunk` holds four values.
            let ln = unsafe {
                use std::arch::x86_64::*;
                let mut ln = [0.0f64; 4];
                _mm256_storeu_pd(ln.as_mut_ptr(), avx2::ln4(_mm256_loadu_pd(chunk.as_ptr())));
                ln
            };
            for ((&x, &value), ln) in chunk.iter().zip(out).zip(ln) {
                assert_eq!(value.to_bits(), log10_f32(x).to_bits(), "x = {x:e}");
                if (f64::MIN_POSITIVE..=f64::MAX).contains(&x) && x != 1.0 {
                    worst = worst.max(((ln - x.ln()) / x.ln()).abs());
                }
            }
        }
        assert!(worst < f64::powi(2.0, -50), "ln relative error {worst:e}");
    }
}
