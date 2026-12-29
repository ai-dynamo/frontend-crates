// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Explicit channel/rate/length policy, independent of any model or transport.

use crate::{MmError, Result};
use rubato::{FftFixedInOut, Resampler};

/// CPU work and allocation bounds, also applied to already-decoded PCM.
#[derive(Clone, Copy, Debug)]
pub struct WaveformLimits {
    pub max_source_frames: usize,
    pub max_output_samples: usize,
}

impl Default for WaveformLimits {
    fn default() -> Self {
        Self {
            max_source_frames: 192_000 * 60,
            max_output_samples: 192_000 * 60,
        }
    }
}

/// Resampling is never implicit. Rubato's FFT backend has its own numerical
/// contract; it is not a bit-exact replacement for librosa/soxr or torchaudio.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResamplePolicy {
    Reject,
    RubatoFft,
}

/// Equal-weight mono/stereo conversion, followed by optional resampling,
/// truncation, then zero padding. Lengths count mono samples at the target
/// rate. `None` leaves that stage inactive; no model window is assumed.
#[derive(Clone, Copy, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WaveformConfig {
    pub sample_rate: u32,
    pub resample: ResamplePolicy,
    pub max_samples: Option<usize>,
    pub pad_to_samples: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioPlan {
    pub source_frames: usize,
    pub resampled_samples: usize,
    /// Samples retained after truncation, excluding right padding.
    pub valid_samples: usize,
    pub output_samples: usize,
    pub truncated: bool,
}

pub struct PreparedAudio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub plan: AudioPlan,
}

/// Length that TorchCodec gives a clip longer than FFmpeg's filter: at the end,
/// `resample_flush` mirrors half of the samples it still holds, at most half a filter.
fn resampled_len(frames: usize, from: u32, to: u32) -> u128 {
    let (frames, from, to) = (frames as u128, u128::from(from), u128::from(to));
    // Half of a 32-tap filter with cutoff 0.97, which a lower target rate widens.
    let half = (1600 * from).div_ceil(97 * to).max(16);
    let ready = frames.saturating_sub(half);
    let next = (ready * to).div_ceil(from) * from / to;
    let missing = (next - ready).div_ceil(2);
    ((frames - missing) * to).div_ceil(from)
}

/// Metadata-only planning. The same integer length rules drive processing.
/// A clip longer than FFmpeg's filter resamples to TorchCodec's length; filter
/// latency is removed, and flushing never adds model-visible samples.
pub fn plan(
    source_frames: usize,
    source_rate: u32,
    config: &WaveformConfig,
    limits: &WaveformLimits,
) -> Result<AudioPlan> {
    if source_frames == 0 || source_rate == 0 || config.sample_rate == 0 {
        return Err(MmError::invalid_input(
            "audio: frame count and rates must be positive",
        ));
    }
    // Keep fixed-size FFT resampler scratch bounded even for coprime rates.
    if source_rate > 384_000 || config.sample_rate > 384_000 {
        return Err(MmError::unsupported(
            "audio: sample rates above 384 kHz are unsupported",
        ));
    }
    if source_frames > limits.max_source_frames {
        return Err(MmError::limit_exceeded(
            "audio: source frame limit exceeded",
        ));
    }
    if source_rate != config.sample_rate && config.resample == ResamplePolicy::Reject {
        return Err(MmError::unsupported(
            "audio: sample rate mismatch; select a resampling backend explicitly",
        ));
    }
    if config.max_samples == Some(0)
        || config.pad_to_samples == Some(0)
        || matches!((config.max_samples, config.pad_to_samples), (Some(max), Some(pad)) if pad > max)
    {
        return Err(MmError::invalid_input(
            "audio: length bounds must be positive and padding must not exceed truncation limit",
        ));
    }
    let resampled_samples = usize::try_from(resampled_len(
        source_frames,
        source_rate,
        config.sample_rate,
    ))
    .map_err(|_| MmError::limit_exceeded("audio: resampled length overflow"))?;
    // Bound intermediates, not just the model-visible truncated prefix.
    if resampled_samples > limits.max_output_samples {
        return Err(MmError::limit_exceeded(
            "audio: resampled sample limit exceeded",
        ));
    }
    let valid_samples = resampled_samples.min(config.max_samples.unwrap_or(usize::MAX));
    let output_samples = valid_samples.max(config.pad_to_samples.unwrap_or(0));
    if output_samples > limits.max_output_samples {
        return Err(MmError::limit_exceeded(
            "audio: padded sample limit exceeded",
        ));
    }
    Ok(AudioPlan {
        source_frames,
        resampled_samples,
        valid_samples,
        output_samples,
        truncated: valid_samples < resampled_samples,
    })
}

pub fn prepare(
    samples: &[f32],
    source_rate: u32,
    channels: u16,
    config: &WaveformConfig,
    limits: &WaveformLimits,
) -> Result<PreparedAudio> {
    // Check bounds before a full PCM scan or copy.
    let frames = samples
        .len()
        .checked_div(usize::from(channels))
        .ok_or_else(|| MmError::invalid_input("audio: zero channels"))?;
    let plan = plan(frames, source_rate, config, limits)?;
    let mono = super::to_mono(samples, source_rate, channels)?;
    let mut output = if source_rate == config.sample_rate {
        mono
    } else {
        resample(
            &mono,
            source_rate,
            config.sample_rate,
            plan.resampled_samples,
            plan.output_samples,
        )?
    };
    output.truncate(plan.valid_samples);
    reserve(&mut output, plan.output_samples)?;
    output.resize(plan.output_samples, 0.0);
    Ok(PreparedAudio {
        samples: output,
        sample_rate: config.sample_rate,
        plan,
    })
}

/// Room in `buf` for `len` samples; idle pool buffers are freed before the allocation fails.
fn reserve(buf: &mut Vec<f32>, len: usize) -> Result<()> {
    let additional = len.saturating_sub(buf.len());
    if buf.try_reserve_exact(additional).is_err() {
        crate::buffers::release();
        buf.try_reserve_exact(additional)
            .map_err(|_| MmError::allocation_failed("audio: cannot allocate waveform"))?;
    }
    Ok(())
}

/// `expected` resampled samples, in a buffer with room for `padded` if the heap
/// allows, so that the padding needs no second allocation.
fn resample(
    mono: &[f32],
    source_rate: u32,
    target_rate: u32,
    expected: usize,
    padded: usize,
) -> Result<Vec<f32>> {
    // A fixed input block of 1024 at e.g. 1 Hz -> 384 kHz would allocate
    // hundreds of millions of output samples. Bound the requested output
    // block too; rubato rounds to a multiple of the reduced rate ratio.
    let chunk_size =
        (4096u64 * u64::from(source_rate) / u64::from(target_rate)).clamp(1, 1024) as usize;
    let mut resampler =
        FftFixedInOut::<f32>::new(source_rate as usize, target_rate as usize, chunk_size, 1)
            .map_err(|e| {
                MmError::invalid_input_with_source("audio: cannot construct FFT resampler", e)
            })?;
    let chunk = resampler.input_frames_next();
    let delay = resampler.output_delay();
    // The small blocks come first, so that the large reservation is the last allocation.
    let (mut input, mut output) = (Vec::new(), Vec::new());
    reserve(&mut input, chunk)?;
    reserve(&mut output, resampler.output_frames_max())?;
    input.resize(chunk, 0.0);
    output.resize(resampler.output_frames_max(), 0.0);
    let mut block = [output];
    let mut collected = Vec::new();
    // Without room for the padding here, `prepare` reserves it after the scratch is free.
    if reserve(&mut collected, expected.max(padded)).is_err() {
        reserve(&mut collected, expected)?;
    }
    let (mut consumed, mut skip) = (0, delay);
    while collected.len() < expected {
        input.fill(0.0);
        let count = chunk.min(mono.len() - consumed);
        input[..count].copy_from_slice(&mono[consumed..consumed + count]);
        consumed += count;
        let (_, written) = resampler
            .process_into_buffer(&[&input], &mut block, None)
            .map_err(|e| MmError::internal_with_source("audio: FFT resampling failed", e))?;
        let start = skip.min(written);
        skip -= start;
        let end = written.min(start + expected - collected.len());
        collected.extend_from_slice(&block[0][start..end]);
    }
    if collected.iter().any(|sample| !sample.is_finite()) {
        // The error message needs heap; `collected` alone can hold fewer bytes.
        drop((input, block, collected));
        return Err(MmError::invalid_input("audio: non-finite resampler output"));
    }
    Ok(collected)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn config(rate: u32) -> WaveformConfig {
        WaveformConfig {
            sample_rate: rate,
            resample: ResamplePolicy::RubatoFft,
            max_samples: None,
            pad_to_samples: None,
        }
    }

    #[test]
    fn rate_length_and_padding_match_metadata_plan() {
        let limits = WaveformLimits::default();
        for (src, dst) in [
            (48000, 16000),
            (44100, 16000),
            (8000, 24000),
            (16000, 16000),
        ] {
            for n in [1, 31, 1024, 10003] {
                let samples = vec![0.0; n * 2];
                let output = prepare(&samples, src, 2, &config(dst), &limits).unwrap();
                assert_eq!(output.plan, plan(n, src, &config(dst), &limits).unwrap());
                assert_eq!(output.samples.len(), output.plan.resampled_samples);
                assert!(output.samples.iter().all(|&x| x == 0.0));
                assert_eq!(output.samples.capacity(), output.samples.len());
            }
        }
        let cfg = WaveformConfig {
            max_samples: Some(8),
            pad_to_samples: Some(8),
            ..config(16000)
        };
        let padded = prepare(&[0.5; 3], 16000, 1, &cfg, &limits).unwrap();
        assert_eq!(padded.samples, [0.5, 0.5, 0.5, 0., 0., 0., 0., 0.]);
        assert_eq!(padded.plan.valid_samples, 3);
        let truncated = prepare(&[0.5; 10], 16000, 1, &cfg, &limits).unwrap();
        assert!(truncated.plan.truncated);
        assert_eq!(truncated.samples, [0.5; 8]);
    }

    #[test]
    fn resampled_length_is_that_of_torchcodec() {
        // `AudioDecoder(wav, sample_rate=16000, num_channels=1)` of TorchCodec 0.17.0, FFmpeg 6.1.1.
        for (rate, frames, expected) in [
            (8_000, 10_003, 20_006),
            (11_025, 10_003, 14_517),
            (22_050, 10_003, 7_259),
            (24_000, 48_238, 32_159),
            (24_000, 48_239, 32_160),
            (32_000, 32_319, 16_160),
            (44_100, 44_539, 16_159),
            (44_100, 44_540, 16_160),
            (48_000, 48_478, 16_159),
            (48_000, 48_479, 16_160),
            (48_000, 48_480, 16_160),
            (96_000, 96_955, 16_159),
            (96_000, 96_956, 16_160),
        ] {
            assert_eq!(
                resampled_len(frames, rate, 16_000),
                expected,
                "{frames} at {rate} Hz"
            );
        }
    }

    #[test]
    fn resampling_preserves_timing_and_rejects_aliasing() {
        let rate = 48000;
        let tone = |hz: f64| {
            (0..rate)
                .map(|i| (std::f64::consts::TAU * hz * f64::from(i) / f64::from(rate)).sin() as f32)
                .collect::<Vec<_>>()
        };
        let low = prepare(
            &tone(1000.),
            rate,
            1,
            &config(16000),
            &WaveformLimits::default(),
        )
        .unwrap();
        let high = prepare(
            &tone(12000.),
            rate,
            1,
            &config(16000),
            &WaveformLimits::default(),
        )
        .unwrap();
        let rms = |s: &[f32]| {
            (s[1000..15000]
                .iter()
                .map(|&x| f64::from(x).powi(2))
                .sum::<f64>()
                / 14000.)
                .sqrt()
        };
        assert!((rms(&low.samples) - 0.5f64.sqrt()).abs() < 0.002);
        assert!(rms(&high.samples) < 0.001);
        assert!(
            (low.samples[4004] - (std::f64::consts::TAU * 1000. * 4004. / 16000.).sin() as f32)
                .abs()
                < 0.005
        );
    }

    #[test]
    fn rejects_mismatch_and_budgets_before_work() {
        let limits = WaveformLimits {
            max_source_frames: 100,
            max_output_samples: 200,
        };
        assert!(plan(101, 16000, &config(16000), &limits).is_err());
        assert!(plan(100, 8000, &config(48000), &limits).is_err());
        let mut cfg = config(16000);
        cfg.resample = ResamplePolicy::Reject;
        assert!(matches!(
            plan(1, 48000, &cfg, &limits),
            Err(MmError::Unsupported { .. })
        ));
        assert!(prepare(&[0.], 16000, 0, &cfg, &limits).is_err());
    }
}
