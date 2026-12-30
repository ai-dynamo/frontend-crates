// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Experimental Qwen3-ASR CPU audio profile. Converts mono/stereo to 16 kHz,
//! pads short clips to at least 30 seconds, and keeps longer clips within a
//! bounded waveform/feature budget. The checkpoint counts complete 10 ms
//! hops; keep one valid frame for an otherwise sub-hop nonempty clip.

use crate::audio::features::{
    CenterPadding, FeatureLimits, FftOutputPrecision, LogMelConfig, LogMelExtractor,
    LogMelFeatures, MelScale, WindowFunction,
};
use crate::audio::waveform::{self, ResamplePolicy, WaveformConfig, WaveformLimits};
use crate::engine_fields::EngineField;
use crate::processor::{
    Capabilities, DecodedMedia, MediaMetadata, MmFamilyProcessor, Modality, PositionOutput,
    ProcessedItem, Tensor, TensorData, TokenLayout, try_name, try_vec,
};
use crate::{MmError, Result, token_layout::layout_by_placeholder};

pub(crate) const SAMPLE_RATE: u32 = 16_000;
const HOP: usize = 160;
const N_FFT: usize = 400;
const MELS: usize = 128;
pub const MAX_SAMPLES: usize = 30 * SAMPLE_RATE as usize;
const WAVEFORM: WaveformConfig = WaveformConfig {
    sample_rate: SAMPLE_RATE,
    resample: ResamplePolicy::RubatoFft,
    max_samples: None,
    pad_to_samples: Some(MAX_SAMPLES),
};
const MAX_DECODED_SAMPLES: usize = 192_000 * 60;
const WAVEFORM_LIMITS: WaveformLimits = WaveformLimits {
    max_source_frames: MAX_DECODED_SAMPLES,
    max_output_samples: MAX_DECODED_SAMPLES,
};
const FEATURE_LIMITS: FeatureLimits = FeatureLimits {
    max_samples: MAX_DECODED_SAMPLES,
    max_frames: MAX_DECODED_SAMPLES / HOP,
    max_values: MELS * (MAX_DECODED_SAMPLES / HOP),
};

#[derive(Clone, Copy, Debug, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct Qwen3AsrSpec {
    pub audio_token_id: i32,
    pub audio_start_id: i32,
    pub audio_end_id: i32,
}

pub struct Qwen3AsrProcessor {
    spec: Qwen3AsrSpec,
    extractor: LogMelExtractor,
}

impl Qwen3AsrProcessor {
    pub fn new(spec: Qwen3AsrSpec) -> Result<Self> {
        let [pad, start, end] = [spec.audio_token_id, spec.audio_start_id, spec.audio_end_id];
        if pad < 0 || start < 0 || end < 0 || pad == start || pad == end || start == end {
            return Err(MmError::invalid_input("qwen3_asr: invalid audio token IDs"));
        }
        let extractor = LogMelExtractor::new(LogMelConfig {
            sample_rate: SAMPLE_RATE,
            n_fft: N_FFT,
            hop_length: HOP,
            n_mels: MELS,
            min_frequency: 0.0,
            max_frequency: f64::from(SAMPLE_RATE) / 2.0,
            mel_scale: MelScale::Slaney,
            slaney_normalize: true,
            window: WindowFunction::HannPeriodic,
            center: CenterPadding::Reflect,
            fft_output: FftOutputPrecision::F32,
            drop_last_frame: true,
            log_floor: 1e-10,
            dynamic_range: Some(8.0),
            output_offset: 4.0,
            output_scale: 0.25,
        })?;
        Ok(Self { spec, extractor })
    }

    fn extract_features(
        &self,
        samples: &[f32],
        plan: &waveform::AudioPlan,
    ) -> Result<LogMelFeatures> {
        self.extractor.extract_with_right_padding(
            &samples[..plan.valid_samples],
            SAMPLE_RATE,
            plan.valid_samples,
            plan.output_samples,
            &FEATURE_LIMITS,
        )
    }

    fn layout_with_counts(&self, ids: &[i32], counts: &[usize]) -> Result<TokenLayout> {
        let placeholder = [
            self.spec.audio_start_id,
            self.spec.audio_token_id,
            self.spec.audio_end_id,
        ];
        if ids.windows(3).filter(|span| *span == placeholder).count() != counts.len() {
            return Err(MmError::invalid_input(
                "qwen3_asr: expected one start/pad/end placeholder per audio item",
            ));
        }
        layout_by_placeholder(ids, self.spec.audio_token_id, counts)
    }
}

/// Each full 100-frame encoder chunk contributes 13 tokens. Three stride-2
/// convolutions reduce the last partial chunk using ceil division.
fn encoder_tokens(valid_samples: usize) -> usize {
    let frames = token_frames(valid_samples);
    (frames / 100) * 13 + (frames % 100).div_ceil(8)
}

fn token_frames(samples: usize) -> usize {
    (samples / HOP).max(1)
}

impl MmFamilyProcessor for Qwen3AsrProcessor {
    /// The padded features and mask of one clip, and its valid frame count,
    /// by which the engine cuts the padding.
    fn engine_fields(&self, mut item: ProcessedItem) -> Result<Vec<EngineField>> {
        use crate::engine_fields::{batched, scalar, take_aux, unbatch};
        let mask = unbatch(take_aux(&mut item, "feature_attention_mask")?);
        let TensorData::I64(valid) = &mask.data else {
            return Err(MmError::internal("qwen3_asr mask is not int64"));
        };
        let frames = valid.iter().filter(|&&flag| flag != 0).count();
        Ok(vec![
            batched("audio_feature_lengths", true, scalar(frames)),
            batched("feature_attention_mask", true, mask),
            batched("input_audio_features", false, unbatch(item.feature)),
        ])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities::new(false, false, true)
    }

    fn num_media_tokens(&self, media: &MediaMetadata) -> Result<usize> {
        let MediaMetadata::Audio {
            num_samples,
            sample_rate,
        } = *media
        else {
            return Err(MmError::invalid_input("qwen3_asr: expected audio metadata"));
        };
        let samples = usize::try_from(num_samples)
            .map_err(|_| MmError::limit_exceeded("qwen3_asr: sample count overflow"))?;
        let waveform = waveform::plan(samples, sample_rate, &WAVEFORM, &WAVEFORM_LIMITS)?;
        Ok(encoder_tokens(waveform.valid_samples))
    }

    fn layout_from_metadata(&self, ids: &[i32], media: &[MediaMetadata]) -> Result<TokenLayout> {
        let counts = media
            .iter()
            .map(|item| self.num_media_tokens(item))
            .collect::<Result<Vec<_>>>()?;
        self.layout_with_counts(ids, &counts)
    }

    fn process_item(&self, media: &DecodedMedia) -> Result<ProcessedItem> {
        let DecodedMedia::Audio {
            samples,
            sample_rate,
            channels,
        } = media
        else {
            return Err(MmError::invalid_input("qwen3_asr: expected decoded audio"));
        };
        let (mut features, valid_samples) = if (*sample_rate, *channels) == (SAMPLE_RATE, 1) {
            let plan = waveform::plan(samples.len(), SAMPLE_RATE, &WAVEFORM, &WAVEFORM_LIMITS)?;
            (self.extract_features(samples, &plan)?, plan.valid_samples)
        } else {
            let prepared = waveform::prepare(
                samples,
                *sample_rate,
                *channels,
                &WAVEFORM,
                &WAVEFORM_LIMITS,
            )?;
            (
                self.extract_features(&prepared.samples, &prepared.plan)?,
                prepared.plan.valid_samples,
            )
        };
        let frames = features.plan.num_frames;
        features.plan.valid_frames = token_frames(valid_samples);
        Ok(ProcessedItem {
            modality: Modality::Audio,
            feature_token_count: encoder_tokens(valid_samples),
            feature: Tensor {
                shape: try_vec([1, MELS, frames])?,
                data: TensorData::F32(features.data),
            },
            aux: try_vec([(
                try_name("feature_attention_mask")?,
                Tensor {
                    shape: try_vec([1, frames])?,
                    data: TensorData::I64(try_vec(features.plan.frame_anchors())?),
                },
            )])?,
            geometry: None,
        })
    }

    fn layout(&self, ids: &[i32], items: &[ProcessedItem]) -> Result<TokenLayout> {
        let counts = items
            .iter()
            .map(|item| item.feature_token_count)
            .collect::<Vec<_>>();
        self.layout_with_counts(ids, &counts)
    }

    fn positions(
        &self,
        input_len: usize,
        _offsets: &[(u32, u32)],
        _items: &[ProcessedItem],
    ) -> Result<PositionOutput> {
        Ok(PositionOutput::MRope {
            positions: (0..3).flat_map(|_| 0..input_len as i64).collect(),
            delta: 0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expands_only_audio_feature_tokens_and_keeps_batch_shapes() {
        let processor = crate::registry::processor_from_spec(
            r#"{"family":"qwen3_asr","audio_token_id":2,"audio_start_id":1,"audio_end_id":3}"#,
        )
        .unwrap();
        let metadata = |num_samples| MediaMetadata::Audio {
            num_samples,
            sample_rate: SAMPLE_RATE,
        };
        for (samples, count) in [
            (1, 1),
            (HOP * 99, 13),
            (HOP * 100, 13),
            (HOP * 100 + 1, 13),
            (160_096, 130),
            (MAX_SAMPLES, 390),
            (MAX_SAMPLES * 10, 3900),
        ] {
            assert_eq!(
                processor
                    .num_media_tokens(&metadata(samples as u64))
                    .unwrap(),
                count
            );
        }
        assert!(processor.num_media_tokens(&metadata(0)).is_err());
        assert!(
            processor
                .num_media_tokens(&metadata(MAX_DECODED_SAMPLES as u64 + 1))
                .is_err()
        );
        let samples = HOP * 100 + 1;
        let item = processor
            .process_item(&DecodedMedia::Audio {
                samples: vec![0.0; samples],
                sample_rate: SAMPLE_RATE,
                channels: 1,
            })
            .unwrap();
        assert_eq!(item.feature_token_count, 13);
        assert_eq!(item.feature.shape, [1, 128, 3000]);
        let (name, mask) = &item.aux[0];
        assert_eq!(name, "feature_attention_mask");
        assert_eq!(mask.shape, [1, 3000]);
        let TensorData::I64(mask) = &mask.data else {
            panic!("expected an I64 mask")
        };
        assert!(mask[..100].iter().all(|&value| value == 1));
        assert!(mask[100..].iter().all(|&value| value == 0));
        let items = [item];
        assert!(processor.layout(&[7, 2, 9], &items).is_err());
        let ids = [7, 1, 2, 3, 9];
        let layout = processor.layout(&ids, &items).unwrap();
        let expanded = crate::token_layout::apply_layout(&ids, &layout, &[13], 32).unwrap();
        assert_eq!(expanded.offsets, [(2, 14)]);
        assert_eq!(expanded.input_ids[15..], [3, 9]);
        let metadata = [metadata(samples as u64)];
        assert!(
            processor
                .layout_from_metadata(&[7, 2, 9], &metadata)
                .is_err()
        );
        let plan = processor.layout_from_metadata(&ids, &metadata).unwrap();
        let planned = crate::token_layout::apply_layout(&ids, &plan, &[13], 32).unwrap();
        assert_eq!(planned.input_ids, expanded.input_ids);
        assert_eq!(planned.offsets, expanded.offsets);
        assert_eq!(planned.feature_ranges, expanded.feature_ranges);
        let PositionOutput::MRope { positions, delta } = processor
            .positions(expanded.input_ids.len(), &expanded.offsets, &items)
            .unwrap()
        else {
            panic!("expected audio M-RoPE positions");
        };
        assert_eq!(delta, 0);
        assert_eq!(positions, (0..17).cycle().take(51).collect::<Vec<_>>());
    }

    #[test]
    fn truncation_discards_pcm_before_reflecting_the_last_window() {
        let processor = Qwen3AsrProcessor::new(Qwen3AsrSpec {
            audio_token_id: 2,
            audio_start_id: 1,
            audio_end_id: 3,
        })
        .unwrap();
        let retained = 4 * HOP;
        let waveform = WaveformConfig {
            max_samples: Some(retained),
            pad_to_samples: Some(retained),
            ..WAVEFORM
        };
        let mut samples = vec![0.0; retained + N_FFT / 2];
        samples[retained..].fill(1.0);
        let plan = waveform::plan(samples.len(), SAMPLE_RATE, &waveform, &WAVEFORM_LIMITS).unwrap();
        let features = processor.extract_features(&samples, &plan).unwrap();
        assert_eq!(features.plan.num_frames, 4);
        assert!(features.data.iter().all(|&value| value == -1.5));
    }

    #[test]
    fn a_resampled_clip_counts_the_tokens_of_hugging_face() {
        let processor = Qwen3AsrProcessor::new(Qwen3AsrSpec {
            audio_token_id: 2,
            audio_start_id: 1,
            audio_end_id: 3,
        })
        .unwrap();
        for (sample_rate, frames, tokens) in [
            (48_000, 48_478, 13),
            (48_000, 48_479, 14),
            (44_100, 44_539, 13),
            (44_100, 44_540, 14),
        ] {
            let metadata = MediaMetadata::Audio {
                num_samples: frames as u64,
                sample_rate,
            };
            assert_eq!(processor.num_media_tokens(&metadata).unwrap(), tokens);
            let item = processor
                .process_item(&DecodedMedia::Audio {
                    samples: vec![0.0; frames],
                    sample_rate,
                    channels: 1,
                })
                .unwrap();
            assert_eq!(item.feature_token_count, tokens);
        }
    }

    #[test]
    fn tone_features_match_the_sglang_whisper_reference() {
        let processor = Qwen3AsrProcessor::new(Qwen3AsrSpec {
            audio_token_id: 2,
            audio_start_id: 1,
            audio_end_id: 3,
        })
        .unwrap();
        let samples = (0..SAMPLE_RATE)
            .map(|i| {
                let phase = std::f64::consts::TAU * 440.0 * f64::from(i) / f64::from(SAMPLE_RATE);
                (0.5 * phase.sin()) as f32
            })
            .collect();
        let item = processor
            .process_item(&DecodedMedia::Audio {
                samples,
                sample_rate: SAMPLE_RATE,
                channels: 1,
            })
            .unwrap();
        let TensorData::F32(features) = &item.feature.data else {
            panic!("expected F32 features")
        };
        let frames = MAX_SAMPLES / HOP;
        // Transformers 5.19 WhisperFeatureExtractor on Torch CPU with SGLang's
        // 30-second padding. Include the reflected edge and padded silence.
        for (mel, frame, expected) in [
            (18, 0, 0.714_360_2),
            (18, 50, 1.485_354_1),
            (18, 99, 1.483_988_2),
            (18, 100, 1.334_928_5),
            (0, 50, -0.514_645_9),
            (18, 2000, -0.514_645_9),
        ] {
            let got = features[mel * frames + frame];
            assert!(
                (got - expected).abs() < 1e-4,
                "mel {mel}, frame {frame}: got {got}, expected {expected}"
            );
        }
    }
}
