// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Sizing adapted from sgl-project/sglang
// `python/sglang/srt/multimodal/processors/muse_spark_omni.py` (Apache-2.0).

//! Muse Spark Omni images, videos and audio (`muse_spark`). Fit the image
//! to a grid of `patch_size * merge_size` pixel cells, one token per cell,
//! within `[min_image_tokens, max_image_tokens]`; resize with Pillow's
//! Lanczos; normalize to planar `[3, H, W]`; and expand each `<|patch|>` into
//! `<|image_start|>`, one `<|patch|>` per cell, `<|image_end|>`.
//!
//! A video's frames all take the first frame's grid, bounded by
//! `max_video_frame_tokens`, and stack to `[T, 3, H, W]`. Each clip of
//! `patch_temporal` frames takes one `<|video|>` per cell after its
//! timestamp text, between `<|vid_start|>` and `<|vid_end|>`, with
//! `<|vid_frame_separator|>` between clips.
//!
//! An audio item is its 24 kHz waveform, the mean of its channels, as one
//! `[n]` float32 feature. It takes one `<|audio|>` per `samples_per_token`
//! samples, rounded up, between `<|soft_audio_start|>` and `<|soft_audio_end|>`.
//!
//! A prompt span that is already expanded is kept as sent when its feature
//! tokens match the item's. A raw `<image>` text placeholder stays text, so its
//! image item is `InvalidInput`.
//! Transformers has no `MuseSparkProcessor`. Its `MuseGlimmerImageProcessor`,
//! which the checkpoint names, fits without the token minimum and with another
//! fallback. Parity reference: SGLang's `MuseSpark1xOmniMultimodalProcessor` on
//! the CPU (`muse_spark_omni.py` blob `bef644bb`).

use crate::engine_fields::EngineField;
use crate::image::decode::DecodeLimits;
use crate::image::resize::{Filter, Resample, try_resize_rgb};
use crate::models::qwen_vl::{Resampler, normalize_lut};
use crate::processor::{
    Capabilities, DecodedMedia, ExpansionPart, Geometry, MediaMetadata, MmFamilyProcessor,
    Modality, ProcessedItem, Segment, Tensor, TensorData, TextEncoder, TokenLayout,
    decode_rgb_image, try_vec,
};
use crate::{MmError, Result, buffers, execution};

/// SGLang's `PreprocessConfig.frame_factor`: a video keeps a multiple of this
/// many frames, and at least this many.
const FRAME_FACTOR: u32 = 2;
/// SGLang's `PreprocessConfig.max_video_tokens`, the frame bound when
/// `max_tokens_per_frame` is 0.
const MAX_VIDEO_TOKENS: u32 = 4096;

/// Resolved processor params: the ids from `tokenizer.json`, the cell size
/// from `config.json` `vision_config`, and the bounds and normalization of
/// SGLang's `PreprocessConfig`.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct MuseSparkSpec {
    /// `<|patch|>`: the chat-template placeholder and every feature position.
    pub image_token_id: i32,
    /// `<|image_start|>`: opens each expanded image.
    pub image_start_token_id: i32,
    /// `<|image_end|>`: closes each expanded image.
    pub image_end_token_id: i32,
    pub patch_size: u32,
    pub merge_size: u32,
    pub min_image_tokens: u32,
    pub max_image_tokens: u32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    /// Apply the EXIF orientation before `convert("RGB")`.
    #[serde(default)]
    pub exif_transpose: bool,
}

/// A [`MuseSparkSpec`] with the checkpoint's video and audio settings, for
/// [`MuseSparkProcessor::omni`]. In JSON, `video` and `audio` sit beside the
/// image fields.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(try_from = "serde_json::Value")]
pub struct MuseSparkOmniSpec {
    #[serde(flatten)]
    pub image: MuseSparkSpec,
    /// `None`: the checkpoint takes no video.
    pub video: Option<MuseSparkVideoSpec>,
    /// `None`: the checkpoint takes no audio.
    pub audio: Option<MuseSparkAudioSpec>,
}

impl TryFrom<serde_json::Value> for MuseSparkOmniSpec {
    type Error = serde_json::Error;

    fn try_from(value: serde_json::Value) -> std::result::Result<Self, Self::Error> {
        #[derive(serde::Deserialize)]
        struct Media {
            video: Option<MuseSparkVideoSpec>,
            audio: Option<MuseSparkAudioSpec>,
        }
        let Media { video, audio } = serde::Deserialize::deserialize(&value)?;
        Ok(Self {
            image: serde_json::from_value(value)?,
            video,
            audio,
        })
    }
}

/// SGLang's Muse audio settings: the ids its audio replacement writes, and the
/// samples per token, the product of `config.json` `audio_config.patch_sizes`.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct MuseSparkAudioSpec {
    /// `<|audio|>`: the chat-template placeholder and every feature position.
    pub audio_token_id: i32,
    /// `<|soft_audio_start|>`: opens each expanded audio.
    pub audio_start_token_id: i32,
    /// `<|soft_audio_end|>`: closes each expanded audio.
    pub audio_end_token_id: i32,
    pub samples_per_token: u32,
}

impl MuseSparkAudioSpec {
    /// SGLang's `AUDIO_SAMPLE_RATE`: the host resamples audio to this rate.
    pub const SAMPLE_RATE: u32 = 24_000;
}

/// SGLang's Muse video settings: the ids `_video_replacement` writes, and the
/// `processor_config.json` `video_processor` values `PreprocessConfig` reads.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct MuseSparkVideoSpec {
    /// `<|video|>`: the chat-template placeholder and every feature position.
    pub video_token_id: i32,
    /// `<|vid_start|>`: opens each expanded video.
    pub video_start_token_id: i32,
    /// `<|vid_end|>`: closes each expanded video.
    pub video_end_token_id: i32,
    /// `<|vid_frame_separator|>`: between clips.
    pub frame_separator_token_id: i32,
    /// Frames per clip: `config.json` `vision_config.patch_temporal`.
    pub patch_temporal: u32,
    /// `fps`, the sampling rate; `None` keeps every frame up to `max_frames`.
    pub sampling_fps: Option<f64>,
    /// `num_frames`.
    pub max_frames: u32,
    /// `max_video_frame_tokens`, the token bound of each frame; 0 takes 4096.
    pub max_tokens_per_frame: u32,
    /// `frame_timestamp_format`: Python format text with `{timestamp:.Nf}` or
    /// `{s:.Nf}` fields.
    pub timestamp_format: String,
}

impl MuseSparkVideoSpec {
    /// SGLang's `_video_frames` for a decoder input: the indices of the frames
    /// to decode from `total_frames` at `average_fps`, the last one repeated up
    /// to one clip. The pick matches PyTorch's AVX2 and AVX-512 CPU kernels;
    /// with `ATEN_CPU_CAPABILITY=default`, PyTorch can pick a neighboring frame.
    pub fn frame_indices(&self, total_frames: u64, average_fps: f64) -> Result<Vec<u64>> {
        if total_frames == 0 {
            return Err(MmError::invalid_input(
                "muse_spark: the video has no frames",
            ));
        }
        let factor = u64::from(self.frame_factor());
        let requested = match self.sampling_fps.filter(|&fps| fps != 0.0) {
            Some(fps) => (total_frames as f64 * fps / source_fps(average_fps)) as u64,
            None => total_frames,
        };
        let requested = (requested.max(factor))
            .min(u64::from(self.max_frames))
            .min(total_frames);
        let requested = (requested / factor * factor).max(factor);
        let mut frames = if total_frames > requested {
            torch_linspace_long((total_frames - 1) as f32, requested)
        } else {
            (0..total_frames).collect()
        };
        frames.resize(frames.len().max(factor as usize), total_frames - 1);
        Ok(frames)
    }

    fn frame_factor(&self) -> u32 {
        self.patch_temporal.max(FRAME_FACTOR)
    }

    fn max_tokens(&self) -> u32 {
        match self.max_tokens_per_frame {
            0 => MAX_VIDEO_TOKENS,
            tokens => tokens,
        }
    }
}

/// Python's `float(video.avg_fps)`, or 1.0 when that is not a positive number.
fn source_fps(fps: f64) -> f64 {
    if fps.is_finite() && fps > 0.0 {
        fps
    } else {
        1.0
    }
}

/// `torch.linspace(0, end, steps).long()` on the CPU: float32 values, each from
/// the start in the first half and from the end in the second, truncated.
fn torch_linspace_long(end: f32, steps: u64) -> Vec<u64> {
    if steps == 1 {
        return vec![0];
    }
    let step = end / (steps - 1) as f32;
    let halfway = steps / 2;
    (0..steps)
        .map(|index| {
            let value = if index < halfway {
                step * index as f32
            } else {
                // PyTorch's AVX2 and AVX-512 linspace kernels fuse this multiply-add.
                (-step).mul_add((steps - index - 1) as f32, end)
            };
            value as u64
        })
        .collect()
}

/// A `frame_timestamp_format`: text with `{timestamp:.Nf}` or `{s:.Nf}` fields,
/// and `{{` or `}}` for a brace. Each field is the text before it and its decimals.
#[derive(Debug)]
struct TimestampFormat {
    /// `format!` panics past `u16::MAX` decimals.
    fields: Vec<(String, u16)>,
    tail: String,
}

impl TimestampFormat {
    fn parse(format: &str) -> Option<Self> {
        let mut fields = Vec::new();
        let mut text = String::new();
        let mut chars = format.chars();
        while let Some(c) = chars.next() {
            if matches!(c, '{' | '}') && chars.as_str().starts_with(c) {
                chars.next();
                text.push(c);
            } else if c == '{' {
                let (field, rest) = chars.as_str().split_once('}')?;
                let decimals = (field
                    .strip_prefix("timestamp:.")
                    .or(field.strip_prefix("s:.")))?
                .strip_suffix('f')?;
                if !decimals.bytes().all(|b| b.is_ascii_digit()) {
                    return None;
                }
                fields.push((std::mem::take(&mut text), decimals.parse().ok()?));
                chars = rest.chars();
            } else if c == '}' {
                return None;
            } else {
                text.push(c);
            }
        }
        Some(Self { fields, tail: text })
    }

    fn format(&self, seconds: f64) -> String {
        self.fields
            .iter()
            .map(|(head, decimals)| {
                let decimals = usize::from(*decimals);
                format!("{head}{seconds:.decimals$}")
            })
            .chain([self.tail.clone()])
            .collect()
    }
}

/// Muse Spark Omni image processor: SGLang's pixels and prompt layout.
///
/// ```
/// use dynamo_multimodal::{Result, registry, token_layout};
/// use dynamo_multimodal::processor::MediaMetadata;
/// # fn main() -> Result<()> {
/// let family = registry::processor_from_spec(r#"{
///     "family": "muse_spark", "image_token_id": 200092, "image_start_token_id": 200080,
///     "image_end_token_id": 200081, "patch_size": 14, "merge_size": 2,
///     "min_image_tokens": 1, "max_image_tokens": 4096,
///     "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]
/// }"#)?;
/// // 100x76 pixels: a 3x4 grid of 28-pixel cells, 12 tokens.
/// let media = [MediaMetadata::Image { width: 100, height: 76 }];
/// // The chat template writes one <|patch|> per image.
/// let ids = [9, 200092, 10];
/// assert_eq!(family.num_media_tokens(&media[0])?, 14);
/// let layout = family.layout_from_metadata(&ids, &media)?;
/// let expanded = token_layout::apply_layout(&ids, &layout, &[12], 64)?;
/// assert_eq!(expanded.input_ids.len(), 2 + 14);
/// assert_eq!(expanded.input_ids[1], 200080);
/// assert_eq!(expanded.input_ids[14], 200081);
/// assert_eq!(expanded.feature_ranges[0], [2..14]);
/// # Ok(())
/// # }
/// ```
pub struct MuseSparkProcessor {
    spec: MuseSparkSpec,
    video: Option<MuseSparkVideoSpec>,
    audio: Option<MuseSparkAudioSpec>,
    /// `patch_size * merge_size`: pixels per token side.
    cell: u32,
    lut: [[f32; 256]; 3],
    /// Parsed `video.timestamp_format`.
    timestamp: Option<TimestampFormat>,
    /// The start id and feature id of each modality, the image's for one the
    /// checkpoint lacks.
    openers: [[i32; 2]; 3],
}

/// One media place in a prompt: a lone `<|patch|>` or `<|video|>`, or a span
/// the prompt already holds expanded, from its start id to its end id.
struct Slot {
    modality: Modality,
    src: std::ops::Range<usize>,
    expanded: bool,
}

/// What one slot takes: an image or audio of `tokens` features, or a video
/// whose clips each take `tokens` features after their timestamp.
enum Fill<'a> {
    Image {
        tokens: usize,
    },
    Audio {
        tokens: usize,
    },
    Video {
        tokens: usize,
        timestamps: &'a [f64],
    },
}

/// The text encoder of [`MmFamilyProcessor::layout`], which has none.
struct NoText;

impl TextEncoder for NoText {
    fn encode(&self, _text: &str) -> Result<Vec<i32>> {
        Err(MmError::unsupported(
            "muse_spark: a video layout needs a text encoder; call layout_with_text",
        ))
    }
}

impl MuseSparkProcessor {
    pub fn new(spec: MuseSparkSpec) -> Result<Self> {
        Self::omni(MuseSparkOmniSpec {
            image: spec,
            video: None,
            audio: None,
        })
    }

    pub fn omni(spec: MuseSparkOmniSpec) -> Result<Self> {
        let MuseSparkOmniSpec {
            image: spec,
            video,
            audio,
        } = spec;
        let cell = spec
            .patch_size
            .checked_mul(spec.merge_size)
            .filter(|cell| *cell > 0)
            .ok_or_else(|| {
                MmError::invalid_input(
                    "muse_spark spec: patch_size and merge_size must be positive, and their \
                     product must fit u32",
                )
            })?;
        if spec.min_image_tokens == 0 || spec.min_image_tokens > spec.max_image_tokens {
            return Err(MmError::invalid_input(
                "muse_spark spec: needs 1 <= min_image_tokens <= max_image_tokens",
            ));
        }
        let mut ids = vec![
            spec.image_token_id,
            spec.image_start_token_id,
            spec.image_end_token_id,
        ];
        if let Some(video) = &video {
            ids.extend([
                video.video_token_id,
                video.video_start_token_id,
                video.video_end_token_id,
                video.frame_separator_token_id,
            ]);
        }
        if let Some(audio) = &audio {
            ids.extend([
                audio.audio_token_id,
                audio.audio_start_token_id,
                audio.audio_end_token_id,
            ]);
            if audio.samples_per_token == 0 {
                return Err(MmError::invalid_input(
                    "muse_spark spec: audio samples_per_token must be positive",
                ));
            }
        }
        let mut sorted = ids.clone();
        sorted.sort_unstable();
        sorted.dedup();
        if ids.iter().any(|id| *id < 0) || sorted.len() != ids.len() {
            return Err(MmError::invalid_input(
                "muse_spark spec: the media token ids must be nonnegative and distinct",
            ));
        }
        if (spec.image_std.iter()).any(|std| !std.is_finite() || *std <= 0.0) {
            return Err(MmError::invalid_input(
                "muse_spark spec: image_std values must be finite and positive",
            ));
        }
        if spec.image_mean.iter().any(|mean| !mean.is_finite()) {
            return Err(MmError::invalid_input(
                "muse_spark spec: image_mean values must be finite",
            ));
        }
        let timestamp = match &video {
            None => None,
            Some(video) => Some(Self::check_video(video, spec.min_image_tokens)?),
        };
        let image = [spec.image_start_token_id, spec.image_token_id];
        let openers = [
            image,
            (video.as_ref()).map_or(image, |video| {
                [video.video_start_token_id, video.video_token_id]
            }),
            (audio.as_ref()).map_or(image, |audio| {
                [audio.audio_start_token_id, audio.audio_token_id]
            }),
        ];
        // SGLang's lookup: `(v / 255 - mean) / std` in float32.
        let lut = core::array::from_fn(|c| {
            normalize_lut(Resampler::Pil, spec.image_mean[c], spec.image_std[c])
        });
        Ok(Self {
            spec,
            video,
            audio,
            cell,
            lut,
            timestamp,
            openers,
        })
    }

    fn check_video(video: &MuseSparkVideoSpec, min_tokens: u32) -> Result<TimestampFormat> {
        if video.patch_temporal == 0 {
            return Err(MmError::invalid_input(
                "muse_spark spec: video patch_temporal must be positive",
            ));
        }
        if video.max_tokens() < min_tokens {
            return Err(MmError::invalid_input(
                "muse_spark spec: video max_tokens_per_frame is below min_image_tokens",
            ));
        }
        TimestampFormat::parse(&video.timestamp_format).ok_or_else(|| {
            MmError::invalid_input(format!(
                "muse_spark spec: unsupported video timestamp_format {:?}",
                video.timestamp_format
            ))
        })
    }

    /// `(rows, cols)` of tokens: SGLang's `find_resize_target` in units of
    /// `patch_size * merge_size` pixels.
    pub fn grid(&self, width: u32, height: u32) -> Result<(u32, u32)> {
        self.fit(width, height, self.spec.max_image_tokens)
    }

    fn fit(&self, width: u32, height: u32, max_tokens: u32) -> Result<(u32, u32)> {
        if width == 0 || height == 0 {
            return Err(MmError::invalid_input(format!(
                "muse_spark: a {width}x{height} image has no pixels"
            )));
        }
        let (min, max) = (f64::from(self.spec.min_image_tokens), f64::from(max_tokens));
        let cell = f64::from(self.cell);
        let (mut ideal_h, mut ideal_w) = (f64::from(height) / cell, f64::from(width) / cell);
        let aspect = ideal_w / ideal_h;
        if ideal_h * ideal_w > max {
            ideal_h = (max / aspect).sqrt();
            ideal_w = ideal_h * aspect;
        } else if ideal_h * ideal_w < min {
            ideal_h = (min / aspect).sqrt();
            ideal_w = ideal_h * aspect;
        }
        let image_aspect = f64::from(height) / f64::from(width);
        let distortion =
            |&(rows, cols): &(u64, u64)| (rows as f64 / cols as f64 - image_aspect).abs();
        let (floor_h, floor_w) = (ideal_h.floor() as u64, ideal_w.floor() as u64);
        let (ceil_h, ceil_w) = (ideal_h.ceil() as u64, ideal_w.ceil() as u64);
        let fit = cpython_set_order([
            (floor_h, floor_w),
            (floor_h, ceil_w),
            (ceil_h, floor_w),
            (ceil_h, ceil_w),
        ])
        .filter(|&(rows, cols)| {
            rows > 0 && cols > 0 && (min..=max).contains(&((rows * cols) as f64))
        })
        // `min_by` keeps the first of equal elements, as Python's `min` does.
        .min_by(|a, b| distortion(a).total_cmp(&distortion(b)));
        let (rows, cols) = match fit {
            Some(fit) => fit,
            None => self.least_distance_fit(ideal_h, ideal_w, max_tokens),
        };
        Ok((rows as u32, cols as u32))
    }

    /// SGLang's `_least_distance_fit`: the grid within the bounds nearest to
    /// the ideal one, for when no rounding of it fits.
    fn least_distance_fit(&self, ideal_h: f64, ideal_w: f64, max: u32) -> (u64, u64) {
        let min = self.spec.min_image_tokens;
        let mut best: Option<(f64, u64, u64)> = None;
        for rows in 1..=max {
            let lower = (f64::from(min) / f64::from(rows)).ceil();
            let upper = (f64::from(max) / f64::from(rows)).floor();
            if lower > upper {
                continue;
            }
            let cols = ideal_w.round_ties_even().max(lower).min(upper);
            let distance = (f64::from(rows) - ideal_h).powi(2) + (cols - ideal_w).powi(2);
            if best.is_none_or(|(least, ..)| distance < least) {
                best = Some((distance, u64::from(rows), cols as u64));
            }
        }
        // `new` checks min <= max, so one row always fits.
        let (_, rows, cols) = best.expect("one row fits the token bounds");
        (rows, cols)
    }

    fn image_grid(&self, media: &MediaMetadata) -> Result<(u32, u32)> {
        match *media {
            MediaMetadata::Image { width, height } => self.grid(width, height),
            MediaMetadata::Video { .. } => Err(MmError::unsupported(
                "muse_spark: a video's tokens depend on its frame rate; process the video",
            )),
            _ => Err(MmError::unsupported(
                "muse_spark supports only images, videos and audio",
            )),
        }
    }

    /// The feature tokens an item's metadata gives: an image's cells or a
    /// 24 kHz audio's tokens. A video's depend on its frame rate.
    fn metadata_tokens(&self, media: &MediaMetadata) -> Result<usize> {
        if let MediaMetadata::Audio {
            num_samples,
            sample_rate,
        } = *media
        {
            return self.audio_tokens(num_samples, sample_rate);
        }
        let (rows, cols) = self.image_grid(media)?;
        Ok(rows as usize * cols as usize)
    }

    /// One `<|audio|>` per `samples_per_token` samples of the 24 kHz
    /// waveform, rounded up, as SGLang's `preprocess_audio` counts.
    fn audio_tokens(&self, samples: u64, sample_rate: u32) -> Result<usize> {
        let audio = (self.audio.as_ref())
            .ok_or_else(|| MmError::unsupported("muse_spark: this checkpoint takes no audio"))?;
        if sample_rate != MuseSparkAudioSpec::SAMPLE_RATE {
            return Err(MmError::invalid_input(format!(
                "muse_spark: audio must be resampled to {} Hz, not {sample_rate} Hz",
                MuseSparkAudioSpec::SAMPLE_RATE
            )));
        }
        if samples == 0 {
            return Err(MmError::invalid_input(
                "muse_spark: the audio has no samples",
            ));
        }
        usize::try_from(samples.div_ceil(u64::from(audio.samples_per_token)))
            .map_err(|_| MmError::limit_exceeded("muse_spark: audio token count exceeds usize"))
    }

    /// The prompt's media places in order. SGLang ends a span at the first end
    /// id after its start.
    fn slots(&self, ids: &[i32]) -> Result<Vec<Slot>> {
        let video = self.video.as_ref();
        let audio = self.audio.as_ref();
        let mut slots = Vec::new();
        let mut pos = 0;
        while let Some(skip) = self.next_opener(&ids[pos..]) {
            pos += skip;
            let id = ids[pos];
            let span = if id == self.spec.image_start_token_id {
                Some((Modality::Image, self.spec.image_end_token_id))
            } else {
                (video.filter(|video| id == video.video_start_token_id))
                    .map(|video| (Modality::Video, video.video_end_token_id))
                    .or_else(|| {
                        (audio.filter(|audio| id == audio.audio_start_token_id))
                            .map(|audio| (Modality::Audio, audio.audio_end_token_id))
                    })
            };
            if let Some((modality, end_id)) = span {
                let end = (ids[pos + 1..].iter().position(|id| *id == end_id))
                    .ok_or_else(|| {
                        MmError::invalid_input(format!(
                            "muse_spark: the prompt holds an unterminated expanded {modality:?} span"
                        ))
                    })?;
                let end = pos + 1 + end + 1;
                slots.push(Slot {
                    modality,
                    src: pos..end,
                    expanded: true,
                });
                pos = end;
                continue;
            }
            let modality = if id == self.spec.image_token_id {
                Some(Modality::Image)
            } else if video.is_some_and(|video| id == video.video_token_id) {
                Some(Modality::Video)
            } else {
                audio
                    .filter(|audio| id == audio.audio_token_id)
                    .map(|_| Modality::Audio)
            };
            if let Some(modality) = modality {
                slots.push(Slot {
                    modality,
                    src: pos..pos + 1,
                    expanded: false,
                });
            }
            pos += 1;
        }
        Ok(slots)
    }

    /// The index of the first start id or feature id in `ids`.
    fn next_opener(&self, ids: &[i32]) -> Option<usize> {
        const CHUNK: usize = 64;
        let opens = |id: &i32| {
            (self.openers.as_flattened().iter()).fold(false, |hit, open| hit | (open == id))
        };
        // A whole-chunk fold has no early exit, so it vectorizes.
        let chunk = (ids.chunks(CHUNK))
            .position(|chunk| chunk.iter().fold(false, |hit, id| hit | opens(id)))?;
        let start = chunk * CHUNK;
        Some(start + ids[start..].iter().position(opens)?)
    }

    fn expand(
        &self,
        input_ids: &[i32],
        fills: &[Fill],
        text: &dyn TextEncoder,
    ) -> Result<TokenLayout> {
        let slots = self.slots(input_ids)?;
        if slots.len() != fills.len() {
            return Err(MmError::invalid_input(format!(
                "muse_spark: the prompt has {} media placeholder(s) but {} media item(s)",
                slots.len(),
                fills.len()
            )));
        }
        let mut segments = Vec::new();
        let mut text_start = 0;
        for (item, (slot, fill)) in slots.iter().zip(fills).enumerate() {
            let expansion = match (slot.expanded, fill) {
                (_, Fill::Image { .. }) if slot.modality != Modality::Image => None,
                (_, Fill::Video { .. }) if slot.modality != Modality::Video => None,
                (_, Fill::Audio { .. }) if slot.modality != Modality::Audio => None,
                (true, fill) => Some(self.kept_span(&input_ids[slot.src.clone()], fill)?),
                (false, Fill::Image { tokens }) => Some(vec![
                    ExpansionPart::Literal(vec![self.spec.image_start_token_id]),
                    ExpansionPart::Feature {
                        id: self.spec.image_token_id,
                        n: *tokens,
                    },
                    ExpansionPart::Literal(vec![self.spec.image_end_token_id]),
                ]),
                (false, Fill::Video { tokens, timestamps }) => {
                    Some(self.video_expansion(*tokens, timestamps, text)?)
                }
                (false, Fill::Audio { tokens }) => {
                    let audio = (self.audio.as_ref()).expect("an audio slot needs an audio spec");
                    Some(vec![
                        ExpansionPart::Literal(vec![audio.audio_start_token_id]),
                        ExpansionPart::Feature {
                            id: audio.audio_token_id,
                            n: *tokens,
                        },
                        ExpansionPart::Literal(vec![audio.audio_end_token_id]),
                    ])
                }
            };
            let expansion = expansion.ok_or_else(|| {
                MmError::invalid_input(format!(
                    "muse_spark: media item {item} does not match the modality of its placeholder"
                ))
            })?;
            if text_start < slot.src.start {
                segments.push(Segment::Text(text_start..slot.src.start));
            }
            segments.push(Segment::Media {
                item,
                src: slot.src.clone(),
                expansion,
            });
            text_start = slot.src.end;
        }
        if text_start < input_ids.len() {
            segments.push(Segment::Text(text_start..input_ids.len()));
        }
        Ok(TokenLayout { segments })
    }

    /// A span the prompt already holds, kept as sent: SGLang checks only that
    /// its feature tokens run as the item's do, one run per image or clip.
    fn kept_span(&self, span: &[i32], fill: &Fill) -> Result<Vec<ExpansionPart>> {
        let image = self.spec.image_token_id;
        let video = self.video.as_ref().map(|video| video.video_token_id);
        let audio = self.audio.as_ref().map(|audio| audio.audio_token_id);
        let (feature, expected) = match fill {
            Fill::Image { tokens } => (image, vec![*tokens]),
            Fill::Video { tokens, timestamps } => (
                video.expect("a video fill needs a video spec"),
                vec![*tokens; timestamps.len()],
            ),
            Fill::Audio { tokens } => (
                audio.expect("an audio fill needs an audio spec"),
                vec![*tokens],
            ),
        };
        let others: Vec<i32> = [Some(image), video, audio]
            .into_iter()
            .flatten()
            .filter(|id| *id != feature)
            .collect();
        let mut parts = Vec::new();
        let mut runs = Vec::new();
        for chunk in span.chunk_by(|a, b| (*a == feature) == (*b == feature)) {
            if chunk[0] == feature {
                runs.push(chunk.len());
                parts.push(ExpansionPart::Feature {
                    id: feature,
                    n: chunk.len(),
                });
            } else if chunk.iter().any(|id| others.contains(id)) {
                return Err(MmError::invalid_input(
                    "muse_spark: an expanded span holds another modality's feature token",
                ));
            } else {
                parts.push(ExpansionPart::Literal(chunk.to_vec()));
            }
        }
        if runs != expected {
            return Err(MmError::invalid_input(format!(
                "muse_spark: an expanded span holds feature runs {runs:?}, but its item has {expected:?}"
            )));
        }
        Ok(parts)
    }

    /// SGLang's `_video_replacement`: `<|vid_start|>`, then per clip a separator
    /// after the first, the timestamp text and the clip's `<|video|>` run, then
    /// `<|vid_end|>`. Only a video slot calls it, and one exists only with a video spec.
    fn video_expansion(
        &self,
        tokens: usize,
        timestamps: &[f64],
        text: &dyn TextEncoder,
    ) -> Result<Vec<ExpansionPart>> {
        let video = (self.video.as_ref()).expect("a video slot needs a video spec");
        let format = self
            .timestamp
            .as_ref()
            .expect("new parses a video spec's timestamp format");
        let mut parts = Vec::with_capacity(2 * timestamps.len() + 1);
        let mut literal = vec![video.video_start_token_id];
        for (clip, seconds) in timestamps.iter().enumerate() {
            if clip > 0 {
                literal.push(video.frame_separator_token_id);
            }
            literal.extend(text.encode(&format.format(*seconds))?);
            parts.push(ExpansionPart::Literal(std::mem::take(&mut literal)));
            parts.push(ExpansionPart::Feature {
                id: video.video_token_id,
                n: tokens,
            });
        }
        literal.push(video.video_end_token_id);
        parts.push(ExpansionPart::Literal(literal));
        Ok(parts)
    }

    fn process_image(&self, rgb: &[u8], h: usize, w: usize) -> Result<ProcessedItem> {
        if h.checked_mul(w).and_then(|n| n.checked_mul(3)) != Some(rgb.len()) {
            return Err(MmError::invalid_input(
                "muse_spark: rgb length does not match height * width * 3",
            ));
        }
        let (rows, cols) = self.grid(side(w)?, side(h)?)?;
        let (pixel_values, th, tw) = self.frames_feature(&[rgb], h, w, rows, cols)?;
        Ok(ProcessedItem {
            modality: Modality::Image,
            feature_token_count: rows as usize * cols as usize,
            feature: Tensor {
                shape: try_vec([3, th, tw])?,
                data: TensorData::F32(pixel_values),
            },
            aux: Vec::new(),
            geometry: Some(Geometry::Grid([1, rows, cols])),
        })
    }

    /// SGLang's `preprocess_video` over the frames [`MuseSparkVideoSpec::frame_indices`]
    /// picks: every frame at the first frame's grid, and one timestamp per clip
    /// from its first frame.
    fn process_video(
        &self,
        rgb: &[u8],
        (h, w): (usize, usize),
        frame_indices: &[u64],
        fps: f64,
    ) -> Result<ProcessedItem> {
        let Some(video) = &self.video else {
            return Err(MmError::unsupported(
                "muse_spark: this checkpoint takes no video",
            ));
        };
        let frame_len = (h.checked_mul(w).and_then(|n| n.checked_mul(3)))
            .filter(|len| *len > 0)
            .ok_or_else(|| MmError::invalid_input("muse_spark: a video frame has no pixels"))?;
        let count = frame_indices.len();
        if count == 0 || frame_len.checked_mul(count) != Some(rgb.len()) {
            return Err(MmError::invalid_input(
                "muse_spark: rgb length does not match frames * height * width * 3",
            ));
        }
        let factor = video.frame_factor() as usize;
        if !count.is_multiple_of(factor) {
            return Err(MmError::invalid_input(format!(
                "muse_spark: a video takes whole clips of {factor} frames, not {count}"
            )));
        }
        let frames = try_vec(rgb.chunks_exact(frame_len))?;
        let (rows, cols) = self.fit(side(w)?, side(h)?, video.max_tokens())?;
        let (pixel_values, th, tw) = self.frames_feature(&frames, h, w, rows, cols)?;
        let fps = source_fps(fps);
        let clip_starts = frame_indices.iter().step_by(video.patch_temporal as usize);
        let timestamps = try_vec(clip_starts.map(|&frame| frame as f64 / fps))?;
        let clips = u32::try_from(timestamps.len())
            .map_err(|_| MmError::limit_exceeded("muse_spark: too many video clips"))?;
        Ok(ProcessedItem {
            modality: Modality::Video,
            feature_token_count: timestamps.len() * rows as usize * cols as usize,
            feature: Tensor {
                shape: try_vec([count, 3, th, tw])?,
                data: TensorData::F32(pixel_values),
            },
            aux: Vec::new(),
            geometry: Some(Geometry::TimedGrid {
                grid: [clips, rows, cols],
                timestamps,
            }),
        })
    }

    /// SGLang's `preprocess_audio`: 24 kHz PCM as one `[n]` float32 waveform,
    /// each frame the mean of its channels.
    fn process_audio(
        &self,
        samples: &[f32],
        sample_rate: u32,
        channels: u16,
    ) -> Result<ProcessedItem> {
        let channels = usize::from(channels);
        if channels == 0 || !samples.len().is_multiple_of(channels) {
            return Err(MmError::invalid_input(
                "muse_spark: audio samples do not fill whole frames of its channels",
            ));
        }
        if channels > 4 {
            return Err(MmError::invalid_input(format!(
                "muse_spark: downmix the audio's {channels} channels to at most 4"
            )));
        }
        let tokens = self.audio_tokens((samples.len() / channels) as u64, sample_rate)?;
        let waveform = if channels == 1 {
            samples.to_vec()
        } else {
            // torch's mean over at most 4 channels: an f32 sum in channel order,
            // then one division. Over more channels, torch sums in another order.
            (samples.chunks_exact(channels))
                .map(|frame| frame.iter().sum::<f32>() / channels as f32)
                .collect()
        };
        Ok(ProcessedItem {
            modality: Modality::Audio,
            feature_token_count: tokens,
            feature: Tensor {
                shape: try_vec([waveform.len()])?,
                data: TensorData::F32(waveform),
            },
            aux: Vec::new(),
            geometry: None,
        })
    }

    /// Each `h` x `w` frame resized to the grid with Lanczos and normalized to
    /// planar float32, frame after frame, and the resized `(height, width)`.
    fn frames_feature(
        &self,
        frames: &[&[u8]],
        h: usize,
        w: usize,
        rows: u32,
        cols: u32,
    ) -> Result<(Vec<f32>, usize, usize)> {
        let cell = self.cell as usize;
        let (th, tw) = (rows as usize * cell, cols as usize * cell);
        let plane = th
            .checked_mul(tw)
            .filter(|plane| plane.checked_mul(3 * frames.len()).is_some())
            .ok_or_else(|| MmError::limit_exceeded("muse_spark: feature size overflows usize"))?;
        let mut pixel_values = buffers::try_dirty(3 * plane * frames.len())
            .map_err(|_| MmError::limit_exceeded("muse_spark: feature allocation failed"))?;
        let resize = |rgb: &[u8]| {
            ((th, tw) != (h, w))
                .then(|| try_resize_rgb(rgb, h, w, th, tw, Resample::Pil(Filter::Lanczos)))
                .transpose()
        };
        let normalize = |rgb: &[u8], c: usize, channel: &mut [f32]| {
            for (value, pixel) in channel.iter_mut().zip(rgb.chunks_exact(3)) {
                *value = self.lut[c][pixel[c] as usize];
            }
        };
        if let [rgb] = frames {
            // One job per channel keeps a lone image parallel.
            let mut run = || {
                let resized = resize(rgb)?;
                let rgb = resized.as_deref().unwrap_or(rgb);
                execution::for_chunks_mut(&mut pixel_values, plane, |c, channel| {
                    normalize(rgb, c, channel)
                });
                Ok::<_, MmError>(())
            };
            // On a small image the pool's hand-off costs more than the split saves.
            match h * w < 500_000 {
                true => execution::on_caller(run),
                false => run(),
            }?;
        } else {
            // One frame per thread at a time bounds the resized frames held at once.
            let batch = execution::threads().min(frames.len());
            let batches = pixel_values.chunks_mut(batch * 3 * plane);
            for (out, frames) in batches.zip(frames.chunks(batch)) {
                let resized = execution::try_map_items(frames, |rgb| resize(rgb))?;
                execution::for_chunks_mut(out, 3 * plane, |frame, out| {
                    let rgb = resized[frame].as_deref().unwrap_or(frames[frame]);
                    for (c, channel) in out.chunks_exact_mut(plane).enumerate() {
                        normalize(rgb, c, channel);
                    }
                });
            }
        }
        Ok((pixel_values, th, tw))
    }
}

fn side(n: usize) -> Result<u32> {
    u32::try_from(n).map_err(|_| MmError::limit_exceeded("muse_spark: side exceeds u32"))
}

/// The iteration order of `set(items)` in CPython 3.8 and later, for small
/// nonnegative int pairs: SGLang picks the first of equally distorted grids in
/// this order, and `(n, n)` ties `(n + 1, n + 1)` whenever both fit.
fn cpython_set_order(items: [(u64, u64); 4]) -> impl Iterator<Item = (u64, u64)> {
    const PRIME_1: u64 = 11_400_714_785_074_694_791;
    const PRIME_2: u64 = 14_029_467_366_897_019_727;
    const PRIME_5: u64 = 2_870_177_450_012_600_261;
    // `tuplehash` over two ints, whose hash is the int itself below 2**61 - 1.
    let hash = |(a, b): (u64, u64)| {
        let mut acc = PRIME_5;
        for lane in [a, b] {
            acc = acc.wrapping_add(lane.wrapping_mul(PRIME_2)).rotate_left(31);
            acc = acc.wrapping_mul(PRIME_1);
        }
        match acc.wrapping_add(2 ^ PRIME_5 ^ 3_527_539) {
            u64::MAX => 1_546_275_796,
            acc => acc,
        }
    };
    // A fresh set has 8 slots; 4 keys stay below its resize threshold. With
    // 8 slots `set_add_entry` never probes linearly, only by perturbation.
    let mut table: [Option<(u64, u64)>; 8] = [None; 8];
    for item in items {
        if table.contains(&Some(item)) {
            continue;
        }
        let mut perturb = hash(item);
        let mut slot = (perturb & 7) as usize;
        while table[slot].is_some() {
            perturb >>= 5;
            slot = (slot
                .wrapping_mul(5)
                .wrapping_add(1)
                .wrapping_add(perturb as usize))
                & 7;
        }
        table[slot] = Some(item);
    }
    table.into_iter().flatten()
}

impl MmFamilyProcessor for MuseSparkProcessor {
    fn decode_image(&self, data: &[u8], limits: &DecodeLimits) -> Result<DecodedMedia> {
        decode_rgb_image(data, limits, self.spec.exif_transpose)
    }

    fn engine_fields(&self, item: ProcessedItem) -> Result<Vec<EngineField>> {
        use crate::engine_fields::{batched, flat, ints, scalar};
        let mut values = item.feature;
        let numel = values.shape.iter().product::<usize>();
        let shape = std::mem::replace(&mut values.shape, vec![numel]);
        let tokens = item.feature_token_count;
        match item.modality {
            Modality::Audio => Ok(vec![
                batched("audio_sample_counts", true, scalar(numel)),
                batched("audio_token_counts", true, scalar(tokens)),
                flat("input_features", false, values),
            ]),
            Modality::Image => {
                let [_, height, width] = shape[..] else {
                    return Err(MmError::internal("muse_spark image is not CHW"));
                };
                let target = vec![height as i64, width as i64];
                Ok(vec![
                    batched("image_patch_counts", true, scalar(tokens)),
                    batched("image_pixel_counts", true, scalar(numel)),
                    batched("image_target_hw", true, ints(target)),
                    flat("images", false, values),
                ])
            }
            Modality::Video => {
                let [frames, _, height, width] = shape[..] else {
                    return Err(MmError::internal("muse_spark video is not TCHW"));
                };
                let target = vec![height as i64, width as i64];
                Ok(vec![
                    batched("video_frame_counts", true, scalar(frames)),
                    batched("video_target_hw", true, ints(target)),
                    flat("videos", false, values),
                ])
            }
        }
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities::new(true, self.video.is_some(), self.audio.is_some())
    }

    /// An image's span, `tokens + 2`: the `<|image_start|>` and `<|image_end|>`
    /// around one `<|patch|>` per cell; an audio's likewise. A video's depends
    /// on its frame rate.
    fn num_media_tokens(&self, media: &MediaMetadata) -> Result<usize> {
        (self.metadata_tokens(media)?.checked_add(2))
            .ok_or_else(|| MmError::limit_exceeded("muse_spark: media token count exceeds usize"))
    }

    fn layout_from_metadata(
        &self,
        input_ids: &[i32],
        media: &[MediaMetadata],
    ) -> Result<TokenLayout> {
        let fills = (media.iter())
            .map(|item| {
                let tokens = self.metadata_tokens(item)?;
                Ok(match item {
                    MediaMetadata::Audio { .. } => Fill::Audio { tokens },
                    _ => Fill::Image { tokens },
                })
            })
            .collect::<Result<Vec<_>>>()?;
        self.expand(input_ids, &fills, &NoText)
    }

    fn process_item(&self, media: &DecodedMedia) -> Result<ProcessedItem> {
        match media {
            DecodedMedia::Image { rgb, height, width } => self.process_image(rgb, *height, *width),
            DecodedMedia::Video {
                rgb,
                height,
                width,
                frame_indices,
                fps,
            } => self.process_video(rgb, (*height, *width), frame_indices, *fps),
            DecodedMedia::Audio {
                samples,
                sample_rate,
                channels,
            } => self.process_audio(samples, *sample_rate, *channels),
            _ => Err(MmError::unsupported(
                "muse_spark: expects an RGB image, a video or PCM audio",
            )),
        }
    }

    fn placeholder_modalities(&self, input_ids: &[i32]) -> Result<Vec<Modality>> {
        Ok((self.slots(input_ids)?.iter())
            .map(|slot| slot.modality)
            .collect())
    }

    fn layout(&self, input_ids: &[i32], items: &[ProcessedItem]) -> Result<TokenLayout> {
        self.layout_with_text(input_ids, items, &NoText)
    }

    fn layout_with_text(
        &self,
        input_ids: &[i32],
        items: &[ProcessedItem],
        text: &dyn TextEncoder,
    ) -> Result<TokenLayout> {
        let fills = (items.iter())
            .map(|item| match (&item.modality, &item.geometry) {
                (Modality::Video, Some(Geometry::TimedGrid { grid, timestamps })) => {
                    Ok(Fill::Video {
                        tokens: grid[1] as usize * grid[2] as usize,
                        timestamps,
                    })
                }
                (Modality::Image, _) => Ok(Fill::Image {
                    tokens: item.feature_token_count,
                }),
                (Modality::Audio, _) => Ok(Fill::Audio {
                    tokens: item.feature_token_count,
                }),
                _ => Err(MmError::invalid_input(
                    "muse_spark: an item is neither an image, a processed video nor audio",
                )),
            })
            .collect::<Result<Vec<_>>>()?;
        self.expand(input_ids, &fills, text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4, as SGLang resolves it.
    fn spec() -> MuseSparkSpec {
        MuseSparkSpec {
            image_token_id: 200_092,
            image_start_token_id: 200_080,
            image_end_token_id: 200_081,
            patch_size: 14,
            merge_size: 2,
            min_image_tokens: 1,
            max_image_tokens: 4096,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
            exif_transpose: false,
        }
    }

    /// `spec` with the checkpoint's video and audio values.
    fn omni() -> MuseSparkOmniSpec {
        MuseSparkOmniSpec {
            image: spec(),
            video: Some(MuseSparkVideoSpec {
                video_token_id: 200_091,
                video_start_token_id: 200_082,
                video_end_token_id: 200_083,
                frame_separator_token_id: 200_087,
                patch_temporal: 2,
                sampling_fps: Some(2.0),
                max_frames: 600,
                max_tokens_per_frame: 256,
                timestamp_format: "Time: {timestamp:.2f}s".to_owned(),
            }),
            audio: Some(MuseSparkAudioSpec {
                audio_token_id: 200_038,
                audio_start_token_id: 201_463,
                audio_end_token_id: 201_464,
                samples_per_token: 1920,
            }),
        }
    }

    #[test]
    fn rejects_invalid_specs() {
        let invalid = |edit: fn(&mut MuseSparkSpec)| {
            let mut spec = spec();
            edit(&mut spec);
            assert!(matches!(
                MuseSparkProcessor::new(spec),
                Err(MmError::InvalidInput { .. })
            ));
        };
        invalid(|spec| spec.patch_size = 0);
        invalid(|spec| spec.merge_size = u32::MAX);
        invalid(|spec| spec.min_image_tokens = 0);
        invalid(|spec| spec.min_image_tokens = 4097);
        invalid(|spec| spec.image_token_id = -1);
        invalid(|spec| spec.image_start_token_id = 200_092);
        invalid(|spec| spec.image_end_token_id = 200_080);
        invalid(|spec| spec.image_std[1] = 0.0);
        invalid(|spec| spec.image_mean[0] = f32::NAN);
        let audio = omni().audio.unwrap();
        for audio in [
            MuseSparkAudioSpec {
                audio_token_id: 200_092,
                ..audio.clone()
            },
            MuseSparkAudioSpec {
                samples_per_token: 0,
                ..audio
            },
        ] {
            let spec = MuseSparkOmniSpec {
                audio: Some(audio),
                ..omni()
            };
            assert!(matches!(
                MuseSparkProcessor::omni(spec),
                Err(MmError::InvalidInput { .. })
            ));
        }
    }

    /// `list(set(itertools.product((fh, fh + 1), (fw, fw + 1))))` in CPython 3.12.
    #[test]
    fn set_order_matches_cpython() {
        let product = |h: u64, w: u64| [(h, w), (h, w + 1), (h + 1, w), (h + 1, w + 1)];
        assert_eq!(
            cpython_set_order(product(1, 1)).collect::<Vec<_>>(),
            [(1, 1), (1, 2), (2, 1), (2, 2)]
        );
        assert_eq!(
            cpython_set_order(product(2, 2)).collect::<Vec<_>>(),
            [(2, 3), (3, 2), (3, 3), (2, 2)]
        );
        assert!(cpython_set_order([(5, 7); 4]).eq([(5, 7)]));
    }

    const START: i32 = 200_080;
    const END: i32 = 200_081;
    const PATCH: i32 = 200_092;

    /// SGLang keeps a span the prompt already holds when its patch run is the
    /// image's, beside a lone placeholder, and refuses any other span.
    #[test]
    fn keeps_an_expanded_span_of_the_image_length() {
        let family = MuseSparkProcessor::omni(omni()).unwrap();
        // A 1x2 grid: 2 tokens.
        let image = MediaMetadata::Image {
            width: 56,
            height: 28,
        };
        let ids = [9, START, PATCH, PATCH, END, 10, PATCH, 11];
        let layout = family.layout_from_metadata(&ids, &[image, image]).unwrap();
        let expanded =
            crate::token_layout::apply_layout(&ids, &layout, &[2, 2], usize::MAX).unwrap();
        assert_eq!(
            expanded.input_ids,
            [
                9, START, PATCH, PATCH, END, 10, START, PATCH, PATCH, END, 11
            ]
        );
        assert_eq!(expanded.feature_ranges.concat(), [2..4, 7..9]);
        assert_eq!(
            expanded
                .feature_ranges
                .iter()
                .map(Vec::len)
                .collect::<Vec<_>>(),
            [1, 1]
        );
        for ids in [
            vec![9, START, PATCH, END],
            vec![9, START, PATCH, PATCH, PATCH, END],
            vec![9, START, PATCH, 5, PATCH, END],
            vec![9, START, PATCH, PATCH],
            vec![9, START, PATCH, PATCH, END, PATCH],
        ] {
            assert!(
                matches!(
                    family.layout_from_metadata(&ids, &[image]),
                    Err(MmError::InvalidInput { .. })
                ),
                "{ids:?}"
            );
        }
    }

    /// Places at the last id of a scan chunk, the first id of the next one,
    /// and the last id of a short tail.
    #[test]
    fn finds_places_across_scan_chunks() {
        let family = MuseSparkProcessor::omni(omni()).unwrap();
        let mut ids = vec![9; 130];
        ids[63] = PATCH;
        ids[64] = 200_091;
        ids[129] = 200_038;
        assert_eq!(
            family.placeholder_modalities(&ids).unwrap(),
            [Modality::Image, Modality::Video, Modality::Audio]
        );
    }

    /// Two 28x28 frames: one clip of one token at 0 s.
    fn one_clip(family: &MuseSparkProcessor) -> ProcessedItem {
        let media = DecodedMedia::Video {
            rgb: vec![128; 2 * 28 * 28 * 3],
            height: 28,
            width: 28,
            frame_indices: vec![0, 1],
            fps: 30.0,
        };
        family.process_item(&media).unwrap()
    }

    struct Digits;

    impl TextEncoder for Digits {
        fn encode(&self, text: &str) -> Result<Vec<i32>> {
            Ok(text.bytes().map(i32::from).collect())
        }
    }

    #[test]
    fn expands_a_video_and_keeps_its_expanded_span() {
        let family = MuseSparkProcessor::omni(omni()).unwrap();
        let item = one_clip(&family);
        assert_eq!(item.feature.shape, [2, 3, 28, 28]);
        let video = family.video.clone().unwrap();
        let (start, end, token) = (
            video.video_start_token_id,
            video.video_end_token_id,
            video.video_token_id,
        );
        let items = std::slice::from_ref(&item);
        let layout = family
            .layout_with_text(&[9, token], items, &Digits)
            .unwrap();
        let expanded =
            crate::token_layout::apply_layout(&[9, token], &layout, &[1], usize::MAX).unwrap();
        let mut want = vec![9, start];
        want.extend("Time: 0.00s".bytes().map(i32::from));
        want.extend([token, end]);
        assert_eq!(expanded.input_ids, want);
        let layout = family.layout_with_text(&want, items, &Digits).unwrap();
        let kept = crate::token_layout::apply_layout(&want, &layout, &[1], usize::MAX).unwrap();
        assert_eq!(kept.input_ids, want);
        assert_eq!(kept.feature_ranges, expanded.feature_ranges);
        // A span may not hold the other modality's feature token.
        assert!(matches!(
            family.layout_with_text(&[9, start, PATCH, token, end], items, &Digits),
            Err(MmError::InvalidInput { .. })
        ));
        assert!(family.layout(&[9, token], items).is_err());
    }

    #[test]
    fn expands_audio_and_keeps_its_expanded_span() {
        let family = MuseSparkProcessor::omni(omni()).unwrap();
        let audio = family.audio.clone().unwrap();
        let (start, end, token) = (
            audio.audio_start_token_id,
            audio.audio_end_token_id,
            audio.audio_token_id,
        );
        let pcm = |frames: usize, sample_rate| DecodedMedia::Audio {
            samples: (0..2 * frames).map(|i| i as f32).collect(),
            sample_rate,
            channels: 2,
        };
        let item = family.process_item(&pcm(1921, 24_000)).unwrap();
        assert_eq!(item.feature.shape, [1921]);
        assert_eq!(item.feature_token_count, 2);
        let TensorData::F32(waveform) = &item.feature.data else {
            panic!("audio is f32");
        };
        assert_eq!(waveform[..2], [0.5, 2.5]);
        let audio_metadata = MediaMetadata::Audio {
            num_samples: 1921,
            sample_rate: 24_000,
        };
        assert_eq!(family.num_media_tokens(&audio_metadata).unwrap(), 4);
        let items = std::slice::from_ref(&item);
        let layout = family.layout(&[9, token], items).unwrap();
        let expanded =
            crate::token_layout::apply_layout(&[9, token], &layout, &[2], usize::MAX).unwrap();
        let want = vec![9, start, token, token, end];
        assert_eq!(expanded.input_ids, want);
        let layout = family.layout(&want, items).unwrap();
        let kept = crate::token_layout::apply_layout(&want, &layout, &[2], usize::MAX).unwrap();
        assert_eq!(kept.input_ids, want);
        assert_eq!(kept.feature_ranges, expanded.feature_ranges);
        for span in [
            vec![9, start, token, end],
            vec![9, start, PATCH, token, token, end],
        ] {
            assert!(family.layout(&span, items).is_err(), "{span:?}");
        }
        assert!(family.process_item(&pcm(1921, 16_000)).is_err());
        assert!(family.process_item(&pcm(0, 24_000)).is_err());
        let surround = DecodedMedia::Audio {
            samples: vec![0.0; 5],
            sample_rate: 24_000,
            channels: 5,
        };
        assert!(family.process_item(&surround).is_err());
    }

    #[test]
    fn zero_sampling_fps_keeps_every_frame() {
        let video = MuseSparkVideoSpec {
            sampling_fps: Some(0.0),
            ..omni().video.unwrap()
        };
        assert_eq!(
            video.frame_indices(10, 30.0).unwrap(),
            Vec::from_iter(0..10)
        );
    }

    #[test]
    fn picks_frames_as_torch_fused_linspace() {
        let frames = omni().video.unwrap().frame_indices(25_339, 23.976).unwrap();
        assert_eq!(frames.len(), 600);
        assert_eq!(frames[396], 16_750);
    }

    #[test]
    fn formats_timestamps_as_python() {
        let format = |template: &str, seconds: f64| {
            TimestampFormat::parse(template).map(|format| format.format(seconds))
        };
        assert_eq!(
            format("Time: {timestamp:.2f}s", 1.5).as_deref(),
            Some("Time: 1.50s")
        );
        assert_eq!(
            format("Time: {s:.1f}s", 0.25).as_deref(),
            Some("Time: 0.2s")
        );
        assert_eq!(format("{{at}} {s:.0f}", 2.5).as_deref(), Some("{at} 2"));
        assert_eq!(
            format("{s:.1f} ({timestamp:.2f})", 2.5).as_deref(),
            Some("2.5 (2.50)")
        );
        assert_eq!(format("no time", 2.5).as_deref(), Some("no time"));
        for template in [
            "{timestamp}",
            "{x:.2f}",
            "{s:.f}",
            "a}b",
            "{s:.2f",
            "{s:.65536f}",
        ] {
            assert!(format(template, 1.0).is_none(), "{template}");
        }
    }
}
