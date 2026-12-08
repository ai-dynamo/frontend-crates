// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Nemotron Shortcut videos. The chat template writes one `<nemo:video>` per
//! video; it expands to a header, then one line and one image block per
//! tubelet of `temporal_patch_size` frames:
//!
//! ```text
//! This is a video:
//! Frame 1 sampled at 0.25 seconds and frame 2 sampled at 0.75 seconds: <block>
//! Frame 3 sampled at 1.25 seconds and frame 4 sampled at 1.75 seconds: <block>
//! ```
//!
//! Each block is an image's row layout at `frame_size` x `frame_size`. A frame
//! count that is not a multiple of the tubelet repeats the last frame and its
//! timestamp. Each text span between blocks encodes alone.
//!
//! With EVS (`pruning_rate` above 0), the prompt keeps only the first
//! `max(rows * cols, rows * cols * tubelets * (1 - rate))` image ids, in prompt
//! order; every break, end and text id stays. The engine prunes the features
//! to that count.
//!
//! The host samples frames. [`training_frames`] is the model's training rule.
//! Through [`MmFamilyProcessor::process_item`](crate::processor::MmFamilyProcessor),
//! a video's timestamps are `frame_index / fps`, vLLM's default labels.

use super::NemotronShortcutProcessor;
use crate::processor::{
    ExpansionPart, Geometry, Modality, ProcessedItem, Tensor, TensorData, TextEncoder,
};
use crate::{MmError, Result};

/// Video parameters of a [`super::NemotronShortcutSpec`].
#[derive(Clone, Debug, PartialEq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NemotronShortcutVideoSpec {
    /// `<nemo:video>`: the chat template's video placeholder.
    pub video_token_id: i32,
    /// Frames per tubelet: the processor's `video_temporal_patch_size`.
    pub temporal_patch_size: u32,
    /// Side, in pixels, of the square every frame resizes to.
    pub frame_size: u32,
    /// The EVS rate in `[0, 1)`; 0 keeps every image id.
    #[serde(default)]
    pub pruning_rate: f64,
}

/// The training frame rule's knobs: the HF processor's `sample_video_frames`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameRule {
    pub max_frames: u32,
    pub min_frames: u32,
    /// Sampling rate in frames per second.
    pub fps: f64,
}

impl Default for FrameRule {
    fn default() -> Self {
        Self {
            max_frames: 64,
            min_frames: 8,
            fps: 2.0,
        }
    }
}

/// HF `Nemotron4Processor.sample_video_frames`: each sampled frame's source
/// index and time label in seconds, in time order. An index can repeat.
pub fn training_frames(
    num_source_frames: u64,
    fps: f64,
    rule: FrameRule,
    temporal_patch_size: u32,
) -> Result<(Vec<u64>, Vec<f64>)> {
    let t = u64::from(temporal_patch_size);
    let (max, min) = (u64::from(rule.max_frames), u64::from(rule.min_frames));
    let positive = |x: f64| x.is_finite() && x > 0.0;
    if num_source_frames < 1 || !positive(fps) || !positive(rule.fps) {
        return Err(MmError::invalid_input(
            "nemotron_shortcut: frame sampling needs frames, a known fps and a positive rate",
        ));
    }
    if min < 1 || t < 1 || max < t {
        return Err(MmError::invalid_input(
            "nemotron_shortcut: frame sampling needs min_frames >= 1 and \
             max_frames >= temporal_patch_size >= 1",
        ));
    }
    let duration = num_source_frames as f64 / fps;
    let mut count = if num_source_frames < min {
        num_source_frames.min(max)
    } else {
        ((rule.fps * duration) as u64).max(min).min(max)
    };
    if count % t != 0 {
        let down = count / t * t;
        count = if down + t <= num_source_frames && down + t <= max {
            down + t
        } else {
            down.max(t)
        };
    }
    // torch float32, as training computes the times.
    let segment = ((duration - 1.0) / count as f64) as f32;
    let times: Vec<f64> = (0..count)
        .map(|i| f64::from(segment * (i as f32 + 0.5)))
        .collect();
    let last = (num_source_frames - 1) as f64;
    let indices = (times.iter())
        .map(|time| (time * fps).floor().clamp(0.0, last) as u64)
        .collect();
    Ok((indices, times))
}

impl NemotronShortcutProcessor {
    pub(super) fn video_spec(&self) -> Result<&NemotronShortcutVideoSpec> {
        (self.spec.video.as_ref())
            .ok_or_else(|| MmError::unsupported("nemotron_shortcut: this spec has no video"))
    }

    /// `(rows, cols)` of each frame's block.
    fn frame_grid(&self) -> Result<(u32, u32)> {
        let side = self.video_spec()?.frame_size / self.patch;
        Ok((side, side))
    }

    /// The image ids that a video of `tubelets` tubelets keeps in the prompt.
    fn kept_features(&self, tubelets: usize) -> Result<usize> {
        let (rows, cols) = self.frame_grid()?;
        let per_block = rows as usize * cols as usize;
        let rate = self.video_spec()?.pruning_rate;
        Ok(if rate > 0.0 {
            ((per_block * tubelets) as f64 * (1.0 - rate)) as usize
        } else {
            per_block * tubelets
        }
        .max(per_block))
    }

    /// The prompt expansion of one video with these frame timestamps.
    pub fn video_expansion(
        &self,
        timestamps: &[f64],
        text: &dyn TextEncoder,
    ) -> Result<Vec<ExpansionPart>> {
        let video = self.video_spec()?;
        let t = video.temporal_patch_size as usize;
        let Some(&last) = timestamps.last() else {
            return Err(MmError::invalid_input(
                "nemotron_shortcut: a video needs frames",
            ));
        };
        let mut padded = timestamps.to_vec();
        padded.resize(timestamps.len().div_ceil(t) * t, last);
        let tubelets = padded.len() / t;
        let (rows, cols) = self.frame_grid()?;
        let mut kept = self.kept_features(tubelets)?;
        let spec = &self.spec;
        let mut parts = Vec::new();
        for (block, frames) in padded.chunks_exact(t).enumerate() {
            let labels: Vec<String> = (frames.iter().enumerate())
                .map(|(j, time)| {
                    let word = if j == 0 { "Frame" } else { "frame" };
                    format!("{word} {} sampled at {time:.2} seconds", block * t + j + 1)
                })
                .collect();
            let head = if block == 0 {
                "This is a video:\n"
            } else {
                "\n"
            };
            parts.push(ExpansionPart::Literal(
                text.encode(&format!("{head}{}: ", labels.join(" and ")))?,
            ));
            for row in 1..=rows {
                let n = kept.min(cols as usize);
                kept -= n;
                if n > 0 {
                    parts.push(ExpansionPart::Feature {
                        id: spec.image_token_id,
                        n,
                    });
                }
                let close = if row == rows {
                    spec.image_end_token_id
                } else {
                    spec.image_break_token_id
                };
                parts.push(ExpansionPart::Literal(vec![close]));
            }
        }
        parts.push(ExpansionPart::Literal(text.encode("\n")?));
        Ok(parts)
    }

    /// One video's pixels: `[frames, 3, frame_size, frame_size]` f32, padded
    /// with the last frame to whole tubelets. `timestamps` label the frames.
    pub fn process_video(
        &self,
        rgb: &[u8],
        (height, width): (usize, usize),
        timestamps: &[f64],
    ) -> Result<ProcessedItem> {
        let video = self.video_spec()?;
        let frame_len = height.checked_mul(width).and_then(|n| n.checked_mul(3));
        let frames = timestamps.len();
        if frames == 0
            || frame_len.is_none_or(|n| n == 0 || n.checked_mul(frames) != Some(rgb.len()))
        {
            return Err(MmError::invalid_input(
                "nemotron_shortcut: video buffer does not match its frames and dimensions",
            ));
        }
        let t = video.temporal_patch_size as usize;
        let padded = frames.div_ceil(t) * t;
        let side = video.frame_size as usize;
        let (rows, cols) = self.frame_grid()?;
        let mut feature = Vec::new();
        for frame in rgb.chunks_exact(frame_len.unwrap_or_default()) {
            feature.extend(self.pixels(frame, height, width, side, side)?);
        }
        let frame = 3 * side * side;
        for _ in frames..padded {
            feature.extend_from_within(feature.len() - frame..);
        }
        let mut labels = timestamps.to_vec();
        labels.resize(padded, timestamps[frames - 1]);
        Ok(ProcessedItem {
            modality: Modality::Video,
            feature_token_count: self.kept_features(padded / t)?,
            feature: Tensor {
                shape: vec![padded, 3, side, side],
                data: TensorData::F32(feature),
            },
            aux: Vec::new(),
            geometry: Some(Geometry::TimedGrid {
                grid: [(padded / t) as u32, rows, cols],
                timestamps: labels,
            }),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn training_frames_refuse_unknown_rates() {
        assert!(training_frames(0, 30.0, FrameRule::default(), 2).is_err());
        assert!(training_frames(10, 0.0, FrameRule::default(), 2).is_err());
    }
}
