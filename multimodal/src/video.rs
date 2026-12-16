// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-request video options: frame sampling and pixel budgets.
//!
//! The sampling options are the request keys `fps`, `max_frames` and
//! `num_frames`. The pixel budgets (`total_pixels`, `max_pixels_per_frame`)
//! are specific to this crate. The HF Qwen3-VL video processor takes `size`
//! (`shortest_edge` / `longest_edge`) and `max_video_tokens` instead.
//! See [`VideoPixelBudget`] for how the two map. A router deserializes each
//! namespace into [`VideoOptions`] and [`VideoPixelBudget`]; the crate turns
//! them into a frame count ([`resolve_num_frames`]) and, per model family, a
//! target frame size (`Qwen3VlVideo::resize`, which takes the model's bounds
//! from its video processor config).
//!
//! Nothing here decodes video. It is the arithmetic a decoder and a resizer
//! must agree on, kept pure so every consumer gets the same answer.

use crate::{MmError, Result};

pub mod sample;

/// Frame-sampling options (`media_io_kwargs.video`).
///
/// Unknown keys are ignored: the namespace is shared with the engine's own
/// loader options (`do_sample_frames`, `size`, `max_pixels`, ...), so a router
/// can deserialize the whole map. A misspelled key is therefore not an error.
///
/// Either `fps` (optionally capped by `max_frames`) or `num_frames`, as in
/// Dynamo's video decoder: `num_frames` with `fps` or `max_frames` is
/// rejected. With none set, every frame is requested.
///
/// Each field defaults to unset (`None`): all frames, at the source frame
/// rate. A literal `-1` in the request is accepted and read as unset.
/// Parity reference: vLLM's `media_io_kwargs.video`, which spells unset `-1`
/// and also accepts `fps` with `num_frames`.
/// Deserialization runs [`VideoOptions::validate`], so options that fail it
/// never deserialize.
#[derive(Clone, Debug, Default, PartialEq, serde::Deserialize)]
#[serde(try_from = "RawVideoOptions")]
pub struct VideoOptions {
    /// Sample this many frames per second of video.
    pub fps: Option<f64>,
    /// Upper bound on the number of frames sampled by `fps`.
    pub max_frames: Option<u64>,
    /// Sample exactly this many frames, evenly spaced.
    pub num_frames: Option<u64>,
}

/// The wire form of [`VideoOptions`], before validation.
#[derive(serde::Deserialize)]
struct RawVideoOptions {
    #[serde(default, deserialize_with = "unset_if_minus_one_f64")]
    fps: Option<f64>,
    #[serde(default, deserialize_with = "unset_if_minus_one_u64")]
    max_frames: Option<u64>,
    #[serde(default, deserialize_with = "unset_if_minus_one_u64")]
    num_frames: Option<u64>,
}

impl TryFrom<RawVideoOptions> for VideoOptions {
    type Error = MmError;

    fn try_from(raw: RawVideoOptions) -> Result<Self> {
        let options = Self {
            fps: raw.fps,
            max_frames: raw.max_frames,
            num_frames: raw.num_frames,
        };
        options.validate()?;
        Ok(options)
    }
}

/// `-1` and JSON `null` as unset; any other negative count is an error.
fn unset_if_minus_one_u64<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Option<u64>, D::Error> {
    use serde::de::Error;
    match <Option<i64> as serde::Deserialize>::deserialize(deserializer)? {
        None | Some(-1) => Ok(None),
        Some(n) => u64::try_from(n)
            .map(Some)
            .map_err(|_| D::Error::custom(format!("expected a frame count or -1, got {n}"))),
    }
}

/// `-1` and JSON `null` as unset; [`VideoOptions::validate`] checks the
/// other values.
fn unset_if_minus_one_f64<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Option<f64>, D::Error> {
    let value = <Option<f64> as serde::Deserialize>::deserialize(deserializer)?;
    Ok(value.filter(|v| *v != -1.0))
}

/// Per-request pixel budgets, both optional. These keys are specific to this
/// crate. A router removes them before it forwards a request to an engine
/// that does not read them. Their HF Qwen3-VL equivalents:
///
/// * `total_pixels`: the video processor's `size["longest_edge"]` (named
///   after qwen-vl-utils' per-video `total_pixels`).
/// * `max_pixels_per_frame`: `max_video_tokens * (patch_size * merge_size)^2`,
///   applied as HF does with `cap_pixels_per_frame=True`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
pub struct VideoPixelBudget {
    /// Budget for the whole clip: all sampled frames share it, so more frames
    /// mean smaller frames. It can only lower the model's clip maximum, never
    /// raise it.
    #[serde(default)]
    pub total_pixels: Option<usize>,
    /// Cap on one frame's pixels. A frame also never gets more than its even
    /// share of the clip budget, and never less than `1.05 * min_pixels`, so
    /// the cap is exceeded when it is below that floor. The clip as a whole
    /// still stays within the model's maximum.
    #[serde(default)]
    pub max_pixels_per_frame: Option<usize>,
}

impl VideoOptions {
    /// Reject `num_frames` combined with `fps` or `max_frames`, and
    /// non-positive or non-finite values, before they reach a decoder.
    pub fn validate(&self) -> Result<()> {
        if self.fps.is_some() && self.num_frames.is_some() {
            return Err(MmError::invalid_input(
                "fps and num_frames cannot be specified at the same time",
            ));
        }
        if self.max_frames.is_some() && self.num_frames.is_some() {
            return Err(MmError::invalid_input(
                "max_frames and num_frames cannot be specified at the same time",
            ));
        }
        if let Some(fps) = self.fps
            && !(fps.is_finite() && fps > 0.0)
        {
            return Err(MmError::invalid_input(format!(
                "video fps must be a positive finite number, got {fps}"
            )));
        }
        if self.max_frames == Some(0) || self.num_frames == Some(0) {
            return Err(MmError::invalid_input(
                "video max_frames and num_frames must be at least 1",
            ));
        }
        Ok(())
    }
}

impl VideoPixelBudget {
    pub fn validate(&self) -> Result<()> {
        if self.total_pixels == Some(0) || self.max_pixels_per_frame == Some(0) {
            return Err(MmError::invalid_input(
                "video total_pixels and max_pixels_per_frame must be at least 1",
            ));
        }
        Ok(())
    }
}

/// The feature tokens that EVS keeps of a video of `groups` frame groups, each
/// of `per_group` tokens, at pruning rate `rate`: vLLM's
/// `compute_retained_tokens_count`. It never keeps less than one whole group.
pub(crate) fn evs_retained_tokens(per_group: u64, groups: u64, rate: f64) -> u64 {
    ((per_group.saturating_mul(groups) as f64 * (1.0 - rate)) as u64).max(per_group)
}

/// How many frames to sample from a video of `duration_secs` seconds holding
/// `total_frames` frames.
///
/// `fps` gives `trunc(duration * fps)`, `num_frames` gives itself, and with
/// neither every frame is requested. The result is capped by `max_frames` and
/// is at least 1. Asking for more frames than the video holds is an error
/// rather than a silent clamp, so a caller notices a mismatched `fps`.
pub fn resolve_num_frames(
    options: &VideoOptions,
    duration_secs: f64,
    total_frames: u64,
) -> Result<u64> {
    options.validate()?;
    if total_frames == 0 {
        return Err(MmError::invalid_input("video has no frames"));
    }
    let requested = match options.fps {
        Some(fps) => {
            if !(duration_secs.is_finite() && duration_secs > 0.0) {
                return Err(MmError::invalid_input(
                    "video duration is required to sample by fps",
                ));
            }
            // Truncation matches the decoder this mirrors; the cast saturates.
            (duration_secs * fps) as u64
        }
        None => options.num_frames.unwrap_or(total_frames),
    };
    let requested = requested
        .min(options.max_frames.unwrap_or(requested))
        .max(1);
    if requested > total_frames {
        return Err(MmError::invalid_input(format!(
            "cannot sample {requested} frames from a video with {total_frames}"
        )));
    }
    Ok(requested)
}

/// The source frame of each sampled frame, from its timestamp:
/// `round(timestamp * source_fps)`, ties to even. This is how Dynamo's router
/// turns the sampled timestamps a decoder reports back into the frame indices
/// a model's video processor works from (`VideoRoutingInput::frame_indices`),
/// with its checks.
///
/// `timestamps` are seconds from the source's first frame (for a decoder's
/// player times, less the start time), in presentation order, and
/// `source_fps` the rate they are counted at. A caller that chose its frames
/// by index already has the indices; this is for one that holds only the
/// times.
///
/// Errors ([`MmError::InvalidInput`]): no timestamps, a `source_fps` that is
/// not positive and finite, a timestamp that is not finite, is negative or
/// is less than the one before, or an index above 2^64 (2^64 itself becomes
/// `u64::MAX`, as in Dynamo).
pub fn source_frame_indices(timestamps: &[f64], source_fps: f64) -> Result<Vec<u64>> {
    if timestamps.is_empty() {
        return Err(MmError::invalid_input(
            "a video needs at least one sampled frame",
        ));
    }
    if !(source_fps.is_finite() && source_fps > 0.0) {
        return Err(MmError::invalid_input(
            "video source fps must be finite and positive",
        ));
    }
    if !timestamps.iter().all(|t| t.is_finite() && *t >= 0.0) {
        return Err(MmError::invalid_input(
            "sampled timestamps must be finite and non-negative",
        ));
    }
    if !timestamps.windows(2).all(|pair| pair[0] <= pair[1]) {
        return Err(MmError::invalid_input(
            "sampled timestamps must be non-decreasing",
        ));
    }
    timestamps
        .iter()
        .map(|timestamp| {
            let index = (timestamp * source_fps).round_ties_even();
            if index > u64::MAX as f64 {
                return Err(MmError::invalid_input(
                    "sampled frame index is out of range",
                ));
            }
            Ok(index as u64)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_frame_indices_round_ties_to_even() {
        let indices = |timestamps: &[f64], fps| source_frame_indices(timestamps, fps);
        // Dynamo's `timestamp_frame_indices_use_ties_to_even_like_worker`:
        // 1.25 s at 2 fps is frame 2.5, which rounds to frame 2.
        assert_eq!(indices(&[1.25, 1.25], 2.0).unwrap(), [2, 2]);
        // 0.25 s is frame 0.5 (to 0), 0.75 s frame 1.5 (to 2); `f64::round`
        // would give 1 and 2.
        assert_eq!(indices(&[0.25, 0.75, 1.75], 2.0).unwrap(), [0, 2, 4]);
        assert_eq!(indices(&[0.0, 1.5, 2.5], 2.0).unwrap(), [0, 3, 5]);
        assert_eq!(indices(&[0.0, 0.5, 1.0], 29.97).unwrap(), [0, 15, 30]);
        // The largest indices. As in Dynamo, 2^64 itself (`u64::MAX as f64`)
        // passes the range check and saturates; the next float is refused.
        let below = 18_446_744_073_709_549_568.0;
        assert_eq!(indices(&[below], 1.0).unwrap(), [u64::MAX - 2047]);
        let two_to_64 = 18_446_744_073_709_551_616.0;
        assert_eq!(indices(&[two_to_64], 1.0).unwrap(), [u64::MAX]);
        for (timestamps, fps) in [
            (&[][..], 2.0),
            (&[0.0], 0.0),
            (&[0.0], -1.0),
            (&[0.0], f64::NAN),
            (&[0.0], f64::INFINITY),
            (&[-0.5], 2.0),
            (&[f64::NAN], 2.0),
            (&[f64::INFINITY], 2.0),
            // Dynamo's `rejects_non_monotonic_timestamps`.
            (&[0.0, 2.0, 1.0, 3.0], 1.0),
            (&[1e300], 1e300),
            (&[18_446_744_073_709_555_712.0], 1.0),
        ] {
            let r = indices(timestamps, fps);
            assert!(
                matches!(r, Err(MmError::InvalidInput { .. })),
                "{timestamps:?} at {fps}: {r:?}"
            );
        }
    }

    fn opts(fps: Option<f64>, max_frames: Option<u64>, num_frames: Option<u64>) -> VideoOptions {
        VideoOptions {
            fps,
            max_frames,
            num_frames,
        }
    }

    #[test]
    fn fps_truncates_duration_times_fps() {
        // 10 s at 2 fps -> 20; 3.9 s at 2 fps -> trunc(7.8) = 7.
        assert_eq!(
            resolve_num_frames(&opts(Some(2.0), None, None), 10.0, 300).unwrap(),
            20
        );
        assert_eq!(
            resolve_num_frames(&opts(Some(2.0), None, None), 3.9, 300).unwrap(),
            7
        );
    }

    #[test]
    fn num_frames_with_fps_or_max_frames_is_rejected() {
        // As Dynamo's video decoder does, whether built in code or deserialized.
        for (o, json) in [
            (
                opts(Some(1.0), None, Some(50)),
                r#"{"fps": 1, "num_frames": 50}"#,
            ),
            (
                opts(None, Some(5), Some(8)),
                r#"{"max_frames": 5, "num_frames": 8}"#,
            ),
        ] {
            assert!(resolve_num_frames(&o, 10.0, 300).is_err(), "{o:?}");
            assert!(
                serde_json::from_str::<VideoOptions>(json).is_err(),
                "{json}"
            );
        }
    }

    #[test]
    fn num_frames_then_all_frames() {
        assert_eq!(
            resolve_num_frames(&opts(None, None, Some(8)), 10.0, 300).unwrap(),
            8
        );
        assert_eq!(
            resolve_num_frames(&opts(None, None, None), 10.0, 300).unwrap(),
            300
        );
    }

    #[test]
    fn max_frames_caps_fps_and_all_frames() {
        assert_eq!(
            resolve_num_frames(&opts(Some(2.0), Some(5), None), 10.0, 300).unwrap(),
            5
        );
        assert_eq!(
            resolve_num_frames(&opts(None, Some(5), None), 10.0, 300).unwrap(),
            5
        );
    }

    #[test]
    fn at_least_one_frame() {
        // trunc(0.4 s * 1 fps) = 0, raised to 1.
        assert_eq!(
            resolve_num_frames(&opts(Some(1.0), None, None), 0.4, 300).unwrap(),
            1
        );
    }

    #[test]
    fn more_frames_than_the_video_holds_is_an_error() {
        assert!(resolve_num_frames(&opts(Some(60.0), None, None), 10.0, 300).is_err());
        assert!(resolve_num_frames(&opts(None, None, Some(301)), 10.0, 300).is_err());
        // A max_frames cap below the total makes the same request valid.
        assert_eq!(
            resolve_num_frames(&opts(Some(60.0), Some(300), None), 10.0, 300).unwrap(),
            300
        );
    }

    #[test]
    fn rejects_invalid_options() {
        for o in [
            opts(Some(0.0), None, None),
            opts(Some(-1.0), None, None),
            opts(Some(f64::NAN), None, None),
            opts(Some(f64::INFINITY), None, None),
            opts(None, Some(0), None),
            opts(None, None, Some(0)),
        ] {
            assert!(resolve_num_frames(&o, 10.0, 300).is_err(), "{o:?}");
        }
        assert!(resolve_num_frames(&opts(None, None, None), 10.0, 0).is_err());
        assert!(resolve_num_frames(&opts(Some(1.0), None, None), 0.0, 300).is_err());
    }

    #[test]
    fn deserializes_realistic_payloads_ignoring_engine_keys() {
        let o: VideoOptions = serde_json::from_str(
            r#"{"fps": 2, "max_frames": 32, "do_sample_frames": true, "max_duration": 60}"#,
        )
        .unwrap();
        assert_eq!(o, opts(Some(2.0), Some(32), None));
        let b: VideoPixelBudget = serde_json::from_str(
            r#"{"total_pixels": 16777216, "size": {"longest_edge": 1}, "max_pixels": 5}"#,
        )
        .unwrap();
        assert_eq!(b.total_pixels, Some(16_777_216));
        assert_eq!(b.max_pixels_per_frame, None);
    }

    #[test]
    fn vllm_minus_one_means_unset() {
        let o: VideoOptions =
            serde_json::from_str(r#"{"fps": -1, "num_frames": -1, "max_frames": -1}"#).unwrap();
        assert_eq!(o, VideoOptions::default());
        let o: VideoOptions = serde_json::from_str(r#"{"fps": -1.0, "num_frames": null}"#).unwrap();
        assert_eq!(o, VideoOptions::default());
        // Unset everywhere means every frame, as vLLM's -1 does.
        assert_eq!(resolve_num_frames(&o, 10.0, 300).unwrap(), 300);
        // A real value next to a -1 still counts.
        let o: VideoOptions = serde_json::from_str(r#"{"fps": 2, "num_frames": -1}"#).unwrap();
        assert_eq!(o, opts(Some(2.0), None, None));
    }

    #[test]
    fn other_negative_counts_are_errors() {
        for bad in [r#"{"num_frames": -2}"#, r#"{"max_frames": -5}"#] {
            assert!(serde_json::from_str::<VideoOptions>(bad).is_err(), "{bad}");
        }
        // Invalid values fail deserialization through `validate`.
        for bad in [r#"{"fps": -2}"#, r#"{"fps": 0}"#, r#"{"num_frames": 0}"#] {
            assert!(serde_json::from_str::<VideoOptions>(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn validate_is_public_and_rejects_zero_budgets() {
        assert!(opts(Some(0.0), None, None).validate().is_err());
        assert!(opts(Some(2.0), Some(8), None).validate().is_ok());
        let zero = VideoPixelBudget {
            total_pixels: Some(0),
            max_pixels_per_frame: None,
        };
        assert!(zero.validate().is_err());
        let zero = VideoPixelBudget {
            total_pixels: None,
            max_pixels_per_frame: Some(0),
        };
        assert!(zero.validate().is_err());
        assert!(VideoPixelBudget::default().validate().is_ok());
    }
}
