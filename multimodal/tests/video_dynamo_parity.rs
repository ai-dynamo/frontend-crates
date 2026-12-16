// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The frame selection of `ai-dynamo/dynamo`'s frontend video decoder, written
//! against this crate's public API, on Dynamo's own fixtures.
//!
//! Dynamo picks frames by time, not by index: it spreads target times over
//! the video track's duration and keeps, for each, the first frame at or after
//! it. It measures the duration from the video packets, uses the declared
//! frame rate, and reports times from the first frame. `select` below is that
//! rule (`get_target_times` and the decode loop of
//! `lib/frontend/preprocessor/src/media/decoders/video.rs` at 046c4ba8e555)
//! over [`Video::frame_times`], [`VideoInfo::video_duration`] and
//! [`VideoInfo::declared_fps`]; the tests check the values Dynamo's tests
//! state for the same files.
//!
//! Decodes on the CPU, so it needs libvpx and no GPU.

#![cfg(all(target_os = "linux", feature = "video-decode"))]

use dynamo_multimodal::MmError;
use dynamo_multimodal::video_decode::{
    RgbConversion, Video, VideoBackend, VideoCodec, VideoCodecs, VideoDecodeLimits, VideoInfo,
};

fn fixture(name: &str) -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/video_decode/dynamo")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// What Dynamo's frontend allows: VP8 and VP9, on the CPU.
fn limits() -> VideoDecodeLimits {
    let mut limits = VideoDecodeLimits::default();
    limits.codecs = VideoCodecs::only(&[VideoCodec::Vp8, VideoCodec::Vp9]);
    limits.backend = VideoBackend::Cpu;
    limits
}

/// Dynamo's `get_target_times`: `n` times from 0 to one frame (and 1 ms)
/// before the end, or the middle of that span for one frame. Dynamo holds
/// them as `f32` seconds.
fn target_times(n: u64, duration: f64, fps: f64) -> Vec<f64> {
    let last = (duration - 1.0 / fps - 0.001).max(0.0);
    if n == 1 {
        return vec![f64::from(last as f32 / 2.0)];
    }
    (0..n)
        .map(|i| f64::from(((i as f64 * last) / (n as f64 - 1.0)) as f32))
        .collect()
}

/// The frames Dynamo keeps: each frame's index and its time from the first
/// frame.
struct Selection {
    source_fps: f64,
    source_duration: f64,
    indices: Vec<u64>,
    timestamps: Vec<f64>,
}

fn select(video: &Video<'_>, info: &VideoInfo, num_frames: u64) -> Selection {
    // FFmpeg's `r_frame_rate` where the container declares it.
    let source_fps = info.declared_fps.unwrap_or(info.fps);
    let source_duration = info.video_duration;
    let targets = target_times(num_frames, source_duration, source_fps);
    let (mut indices, mut timestamps) = (Vec::new(), Vec::new());
    for (index, time) in video.frame_times().into_iter().enumerate() {
        let Some(target) = targets.get(indices.len()) else {
            break;
        };
        let time = time - info.start_time;
        if time >= *target {
            indices.push(index as u64);
            timestamps.push(time);
        }
    }
    Selection {
        source_fps,
        source_duration,
        indices,
        timestamps,
    }
}

fn assert_close(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{got:?}");
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < 0.01, "{got:?} != {want:?}");
    }
}

/// Dynamo's `test_get_target_times`.
#[test]
fn target_times_stop_a_frame_before_the_end() {
    let times = target_times(10, 10.0, 1.0);
    assert_eq!(times.len(), 10);
    assert_eq!(times[0], 0.0);
    assert!(times[9] > 8.0 && times[9] < 9.0, "{times:?}");
    assert_close(&target_times(1, 3.0, 2.0), &[1.2495]);
}

/// Dynamo's `test_decode_video_samples_relative_to_nonzero_stream_start`:
/// three of six frames, `[3, 224, 224, 3]`, a 3 s source, times 0, 1.5, 2.5.
#[test]
fn a_nonzero_start_gives_times_from_the_first_frame() {
    let bytes = fixture("webm_nonzero_start_6.webm");
    let limits = limits();
    let video = Video::open(&bytes, &limits).unwrap();
    let info = video.info();
    let picked = select(&video, &info, 3);
    assert!((picked.source_duration - 3.0).abs() < 0.01);
    assert_eq!(picked.source_fps, 2.0);
    assert_eq!(picked.indices, [0, 3, 5]);
    assert_close(&picked.timestamps, &[0.0, 1.5, 2.5]);

    let frames = video.decode(&picked.indices, None, &limits).unwrap();
    assert_eq!(
        (frames.frame_count(), frames.height(), frames.width()),
        (3, 224, 224)
    );
    // The decode returns player times: the same frames, 5 s later.
    let from_start: Vec<f64> = (frames.timestamps().iter())
        .map(|t| t - info.start_time)
        .collect();
    assert_eq!(from_start, picked.timestamps);
}

/// Dynamo's `test_decode_video_uses_video_duration_when_audio_outlasts_video`:
/// all six frames, a 3 s source, the last frame at 2.5 s.
#[test]
fn audio_that_outlasts_the_video_does_not_stretch_the_selection() {
    let bytes = fixture("webm_audio_outlasts_video_6.webm");
    let limits = limits();
    let video = Video::open(&bytes, &limits).unwrap();
    let info = video.info();
    let picked = select(&video, &info, 6);
    assert!((picked.source_duration - 3.0).abs() < 0.01);
    assert_eq!(picked.indices, [0, 1, 2, 3, 4, 5]);
    assert!((picked.timestamps[5] - 2.5).abs() < 0.01);

    let frames = video.decode(&picked.indices, None, &limits).unwrap();
    assert_eq!(
        (frames.frame_count(), frames.height(), frames.width()),
        (6, 224, 224)
    );
    // With the segment's duration (the audio's 5.008 s), which the existing
    // `duration` and `fps` keep, the targets run past the last frame and
    // only four of the six frames are picked.
    let stretched = target_times(6, info.duration, info.fps);
    assert!(stretched[4] > 2.5, "{stretched:?}");
}

/// Dynamo's `test_sample_error_respects_strict_mode`: two 16x16 frames, then
/// two of 32x32. Not strict (Dynamo's default), the first two come back,
/// `[2, 16, 16, 3]` at 0 and 0.5 s; strict, the decode fails.
#[test]
fn a_resolution_change_keeps_the_frames_before_it_unless_strict() {
    let bytes = fixture("dynamic_resolution_4.mp4");
    let limits = limits();
    let video = Video::open_lenient(&bytes, &limits).unwrap();
    let info = video.info();
    let picked = select(&video, &info, 4);
    assert_eq!(picked.indices, [0, 1, 2, 3]);

    let kept = video
        .decode_lenient(&picked.indices, None, &limits, RgbConversion::Float)
        .unwrap();
    assert_eq!(
        (
            kept.frames.frame_count(),
            kept.frames.height(),
            kept.frames.width()
        ),
        (2, 16, 16)
    );
    assert_eq!(kept.indices, [0, 1]);
    assert_eq!(kept.dropped, 2);
    let from_start: Vec<f64> = (kept.frames.timestamps().iter())
        .map(|t| t - info.start_time)
        .collect();
    assert_eq!(from_start, [0.0, 0.5]);

    let strict = video.decode(&picked.indices, None, &limits);
    assert!(strict.is_err_and(|e| !matches!(e, MmError::Internal { .. })));
}
