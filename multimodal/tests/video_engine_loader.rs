// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A host that decodes a video for an engine's worker has to hand it what
//! the engine's own video loader would have: the same view of the clip
//! (frame count, rate, duration) and the same frames. These tests hold the
//! crate to what the loaders of vLLM v0.35.0 report for the crate's clips.
//!
//! `tests/fixtures/video_decode/loader_facts.txt` is recorded by
//! `loader_facts.py`, which runs vLLM's own metadata functions on OpenCV and
//! on torchcodec; SGLang v1.0.0 reads the same torchcodec values.

#![cfg(feature = "video-decode")]

use dynamo_multimodal::video::sample::{FrameRule, LinspaceFrames, VllmLoaderOptions, plan_frames};
use dynamo_multimodal::video_decode::{
    LoaderFacts, LoaderLibrary, Rational, Video, VideoDecodeLimits,
};

fn fixture(name: &str) -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/video_decode")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// A clip, a library, what the crate reports for them (frame count, rate,
/// duration) and why that is not what the library reports.
type Difference = (
    &'static str,
    &'static str,
    Option<(u64, f64, f64)>,
    &'static str,
);

/// What the test expects of one clip: its time base, frame rate, duration in
/// ticks and the first frames' ticks.
type Clock = (
    &'static str,
    Rational,
    Option<Rational>,
    Option<u64>,
    &'static [u64],
);

/// Clips for which the crate does not report what the library does, each
/// with what it reports instead and why. A clip that starts to agree fails
/// the test, so the list cannot go stale.
const DIFFERENT: &[Difference] = &[
    (
        "vp9_invisible.webm",
        "opencv",
        Some((9, 10.0, 0.9)),
        "FFmpeg shows a Matroska frame that is marked invisible; the crate does not count it",
    ),
    (
        "vp9_invisible.webm",
        "torchcodec",
        Some((9, 10.0, 1.0)),
        "FFmpeg shows a Matroska frame that is marked invisible; the crate does not count it",
    ),
    (
        "vp9_huge.webm",
        "torchcodec",
        Some((10, 10.0, 1.0)),
        "torchcodec refuses the clip when it opens it; the crate when it decodes it",
    ),
];

#[test]
fn loader_facts_are_what_the_engines_libraries_report() {
    let table = include_str!("fixtures/video_decode/loader_facts.txt");
    let mut failures = Vec::new();
    for line in table.lines() {
        let fields: Vec<&str> = line.split(' ').collect();
        let (name, library) = (fields[0], fields[1]);
        let reported = (fields[2] != "error").then(|| LoaderFacts {
            total_frames: fields[2].parse().unwrap(),
            fps: fields[3].parse().unwrap(),
            duration: fields[4].parse().unwrap(),
        });
        let which = match library {
            "opencv" => LoaderLibrary::OpenCv,
            "torchcodec" => LoaderLibrary::TorchCodec,
            other => panic!("unknown library {other}"),
        };
        let bytes = fixture(name);
        let ours = Video::open(&bytes, &VideoDecodeLimits::default())
            .ok()
            .map(|video| video.info().loader_facts(which));
        let known = DIFFERENT
            .iter()
            .find(|(file, lib, ..)| (*file, *lib) == (name, library));
        match known {
            Some((.., expected, why)) => {
                let expected = expected.map(|(total_frames, fps, duration)| LoaderFacts {
                    total_frames,
                    fps,
                    duration,
                });
                if ours == reported || ours != expected {
                    failures.push(format!("{line}: listed as different ({why}), got {ours:?}"));
                }
            }
            None if ours != reported => failures.push(format!("{line}: got {ours:?}")),
            None => {}
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert_eq!(table.lines().count(), 70);
}

/// The frame rate is FFmpeg's reduced `avg_frame_rate`, the ticks are the
/// container's integers and the duration is exact in them. The expected
/// values are what `ffprobe` 6.1.1 prints for each clip (`time_base`,
/// `avg_frame_rate`, `duration_ts`, and the packets' `pts` less the first
/// shown frame's).
#[test]
fn ticks_time_base_and_frame_rate_are_exact() {
    let limits = VideoDecodeLimits::default();
    let rational = |num, den| Rational { num, den };
    // name, time base, frame rate, duration in ticks, the first frames' ticks.
    let cases: [Clock; 7] = [
        // 10 fps in a 1/10240 s timescale: 1024 ticks a frame.
        (
            "vp9.mp4",
            rational(1, 10_240),
            Some(rational(10, 1)),
            Some(10_240),
            &[0, 1024, 2048],
        ),
        // WebM counts in milliseconds.
        (
            "vp9.webm",
            rational(1, 1000),
            Some(rational(10, 1)),
            Some(1000),
            &[0, 100, 200],
        ),
        // The first frame is at 5 s: ticks still count from it.
        (
            "dynamo/webm_nonzero_start_6.webm",
            rational(1, 1000),
            Some(rational(2, 1)),
            Some(3000),
            &[0, 500, 1000],
        ),
        // An audio track that outlasts the video does not lengthen it.
        (
            "dynamo/webm_audio_outlasts_video_6.webm",
            rational(1, 1000),
            Some(rational(2, 1)),
            Some(3000),
            &[0, 500, 1000],
        ),
        // An edit list that cuts frames: the rate still counts every sample
        // of the track (120 over 12 s), as FFmpeg's does.
        (
            "cut.mp4",
            rational(1, 10_240),
            Some(rational(10, 1)),
            Some(107_520),
            &[0, 1024, 2048],
        ),
        // A fragmented MP4 has no sample table to take a rate from.
        (
            "gop_frag.mp4",
            rational(1, 10_240),
            None,
            Some(40_960),
            &[0, 1024, 2048],
        ),
        (
            "dynamo/dynamic_resolution_4.mp4",
            rational(1, 16_000),
            Some(rational(2, 1)),
            Some(32_000),
            &[0, 8000, 16_000],
        ),
    ];
    for (name, time_base, frame_rate, duration_ticks, first_ticks) in cases {
        let bytes = fixture(name);
        let video = Video::open(&bytes, &limits).unwrap();
        let info = video.info();
        assert_eq!(info.time_base, time_base, "{name}");
        assert_eq!(info.frame_rate, frame_rate, "{name}");
        assert_eq!(info.duration_ticks, duration_ticks, "{name}");
        let ticks = video.frame_ticks();
        assert_eq!(ticks.len() as u64, info.frame_count, "{name}");
        assert_eq!(&ticks[..first_ticks.len()], first_ticks, "{name}");
        // The seconds the crate already reports are these ticks, rounded.
        let times = video.frame_times();
        for (tick, time) in ticks.iter().zip(&times) {
            let exact = info.start_time + *tick as f64 * info.time_base.as_f64();
            assert!((exact - time).abs() < 1e-9, "{name}: {tick} {time}");
        }
        if let Some(ticks) = duration_ticks {
            let seconds = ticks as f64 * info.time_base.as_f64();
            assert!((seconds - info.video_duration).abs() < 1e-9, "{name}");
        }
    }
}

/// vLLM's default loader on its OpenCV reader, end to end: the frames kept
/// for a request are the ones `VideoBackend.load_bytes` kept when it was run
/// on these clips (vLLM v0.35.0 with opencv-python-headless 5.1.0.95).
#[test]
fn the_vllm_loader_keeps_the_frames_vllm_keeps() {
    let limits = VideoDecodeLimits::default();
    let map = |num_frames, fps| VllmLoaderOptions { num_frames, fps };
    // Dynamo's vLLM worker sets `num_frames` 32 for the deployment.
    let deployment = map(Some(32), None);
    // name, request, vLLM's `frames_indices`.
    let cases: [(&str, VllmLoaderOptions, &[u64]); 8] = [
        (
            "dynamo/webm_audio_outlasts_video_6.webm",
            map(None, None),
            &[0, 1, 2, 3, 4, 5],
        ),
        (
            "dynamo/webm_nonzero_start_6.webm",
            map(Some(3), None),
            &[0, 2, 5],
        ),
        (
            "dynamo/webm_nonzero_start_6.webm",
            map(None, Some(1.0)),
            &[0, 2, 5],
        ),
        ("cut.mp4", map(Some(3), None), &[0, 52, 104]),
        (
            "cut.mp4",
            map(None, Some(1.0)),
            &[0, 11, 23, 34, 46, 57, 69, 80, 92, 104],
        ),
        ("cut.mp4", map(Some(4), Some(1.0)), &[0, 34, 69, 104]),
        ("delay.mp4", map(None, Some(1.0)), &[0, 13, 26, 39]),
        ("vp9_altref.webm", map(Some(4), Some(1.0)), &[0, 19]),
    ];
    for (name, request, kept) in cases {
        let bytes = fixture(name);
        let video = Video::open(&bytes, &limits).unwrap();
        let facts = video.info().loader_facts(LoaderLibrary::OpenCv);
        let rule = FrameRule::Linspace(LinspaceFrames::vllm(&deployment, &request).unwrap());
        let picked =
            plan_frames(&rule, facts.total_frames, facts.fps, Some(facts.duration)).unwrap();
        assert_eq!(picked, kept, "{name} {request:?}");
    }
}
