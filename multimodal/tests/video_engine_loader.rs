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
    LoaderFacts, LoaderLibrary, Rational, RgbConversion, Video, VideoBackend, VideoDecodeLimits,
};
use dynamo_multimodal::{MmError, content_hash_bytes};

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
const DIFFERENT: &[Difference] = &[(
    "vp9_huge.webm",
    "torchcodec",
    Some((10, 10.0, 1.0)),
    "torchcodec refuses the clip when it opens it; the crate when it decodes it",
)];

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
    assert_eq!(table.lines().count(), 86);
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

/// The frame count is the container's, as vLLM's loader takes it from
/// OpenCV, and the frames kept are the ones the video has. Each case is what
/// `VideoMediaIO.load_bytes` returned (vLLM v0.35.0 on opencv-python-headless
/// 5.1.0.95) for the deployment map `{"num_frames": 32}` and the request:
/// `total_num_frames`, `duration`, `frames_indices`, and the frames as
/// `content_hash_bytes`. Every clip declares 10 fps.
///
/// * `vp9_late_start.webm`: six frames, the first at 0.1 s. The Segment
///   `Duration` counts from 0, so OpenCV counts 0.7 s x 10 = 7.
/// * `vp9_cut_one.mp4`: seven samples, of which the edit list cuts one.
///   OpenCV counts the samples.
/// * `vp9_cut_inside.mp4`: twelve samples behind an edit list that starts
///   0.35 s in, inside the fourth frame. FFmpeg drops a frame that starts
///   before the edit, so eight frames show, the first of them the fifth
///   sample. OpenCV can present 8 of the 12 it counts, so vLLM takes 8.
/// * `vp9_short_duration.webm`: six frames in a Segment `Duration` of 0.5 s.
///   OpenCV counts 5, and vLLM never asks for the sixth.
///
/// * `vp9_uneven_early.webm` and `vp9_uneven_gap.webm`: forty frames at
///   uneven times, in a Segment `Duration` of 8.7 s and of 10 s. OpenCV
///   counts 87 and 100. Its seek to the end, which numbers frames by their
///   timestamps, stops at 75 in the first clip and reaches 100 in the second.
///
/// vLLM corrects a count only when it is two or more above the frames OpenCV
/// can present. It plans over the count it keeps (7, 75 or 100), and its
/// reader then finds no frame past the last one: those frames are left out.
#[test]
fn the_frame_count_and_the_frames_kept_are_vllms() {
    let mut limits = VideoDecodeLimits::default();
    limits.backend = VideoBackend::Cpu;
    let map = |num_frames, fps| VllmLoaderOptions { num_frames, fps };
    let deployment = map(Some(32), None);
    let (none, three, five_fps) = (map(None, None), map(Some(3), None), map(None, Some(5.0)));
    let (eight, two_fps) = (map(Some(8), None), map(None, Some(2.0)));
    // name, frames shown, request, vLLM's total and duration, its frame
    // indices, and its frames.
    type Case = (
        &'static str,
        u64,
        VllmLoaderOptions,
        (u64, f64),
        &'static [u64],
        u64,
    );
    let cases: [Case; 18] = [
        (
            "vp9_late_start.webm",
            6,
            none,
            (7, 0.7),
            &[0, 1, 2, 3, 4, 5],
            13_092_251_056_714_614_988,
        ),
        (
            "vp9_late_start.webm",
            6,
            three,
            (7, 0.7),
            &[0, 3],
            6_490_030_571_488_170_774,
        ),
        (
            "vp9_late_start.webm",
            6,
            five_fps,
            (7, 0.7),
            &[0, 3],
            6_490_030_571_488_170_774,
        ),
        (
            "vp9_cut_one.mp4",
            6,
            none,
            (7, 0.7),
            &[0, 1, 2, 3, 4, 5],
            18_368_647_740_197_191_754,
        ),
        (
            "vp9_cut_one.mp4",
            6,
            three,
            (7, 0.7),
            &[0, 3],
            13_451_369_579_490_228_220,
        ),
        (
            "vp9_cut_one.mp4",
            6,
            five_fps,
            (7, 0.7),
            &[0, 3],
            13_451_369_579_490_228_220,
        ),
        (
            "vp9_cut_inside.mp4",
            8,
            none,
            (8, 0.8),
            &[0, 1, 2, 3, 4, 5, 6, 7],
            18_439_226_559_616_184_012,
        ),
        (
            "vp9_cut_inside.mp4",
            8,
            three,
            (8, 0.8),
            &[0, 3, 7],
            1_877_584_146_788_991_102,
        ),
        (
            "vp9_cut_inside.mp4",
            8,
            five_fps,
            (8, 0.8),
            &[0, 2, 4, 7],
            6_030_852_238_683_056_083,
        ),
        (
            "vp9_short_duration.webm",
            6,
            none,
            (5, 0.5),
            &[0, 1, 2, 3, 4],
            281_057_193_240_247_756,
        ),
        (
            "vp9_short_duration.webm",
            6,
            three,
            (5, 0.5),
            &[0, 2, 4],
            11_076_558_674_072_258_408,
        ),
        (
            "vp9_short_duration.webm",
            6,
            five_fps,
            (5, 0.5),
            &[0, 4],
            18_012_292_851_705_929_526,
        ),
        (
            "vp9_uneven_early.webm",
            40,
            none,
            (75, 7.5),
            &[
                0, 2, 4, 7, 9, 11, 14, 16, 19, 21, 23, 26, 28, 31, 33, 35, 38,
            ],
            4_001_527_882_907_160_844,
        ),
        (
            "vp9_uneven_early.webm",
            40,
            eight,
            (75, 7.5),
            &[0, 10, 21, 31],
            3_435_149_437_049_522_925,
        ),
        (
            "vp9_uneven_early.webm",
            40,
            two_fps,
            (75, 7.5),
            &[0, 5, 10, 15, 21, 26, 31, 37],
            12_917_440_258_863_679_577,
        ),
        (
            "vp9_uneven_gap.webm",
            40,
            none,
            (100, 10.0),
            &[0, 3, 6, 9, 12, 15, 19, 22, 25, 28, 31, 35, 38],
            17_626_474_588_436_074_948,
        ),
        (
            "vp9_uneven_gap.webm",
            40,
            eight,
            (100, 10.0),
            &[0, 14, 28],
            6_562_218_569_327_423_863,
        ),
        (
            "vp9_uneven_gap.webm",
            40,
            two_fps,
            (100, 10.0),
            &[0, 5, 10, 15, 20, 26, 31, 36],
            778_238_677_641_773_477,
        ),
    ];
    for (name, shown, request, (total_frames, duration), kept, hash) in cases {
        let bytes = fixture(name);
        let video = Video::open(&bytes, &limits).unwrap();
        let info = video.info();
        assert_eq!(info.frame_count, shown, "{name}");
        let facts = info.loader_facts(LoaderLibrary::OpenCv);
        let reported = LoaderFacts {
            total_frames,
            fps: 10.0,
            duration,
        };
        assert_eq!(facts, reported, "{name}");
        let rule = FrameRule::Linspace(LinspaceFrames::vllm(&deployment, &request).unwrap());
        let planned =
            plan_frames(&rule, facts.total_frames, facts.fps, Some(facts.duration)).unwrap();
        // The lenient decode leaves out a planned frame that the video does
        // not have, as vLLM's reader skips a frame it cannot grab.
        let frames = video
            .decode_lenient(&planned, None, &limits, RgbConversion::Swscale)
            .unwrap();
        assert_eq!(frames.indices, kept, "{name} {request:?}");
        assert_eq!(frames.dropped, planned.len() - kept.len(), "{name}");
        assert_eq!(frames.first_failure.is_some(), frames.dropped > 0, "{name}");
        assert_eq!(
            content_hash_bytes(frames.frames.rgb()),
            hash,
            "{name} {request:?}"
        );
        // A strict decode refuses the frame instead.
        let strict = video.decode_with(&planned, None, &limits, RgbConversion::Swscale);
        match planned.last() {
            Some(last) if *last >= shown => assert!(
                matches!(strict, Err(MmError::InvalidInput { .. })),
                "{name} {request:?}: {:?}",
                strict.map(|frames| frames.frame_count())
            ),
            _ => assert!(strict.unwrap().rgb() == frames.frames.rgb(), "{name}"),
        }
    }
    // Asking only for frames the video does not have is refused, not empty.
    let bytes = fixture("vp9_late_start.webm");
    let video = Video::open(&bytes, &limits).unwrap();
    let none_kept = video.decode_lenient(&[6, 7], None, &limits, RgbConversion::Swscale);
    assert!(
        matches!(none_kept, Err(MmError::InvalidInput { .. })),
        "{:?}",
        none_kept.map(|frames| frames.indices)
    );
}

/// Colour, by picture size. A frame of odd width converts as one of even
/// width: for `vp9_odd_width.webm` (two 17x16 frames) vLLM v0.35.0's loader
/// on OpenCV 5.1.0 (opencv-python-headless 5.1.0.95) and torchcodec 0.17.0
/// (FFmpeg 6.1.1) return the same bytes, pinned here as `content_hash_bytes`.
///
/// A frame of odd height does not: FFmpeg converts it with its scaler, and
/// for `vp9_odd.webm` (130x129) the two libraries return different pixels
/// (37,993 of the 50,310 samples differ between them, by up to 3). That
/// conversion is not reproduced, so the video is refused, by a strict and by
/// a lenient decode, before anything is decoded.
#[test]
fn an_odd_width_converts_as_the_engines_do_and_an_odd_height_is_refused() {
    let mut limits = VideoDecodeLimits::default();
    limits.backend = VideoBackend::Cpu;
    let bytes = fixture("vp9_odd_width.webm");
    let video = Video::open(&bytes, &limits).unwrap();
    let info = video.info();
    assert_eq!((info.width, info.height, info.frame_count), (17, 16, 2));
    let frames = video
        .decode_with(&[0, 1], None, &limits, RgbConversion::Swscale)
        .unwrap();
    assert_eq!(content_hash_bytes(frames.rgb()), 8_857_416_670_717_983_510);

    let bytes = fixture("vp9_odd.webm");
    let video = Video::open(&bytes, &limits).unwrap();
    let info = video.info();
    assert_eq!((info.width, info.height), (130, 129));
    let strict = video
        .decode_with(&[0], None, &limits, RgbConversion::Swscale)
        .map(|frames| frames.frame_count());
    let lenient = video
        .decode_lenient(&[0], None, &limits, RgbConversion::Swscale)
        .map(|kept| kept.indices.len());
    for refused in [strict, lenient] {
        match refused {
            Err(MmError::Unsupported { .. }) => {
                let message = refused.unwrap_err().to_string();
                assert!(
                    message.contains("130x129 video has an odd height"),
                    "{message}"
                );
            }
            other => panic!("an odd height was not refused: {other:?}"),
        }
    }
}
