// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Video frame rules and resizes against the reference code that
//! `tests/fixtures/video/generate.py` runs: the frames and sizes of HF's
//! `Qwen3VLVideoProcessor` (`sample_frames`, `smart_resize` and the
//! `cap_pixels_per_frame` branch of `resize`), and the even-count frame rule
//! with its per-frame pre-resize.

use dynamo_multimodal::models::qwen_vl::{
    QWEN3_VL_FRAMES, Qwen3VlVideo, VideoPreResize, smart_video_resize,
};
use dynamo_multimodal::video::VideoPixelBudget;
use dynamo_multimodal::video::sample::{
    CountRule, FrameRule, Rounding, UniformFrames, plan_frames,
};

#[derive(serde::Deserialize)]
struct ResizeCase {
    num_frames: usize,
    height: usize,
    width: usize,
    temporal_factor: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
    expected: Option<[usize; 2]>,
}

#[derive(serde::Deserialize)]
struct BudgetCase {
    num_frames: usize,
    height: usize,
    width: usize,
    total_pixels: Option<usize>,
    max_pixels_per_frame: Option<usize>,
    expected: [usize; 2],
}

#[derive(serde::Deserialize)]
struct Fixture {
    video_config: Qwen3VlVideo,
    resize: Vec<ResizeCase>,
    budget: Vec<BudgetCase>,
}

fn fixture() -> Fixture {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/video/smart_resize.json");
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

#[test]
fn smart_video_resize_matches_hf() {
    for c in fixture().resize {
        let got = smart_video_resize(
            c.num_frames,
            c.height,
            c.width,
            c.temporal_factor,
            c.factor,
            c.min_pixels,
            c.max_pixels,
        )
        .ok()
        .map(|(h, w)| [h, w]);
        assert_eq!(got, c.expected, "{}x{}x{}", c.num_frames, c.height, c.width);
    }
}

#[test]
fn request_budgets_match_hf_cap_semantics() {
    let f = fixture();
    for c in f.budget {
        let budget = VideoPixelBudget {
            total_pixels: c.total_pixels,
            max_pixels_per_frame: c.max_pixels_per_frame,
        };
        let (h, w) = f
            .video_config
            .resize(c.num_frames, c.height, c.width, &budget)
            .unwrap();
        assert_eq!(
            [h, w],
            c.expected,
            "{} frames, total {:?}, cap {:?}",
            c.num_frames,
            c.total_pixels,
            c.max_pixels_per_frame
        );
    }
}

#[test]
fn qwen3_vl_frames_match_hf_sample_frames() {
    let table = include_str!("fixtures/video/qwen3_vl_frames.txt");
    for line in table.lines() {
        let (case, want) = line.split_once(": ").unwrap();
        let (frames, fps) = case.split_once(' ').unwrap();
        let picked = plan_frames(
            &FrameRule::Uniform(QWEN3_VL_FRAMES),
            frames.parse().unwrap(),
            fps.parse().unwrap(),
        )
        .unwrap();
        let want: Vec<u64> = want.split(' ').map(|i| i.parse().unwrap()).collect();
        assert_eq!(picked, want, "{line}");
    }
    assert_eq!(table.lines().count(), 236);
}

#[test]
fn even_frames_and_pre_resize_match_the_reference() {
    let table = include_str!("fixtures/video/even_frames_pre_resize.txt");
    let mut values = None;
    for line in table.lines() {
        if let Some(line) = line.strip_prefix("@ ") {
            let v: Vec<&str> = line.split(' ').collect();
            let frame_factor = v[3].parse().unwrap();
            let rule = FrameRule::Uniform(UniformFrames {
                fps: v[0].parse().unwrap(),
                min_frames: v[1].parse().unwrap(),
                max_frames: v[2].parse().unwrap(),
                count: CountRule::FloorToFactor(frame_factor),
                rounding: Rounding::TruncF64Unique,
            });
            let pre_resize = VideoPreResize {
                factor: v[4].parse().unwrap(),
                min_pixels: v[5].parse().unwrap(),
                max_pixels: v[6].parse().unwrap(),
                total_pixels: v[7].parse().unwrap(),
                frame_factor,
            };
            values = Some((rule, pre_resize));
            continue;
        }
        let (rule, pre_resize) = values.unwrap();
        let (case, want) = line.split_once(": ").unwrap();
        let case: Vec<&str> = case.split(' ').collect();
        let want: Option<Vec<usize>> =
            (want != "error").then(|| want.split(' ').map(|n| n.parse().unwrap()).collect());
        let got = match case[0] {
            "pick" => plan_frames(&rule, case[1].parse().unwrap(), case[2].parse().unwrap())
                .ok()
                .map(|picked| picked.into_iter().map(|i| i as usize).collect()),
            "size" => {
                let [n, h, w] = [1, 2, 3].map(|i| case[i].parse().unwrap());
                pre_resize.resize(n, h, w).ok().map(|(h, w)| vec![h, w])
            }
            kind => panic!("unknown case {kind}"),
        };
        assert_eq!(got, want, "{line}");
    }
    assert_eq!(table.lines().count(), 461);
}
