// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Video resize parity: sizes must equal what HF's `smart_resize` (and the
//! `cap_pixels_per_frame` branch of `Qwen3VLVideoProcessor.resize`) return,
//! and SGLang's Qwen-VL frame pick and resize must equal its
//! `preprocess_video_sync`, as recorded by `tests/fixtures/video/generate.py`.

use dynamo_multimodal::models::qwen_vl::{
    Qwen3VlVideo, SglangQwenVideoPreprocess, smart_video_resize,
};
use dynamo_multimodal::video::VideoPixelBudget;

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
fn sglang_qwen_video_matches_sglang() {
    let table = include_str!("fixtures/video/sglang_qwen_video.txt");
    let mut sglang = None;
    for line in table.lines() {
        if let Some(values) = line.strip_prefix("@ ") {
            let v: Vec<&str> = values.split(' ').collect();
            sglang = Some(SglangQwenVideoPreprocess {
                fps: v[0].parse().unwrap(),
                min_frames: v[1].parse().unwrap(),
                max_frames: v[2].parse().unwrap(),
                frame_factor: v[3].parse().unwrap(),
                image_factor: v[4].parse().unwrap(),
                min_pixels: v[5].parse().unwrap(),
                max_pixels: v[6].parse().unwrap(),
                total_pixels: v[7].parse().unwrap(),
            });
            continue;
        }
        let sglang = sglang.unwrap();
        let (case, want) = line.split_once(": ").unwrap();
        let case: Vec<&str> = case.split(' ').collect();
        let want: Option<Vec<usize>> =
            (want != "error").then(|| want.split(' ').map(|n| n.parse().unwrap()).collect());
        let got = match case[0] {
            "pick" => sglang
                .frame_indices(case[1].parse().unwrap(), case[2].parse().unwrap())
                .ok()
                .map(|picked| picked.into_iter().map(|i| i as usize).collect()),
            "size" => {
                let [n, h, w] = [1, 2, 3].map(|i| case[i].parse().unwrap());
                sglang.resize(n, h, w).ok().map(|(h, w)| vec![h, w])
            }
            kind => panic!("unknown case {kind}"),
        };
        assert_eq!(got, want, "{line}");
    }
    assert_eq!(table.lines().count(), 461);
}
