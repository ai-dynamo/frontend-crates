// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Nemotron Shortcut pixels against the HF torchvision image processor on
//! x86-64. `tests/fixtures/nemotron_shortcut/generate.py` writes the goldens.

mod common;

use dynamo_multimodal::image::decode::DecodeLimits;
use dynamo_multimodal::models::nemotron_shortcut::{
    FrameRule, NemotronShortcutProcessor, training_frames,
};
use dynamo_multimodal::processor::{
    DecodedMedia, ExpansionPart, MmFamilyProcessor, Modality, TensorData, TextEncoder,
};
use dynamo_multimodal::registry::processor_from_spec;
use dynamo_multimodal::token_layout::apply_layout;
use serde_json::{Value, json};

fn family(longest_edge: u64) -> Box<dyn MmFamilyProcessor> {
    let spec = json!({
        "family": "nemotron_shortcut", "image_token_id": 18, "image_break_token_id": 20,
        "image_end_token_id": 19, "patch_size": 14, "spatial_merge_size": 2,
        "longest_edge": longest_edge, "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711]
    });
    processor_from_spec(&spec.to_string()).unwrap()
}

fn synthetic(h: usize, w: usize, seed: u64) -> Vec<u8> {
    (0..(h * w * 3) as u64)
        .map(|i| ((((i + seed) * 2_654_435_761) >> 20) & 255) as u8)
        .collect()
}

#[test]
fn pixels_match_the_hf_processor() {
    let cases: Value =
        serde_json::from_str(include_str!("fixtures/nemotron_shortcut/cases.json")).unwrap();
    for case in cases["cases"].as_array().unwrap() {
        let family = family(case["longest_edge"].as_u64().unwrap());
        let media = match case["file"].as_str() {
            Some(file) => {
                let dir = concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/tests/fixtures/nemotron_shortcut"
                );
                let encoded = std::fs::read(format!("{dir}/{file}")).unwrap();
                family
                    .decode_image(&encoded, &DecodeLimits::default())
                    .unwrap()
            }
            None => {
                let (h, w) = (
                    case["height"].as_u64().unwrap(),
                    case["width"].as_u64().unwrap(),
                );
                let (h, w) = (h as usize, w as usize);
                let rgb = synthetic(h, w, case["seed"].as_u64().unwrap());
                DecodedMedia::Image {
                    rgb,
                    height: h,
                    width: w,
                }
            }
        };
        let item = family.process_item(&media).unwrap();
        let shape: Vec<usize> = serde_json::from_value(case["shape"].clone()).unwrap();
        assert_eq!(item.feature.shape[1..], shape[..], "{case}");
        let TensorData::F32(values) = &item.feature.data else {
            panic!("f32 pixels")
        };
        let first: Vec<f32> = serde_json::from_value(case["first"].clone()).unwrap();
        assert_eq!(values[..4], first[..], "{case}");
        assert_eq!(
            common::sha256_le(values.iter().map(|v| v.to_le_bytes())),
            case["sha256"],
            "{case}"
        );
    }
}

/// Text as one id per character, so a layout's literals read back as text.
struct Chars;

impl TextEncoder for Chars {
    fn encode(&self, text: &str) -> dynamo_multimodal::Result<Vec<i32>> {
        Ok(text.chars().map(|c| c as i32).collect())
    }
}

fn video_family(
    pruning_rate: f64,
    temporal_patch_size: u32,
    frame_size: u32,
) -> NemotronShortcutProcessor {
    let spec = json!({
        "image_token_id": 18, "image_break_token_id": 20, "image_end_token_id": 19,
        "patch_size": 14, "spatial_merge_size": 2, "longest_edge": 2048,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
        "video": {"video_token_id": 30, "temporal_patch_size": temporal_patch_size,
                  "frame_size": frame_size, "pruning_rate": pruning_rate}
    });
    NemotronShortcutProcessor::new(serde_json::from_value(spec).unwrap()).unwrap()
}

#[test]
fn video_frames_and_prompts_match_the_hf_processor() {
    let golden: Value =
        serde_json::from_str(include_str!("fixtures/nemotron_shortcut/video.json")).unwrap();
    for case in golden["frames"].as_array().unwrap() {
        let (indices, timestamps) = training_frames(
            case["num_source_frames"].as_u64().unwrap(),
            case["fps"].as_f64().unwrap(),
            FrameRule::default(),
            case["temporal_patch_size"].as_u64().unwrap() as u32,
        )
        .unwrap();
        assert_eq!(json!(indices), case["indices"], "{case}");
        // The times are f32; serde_json can parse their f64 text 1 ulp off.
        let expected: Vec<f64> = serde_json::from_value(case["timestamps"].clone()).unwrap();
        let as_f32 = |times: &[f64]| times.iter().map(|&t| t as f32).collect::<Vec<_>>();
        assert_eq!(as_f32(&timestamps), as_f32(&expected), "{case}");
    }
    // One-token frames, so each block is a single `<nemo:img>` and its end id,
    // HF's prompt without `frame_size`.
    for case in golden["prompts"].as_array().unwrap() {
        let t = case["temporal_patch_size"].as_u64().unwrap() as u32;
        let timestamps: Vec<f64> = serde_json::from_value(case["timestamps"].clone()).unwrap();
        let parts = video_family(0.0, t, 28)
            .video_expansion(&timestamps, &Chars)
            .unwrap();
        let mut prompt = String::new();
        for part in parts {
            match part {
                ExpansionPart::Feature { id: 18, n: 1 } => prompt.push_str("<nemo:img>"),
                ExpansionPart::Literal(ids) if ids == [19] => {}
                ExpansionPart::Literal(ids) => {
                    prompt.extend(ids.iter().map(|&c| char::from_u32(c as u32).unwrap()))
                }
                _ => panic!("unexpected part"),
            }
        }
        assert_eq!(prompt, case["prompt"].as_str().unwrap());
    }
}

#[test]
fn evs_keeps_the_first_image_ids_and_every_literal() {
    // 3 frames at T = 2 pad to 2 tubelets of 2 x 2 ids: 8 ids, 6 at rate 0.25.
    let layout = |rate| {
        let parts = video_family(rate, 2, 56)
            .video_expansion(&[0.0, 0.5, 1.0], &Chars)
            .unwrap();
        let mut runs = Vec::new();
        for part in parts {
            match part {
                ExpansionPart::Feature { n, .. } => runs.push(n as i32),
                ExpansionPart::Literal(ids) if ids == [19] || ids == [20] => runs.push(-ids[0]),
                ExpansionPart::Literal(_) => {}
                _ => panic!("unexpected part"),
            }
        }
        runs
    };
    assert_eq!(layout(0.0), [2, -20, 2, -19, 2, -20, 2, -19]);
    assert_eq!(layout(0.25), [2, -20, 2, -19, 2, -20, -19]);
    // At least one tubelet always stays.
    assert_eq!(layout(0.9), [2, -20, 2, -19, -20, -19]);
    // The processed item counts the kept ids, so the layout applies.
    let family = video_family(0.25, 2, 56);
    let video = DecodedMedia::Video {
        rgb: vec![0; 3 * 28 * 28 * 3],
        height: 28,
        width: 28,
        frame_indices: vec![0, 15, 30],
        fps: 30.0,
    };
    let item = family.process_item(&video).unwrap();
    assert_eq!(item.feature_token_count, 6);
    let layout = family.layout_with_text(&[30], &[item], &Chars).unwrap();
    assert!(apply_layout(&[30], &layout, &[6], 1 << 20).is_ok());
}

#[test]
fn video_pixels_pad_whole_tubelets_and_lay_out_with_images() {
    let family = video_family(0.0, 2, 56);
    let (h, w) = (30usize, 40usize);
    let rgb: Vec<u8> = (0..3 * h * w * 3).map(|i| (i % 251) as u8).collect();
    let video = DecodedMedia::Video {
        rgb,
        height: h,
        width: w,
        frame_indices: vec![0, 15, 30],
        fps: 30.0,
    };
    let item = family.process_item(&video).unwrap();
    assert_eq!(item.feature.shape, [4, 3, 56, 56]);
    let TensorData::F32(values) = &item.feature.data else {
        panic!("f32 pixels")
    };
    let frame = 3 * 56 * 56;
    assert_eq!(values[2 * frame..3 * frame], values[3 * frame..]);
    let image = family
        .process_item(&DecodedMedia::Image {
            rgb: vec![0; 28 * 28 * 3],
            height: 28,
            width: 28,
        })
        .unwrap();
    let ids = [1, 30, 2, 18];
    assert_eq!(
        family.placeholder_modalities(&ids).unwrap(),
        [Modality::Video, Modality::Image]
    );
    let layout = family
        .layout_with_text(&ids, &[item, image], &Chars)
        .unwrap();
    let counts = common::layout_counts(&layout);
    assert_eq!(
        counts
            .iter()
            .map(|(features, _)| features)
            .collect::<Vec<_>>(),
        [&8, &1]
    );
}
