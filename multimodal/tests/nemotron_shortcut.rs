// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Nemotron Shortcut pixels against the HF torchvision image processor on
//! x86-64. `tests/fixtures/nemotron_shortcut/generate.py` writes the goldens.

mod common;

use dynamo_multimodal::image::decode::DecodeLimits;
use dynamo_multimodal::processor::{DecodedMedia, MmFamilyProcessor, TensorData};
use dynamo_multimodal::registry::processor_from_spec;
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
