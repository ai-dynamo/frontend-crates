// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Gemma 4 video parity: each stage must equal what
//! `tests/fixtures/gemma4_video/generate.py` records. The spec that every
//! checkpoint resolves must equal transformers' `Gemma4Processor`. With vLLM's
//! fields, it must equal vLLM's Gemma 4 processor.

use std::collections::HashMap;

use dynamo_multimodal::MmError;
use dynamo_multimodal::models::gemma4::{Gemma4FramePick, Gemma4FramePixels, Gemma4Spec};
use dynamo_multimodal::processor::{DecodedMedia, Modality, TensorData, TextEncoder};
use dynamo_multimodal::registry::{ProcessorSpec, build_processor, spec_from_hf_configs};
use dynamo_multimodal::token_layout;
use dynamo_multimodal::video::VideoOptions;
use dynamo_multimodal::video::sample::{RequestFps, plan_frames};

#[derive(serde::Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
enum Media {
    Image {
        shape: [usize; 2],
        seed: u64,
    },
    Video {
        shape: [usize; 3],
        seed: u64,
        fps: f64,
    },
}

#[derive(Debug, PartialEq, serde::Deserialize)]
struct Reference {
    sampled: Vec<Vec<u64>>,
    input_ids: Vec<i32>,
    video_spans: Vec<[u32; 2]>,
    pixel_values_videos_shape: Vec<usize>,
    pixel_values_videos_blake3: String,
    video_position_ids_blake3: String,
}

#[derive(serde::Deserialize)]
#[serde(untagged)]
enum Outcome {
    Rejects { rejects: String },
    Items(Reference),
}

/// The request's video options; `max_soft_tokens` is the video budget.
#[derive(serde::Deserialize)]
struct Request {
    num_frames: Option<u64>,
    fps: Option<f64>,
    max_soft_tokens: Option<u32>,
}

#[derive(serde::Deserialize)]
struct Case {
    media: Vec<Media>,
    request: Request,
    prompt_ids: Vec<i32>,
    timestamp_ids: HashMap<String, Vec<i32>>,
    hf: Outcome,
    vllm: Outcome,
}

/// The checkpoint's `config.json` (the fields the resolver reads) and
/// `processor_config.json`.
#[derive(serde::Deserialize)]
struct Checkpoint {
    config: serde_json::Value,
    processor_config: serde_json::Value,
}

#[derive(serde::Deserialize)]
struct Checkpoints {
    spec: serde_json::Value,
    checkpoints: HashMap<String, Checkpoint>,
}

/// The tokenizer's ids for each timestamp text, as the generator recorded them.
struct Recorded<'a>(&'a HashMap<String, Vec<i32>>);

impl TextEncoder for Recorded<'_> {
    fn encode(&self, text: &str) -> dynamo_multimodal::Result<Vec<i32>> {
        (self.0.get(text).cloned())
            .ok_or_else(|| MmError::invalid_input(format!("no recorded ids for {text:?}")))
    }
}

/// The generator's `noise`: byte `i` is `(((i + seed) * 2654435761) >> 20) & 255`.
fn noise(len: usize, seed: u64) -> Vec<u8> {
    (0..len as u64)
        .map(|i| ((i + seed).wrapping_mul(2_654_435_761) >> 20) as u8)
        .collect()
}

fn digest(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}

/// The crate's pipeline on `case`, with the host's `spec` and `options`.
fn run(
    spec: Gemma4Spec,
    case: &Case,
    options: &VideoOptions,
) -> dynamo_multimodal::Result<Reference> {
    let spec = ProcessorSpec::Gemma4(spec);
    let rule = (spec.frame_rule()?)
        .expect("a gemma4 spec with video has a frame rule")
        .limit(options, RequestFps::Replace)?;
    let family = build_processor(spec)?;
    let mut media = Vec::new();
    let mut sampled = Vec::new();
    for item in &case.media {
        media.push(match *item {
            Media::Image {
                shape: [h, w],
                seed,
            } => DecodedMedia::Image {
                rgb: noise(h * w * 3, seed),
                height: h,
                width: w,
            },
            Media::Video {
                shape: [t, h, w],
                seed,
                fps,
            } => {
                let source = noise(t * h * w * 3, seed);
                let indices = plan_frames(&rule, t as u64, fps, None)?;
                let frame = h * w * 3;
                let rgb = (indices.iter())
                    .flat_map(|&i| &source[i as usize * frame..][..frame])
                    .copied()
                    .collect();
                sampled.push(indices.clone());
                DecodedMedia::Video {
                    rgb,
                    height: h,
                    width: w,
                    frame_indices: indices,
                    fps,
                }
            }
        });
    }
    let items = family.process_items(&case.prompt_ids, &media)?;
    let layout =
        family.layout_with_text(&case.prompt_ids, &items, &Recorded(&case.timestamp_ids))?;
    let counts: Vec<usize> = items.iter().map(|item| item.feature_token_count).collect();
    let expanded = token_layout::apply_layout(&case.prompt_ids, &layout, &counts, usize::MAX)?;
    let mut video_spans = Vec::new();
    let (mut pixels, mut positions) = (Vec::new(), Vec::new());
    let mut shape = [0, 0, 0];
    for (item, ranges) in items.iter().zip(&expanded.feature_ranges) {
        if item.modality != Modality::Video {
            continue;
        }
        video_spans.extend(ranges.iter().map(|r| [r.start, r.end - 1]));
        let TensorData::F32(values) = &item.feature.data else {
            panic!("feature dtype");
        };
        pixels.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        let [(name, aux)] = item.aux.as_slice() else {
            panic!("one aux tensor");
        };
        assert_eq!(name, "video_position_ids");
        let [frames, rows, _] = item.feature.shape[..] else {
            panic!("feature rank");
        };
        assert_eq!(aux.shape, [frames, rows, 2], "{name} shape");
        let TensorData::I64(ids) = &aux.data else {
            panic!("{name} dtype");
        };
        positions.extend(ids.iter().flat_map(|v| v.to_le_bytes()));
        shape = [
            shape[0] + item.feature.shape[0],
            item.feature.shape[1],
            item.feature.shape[2],
        ];
    }
    Ok(Reference {
        sampled,
        input_ids: expanded.input_ids,
        video_spans,
        pixel_values_videos_shape: shape.to_vec(),
        pixel_values_videos_blake3: digest(&pixels),
        video_position_ids_blake3: digest(&positions),
    })
}

/// Each reference refusal and the crate's error for the same cause.
const REFUSALS: [(&str, &str); 2] = [
    ("mutually exclusive", "takes no video fps"),
    ("exceeds total_num_frames", "fewer than the"),
];

/// Cases where the crate refuses what the reference serves: a request
/// `num_frames` above the linspace rule's 32 frames exceeds the rule's cap.
const OVER_CAP: [&str; 1] = ["num_frames_40 vllm"];

fn check(label: &str, got: dynamo_multimodal::Result<Reference>, want: &Outcome) {
    if OVER_CAP.contains(&label) {
        assert!(
            matches!(
                (&got, want),
                (Err(MmError::LimitExceeded { .. }), Outcome::Items(_))
            ),
            "{label}: over the cap"
        );
        return;
    }
    match (got, want) {
        (Err(error), Outcome::Rejects { rejects }) => {
            let (_, ours) = (REFUSALS.iter())
                .find(|(theirs, _)| rejects.contains(theirs))
                .unwrap_or_else(|| panic!("{label}: no crate error for {rejects}"));
            assert!(
                matches!(error, MmError::InvalidInput { .. }) && error.to_string().contains(ours),
                "{label}: {error}"
            );
        }
        (Ok(_), Outcome::Rejects { rejects }) => {
            panic!("{label}: the reference refuses: {rejects}")
        }
        (Err(error), Outcome::Items(_)) => panic!("{label}: {error}"),
        (Ok(got), Outcome::Items(want)) => assert_eq!(&got, want, "{label}"),
    }
}

#[test]
fn video_pipeline_matches_each_engine() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gemma4_video");
    let json = std::fs::read(root.join("checkpoints.json")).unwrap();
    let checkpoints: Checkpoints = serde_json::from_slice(&json).unwrap();
    let Ok(ProcessorSpec::Gemma4(hf)) = serde_json::from_value(checkpoints.spec) else {
        panic!("checkpoints.json: expected a gemma4 spec");
    };
    assert_eq!(checkpoints.checkpoints.len(), 3);
    for (name, files) in &checkpoints.checkpoints {
        let resolved = spec_from_hf_configs(
            &files.config.to_string(),
            &files.processor_config.to_string(),
        );
        let Ok(ProcessorSpec::Gemma4(resolved)) = resolved else {
            panic!("{name}: expected a gemma4 spec");
        };
        assert_eq!(resolved, hf, "{name}: resolved spec");
    }

    let mut vllm = hf.clone();
    let video = vllm.video.as_mut().unwrap();
    video.frame_pick = Gemma4FramePick::Linspace;
    video.frame_pixels = Gemma4FramePixels::ImageProcessor;

    let mut cases = 0;
    for entry in std::fs::read_dir(&root).unwrap() {
        let entry = entry.unwrap();
        let path = entry.path().join("case.json");
        if !path.exists() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        let case: Case = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let options = VideoOptions {
            fps: case.request.fps,
            num_frames: case.request.num_frames,
            ..VideoOptions::default()
        };
        // The host applies a request budget; vLLM gives every frame 70.
        let mut budget = hf.clone();
        if let Some(tokens) = case.request.max_soft_tokens {
            budget.video.as_mut().unwrap().max_soft_tokens = tokens;
        }
        check(
            &format!("{name} hf"),
            run(budget, &case, &options),
            &case.hf,
        );
        check(
            &format!("{name} vllm"),
            run(vllm.clone(), &case, &options),
            &case.vllm,
        );
        cases += 1;
    }
    assert_eq!(cases, 16);
}
