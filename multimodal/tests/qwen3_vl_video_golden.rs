// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Qwen3-VL video golden replay: each stage must hash as the fixtures
//! `tests/fixtures/qwen3_vl_video/generate.py` records from HF's
//! `Qwen3VLProcessor` (with Qwen3-VL-2B-Instruct's tokenizer) and
//! `Qwen3VLModel.get_rope_index`. The Qwen3.5, `qwen4_exp` and `qwen4_moe`
//! cases resolve their spec with `spec_from_model_dir` and record that
//! checkpoint's own processor and model class. `qwen4_moe` takes `Qwen4ExpModel`:
//! transformers has no `qwen4_moe` model class. A resized video's frames are
//! pinned on their own, so a mismatch names the stage.

use std::collections::HashMap;

use dynamo_multimodal::MmError;
use dynamo_multimodal::image::resize;
use dynamo_multimodal::models::qwen_vl::{QwenVlMedia, QwenVlProcessor, QwenVlSpec};
use dynamo_multimodal::processor::{
    DecodedMedia, Modality, PositionOutput, ProcessedItem, TensorData, TextEncoder,
};
use dynamo_multimodal::registry::{ProcessorSpec, build_processor, spec_from_model_dir};
use dynamo_multimodal::token_layout;

const CASES: [&str; 10] = [
    "downscale_6f",
    "odd_3f",
    "tps3",
    "video_image_video",
    "qwen3_5_video",
    "qwen3_5_image_video",
    "qwen4_exp_video",
    "qwen4_exp_image_video",
    "qwen4_moe_video",
    "qwen4_moe_image_video",
];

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
        frame_indices: Vec<u64>,
        fps: f64,
        resized_blake3: Option<String>,
    },
}

#[derive(serde::Deserialize)]
struct Case {
    spec: Option<QwenVlSpec>,
    model_dir: Option<String>,
    media: Vec<Media>,
    prompt_ids: Vec<i32>,
    timestamp_ids: HashMap<String, Vec<i32>>,
    input_ids: Vec<i32>,
    video_grids: Vec<Vec<i64>>,
    mrope_delta: i64,
    pixel_values_videos_blake3: String,
    mrope_blake3: String,
}

/// The tokenizer's ids for each timestamp text, as the generator recorded them.
struct Recorded(HashMap<String, Vec<i32>>);

impl TextEncoder for Recorded {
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

fn f32_bytes(item: &ProcessedItem) -> Vec<u8> {
    let TensorData::F32(values) = &item.feature.data else {
        panic!("feature dtype");
    };
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn grid(item: &ProcessedItem) -> Vec<i64> {
    let TensorData::I64(grid) = &item.aux[0].1.data else {
        panic!("grid dtype");
    };
    grid.clone()
}

#[test]
fn video_pipeline_matches_golden_fixtures() {
    let root =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3_vl_video");
    for name in CASES {
        let json = std::fs::read(root.join(name).join("case.json")).unwrap();
        let case: Case = serde_json::from_slice(&json).unwrap();
        let spec = match (case.spec, &case.model_dir) {
            (Some(spec), None) => spec,
            (None, Some(dir)) => match spec_from_model_dir(&root.join(dir)).unwrap() {
                ProcessorSpec::QwenVl(spec) => spec,
                _ => panic!("{name}: expected a Qwen spec"),
            },
            _ => panic!("{name}: needs one of spec and model_dir"),
        };
        let family = build_processor(ProcessorSpec::QwenVl(spec.clone())).unwrap();
        let sizing = &spec.video.as_ref().unwrap().processor;

        let mut items = Vec::new();
        for media in &case.media {
            let item = match media {
                Media::Image {
                    shape: [h, w],
                    seed,
                } => family.process_item(&DecodedMedia::Image {
                    rgb: noise(h * w * 3, *seed),
                    height: *h,
                    width: *w,
                }),
                Media::Video {
                    shape: [t, h, w],
                    seed,
                    frame_indices,
                    fps,
                    resized_blake3,
                } => {
                    let (h, w) = (*h, *w);
                    let rgb = noise(t * h * w * 3, *seed);
                    if let Some(want) = resized_blake3 {
                        let (th, tw) = sizing
                            .resize(frame_indices.len(), h, w, &Default::default())
                            .unwrap();
                        let frames: Vec<u8> = rgb
                            .chunks_exact(h * w * 3)
                            .flat_map(|frame| {
                                resize::resize_rgb(frame, h, w, th, tw, resize::Resample::AtenU8)
                            })
                            .collect();
                        assert_eq!(&digest(&frames), want, "{name}: resized frames");
                    }
                    family.process_item(&DecodedMedia::Video {
                        rgb,
                        height: h,
                        width: w,
                        frame_indices: frame_indices.clone(),
                        fps: *fps,
                    })
                }
            };
            items.push(item.unwrap_or_else(|e| panic!("{name}: {e}")));
        }
        let videos: Vec<&ProcessedItem> = (items.iter())
            .filter(|item| item.modality == Modality::Video)
            .collect();
        let grids: Vec<Vec<i64>> = videos.iter().map(|item| grid(item)).collect();
        assert_eq!(grids, case.video_grids, "{name}: video_grid_thw");
        let features: Vec<u8> = videos.iter().flat_map(|item| f32_bytes(item)).collect();
        assert_eq!(
            digest(&features),
            case.pixel_values_videos_blake3,
            "{name}: pixel_values_videos"
        );

        let text = Recorded(case.timestamp_ids);
        let layout = family
            .layout_with_text(&case.prompt_ids, &items, &text)
            .unwrap();
        let counts: Vec<usize> = items.iter().map(|item| item.feature_token_count).collect();
        let expanded = token_layout::apply_layout(&case.prompt_ids, &layout, &counts, usize::MAX)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(expanded.input_ids, case.input_ids, "{name}: input_ids");

        let metadata: Vec<QwenVlMedia<'_>> = (case.media.iter())
            .map(|media| match media {
                Media::Image { shape: [h, w], .. } => QwenVlMedia::Image {
                    width: *w as u32,
                    height: *h as u32,
                },
                Media::Video {
                    shape: [_, h, w],
                    frame_indices,
                    fps,
                    ..
                } => QwenVlMedia::Video {
                    width: *w as u32,
                    height: *h as u32,
                    frame_indices,
                    fps: *fps,
                },
            })
            .collect();
        let pixel_free = QwenVlProcessor::new(spec)
            .unwrap()
            .video_layout(&case.prompt_ids, &metadata, &text)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let from_metadata =
            token_layout::apply_layout(&case.prompt_ids, &pixel_free, &counts, usize::MAX)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(
            (
                &from_metadata.input_ids,
                &from_metadata.offsets,
                &from_metadata.feature_ranges
            ),
            (
                &expanded.input_ids,
                &expanded.offsets,
                &expanded.feature_ranges
            ),
            "{name}: video_layout"
        );

        let PositionOutput::MRope { positions, delta } = family
            .positions_with_features(
                expanded.input_ids.len(),
                &expanded.offsets,
                &expanded.feature_ranges,
                &items,
            )
            .unwrap()
        else {
            panic!("{name}: expected M-RoPE");
        };
        let mrope: Vec<u8> = positions.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(digest(&mrope), case.mrope_blake3, "{name}: mrope");
        assert_eq!(delta, case.mrope_delta, "{name}: mrope delta");
    }
}

/// `video_layout_at` on the fixtures' prompts, whose chat template writes each
/// placeholder between `<|vision_start|>` and `<|vision_end|>`. At the
/// placeholder id of each item, it gives HF's `input_ids`, as `video_layout`
/// does. At the three ids of each video, the same expansion replaces the
/// wrappers too: the result is HF's `input_ids` without the wrapper before
/// and after each video's expansion.
#[test]
fn video_layout_at_expands_the_golden_prompts_at_one_id_and_at_three() {
    use dynamo_multimodal::processor::{ExpansionPart, Segment};

    let root =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3_vl_video");
    for name in CASES {
        let json = std::fs::read(root.join(name).join("case.json")).unwrap();
        let case: Case = serde_json::from_slice(&json).unwrap();
        let spec = match (case.spec, &case.model_dir) {
            (Some(spec), None) => spec,
            (None, Some(dir)) => match spec_from_model_dir(&root.join(dir)).unwrap() {
                ProcessorSpec::QwenVl(spec) => spec,
                _ => panic!("{name}: expected a Qwen spec"),
            },
            _ => panic!("{name}: needs one of spec and model_dir"),
        };
        let video = spec.video.as_ref().unwrap();
        let image_id = [spec.image_token_id];
        let video_id = [video.video_token_id];
        let wrapped_video = [
            video.vision_start_token_id,
            video.video_token_id,
            video.vision_end_token_id,
        ];
        let media: Vec<QwenVlMedia<'_>> = (case.media.iter())
            .map(|media| match media {
                Media::Image { shape: [h, w], .. } => QwenVlMedia::Image {
                    width: *w as u32,
                    height: *h as u32,
                },
                Media::Video {
                    shape: [_, h, w],
                    frame_indices,
                    fps,
                    ..
                } => QwenVlMedia::Video {
                    width: *w as u32,
                    height: *h as u32,
                    frame_indices,
                    fps: *fps,
                },
            })
            .collect();
        let text = Recorded(case.timestamp_ids);
        let processor = QwenVlProcessor::new(spec.clone()).unwrap();
        let expand = |video_placeholder: &[i32]| {
            let placeholders: Vec<&[i32]> = (media.iter())
                .map(|item| match item {
                    QwenVlMedia::Image { .. } => &image_id[..],
                    QwenVlMedia::Video { .. } => video_placeholder,
                })
                .collect();
            let positions = token_layout::placeholder_positions(&case.prompt_ids, &placeholders)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let layout = processor
                .video_layout_at(&case.prompt_ids, &positions, &media, &text)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let counts: Vec<usize> = (layout.segments.iter())
                .filter_map(|segment| match segment {
                    Segment::Media { expansion, .. } => Some(
                        (expansion.iter())
                            .map(|part| match part {
                                ExpansionPart::Feature { n, .. } => *n,
                                _ => 0,
                            })
                            .sum(),
                    ),
                    Segment::Text(_) => None,
                })
                .collect();
            token_layout::apply_layout(&case.prompt_ids, &layout, &counts, usize::MAX)
                .unwrap_or_else(|e| panic!("{name}: {e}"))
        };

        let one_id = expand(&video_id);
        assert_eq!(one_id.input_ids, case.input_ids, "{name}: one id");

        let mut without_wrappers = case.input_ids.clone();
        for (item, &(start, end)) in media.iter().zip(&one_id.offsets).rev() {
            if matches!(item, QwenVlMedia::Video { .. }) {
                without_wrappers.remove(end as usize + 1);
                without_wrappers.remove(start as usize - 1);
            }
        }
        assert_eq!(
            expand(&wrapped_video).input_ids,
            without_wrappers,
            "{name}: three ids"
        );
    }
}
