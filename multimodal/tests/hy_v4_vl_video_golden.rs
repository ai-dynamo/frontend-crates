// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! HY4-VL video parity: `tests/fixtures/hy_v4_vl_video/generate.py` records
//! vLLM 0.35.0's `HYV4VLProcessor` and transformers' on the same clips. The
//! crate must equal vLLM, the engine that serves Hy4, at each stage: the frames
//! that its loader and processor keep, the grids, the pixels, the timestamps and
//! ids at the served dtype (bfloat16), the feature spans and the M-RoPE. A case
//! keeps each id list as its length and sha256; with `HY4_VIDEO_IDS` set to the
//! directory of `generate.py --ids`, a mismatch names the first id that differs.

mod common;

use std::collections::HashMap;
use std::path::Path;

use dynamo_multimodal::MmError;
use dynamo_multimodal::models::hy_v4_vl::HyV4VlSpec;
use dynamo_multimodal::processor::{
    DecodedMedia, Modality, PositionOutput, ProcessedItem, TensorData, TextEncoder,
};
use dynamo_multimodal::registry::{ProcessorSpec, build_processor, spec_from_hf_configs};
use dynamo_multimodal::token_layout;
use dynamo_multimodal::video::VideoOptions;
use dynamo_multimodal::video::sample::{RequestFps, plan_frames};

/// The cases whose request sets a processor key that the crate does not take,
/// so a host refuses them: a frame count (`num_frames`) and a timestamp
/// interval (`second_per_grid_ts`).
const NOT_TAKEN: [&str; 2] = ["kw_num_frames3", "kw_second_per_grid"];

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

/// The timestamps and ids of vLLM's run at bfloat16.
#[derive(serde::Deserialize)]
struct Served {
    video_timestamps: Vec<Vec<f64>>,
    num_input_ids: usize,
    input_ids_sha256: String,
}

#[derive(serde::Deserialize)]
struct Reference {
    sampled: Vec<Vec<u64>>,
    video_grids: Vec<Vec<i64>>,
    #[serde(default)]
    image_grids: Vec<Vec<i64>>,
    video_spans: Vec<Vec<[u32; 2]>>,
    pixel_values_videos_blake3: String,
    mrope_blake3: String,
    mrope_delta: i64,
    served_bfloat16: Served,
}

#[derive(serde::Deserialize)]
#[serde(untagged)]
enum Outcome {
    Rejects { rejects: String },
    Items(Box<Reference>),
}

/// The checkpoint's `config.json` (the fields the resolver reads) and
/// `processor_config.json`.
#[derive(serde::Deserialize)]
struct Checkpoint {
    config: serde_json::Value,
    processor_config: serde_json::Value,
}

/// `checkpoints.json`: what every case shares.
#[derive(serde::Deserialize)]
struct Shared {
    spec: HyV4VlSpec,
    checkpoint: Checkpoint,
    timestamp_ids: HashMap<String, Vec<i32>>,
}

#[derive(serde::Deserialize)]
struct Case {
    media: Vec<Media>,
    prompt_ids: Vec<i32>,
    kwargs: serde_json::Map<String, serde_json::Value>,
    loader: serde_json::Value,
    video_budget: Option<u64>,
    vllm: Outcome,
}

/// The tokenizer's ids for each timestamp text, as the generator recorded them.
struct Recorded(HashMap<String, Vec<i32>>);

impl TextEncoder for Recorded {
    fn encode(&self, text: &str) -> dynamo_multimodal::Result<Vec<i32>> {
        (self.0.get(text).cloned())
            .ok_or_else(|| MmError::invalid_input(format!("no recorded ids for {text:?}")))
    }
}

fn aux<'a>(item: &'a ProcessedItem, name: &str) -> &'a TensorData {
    let (_, tensor) = (item.aux.iter()).find(|(key, _)| key == name).unwrap();
    &tensor.data
}

fn ints(data: &TensorData) -> Vec<i64> {
    let TensorData::I64(values) = data else {
        panic!("int dtype");
    };
    values.clone()
}

fn floats(data: &TensorData) -> &[f32] {
    let TensorData::F32(values) = data else {
        panic!("float dtype");
    };
    values
}

/// Where the crate's ids first differ from vLLM's served ids, from the lists
/// that `generate.py --ids` wrote to `HY4_VIDEO_IDS`.
fn where_ids_differ(name: &str, got: &[i32], len: usize) -> String {
    let Some(dir) = std::env::var_os("HY4_VIDEO_IDS") else {
        return format!(
            "{} ids, want {len} with another sha256; set HY4_VIDEO_IDS to the directory of `generate.py --ids` to see where they differ",
            got.len()
        );
    };
    let lists = common::read_json(&Path::new(&dir).join(format!("{name}.json")));
    let want: Vec<i32> = serde_json::from_value(lists["vllm.served_bfloat16"].clone()).unwrap();
    let at = (got.iter().zip(&want))
        .position(|(a, b)| a != b)
        .unwrap_or(got.len().min(want.len()));
    let window = |ids: &[i32]| ids[at..ids.len().min(at + 8)].to_vec();
    format!(
        "{} ids, want {}; the first difference is at {at}: the crate has {:?}, vLLM {:?}",
        got.len(),
        want.len(),
        window(got),
        window(&want)
    )
}

/// The spec that `checkpoint` resolves to, with `video_budget`, if any, as the
/// budget of its `video_processor` section, as `generate.py`'s `model_variant`
/// writes it.
fn resolve(checkpoint: &Checkpoint, video_budget: Option<u64>) -> HyV4VlSpec {
    let mut processor = checkpoint.processor_config.clone();
    if let Some(budget) = video_budget {
        let video = &mut processor["video_processor"];
        video["max_pixels"] = budget.into();
        video["size"]["longest_edge"] = budget.into();
    }
    let resolved = spec_from_hf_configs(&checkpoint.config.to_string(), &processor.to_string());
    let Ok(ProcessorSpec::HyV4Vl(spec)) = resolved else {
        panic!("expected the hy_v4_vl spec");
    };
    spec
}

/// The spec under the case's `mm_processor_kwargs`, as vLLM's video processor
/// takes them. `None` for a key that the crate does not take.
fn under_request(mut spec: HyV4VlSpec, case: &Case) -> Option<HyV4VlSpec> {
    let video = spec.video.as_mut().unwrap();
    for (key, value) in &case.kwargs {
        match key.as_str() {
            "fps" => video.fps = value.as_f64().unwrap(),
            "max_pixels" => video.max_pixels = value.as_u64().unwrap() as usize,
            // The loader's metadata sets `do_sample_frames`, and the video
            // processor's `max_pixels` replaces the bound of a `size`.
            "do_sample_frames" | "size" => {}
            _ => return None,
        }
    }
    Some(spec)
}

/// Runs `case` through `spec`, with its loader options, and checks each stage
/// against `want`, if any; the error is the crate's refusal.
fn check(
    name: &str,
    case: &Case,
    text: &Recorded,
    spec: HyV4VlSpec,
    want: Option<&Reference>,
) -> Result<(), MmError> {
    let spec = ProcessorSpec::HyV4Vl(spec);
    let options: VideoOptions = serde_json::from_value(case.loader.clone()).unwrap();
    let rule = (spec.frame_rule()?.unwrap()).limit(&options, RequestFps::Replace)?;
    let family = build_processor(spec)?;

    let mut media = Vec::new();
    let mut sampled = Vec::new();
    for item in &case.media {
        media.push(match item {
            Media::Image {
                shape: [h, w],
                seed,
            } => DecodedMedia::Image {
                rgb: common::noise(h * w * 3, *seed),
                height: *h,
                width: *w,
            },
            Media::Video {
                shape: [t, h, w],
                seed,
                fps,
            } => {
                let source = common::noise(t * h * w * 3, *seed);
                let indices = plan_frames(&rule, *t as u64, *fps, None)?;
                let frame = h * w * 3;
                let rgb = (indices.iter())
                    .flat_map(|&i| &source[i as usize * frame..][..frame])
                    .copied()
                    .collect();
                sampled.push(indices.clone());
                DecodedMedia::Video {
                    rgb,
                    height: *h,
                    width: *w,
                    frame_indices: indices,
                    fps: *fps,
                }
            }
        });
    }
    let items = family.process_items(&case.prompt_ids, &media)?;
    let Some(want) = want else {
        return Ok(());
    };
    assert_eq!(sampled, want.sampled, "{name}: sampled frames");
    let of =
        |modality| (items.iter()).filter(move |item: &&ProcessedItem| item.modality == modality);
    let grids: Vec<Vec<i64>> = of(Modality::Video)
        .map(|item| ints(aux(item, "video_grid_thw")))
        .collect();
    assert_eq!(grids, want.video_grids, "{name}: video_grid_thw");
    let grids: Vec<Vec<i64>> = of(Modality::Image)
        .map(|item| ints(aux(item, "image_grid_thw")))
        .collect();
    assert_eq!(grids, want.image_grids, "{name}: image_grid_thw");
    let features: Vec<u8> = of(Modality::Video)
        .flat_map(|item| floats(&item.feature.data))
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert_eq!(
        common::digest(&features),
        want.pixel_values_videos_blake3,
        "{name}: pixel_values_videos"
    );
    let timestamps: Vec<Vec<f64>> = of(Modality::Video)
        .map(|item| {
            (floats(aux(item, "video_timestamps"))
                .iter()
                .map(|&t| f64::from(t)))
            .collect()
        })
        .collect();
    assert_eq!(
        timestamps, want.served_bfloat16.video_timestamps,
        "{name}: video_timestamps"
    );

    let layout = family.layout_with_text(&case.prompt_ids, &items, text)?;
    let counts: Vec<usize> = items.iter().map(|item| item.feature_token_count).collect();
    let expanded = token_layout::apply_layout(&case.prompt_ids, &layout, &counts, usize::MAX)?;
    let spans: Vec<Vec<[u32; 2]>> = (items.iter().zip(&expanded.feature_ranges))
        .filter(|(item, _)| item.modality == Modality::Video)
        .map(|(_, ranges)| ranges.iter().map(|r| [r.start, r.end - 1]).collect())
        .collect();
    assert_eq!(spans, want.video_spans, "{name}: video feature spans");
    let ids = &expanded.input_ids;
    let sha = common::sha256_le(ids.iter().map(|id| id.to_le_bytes()));
    let served = &want.served_bfloat16;
    if (ids.len(), &sha) != (served.num_input_ids, &served.input_ids_sha256) {
        panic!(
            "{name}: input_ids: {}",
            where_ids_differ(name, ids, served.num_input_ids)
        );
    }

    let PositionOutput::MRope { positions, delta } = family.positions_with_features(
        expanded.input_ids.len(),
        &expanded.offsets,
        &expanded.feature_ranges,
        &items,
    )?
    else {
        panic!("{name}: expected M-RoPE");
    };
    let mrope: Vec<u8> = positions.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(common::digest(&mrope), want.mrope_blake3, "{name}: mrope");
    assert_eq!(delta, want.mrope_delta, "{name}: mrope delta");
    Ok(())
}

#[test]
fn video_pipeline_matches_vllm() {
    let root =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hy_v4_vl_video");
    let shared: Shared =
        serde_json::from_slice(&std::fs::read(root.join("checkpoints.json")).unwrap()).unwrap();
    assert_eq!(resolve(&shared.checkpoint, None), shared.spec);
    let text = Recorded(shared.timestamp_ids);
    let mut names: Vec<String> = (std::fs::read_dir(&root).unwrap())
        .map(|entry| entry.unwrap())
        .filter(|entry| entry.file_type().unwrap().is_dir())
        .map(|entry| entry.file_name().into_string().unwrap())
        .collect();
    names.sort();
    assert_eq!(names.len(), 26);
    let mut not_taken = Vec::new();
    for name in &names {
        let json = std::fs::read(root.join(name).join("case.json")).unwrap();
        let case: Case = serde_json::from_slice(&json).unwrap();
        if let Some(budget) = case.video_budget {
            // vLLM builds the video processor from the image processor's settings.
            let spec = resolve(&shared.checkpoint, Some(budget));
            assert_eq!(spec, shared.spec, "{name}: resolved spec");
        }
        let Some(spec) = under_request(shared.spec.clone(), &case) else {
            not_taken.push(name.as_str());
            continue;
        };
        match &case.vllm {
            Outcome::Items(want) => check(name, &case, &text, spec, Some(want))
                .unwrap_or_else(|e| panic!("{name}: {e}")),
            Outcome::Rejects { rejects } => assert!(
                matches!(
                    check(name, &case, &text, spec, None),
                    Err(MmError::InvalidInput { .. })
                ),
                "{name}: vLLM rejects ({rejects}); the crate did not"
            ),
        }
    }
    assert_eq!(not_taken, NOT_TAKEN);
}
