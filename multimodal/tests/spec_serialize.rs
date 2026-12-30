// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Every fixture spec, and every spec that a fixture checkpoint resolves to,
//! serializes to JSON that `processor_from_spec` reads back to the same spec.

mod common;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use dynamo_multimodal::models::nemotron_vl::NemotronVlProcessor;
use dynamo_multimodal::registry::{
    ProcessorSpec, build_processor, processor_from_spec, spec_from_hf_configs, spec_from_model_dir,
};
use serde_json::{Value, json};

type Found = (String, Result<ProcessorSpec, String>);

#[test]
fn every_fixture_spec_round_trips() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let name = |path: &Path| path.strip_prefix(&fixtures).unwrap().display().to_string();
    let tables = tables();
    let mut found: Vec<Found> = Vec::new();
    for path in &tables {
        let table = common::read_json(path);
        for case in table["cases"].as_array().unwrap() {
            found.push((name(path), parse(case_spec(&table, case))));
        }
    }
    for path in json_files(&fixtures) {
        if path.ends_with("config.json") {
            let dir = path.parent().unwrap();
            found.push((
                name(dir),
                spec_from_model_dir(dir).map_err(|e| e.to_string()),
            ));
        } else if !tables.contains(&path) {
            specs_in(&name(&path), &common::read_json(&path), &mut found);
        }
    }
    found.push((
        "muse_spark video and audio".into(),
        parse(json!({
            "family": "muse_spark",
            "image_token_id": 200092, "image_start_token_id": 200080, "image_end_token_id": 200081,
            "patch_size": 14, "merge_size": 2, "min_image_tokens": 1, "max_image_tokens": 4096,
            "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
            "video": {
                "video_token_id": 200091, "video_start_token_id": 200082,
                "video_end_token_id": 200083, "frame_separator_token_id": 200087,
                "patch_temporal": 2, "sampling_fps": 2.0, "max_frames": 600,
                "max_tokens_per_frame": 256, "timestamp_format": "Time: {timestamp:.2f}s"
            },
            "audio": {
                "audio_token_id": 200038, "audio_start_token_id": 201463,
                "audio_end_token_id": 201464, "samples_per_token": 1920
            }
        })),
    ));
    #[cfg(feature = "audio")]
    found.push((
        "qwen3_asr".into(),
        Ok(ProcessorSpec::Qwen3Asr(
            dynamo_multimodal::models::qwen3_asr::Qwen3AsrSpec {
                audio_token_id: 151676,
                audio_start_id: 151669,
                audio_end_id: 151670,
            },
        )),
    ));

    let mut counts = BTreeMap::<String, usize>::new();
    let mut failures = Vec::new();
    let mut unresolved = Vec::new();
    for (name, spec) in found {
        let spec = match spec {
            Ok(spec) => spec,
            Err(error) => {
                unresolved.push(format!("{name}: {error}"));
                continue;
            }
        };
        let json = serde_json::to_string(&spec).unwrap();
        match serde_json::from_str::<ProcessorSpec>(&json) {
            Ok(back)
                if format!("{back:?}") == format!("{spec:?}")
                    && serde_json::to_string(&back).unwrap() == json
                    && processor_from_spec(&json).is_ok()
                        == build_processor(spec.clone()).is_ok() =>
            {
                let family = format!("{spec:?}");
                *counts
                    .entry(family.split('(').next().unwrap().to_string())
                    .or_default() += 1;
            }
            Ok(back) => failures.push(format!("{name}: {spec:?} reads back as {back:?}")),
            Err(error) => failures.push(format!("{name}: {json} does not read back: {error}")),
        }
    }
    eprintln!("round trips per family: {counts:?}");
    eprintln!("fixtures that resolve to no spec: {unresolved:#?}");
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

/// 4/11 writes as 0.36363636363636365, and the planned count depends on its
/// last bit: 2,816 video tokens times 7/11 is 1,792 only at the exact value.
#[test]
fn a_pruning_rate_keeps_its_video_token_count_through_json_text() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/nemotron_vl/nano_omni_sizes.json");
    let mut spec = common::read_json(&path)["vllm_spec"].clone();
    spec["video"] = json!({
        "temporal_patch_size": 2, "target_num_patches": 1024, "maintain_aspect_ratio": true,
        "image_size": 0, "pruning_rate": 4.0_f64 / 11.0
    });
    let json = serde_json::to_string(&parse(common::nemotron_vl_spec(&spec)).unwrap()).unwrap();
    let Ok(ProcessorSpec::NemotronVl(back)) = serde_json::from_str(&json) else {
        panic!("{json} does not read back as a nemotron_vl spec");
    };
    let plan = NemotronVlProcessor::new(back).unwrap();
    let tokens: u32 = plan
        .plan_video(224, 224, 22)
        .unwrap()
        .group_tokens
        .iter()
        .sum();
    assert_eq!(tokens, 1792);
}

/// Every `*.json` in `mm_parity` but the decode stage tables.
fn tables() -> Vec<PathBuf> {
    let mut tables: Vec<PathBuf> = (std::fs::read_dir(common::mm_parity()).unwrap())
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
        .filter(|path| !path.ends_with("decode.json") && !path.ends_with("decode_crate.json"))
        .collect();
    tables.sort();
    tables
}

/// `spec_shared`, which holds the spec fields every case has, under the case's own fields.
fn case_spec(table: &Value, case: &Value) -> Value {
    let mut spec = table.get("spec_shared").cloned().unwrap_or(json!({}));
    (spec.as_object_mut().unwrap()).extend(case["spec"].as_object().unwrap().clone());
    if spec["family"] == "nemotron_vl" {
        common::nemotron_vl_spec(&spec)
    } else {
        spec
    }
}

fn parse(spec: Value) -> Result<ProcessorSpec, String> {
    serde_json::from_value(spec).map_err(|e| e.to_string())
}

/// Every `spec` object with a `family` key in `value`, and the spec of every
/// `checkpoint` object with `config` and `processor_config`.
fn specs_in(name: &str, value: &Value, found: &mut Vec<Found>) {
    match value {
        Value::Object(map) => {
            for (key, child) in map {
                match (
                    key.as_str(),
                    &child["family"],
                    &child["config"],
                    &child["processor_config"],
                ) {
                    ("spec", Value::String(family), ..) => {
                        let spec = match family.as_str() {
                            "nemotron_vl" => common::nemotron_vl_spec(child),
                            _ => child.clone(),
                        };
                        found.push((name.to_string(), parse(spec)));
                    }
                    ("checkpoint", _, config @ Value::Object(_), processor @ Value::Object(_)) => {
                        let spec =
                            spec_from_hf_configs(&config.to_string(), &processor.to_string());
                        found.push((
                            format!("{name} checkpoint"),
                            spec.map_err(|e| e.to_string()),
                        ));
                    }
                    _ => specs_in(name, child, found),
                }
            }
        }
        Value::Array(items) => items.iter().for_each(|item| specs_in(name, item, found)),
        _ => {}
    }
}

fn json_files(dir: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            files.extend(json_files(&path));
        } else if path.extension().is_some_and(|ext| ext == "json") {
            files.push(path);
        }
    }
    files.sort();
    files
}
