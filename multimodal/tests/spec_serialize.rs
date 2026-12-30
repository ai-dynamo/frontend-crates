// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Every fixture spec, and every spec that a fixture checkpoint resolves to,
//! passes `ProcessorSpec::validate` and serializes to JSON that
//! `processor_from_spec` reads back to the same spec.

mod common;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use dynamo_multimodal::models::nemotron_vl::NemotronVlProcessor;
use dynamo_multimodal::registry::{
    ProcessorSpec, processor_from_spec, spec_from_hf_configs, spec_from_model_dir,
};
use serde_json::{Value, json};

type Found = (String, Result<ProcessorSpec, String>);

const SOFT_TOKENS_100: &str =
    "gemma4 spec: max_soft_tokens must be one of [70, 140, 280, 560, 1120], got 100";

/// Table cases whose `rust_error` the crate gives when it builds the spec,
/// with the error of `validate`.
const REFUSED_AT_BUILD: [(&str, &str); 2] = [
    (
        "mm_parity/gemma-4-12B.json rgb_96x80.png max_soft_tokens 100",
        SOFT_TOKENS_100,
    ),
    (
        "mm_parity/gemma-4-31B-it.json rgb_96x80.png max_soft_tokens 100",
        SOFT_TOKENS_100,
    ),
];

#[test]
fn every_fixture_spec_round_trips() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let name = |path: &Path| path.strip_prefix(&fixtures).unwrap().display().to_string();
    let tables = tables();
    let mut found: Vec<Found> = Vec::new();
    let mut failures = Vec::new();
    for path in &tables {
        let table = common::read_json(path);
        for case in table["cases"].as_array().unwrap() {
            let case_name = format!("{} {}", name(path), case["name"].as_str().unwrap());
            // A table spec that does not parse would pass a row that expects a refusal.
            match parse(case_spec(&table, case)) {
                Ok(spec) => found.push((case_name, Ok(spec))),
                Err(error) => failures.push(format!("{case_name} does not parse: {error}")),
            }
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
        parse(muse_spark_omni()),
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
        let valid = spec.validate();
        match serde_json::from_str::<ProcessorSpec>(&json) {
            Ok(back)
                if format!("{back:?}") == format!("{spec:?}")
                    && serde_json::to_string(&back).unwrap() == json
                    && processor_from_spec(&json).is_ok() == valid.is_ok() =>
            {
                let family = format!("{spec:?}");
                *counts
                    .entry(family.split('(').next().unwrap().to_string())
                    .or_default() += 1;
                let refused = REFUSED_AT_BUILD.iter().find(|(case, _)| *case == name);
                let error = valid.err().map(|error| error.to_string());
                if error.as_deref() != refused.map(|(_, error)| *error) {
                    failures.push(format!("{name}: {spec:?} validate gives {error:?}"));
                }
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

/// JSON writes a non-finite value as null, which reads back as another spec
/// or as none, so `validate` and `merge_patch` refuse it.
#[test]
fn a_spec_with_a_non_finite_value_fails_validate_and_merge_patch() {
    let Ok(ProcessorSpec::MuseSparkOmni(mut muse)) = parse(muse_spark_omni()) else {
        panic!("the muse_spark spec does not parse");
    };
    (muse.video.as_mut().unwrap()).sampling_fps = Some(f64::NAN);
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/glm5_next_video/fps30_3s/case.json");
    let Ok(ProcessorSpec::Glm5NextImage(glm)) = parse(common::read_json(&path)["spec"].clone())
    else {
        panic!("{} has no glm5_next pixel spec", path.display());
    };
    let mut glm = glm.planner;
    (glm.video.as_mut().unwrap()).image_mean[0] = f32::INFINITY;
    for (spec, error) in [
        (
            ProcessorSpec::MuseSparkOmni(muse),
            "muse_spark spec: video sampling_fps must be finite",
        ),
        (
            ProcessorSpec::Glm5Next(glm),
            "glm5_next: video image_mean and image_std must be finite",
        ),
    ] {
        assert_eq!(spec.validate().unwrap_err().to_string(), error);
        let patch = json!({"max_image_tokens": 2048});
        assert_eq!(
            (spec.merge_patch(patch.as_object().unwrap()))
                .unwrap_err()
                .to_string(),
            "the spec does not read back from its JSON"
        );
    }
}

fn muse_spark_omni() -> Value {
    json!({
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
    })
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
