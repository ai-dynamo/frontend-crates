// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Spec resolution from the Inkling checkpoint files. The parity table
//! `mm_parity/inkling-small.json` replays the pixels; `tests/fixtures/mm_parity/generate.py
//! --family inkling` copies the checkpoint files into `tests/fixtures/inkling/`.

mod common;

use std::path::Path;

use dynamo_multimodal::MmError;
use dynamo_multimodal::models::inkling::InklingSpec;
use dynamo_multimodal::registry::{ProcessorSpec, spec_from_hf_configs, spec_from_model_dir};
use serde_json::{Value, json};

/// The spec SGLang's Python processor ran the parity table with.
fn table_spec() -> InklingSpec {
    let spec = &common::table("inkling-small.json")["spec_shared"];
    inkling(serde_json::from_value(spec.clone()).expect("the table spec deserializes"))
}

/// `config.json` and `processor_config.json` of thinkingmachines/Inkling-Small.
fn checkpoint() -> (Value, Value) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/inkling/checkpoint.json");
    let files = common::read_json(&path);
    (
        files["config.json"].clone(),
        files["processor_config.json"].clone(),
    )
}

fn inkling(spec: ProcessorSpec) -> InklingSpec {
    match spec {
        ProcessorSpec::Inkling(spec) => spec,
        _ => panic!("expected an inkling spec"),
    }
}

fn resolve(config: &Value) -> dynamo_multimodal::Result<InklingSpec> {
    let (_, processor_config) = checkpoint();
    spec_from_hf_configs(&config.to_string(), &processor_config.to_string()).map(inkling)
}

#[test]
fn the_checkpoint_resolves_to_what_sglang_runs() {
    let (config, processor_config) = checkpoint();
    let dir = std::env::temp_dir().join(format!("mm-inkling-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    std::fs::write(
        dir.join("processor_config.json"),
        processor_config.to_string(),
    )
    .unwrap();
    let spec = spec_from_model_dir(&dir).map(inkling);
    std::fs::remove_file(dir.join("processor_config.json")).unwrap();
    let config_only = spec_from_model_dir(&dir).map(inkling);
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(spec.unwrap(), table_spec());
    assert_eq!(config_only.unwrap(), table_spec());
}

/// SGLang's defaults: `InklingVisionConfig`'s patch size of 16, and the
/// renderer's placeholder unless `config.json` sets `image_token_id`.
#[test]
fn config_json_defaults_and_overrides() {
    let (config, _) = checkpoint();
    let mut defaults = config.clone();
    defaults["vision_config"]
        .as_object_mut()
        .unwrap()
        .remove("patch_size");
    assert_eq!(resolve(&defaults).unwrap().patch_size, 16);
    let mut with_id = config;
    with_id["image_token_id"] = json!(200054);
    assert_eq!(resolve(&with_id).unwrap().image_token_id, 200054);
}

/// SGLang builds no image path without a vision decoder width.
#[test]
fn a_checkpoint_without_a_vision_tower_takes_no_images() {
    let (mut config, _) = checkpoint();
    config["vision_config"]["decoder_dmodel"] = Value::Null;
    assert!(matches!(resolve(&config), Err(MmError::Unsupported { .. })));
}

/// An explicit null patch size reaches SGLang's processor as `None`, which it
/// cannot build; 0 is refused by the spec.
#[test]
fn refuses_malformed_values() {
    let invalid = |edit: fn(&mut Value)| {
        let (mut config, _) = checkpoint();
        edit(&mut config);
        assert!(matches!(
            resolve(&config),
            Err(MmError::InvalidInput { .. })
        ));
    };
    invalid(|config| config["vision_config"]["patch_size"] = Value::Null);
    invalid(|config| config["vision_config"]["patch_size"] = json!(0));
    invalid(|config| config["vision_config"]["patch_size"] = json!("40"));
    invalid(|config| config["image_token_id"] = json!(1_i64 << 40));
}
