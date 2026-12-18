// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `ModelFacts::image_marker` against the prompts of the parity tables in
//! `tests/fixtures/mm_parity/`. Each table records the unexpanded prompt that
//! its reference processor took, so the marker is checked against that
//! processor's prompt and not against the crate's own layout.

mod common;

use std::path::PathBuf;

use dynamo_multimodal::registry::{Marker, ProcessorSpec};
use dynamo_multimodal::token_layout::placeholder_positions;
use serde_json::{Value, json};

/// Every model table: a `*.json` with a target framework. The decode stage
/// tables have none.
fn tables() -> Vec<(String, Value)> {
    let mut paths: Vec<PathBuf> = (std::fs::read_dir(common::mm_parity()).unwrap())
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
        .collect();
    paths.sort();
    (paths.iter())
        .map(|path| {
            let name = path.file_stem().unwrap().to_string_lossy().into_owned();
            (name, common::read_json(path))
        })
        .filter(|(_, table)| table["target"].is_string())
        .collect()
}

/// The spec of a table case: `spec_shared`, which holds the spec fields every
/// case has, under the case's own fields.
fn spec(table: &Value, case: &Value) -> ProcessorSpec {
    let mut spec = table.get("spec_shared").cloned().unwrap_or(json!({}));
    (spec.as_object_mut().unwrap()).extend(case["spec"].as_object().unwrap().clone());
    let spec = if spec["family"] == "nemotron_vl" {
        common::nemotron_vl_spec(&spec)
    } else {
        spec
    };
    serde_json::from_value(spec).unwrap()
}

/// In each case that the reference served, the prompt holds the marker once
/// per image, in order, and `placeholder_positions` finds it from the marker.
/// The marker is the id at the feature positions for every family but Llama 4
/// and Phi-3 Vision.
#[test]
fn reference_prompts_hold_the_image_marker_once_per_image() {
    let tables = tables();
    assert!(tables.len() >= 20, "{} model tables", tables.len());
    for (name, table) in &tables {
        let mut served = 0;
        for case in table["cases"].as_array().unwrap() {
            // The cases that the reference and the crate both serve.
            if case.get("expected").is_none() || case.get("rust_error").is_some() {
                continue;
            }
            served += 1;
            let label = format!("{name} {}", case["name"]);
            let spec = spec(table, case);
            let own_marker = matches!(spec, ProcessorSpec::Llama4(_) | ProcessorSpec::Phi3V(_));
            let facts = spec.model_facts().unwrap();
            assert_eq!(
                facts.image_marker != Marker::Id(facts.token_ids.image),
                own_marker,
                "{label}"
            );

            let images = case["images"].as_array().unwrap().len();
            let sequences: Vec<[i32; 1]> = (1..=images as i32)
                .map(|k| match facts.image_marker {
                    Marker::Id(id) => [id],
                    Marker::Ordinal(_) => [-k],
                    _ => panic!("{label}: a marker this test does not know"),
                })
                .collect();
            let placeholders: Vec<&[i32]> = sequences.iter().map(|ids| &ids[..]).collect();
            let input_ids: Vec<i32> = serde_json::from_value(case["input_ids"].clone()).unwrap();
            let positions = placeholder_positions(&input_ids, &placeholders)
                .unwrap_or_else(|error| panic!("{label}: {error}"));
            assert_eq!(positions.len(), images, "{label}");
            // The feature id is not in the prompt before the layout writes it.
            if own_marker {
                let feature = facts.token_ids.image;
                assert!(!input_ids.contains(&feature), "{label}");
            }
        }
        assert!(served > 0, "{name}: no served case");
    }
}

/// The two families whose marker is not the id at the feature positions.
#[test]
fn llama4_and_phi3_vision_name_their_own_marker() {
    let facts = |table: &str| {
        let table = common::table(table);
        spec(&table, &table["cases"][0]).model_facts().unwrap()
    };
    // `<|image|>` in the prompt, `<|patch|>` at the feature positions.
    let llama4 = facts("llama-4-scout.json");
    assert_eq!(
        (llama4.image_marker, llama4.token_ids.image),
        (Marker::Id(200090), 200092)
    );
    // `-k` for image `k` in the prompt; `<|image|>` is what the model reads.
    let phi3 = facts("phi-3.5-vision.json");
    assert_eq!(
        (phi3.image_marker, phi3.token_ids.image),
        (Marker::Ordinal(32044), 32044)
    );
}
