// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Spec resolution from the Inkling 2 checkpoint files. The parity table
//! `mm_parity/inkling-2-mini.json` replays the counts; `tests/fixtures/mm_parity/generate.py
//! --family inkling2` copies the checkpoint files into `tests/fixtures/inkling2/`.

mod common;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use dynamo_multimodal::MmError;
use dynamo_multimodal::models::inkling2::Inkling2Spec;
use dynamo_multimodal::registry::{ProcessorSpec, spec_from_hf_configs, spec_from_model_dir};
use serde_json::{Value, json};

/// The spec `Inkling2Processor` ran the parity table with.
fn table_spec() -> Inkling2Spec {
    let spec = &common::table("inkling-2-mini.json")["spec_shared"];
    inkling2(serde_json::from_value(spec.clone()).expect("the table spec deserializes"))
}

/// The files of thinkingmachines/Inkling-2-Mini that the resolver reads.
fn checkpoint() -> Value {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/inkling2/checkpoint.json");
    common::read_json(&path)
}

fn inkling2(spec: ProcessorSpec) -> Inkling2Spec {
    match spec {
        ProcessorSpec::Inkling2(spec) => spec,
        _ => panic!("expected an inkling2 spec"),
    }
}

struct ModelDir(PathBuf);

impl ModelDir {
    fn new(files: &Value) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        // `create_dir` fails on a directory that an earlier run with the same id left behind.
        let dir = loop {
            let dir = std::env::temp_dir().join(format!(
                "mm-inkling2-test-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match std::fs::create_dir(&dir) {
                Ok(()) => break dir,
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => panic!("{error}"),
            }
        };
        for (name, json) in files.as_object().unwrap() {
            std::fs::write(dir.join(name), json.to_string()).unwrap();
        }
        Self(dir)
    }
}

impl Drop for ModelDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn resolve(files: &Value) -> dynamo_multimodal::Result<Inkling2Spec> {
    spec_from_model_dir(&ModelDir::new(files).0).map(inkling2)
}

#[test]
fn a_compact_tokenizer_fixture_is_outside_the_published_configuration() {
    let mut files = checkpoint();
    files["tokenizer_config.json"] = json!({});
    assert!(matches!(
        resolve(&files),
        Err(MmError::Unsupported { message, .. }) if message.contains("published tokenizer")
    ));
}

#[test]
fn refuses_geometry_that_disagrees_with_the_processor() {
    for (key, value) in [
        ("native_patch_size", json!(16)),
        ("adapter_merge_size", json!(3)),
        ("num_channels", json!(1)),
        ("temporal_patch_size", json!(1)),
        ("text_hidden_size", json!(4608)),
    ] {
        let mut files = checkpoint();
        files["config.json"]["vision_config"][key] = value;
        assert!(
            matches!(
                resolve(&files),
                Err(MmError::InvalidInput { message, .. }) if message.contains("geometry")
            ),
            "{key}"
        );
    }
}

#[test]
fn refuses_a_marker_the_model_cannot_use() {
    let mut files = checkpoint();
    files["config.json"]["image_token_id"] = json!(200055);
    assert!(matches!(
        resolve(&files),
        Err(MmError::InvalidInput { message, .. }) if message.contains("image marker")
    ));
    files["config.json"]["image_token_id"] = json!(200054);
    files["config.json"]["text_config"]["vocab_size"] = json!(200054);
    assert!(matches!(
        resolve(&files),
        Err(MmError::InvalidInput { message, .. }) if message.contains("embedding table")
    ));
}

#[test]
fn refuses_processor_overrides_before_loading_the_tokenizer() {
    let mut files = checkpoint();
    files["processor_config.json"]["image_processor"]["size"]["width"] = json!(80);
    assert!(matches!(
        resolve(&files),
        Err(MmError::Unsupported { message, .. }) if message.contains("processor configuration")
    ));
    let mut files = checkpoint();
    files["special_tokens_map.json"] = json!({"image_token": "<|content_image|>"});
    assert!(matches!(
        resolve(&files),
        Err(MmError::Unsupported { message, .. }) if message.contains("special_tokens_map.json")
    ));
}

#[test]
fn one_processor_file_cannot_resolve_the_token_id() {
    let files = checkpoint();
    assert!(matches!(
        spec_from_hf_configs(
            &files["config.json"].to_string(),
            &files["processor_config.json"].to_string(),
        ),
        Err(MmError::Unsupported { .. })
    ));
}

// The shipped tokenizer is 26 MB. Run against downloaded checkpoint configs
// instead of checking a second copy of those files into the repository.
#[test]
#[ignore = "requires INKLING2_MINI_DIR and INKLING2_SMALL_DIR"]
fn both_published_checkpoints_resolve_to_the_parity_spec() {
    use dynamo_multimodal::processor::MediaMetadata;
    use dynamo_multimodal::registry::build_processor;

    for var in ["INKLING2_MINI_DIR", "INKLING2_SMALL_DIR"] {
        let path = PathBuf::from(std::env::var_os(var).expect(var));
        let spec = spec_from_model_dir(&path).unwrap_or_else(|error| panic!("{var}: {error}"));
        assert_eq!(inkling2(spec.clone()), table_spec(), "{var}");
        let processor = build_processor(spec).unwrap();
        let media = [MediaMetadata::Image {
            width: 81,
            height: 40,
        }];
        assert_eq!(processor.num_media_tokens(&media[0]).unwrap(), 3, "{var}");
        let input = [200005, 200054, 1000];
        let layout = processor.layout_from_metadata(&input, &media).unwrap();
        let expanded =
            dynamo_multimodal::token_layout::apply_layout(&input, &layout, &[3], 64).unwrap();
        assert_eq!(
            expanded.input_ids,
            [200005, 200054, 200054, 200054, 1000],
            "{var}"
        );
    }
}
