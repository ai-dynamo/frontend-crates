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

/// A model directory under the temp dir, removed on drop.
struct ModelDir(PathBuf);

impl ModelDir {
    fn new(files: &Value) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "mm-inkling2-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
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

/// Inkling-2-Small is `inkling2` with the same processor and tokenizer files.
#[test]
fn both_model_types_resolve_to_what_transformers_runs() {
    for model_type in ["inkling2_loop", "inkling2"] {
        let mut files = checkpoint();
        files["config.json"]["model_type"] = json!(model_type);
        assert_eq!(resolve(&files).unwrap(), table_spec(), "{model_type}");
    }
}

/// transformers reads the flat file when `processor_config.json` has no
/// image entry, and passes none of its keys to `Inkling2Processor`.
#[test]
fn a_flat_preprocessor_config_takes_the_default_placeholder() {
    let mut files = checkpoint();
    let nested = files
        .as_object_mut()
        .unwrap()
        .remove("processor_config.json")
        .unwrap();
    files["preprocessor_config.json"] = nested["image_processor"].clone();
    assert_eq!(resolve(&files).unwrap(), table_spec());
    files["preprocessor_config.json"]["image_token"] = json!("<|content_image|>");
    assert_eq!(resolve(&files).unwrap(), table_spec());
}

/// `Inkling2Processor` takes the tokenizer's `image_token` before its own, and
/// the tokenizer takes the id from `tokenizer.json`: an added token, else a
/// vocabulary entry.
#[test]
fn the_tokenizer_names_the_image_token_and_gives_its_id() {
    let mut files = checkpoint();
    let content_image = json!({"id": 200005, "content": "<|content_image|>"});
    files["tokenizer.json"]["added_tokens"]
        .as_array_mut()
        .unwrap()
        .push(content_image);
    let added_token = json!({"__type": "AddedToken", "content": "<|content_image|>"});
    for tokenizer_config in [
        json!({"extra_special_tokens": {"image_token": "<|content_image|>"}}),
        json!({"extra_special_tokens": {"image_token": added_token}}),
        json!({"image_token": added_token}),
        json!({"image_token": "<|unused_200054|>", "extra_special_tokens": {"image_token": "<|content_image|>"}}),
    ] {
        files["tokenizer_config.json"] = tokenizer_config;
        assert_eq!(resolve(&files).unwrap().image_token_id, 200005);
    }
    for tokenizer_config in [
        json!({"image_token": {"content": "<|content_image|>"}}),
        json!({"image_token": null}),
        json!({"added_tokens_decoder": {"2000540": {"content": "<|unused_200054|>"}}}),
    ] {
        files["tokenizer_config.json"] = tokenizer_config;
        assert_eq!(resolve(&files).unwrap(), table_spec());
    }
    files["tokenizer.json"] = json!({
        "added_tokens": [],
        "model": {"vocab": {"<|unused_200054|>": 200054}}
    });
    assert_eq!(resolve(&files).unwrap(), table_spec());
}

#[test]
fn a_non_square_size_keeps_height_and_width_apart() {
    let mut files = checkpoint();
    files["processor_config.json"]["image_processor"]["size"] = json!({"height": 20, "width": 80});
    let spec = resolve(&files).unwrap();
    assert_eq!((spec.patch_height, spec.patch_width), (20, 80));
}

/// transformers loads `Inkling2ImageProcessor` for these, at its default size.
#[test]
fn accepts_what_transformers_also_loads() {
    for edit in [
        (|image: &mut Value| image["image_processor_type"] = json!("Inkling2ImageProcessorFast"))
            as fn(&mut Value),
        |image| {
            image.as_object_mut().unwrap().remove("size");
        },
        |image| image["do_resize"] = json!(false),
    ] {
        let mut files = checkpoint();
        edit(&mut files["processor_config.json"]["image_processor"]);
        assert_eq!(resolve(&files).unwrap(), table_spec());
    }
}

#[test]
fn refuses_what_transformers_cannot_run_or_the_crate_cannot_honor() {
    let refused = |edit: fn(&mut Value)| {
        let mut files = checkpoint();
        edit(&mut files);
        resolve(&files).unwrap_err()
    };
    for edit in [
        (|files: &mut Value| {
            files["processor_config.json"]["image_processor"]["do_resize"] = json!(true)
        }) as fn(&mut Value),
        |files| files["processor_config.json"]["image_processor"]["do_resize"] = json!("true"),
        |files| files["processor_config.json"]["processor_class"] = json!("InklingProcessor"),
        |files| {
            files["processor_config.json"]["image_processor"]["image_processor_type"] =
                json!("InklingImageProcessor")
        },
        |files| {
            let image = &mut files["processor_config.json"]["image_processor"];
            image
                .as_object_mut()
                .unwrap()
                .remove("image_processor_type");
        },
        |files| files["processor_config.json"]["image_processor"]["size"] = Value::Null,
        |files| {
            files["processor_config.json"]["image_processor"]["size"]["longest_edge"] = json!(100)
        },
        |files| files["processor_config.json"]["image_processor"]["size"] = json!(40),
    ] {
        assert!(matches!(refused(edit), MmError::Unsupported { .. }));
    }
    for edit in [
        (|files: &mut Value| {
            files["processor_config.json"]["image_processor"]["size"]["width"] = json!(0)
        }) as fn(&mut Value),
        |files| {
            let size = &mut files["processor_config.json"]["image_processor"]["size"];
            size.as_object_mut().unwrap().remove("height");
        },
        |files| files["processor_config.json"]["image_token"] = json!(""),
        |files| files["processor_config.json"]["image_token"] = json!("<|nope|>"),
        |files| {
            files.as_object_mut().unwrap().remove("tokenizer.json");
        },
    ] {
        assert!(matches!(refused(edit), MmError::InvalidInput { .. }));
    }
}

/// The token id lives in the tokenizer files, which one processor file lacks.
#[test]
fn one_processor_file_cannot_resolve_the_token_id() {
    let files = checkpoint();
    let resolved = spec_from_hf_configs(
        &files["config.json"].to_string(),
        &files["processor_config.json"].to_string(),
    );
    let error = resolved.unwrap_err();
    assert!(matches!(error, MmError::Unsupported { .. }));
    assert!(
        error.to_string().contains("use spec_from_model_dir"),
        "{error}"
    );
}
