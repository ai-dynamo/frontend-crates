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

/// A vocabulary entry makes the tokenizers library load the added token at `id`.
fn add_token(files: &mut Value, id: u32, content: &str) {
    let tokenizer = &mut files["tokenizer.json"];
    (tokenizer["added_tokens"].as_array_mut().unwrap()).push(json!({
        "id": id,
        "content": content,
        "single_word": false,
        "lstrip": false,
        "rstrip": false,
        "normalized": false,
        "special": true
    }));
    tokenizer["model"]["vocab"][content] = json!(id);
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
/// the id is the added token of `tokenizer.json`.
#[test]
fn the_tokenizer_names_the_image_token_and_gives_its_id() {
    let mut files = checkpoint();
    add_token(&mut files, 200005, "<|content_image|>");
    files["config.json"]["image_token_id"] = json!(200005);
    let added_token = json!({"__type": "AddedToken", "content": "<|content_image|>"});
    for tokenizer_config in [
        json!({"extra_special_tokens": {"image_token": "<|content_image|>"}}),
        json!({"extra_special_tokens": {"image_token": added_token}}),
        json!({"additional_special_tokens": {"image_token": "<|content_image|>"}}),
        json!({"extra_special_tokens": "", "additional_special_tokens": {"image_token": "<|content_image|>"}}),
        json!({"extra_special_tokens": 0, "additional_special_tokens": {"image_token": "<|content_image|>"}}),
        json!({"image_token": added_token}),
        json!({"image_token": "<|unused_200054|>", "extra_special_tokens": {"image_token": "<|content_image|>"}}),
        json!({"model_specific_special_tokens": {"image_token": added_token}}),
        json!({"extra_special_tokens": null, "model_specific_special_tokens": {"image_token": "<|content_image|>"}}),
        json!({"image_token": "<|content_image|>", "model_specific_special_tokens": {"image_token": "<|unused_200054|>"}}),
        json!({"extra_special_tokens": {}, "model_specific_special_tokens": {"image_token": "<|content_image|>"}}),
        json!({"image_token": {"__type": "AddedToken", "content": "<|unused_200054|>"}, "model_specific_special_tokens": {"image_token": "<|content_image|>"}}),
    ] {
        files["tokenizer_config.json"] = tokenizer_config;
        assert_eq!(resolve(&files).unwrap().image_token_id, 200005);
    }
    files["config.json"]
        .as_object_mut()
        .unwrap()
        .remove("image_token_id");
    for tokenizer_config in [
        json!({"image_token": {"content": "<|content_image|>"}}),
        json!({"extra_special_tokens": {"endoftext": "<|endoftext|>"}, "model_specific_special_tokens": {"image_token": "<|content_image|>"}}),
    ] {
        files["tokenizer_config.json"] = tokenizer_config;
        let expected = Inkling2Spec {
            content_image_id: Some(200005),
            ..table_spec()
        };
        assert_eq!(resolve(&files).unwrap(), expected);
    }
    // `from_pretrained` reads special_tokens_map.json only without `added_tokens_decoder`.
    files["tokenizer_config.json"] = json!({});
    for special_tokens_map in [
        json!({"image_token": "<|content_image|>"}),
        json!({"image_token": {"content": "<|content_image|>"}}),
        json!({"extra_special_tokens": {"image_token": "<|content_image|>"}}),
    ] {
        files["special_tokens_map.json"] = special_tokens_map;
        assert!(matches!(resolve(&files), Err(MmError::InvalidInput { .. })));
        files["config.json"]["image_token_id"] = json!(200005);
        assert_eq!(resolve(&files).unwrap().image_token_id, 200005);
        files["config.json"]
            .as_object_mut()
            .unwrap()
            .remove("image_token_id");
    }
    files["tokenizer_config.json"] =
        json!({"image_token": {"__type": "AddedToken", "content": "<|unused_200054|>"}});
    files["special_tokens_map.json"] = json!({"image_token": "<|content_image|>"});
    files["config.json"]["image_token_id"] = json!(200005);
    assert_eq!(resolve(&files).unwrap().image_token_id, 200005);
    files["config.json"]
        .as_object_mut()
        .unwrap()
        .remove("image_token_id");
}

/// The vision tower packs square cells of `patch_size × spatial_merge_size`,
/// and the aliases that `config.json` writes win over those names. A `size`
/// in `tokenizer_config.json` wins over the image processor's.
#[test]
fn the_size_is_the_vision_cell() {
    let mut files = checkpoint();
    files["processor_config.json"]["image_processor"]["size"] = json!({"height": 32, "width": 32});
    for vision_config in [
        json!({"native_patch_size": 16}),
        json!({"patch_size": 16}),
        json!({"native_patch_size": 16, "patch_size": 20}),
        json!({"patch_size": 8, "spatial_merge_size": 3, "adapter_merge_size": 4}),
    ] {
        files["config.json"]["vision_config"] = vision_config;
        files["config.json"]["vision_config"]["text_hidden_size"] = json!(2304);
        let spec = resolve(&files).unwrap();
        assert_eq!((spec.patch_height, spec.patch_width), (32, 32));
    }
    files["processor_config.json"]["image_processor"]["size"] = json!({"height": 40, "width": 40});
    files["tokenizer_config.json"] = json!({"size": {"height": 32, "width": 32}});
    let spec = resolve(&files).unwrap();
    assert_eq!((spec.patch_height, spec.patch_width), (32, 32));
}

/// transformers loads `Inkling2Processor` and `Inkling2ImageProcessor` for
/// these, at the default size. `AutoProcessor` reads a nested class only from a
/// standalone preprocessor_config.json, and without any class it takes the class
/// of the model type.
#[test]
fn accepts_what_transformers_also_loads() {
    for edit in [
        (|files: &mut Value| {
            files["processor_config.json"]["image_processor"]["image_processor_type"] =
                json!("Inkling2ImageProcessorFast")
        }) as fn(&mut Value),
        |files| {
            let image = &mut files["processor_config.json"]["image_processor"];
            image.as_object_mut().unwrap().remove("size");
        },
        |files| files["processor_config.json"]["image_processor"]["do_resize"] = json!(false),
        |files| {
            files["processor_config.json"]["image_processor"]["processor_class"] =
                json!("CLIPProcessor")
        },
        |files| {
            let processor = files["processor_config.json"].as_object_mut().unwrap();
            processor.remove("processor_class");
        },
        |files| {
            let processor = files["processor_config.json"].as_object_mut().unwrap();
            processor.remove("processor_class");
            processor["image_processor"]["processor_class"] = json!("CLIPProcessor");
        },
        |files| {
            files["processor_config.json"]["image_processor"]["auto_map"] =
                json!({"AutoProcessor": "custom_processor.Inkling2Processor"})
        },
        |files| {
            files["tokenizer_config.json"] = json!({"split_special_tokens": true});
            files["special_tokens_map.json"] = json!({"split_special_tokens": false});
        },
        |files| {
            files["tokenizer_config.json"] =
                json!({"extra_special_tokens": {"padding": "max_length"}})
        },
        |files| {
            files["tokenizer_config.json"] = json!({
                "padding": false,
                "extra_special_tokens": {"endoftext": "<|endoftext|>"},
                "additional_special_tokens": {"padding": "max_length"}
            })
        },
        |files| {
            files["tokenizer_config.json"] = json!({"tokenizer_class": "PreTrainedTokenizerFast"})
        },
        |files| {
            files["tokenizer_config.json"] = json!({"tokenizer_class": "PreTrainedTokenizerFast"});
            files["config.json"]["tokenizer_class"] = json!("BertTokenizer");
        },
        |files| files["tokenizer_config.json"] = json!({"tokenizer_class": "TokenizersBackend"}),
        |files| {
            files["tokenizer_config.json"] = json!({
                "padding": false,
                "extra_special_tokens": {"endoftext": "<|endoftext|>"},
                "model_specific_special_tokens": {"padding": "max_length"}
            })
        },
        |files| {
            let image = &mut files["processor_config.json"]["image_processor"];
            image["image_mean"] = json!([0.5, 0.5]);
            image["do_normalize"] = json!(false);
        },
        |files| files["processor_config.json"]["image_processor"]["image_std"] = json!(0.5),
        |files| files["processor_config.json"]["image_processor"]["image_mean"] = json!([0.5]),
        |files| {
            let image = &mut files["processor_config.json"]["image_processor"];
            image["image_mean"] = json!([0.5, 0.5]);
            image["do_normalize"] = Value::Null;
        },
        |files| {
            let image = &mut files["processor_config.json"]["image_processor"];
            image["rescale_factor"] = json!(0);
            image["do_normalize"] = json!(false);
        },
        |files| {
            let image = &mut files["processor_config.json"]["image_processor"];
            image["rescale_factor"] = Value::Null;
            image["do_rescale"] = json!(false);
        },
        |files| files["tokenizer_config.json"] = json!({"eos_token": null, "model_max_length": 8}),
        |files| {
            files["tokenizer_config.json"] = json!({"eos_token": 1, "pad_token": {}});
            files["special_tokens_map.json"] =
                json!({"eos_token": "<|endoftext|>", "pad_token": "<|endoftext|>"});
        },
        |files| files["processor_config.json"]["auto_map"] = json!([]),
        |files| files["processor_config.json"]["image_processor"]["auto_map"] = json!("x"),
        |files| files["config.json"]["auto_map"] = json!([]),
        |files| files["config.json"]["auto_map"] = json!("AutoProcessor"),
        |files| files["processor_config.json"]["auto_map"] = json!(["AutoImageProcessor"]),
        |files| {
            files["video_preprocessor_config.json"] = json!({"auto_map": ["AutoVideoProcessor"]})
        },
        |files| files["video_preprocessor_config.json"] = json!({"auto_map": null}),
        |files| {
            let processor = files["processor_config.json"].as_object_mut().unwrap();
            processor.remove("processor_class");
            files["tokenizer_config.json"]["processor_class"] = json!("Inkling2Processor");
            files["config.json"]["auto_map"] = json!(["AutoProcessor"]);
        },
        |files| {
            files["tokenizer_config.json"] = json!({
                "extra_special_tokens": {"endoftext": "<|endoftext|>"},
                "additional_special_tokens": "x"
            });
            files["special_tokens_map.json"] =
                json!({"additional_special_tokens": ["<|endoftext|>"]});
        },
        |files| {
            files["tokenizer_config.json"] =
                json!({"additional_special_tokens": ["<|endoftext|>"]});
            files["special_tokens_map.json"] = json!({"additional_special_tokens": "x"});
        },
        |files| files["config.json"]["vision_config"] = Value::Null,
        |files| files["video_preprocessor_config.json"] = json!([]),
        |files| {
            files["tokenizer_config.json"] = json!({
                "extra_special_tokens": ["<|endoftext|>"],
                "additional_special_tokens": "x"
            });
            files["special_tokens_map.json"] = json!({});
        },
        |files| {
            files["tokenizer_config.json"] = json!({"additional_special_tokens": 12});
            files["special_tokens_map.json"] = json!({"extra_special_tokens": null});
        },
        |files| {
            files["config.json"]["auto_map"] =
                json!({"AutoProcessor": "missing.NonInklingProcessor"})
        },
        |files| files["config.json"]["auto_map"] = json!(["AutoTokenizer"]),
        |files| {
            files["config.json"]["auto_map"] =
                json!({"AutoModelForSequenceClassification": "missing.Classifier"})
        },
        |files| files["config.json"]["vision_config"]["model_type"] = json!("inkling2_vision"),
        |files| {
            files["config.json"]["model_type"] = json!("inkling2");
            files["config.json"]["vision_config"]["model_type"] = json!("vit");
            files["config.json"]["vision_config"]["auto_map"] = json!({"AutoModel": null});
        },
        |files| {
            files["config.json"]["vision_config"]["auto_map"] =
                json!({"AutoImageProcessor": "custom.ImageProcessor"})
        },
        |files| {
            files["config.json"]["vision_config"]["auto_map"] =
                json!({"AutoModel": "missing.Inkling2VisionModel"})
        },
        |files| {
            files["config.json"]["model_type"] = json!("inkling2");
            files["config.json"]["vision_config"]["model_type"] = Value::Null;
        },
        |files| files["config.json"]["text_config"]["model_type"] = json!("inkling2_loop_text"),
        |files| files["config.json"]["text_config"]["vocab_size"] = json!(200055),
        |files| files["config.json"]["vocab_size"] = json!(100),
        |files| {
            files["config.json"]["model_type"] = json!("inkling2");
            files["config.json"]["text_config"]["model_type"] = json!("inkling2_text");
            files["config.json"]["vision_config"]["model_type"] = json!("llama");
        },
        |files| {
            let vision = files["config.json"]["vision_config"]
                .as_object_mut()
                .unwrap();
            vision.remove("text_hidden_size");
            files["config.json"]["text_config"]["hidden_size"] = json!(4608);
        },
        |files| {
            let text = files["config.json"]["text_config"].as_object_mut().unwrap();
            text.remove("hidden_size");
        },
        |files| {
            files["config.json"]["model_type"] = json!("inkling2");
            files["config.json"]["text_config"] = Value::Null;
            let vision = files["config.json"]["vision_config"]
                .as_object_mut()
                .unwrap();
            vision.remove("text_hidden_size");
        },
        |files| {
            files["video_preprocessor_config.json"] =
                json!({"auto_map": {"AutoVideoProcessor": "custom.VideoProcessor"}})
        },
        |files| {
            let processor = files["processor_config.json"].as_object_mut().unwrap();
            processor.remove("processor_class");
            processor.insert(
                "auto_map".into(),
                json!({"AutoProcessor": "custom.Processor"}),
            );
            let mut image = processor.remove("image_processor").unwrap();
            image["auto_map"] = json!({"AutoProcessor": null});
            files["preprocessor_config.json"] = image;
        },
    ] {
        let mut files = checkpoint();
        edit(&mut files);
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
        |files| {
            files["processor_config.json"]
                .as_object_mut()
                .unwrap()
                .remove("processor_class");
            files["tokenizer_config.json"] = json!({"processor_class": "CLIPProcessor"});
        },
        |files| {
            files["processor_config.json"]
                .as_object_mut()
                .unwrap()
                .remove("processor_class");
            files["config.json"]["processor_class"] = json!("CLIPProcessor");
        },
        |files| {
            let processor = (files.as_object_mut().unwrap())
                .remove("processor_config.json")
                .unwrap();
            files["preprocessor_config.json"] = processor["image_processor"].clone();
            files["preprocessor_config.json"]["processor_class"] = json!("CLIPProcessor");
        },
        |files| {
            files["processor_config.json"]["image_processor"]["auto_map"] =
                json!({"AutoImageProcessor": "custom_processor.Inkling2ImageProcessor"})
        },
        |files| {
            files["processor_config.json"]["auto_map"] =
                json!({"AutoProcessor": "custom_processor.Inkling2Processor"})
        },
        |files| files["config.json"]["auto_map"] = json!({"AutoConfig": "custom.Inkling2Config"}),
        |files| {
            files["tokenizer_config.json"] =
                json!({"auto_map": {"AutoTokenizer": ["custom.Inkling2Tokenizer", null]}})
        },
        |files| {
            files["tokenizer_config.json"] =
                json!({"fast_tokenizer_files": ["tokenizer.4.0.0.json"]})
        },
        |files| files["tokenizer_config.json"] = json!({"size": null}),
        |files| {
            files["tokenizer_config.json"] =
                json!({"auto_map": [null, "custom_tokenizer.InklingTokenizer"]})
        },
        |files| files["tokenizer_config.json"] = json!({"do_resize": true}),
        |files| files["tokenizer_config.json"] = json!({"truncation": true}),
        |files| files["tokenizer_config.json"] = json!({"padding": "max_length"}),
        |files| files["tokenizer_config.json"] = json!({"max_length": 4}),
        |files| files["tokenizer_config.json"] = json!({"max_length": false}),
        |files| files["tokenizer_config.json"] = json!({"tokenizer_truncation": {"max_length": 4}}),
        |files| {
            files["tokenizer_config.json"] =
                json!({"padding": false, "extra_special_tokens": {"padding": "max_length"}})
        },
        |files| {
            files["tokenizer_config.json"] = json!({});
            files["special_tokens_map.json"] = json!({"do_resize": true});
        },
        |files| files["tokenizer_config.json"] = json!({"audio_token": "<|endoftext|>"}),
        |files| files["tokenizer_config.json"] = json!({"tokenizer_class": "BertTokenizer"}),
        |files| files["config.json"]["tokenizer_class"] = json!("BertTokenizer"),
        |files| {
            files["tokenizer_config.json"] = json!({"padding": false, "model_specific_special_tokens": {"padding": "max_length"}})
        },
        |files| {
            files["tokenizer_config.json"] =
                json!({"padding": false, "additional_special_tokens": {"padding": "max_length"}})
        },
        |files| {
            files["tokenizer_config.json"] = json!({});
            files["special_tokens_map.json"] =
                json!({"add_bos_token": true, "bos_token": "<|unused_200054|>"});
        },
        |files| files["tokenizer_config.json"] = json!({"eos_token": "<|unused_200054|>"}),
        |files| {
            files["tokenizer_config.json"] =
                json!({"extra_special_tokens": {"content_image": "<|unused_200054|>"}})
        },
        |files| {
            files["tokenizer.json"]["post_processor"] = json!({"type": "TemplateProcessing", "single": [], "pair": [], "special_tokens": {}})
        },
        |files| files["processor_config.json"]["chat_template"] = json!("{{ messages }}"),
        |files| files["processor_config.json"]["image_processor"]["patch_size"] = json!(14),
        |files| files["tokenizer_config.json"] = json!({"padding": null}),
        |files| {
            files["tokenizer.json"]["truncation"] = json!({"max_length": 4, "strategy": "LongestFirst", "stride": 0, "direction": "Right"})
        },
        |files| {
            files["tokenizer_config.json"] = json!({});
            files["special_tokens_map.json"] = json!({"model_specific_special_tokens": null});
        },
        |files| files["tokenizer_config.json"] = json!({"auto_map": null}),
        |files| files["tokenizer_config.json"] = json!({"auto_map": []}),
        |files| files["tokenizer.json"]["model"]["type"] = json!("WordPiece"),
        |files| files["tokenizer.json"]["model"]["fuse_unk"] = json!(true),
        |files| files["tokenizer.json"]["pre_tokenizer"] = json!({"type": "Whitespace"}),
        |files| files["tokenizer.json"]["decoder"] = json!({"type": "BPEDecoder"}),
        |files| files["tokenizer.json"]["post_processor"] = json!({"type": "ByteLevel"}),
        |files| files["tokenizer.json"]["version"] = json!("2.0"),
        |files| files["tokenizer.json"]["foo"] = json!(1),
        |files| files["tokenizer_config.json"] = json!({"auto_map": [null, null]}),
        |files| files["processor_config.json"]["auto_map"] = json!(["AutoProcessor"]),
        |files| files["config.json"]["auto_map"] = json!(["AutoConfig"]),
        |files| {
            files["processor_config.json"]["image_processor"]["auto_map"] =
                json!("AutoImageProcessor")
        },
        |files| {
            files["tokenizer_config.json"] = json!({});
            files["added_tokens.json"] = json!({});
        },
        |files| {
            let processor = files["processor_config.json"].as_object_mut().unwrap();
            processor.remove("processor_class");
            files["video_preprocessor_config.json"] = json!({"auto_map": ["AutoProcessor"]});
        },
        |files| {
            let processor = files["processor_config.json"].as_object_mut().unwrap();
            processor.remove("processor_class");
            let mut image = processor.remove("image_processor").unwrap();
            image["auto_map"] = json!(["AutoProcessor"]);
            files["preprocessor_config.json"] = image;
        },
        |files| {
            let processor = files["processor_config.json"].as_object_mut().unwrap();
            processor.remove("processor_class");
            files["config.json"]["processor_class"] = json!("Inkling2Processor");
            files["config.json"]["auto_map"] = json!(["AutoProcessor"]);
        },
        |files| files["config.json"]["auto_map"] = json!({"AutoConfig": null}),
        |files| files["config.json"]["configuration_files"] = json!(["config.5.0.0.json"]),
        |files| {
            files["config.json"]["auto_map"] =
                json!({"AutoModelForImageTextToText": "custom.Inkling2Model"})
        },
        |files| files["config.json"]["auto_map"] = json!({"AutoModelForImageTextToText": null}),
        |files| files["config.json"]["auto_map"] = json!(["AutoModelForImageTextToText"]),
        |files| files["config.json"]["vision_config"]["model_type"] = json!("vit"),
        |files| files["config.json"]["vision_config"]["auto_map"] = json!({"AutoModel": null}),
        |files| files["config.json"]["vision_config"]["auto_map"] = json!(["AutoModel"]),
        |files| {
            files["config.json"]["model_type"] = json!("inkling2");
            files["config.json"]["vision_config"]["model_type"] = json!([]);
        },
        |files| {
            files["config.json"]["model_type"] = json!("inkling2");
            files["config.json"]["vision_config"]["model_type"] = json!({});
        },
        |files| files["config.json"]["text_config"]["model_type"] = json!(["inkling2_loop_text"]),
        |files| files["config.json"]["text_config"]["model_type"] = json!("llama"),
        |files| files["config.json"]["text_config"]["model_type"] = Value::Null,
        |files| files["config.json"]["text_config"]["model_type"] = json!("inkling2_text"),
        |files| {
            files["config.json"]["model_type"] = json!("inkling2");
            files["config.json"]["text_config"]["model_type"] = json!("inkling2_loop_text");
        },
        |files| {
            files["config.json"]["model_type"] = json!("inkling2");
            files["config.json"]["text_config"]["model_type"] = Value::Null;
        },
        |files| {
            files["config.json"]["model_type"] = json!("inkling2");
            files["config.json"]["text_config"]["model_type"] = json!({});
        },
        |files| {
            let processor = files["processor_config.json"].as_object_mut().unwrap();
            processor.remove("processor_class");
            processor.insert(
                "auto_map".into(),
                json!({"AutoProcessor": "custom.Processor"}),
            );
        },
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
        |files| {
            files["processor_config.json"]["image_processor"]["size"] =
                json!({"height": 20, "width": 40})
        },
        |files| files["tokenizer_config.json"] = json!({"size": {"height": 20, "width": 80}}),
        |files| {
            files["tokenizer_config.json"] = json!({});
            files["special_tokens_map.json"] = json!({"size": {"height": 40, "width": 40}});
        },
        |files| {
            files["tokenizer.json"] = json!({
                "added_tokens": [],
                "model": {"vocab": {"<|unused_200054|>": 200054}}
            })
        },
        |files| files["tokenizer_config.json"] = json!({"split_special_tokens": true}),
        |files| files["tokenizer_config.json"] = json!({"split_special_tokens": "false"}),
        |files| files["tokenizer_config.json"] = json!({"split_special_tokens": null}),
        |files| {
            files["tokenizer_config.json"] = json!({"split_special_tokens": false});
            files["special_tokens_map.json"] = json!({"split_special_tokens": "false"});
        },
        |files| {
            for added in files["tokenizer.json"]["added_tokens"]
                .as_array_mut()
                .unwrap()
            {
                added["single_word"] = json!(true);
            }
        },
        |files| add_token(files, 1, "<|unused_200054|><|unused_200054|>"),
        |files| files["config.json"]["vision_config"] = json!({"native_patch_size": 16}),
        |files| files["config.json"]["vision_config"] = json!({"patch_size": 20.0}),
        |files| files["config.json"]["vision_config"] = json!({"num_channels": 1}),
        |files| {
            add_token(
                files,
                1,
                "<|vision_start|><|unused_200054|><|unused_200054|>",
            )
        },
        |files| files["tokenizer.json"]["added_tokens"][0]["rstrip"] = json!(true),
        |files| files["tokenizer.json"]["normalizer"] = json!({"type": "Prepend", "prepend": "X"}),
        |files| {
            files["tokenizer_config.json"] = json!({"extra_special_tokens": {
                "content": "ordinary",
                "other_token": "<|unused_200054|><|unused_200054|>"
            }})
        },
        |files| {
            files["tokenizer_config.json"] = json!({});
            files["special_tokens_map.json"] = json!({"split_special_tokens": true});
        },
        |files| files["tokenizer_config.json"] = json!({"image_token": null}),
        |files| {
            files["tokenizer_config.json"] =
                json!({"model_specific_special_tokens": {"image_token": null}})
        },
        |files| {
            files["tokenizer_config.json"] = json!({});
            files["special_tokens_map.json"] = json!({"image_token": null});
        },
        |files| files["processor_config.json"]["image_token"] = Value::Null,
        |files| files["processor_config.json"]["image_processor"]["image_mean"] = json!([0.5, 0.5]),
        |files| files["processor_config.json"]["image_processor"]["image_std"] = json!([0.5, 0.5]),
        |files| files["tokenizer_config.json"] = json!({"added_tokens_decoder": null}),
        |files| files["tokenizer_config.json"] = json!({"added_tokens_decoder": []}),
        |files| files["config.json"]["image_token_id"] = json!(4),
        |files| files["config.json"]["image_token_id"] = Value::Null,
        |files| files["processor_config.json"]["image_processor"]["rescale_factor"] = json!(0),
        |files| files["processor_config.json"]["image_processor"]["rescale_factor"] = Value::Null,
        |files| files["processor_config.json"]["image_processor"]["rescale_factor"] = json!("0.5"),
        |files| {
            let image = &mut files["processor_config.json"]["image_processor"];
            image["rescale_factor"] = json!([0.5]);
            image["do_rescale"] = json!(false);
        },
        |files| files["processor_config.json"]["image_processor"]["do_rescale"] = json!([]),
        |files| files["processor_config.json"]["image_processor"]["do_convert_rgb"] = json!(false),
        |files| {
            files["processor_config.json"]["image_processor"]["image_std"] = json!([0.5, 0, 0.5])
        },
        |files| {
            let image = &mut files["processor_config.json"]["image_processor"];
            image["image_mean"] = json!({});
            image["do_normalize"] = json!(false);
        },
        |files| {
            files["tokenizer_config.json"] = json!({"added_tokens_decoder": {
                "200054": {"content": "<|unused_200054|>", "special": "false"}
            }})
        },
        |files| {
            files["tokenizer_config.json"] = json!({"added_tokens_decoder": {
                "200054": {"content": "<|unused_200054|>", "lstrip": null}
            }})
        },
        |files| files["tokenizer_config.json"] = json!({"eos_token": 1}),
        |files| files["tokenizer_config.json"] = json!({"pad_token": {"content": "<|endoftext|>"}}),
        |files| files["tokenizer_config.json"] = json!({"additional_special_tokens": [1]}),
        |files| files["tokenizer_config.json"] = json!({"extra_special_tokens": "x"}),
        |files| files["tokenizer_config.json"] = json!({"model_max_length": "8"}),
        |files| files["tokenizer_config.json"] = json!({"extra_special_tokens": 0}),
        |files| files["tokenizer_config.json"] = json!([]),
        |files| {
            files["tokenizer_config.json"] = json!({});
            files["special_tokens_map.json"] = json!([]);
        },
        |files| files["tokenizer.json"]["added_tokens"][0]["special"] = json!("false"),
        |files| files["tokenizer.json"]["added_tokens"][0]["normalized"] = Value::Null,
        |files| {
            let row = files["tokenizer.json"]["added_tokens"][0]
                .as_object_mut()
                .unwrap();
            row.remove("lstrip");
        },
        |files| {
            files["tokenizer_config.json"] = json!({"extra_special_tokens": 0});
            files["special_tokens_map.json"] =
                json!({"additional_special_tokens": ["<|endoftext|>"]});
        },
        |files| files["tokenizer.json"]["model"]["merges"] = json!([["<|unused_200054|>", "x"]]),
        |files| {
            let model = files["tokenizer.json"]["model"].as_object_mut().unwrap();
            model.remove("merges");
        },
        |files| {
            files["tokenizer_config.json"] = json!({"additional_special_tokens": "x"});
            files["special_tokens_map.json"] =
                json!({"additional_special_tokens": ["<|endoftext|>"]});
        },
        |files| {
            files["tokenizer_config.json"] =
                json!({"model_specific_special_tokens": {"image_token": 1}})
        },
        |files| {
            files["tokenizer_config.json"] = json!({});
            files["special_tokens_map.json"] = json!({"additional_special_tokens": {}});
        },
        |files| {
            files["tokenizer_config.json"] = json!({});
            files["special_tokens_map.json"] = json!({"image_token": {}});
        },
        |files| {
            files["tokenizer_config.json"] = json!({
                "extra_special_tokens": {"endoftext": "<|endoftext|>"},
                "additional_special_tokens": "x"
            });
            files["special_tokens_map.json"] = json!({});
        },
        |files| files["config.json"]["vision_config"] = json!([]),
        |files| files["config.json"]["text_config"] = json!("x"),
        |files| {
            files["tokenizer_config.json"] = json!({"extra_special_tokens": 5});
            files["special_tokens_map.json"] = json!({"extra_special_tokens": ["<|endoftext|>"]});
        },
        |files| {
            files["tokenizer_config.json"] = json!({
                "extra_special_tokens": ["<|endoftext|>"],
                "additional_special_tokens": [{"__type": "AddedToken", "content": 7}]
            });
            files["special_tokens_map.json"] = json!({});
        },
        |files| {
            files["tokenizer_config.json"] =
                json!({"extra_special_tokens": {"endoftext": "<|endoftext|>"}});
            files["special_tokens_map.json"] =
                json!({"additional_special_tokens": [{"content": "<|endoftext|>"}]});
        },
        |files| {
            let processor = files["processor_config.json"].as_object_mut().unwrap();
            processor.remove("processor_class");
            files["video_preprocessor_config.json"] = json!([]);
        },
        |files| {
            let vision = files["config.json"]["vision_config"]
                .as_object_mut()
                .unwrap();
            vision.remove("text_hidden_size");
        },
        |files| {
            files["config.json"]["vision_config"] = json!({});
            files["config.json"]["text_config"] = Value::Null;
        },
        |files| {
            files["config.json"]["vision_config"] = Value::Null;
            files["config.json"]["text_config"]["hidden_size"] = json!(4608);
        },
        |files| files["config.json"]["vision_config"]["text_hidden_size"] = Value::Null,
        |files| files["config.json"]["text_config"]["vocab_size"] = json!(200054),
        |files| files["config.json"]["text_config"]["vocab_size"] = json!(200054.5),
        |files| {
            files["config.json"]["model_type"] = json!("inkling2");
            files["config.json"]["text_config"]["vocab_size"] = json!(200054);
        },
        |files| {
            files["config.json"]["model_type"] = json!("inkling2");
            files["config.json"]["vision_config"]["text_hidden_size"] = json!(4608);
        },
    ] {
        assert!(matches!(refused(edit), MmError::InvalidInput { .. }));
    }
}

/// The tokenizers library ignores the id that an added token declares: a
/// vocabulary entry keeps its id, and a new token takes the next free id.
#[test]
fn the_image_token_id_is_the_id_the_tokenizer_loads() {
    for edit in [
        (|files: &mut Value| {
            files["tokenizer.json"]["model"]["vocab"]["<|unused_200054|>"] = json!(3)
        }) as fn(&mut Value),
        |files| {
            let vocab = files["tokenizer.json"]["model"]["vocab"]
                .as_object_mut()
                .unwrap();
            vocab.remove("<|unused_200054|>");
        },
        |files| files["tokenizer.json"]["model"]["vocab"]["<|vision_start|>"] = json!(200054),
        |files| files["tokenizer.json"]["model"]["unk_token"] = json!("<|unused_200054|>"),
        |files| files["tokenizer.json"]["model"]["byte_fallback"] = json!(true),
        |files| {
            let tokenizer = &mut files["tokenizer.json"];
            tokenizer["model"]["vocab"]["<|unused_200054|>"] = json!(1);
            tokenizer["added_tokens"][0]["id"] = json!(1);
            let added = tokenizer["added_tokens"].as_array_mut().unwrap();
            added.push(json!({"id": 1, "content": "ordinary", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}));
            files["config.json"]["image_token_id"] = json!(1);
        },
        |files| {
            let added = files["tokenizer.json"]["added_tokens"]
                .as_array_mut()
                .unwrap();
            added.push(json!({"id": 200055, "content": "<|content_image|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}));
        },
        |files| {
            files["tokenizer_config.json"] =
                json!({"added_tokens_decoder": {"2000540": {"content": "<|unused_200054|>"}}})
        },
        |files| {
            files["tokenizer_config.json"] =
                json!({"added_tokens_decoder": {"200055": {"content": "<|content_image|>"}}})
        },
    ] {
        let mut files = checkpoint();
        edit(&mut files);
        assert!(matches!(resolve(&files), Err(MmError::InvalidInput { .. })));
    }
    let mut files = checkpoint();
    files["tokenizer_config.json"] =
        json!({"added_tokens_decoder": {"200054": {"content": "<|unused_200054|>"}}});
    assert_eq!(resolve(&files).unwrap(), table_spec());
}

/// vLLM's renderer writes the `get_vocab` id of `<|content_image|>`: an added
/// token's id, else a vocabulary entry's. The table's tokenizer file has neither.
#[test]
fn content_image_is_the_id_that_vllm_writes() {
    let mut files = checkpoint();
    assert_eq!(resolve(&files).unwrap(), table_spec());
    files["tokenizer.json"]["model"]["vocab"]["<|content_image|>"] = json!(200005);
    let vocabulary = resolve(&files).unwrap();
    // An added token wins over the vocabulary entry, as in `get_vocab()`.
    add_token(&mut files, 200006, "<|content_image|>");
    let with = |id| Inkling2Spec {
        content_image_id: Some(id),
        ..table_spec()
    };
    assert_eq!(
        [vocabulary, resolve(&files).unwrap()],
        [with(200005), with(200006)]
    );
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

/// `AutoProcessor` reads the image settings only from a file named
/// preprocessor_config.json.
#[test]
fn a_directory_is_not_the_image_settings() {
    let mut files = checkpoint();
    let processor = files["processor_config.json"].as_object_mut().unwrap();
    processor.remove("processor_class");
    processor["image_processor"]["processor_class"] = json!("Inkling2Processor");
    files["video_preprocessor_config.json"] = json!({"processor_class": "CLIPProcessor"});
    let dir = ModelDir::new(&files);
    std::fs::create_dir(dir.0.join("preprocessor_config.json")).unwrap();
    assert!(matches!(
        spec_from_model_dir(&dir.0),
        Err(MmError::Unsupported { .. })
    ));
}
