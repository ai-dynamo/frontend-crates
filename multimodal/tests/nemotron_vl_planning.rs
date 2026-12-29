// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Nemotron 3.5 Super VL spec resolution, tile planning against both
//! references (`tests/fixtures/nemotron_vl/sizes.json`, which
//! `tests/fixtures/mm_parity/generate.py --family nemotron_vl` writes) and
//! prompt layout. `tests/mm_parity.rs` replays the pixel cases. The Nemotron 3
//! Nano Omni tests at the end plan against vLLM's tiler
//! (`tests/fixtures/nemotron_vl/nano_omni_sizes.json`, from
//! `generate.py --family nemotron_vl:nano_omni`).

mod common;

use std::path::Path;

use dynamo_multimodal::models::nemotron_vl::{
    NemotronVlBudget, NemotronVlImagePlan, NemotronVlMissingFps, NemotronVlProcessor,
    NemotronVlPrunedTokens, NemotronVlSpec, NemotronVlTileRule, NemotronVlVideoPrompt,
    NemotronVlVideoSpec,
};
use dynamo_multimodal::processor::{
    DecodedMedia, MediaMetadata, MmFamilyProcessor, Modality, TensorData, TextEncoder,
};
use dynamo_multimodal::registry::{
    ProcessorSpec, build_processor, processor_from_spec, spec_from_hf_configs, spec_from_model_dir,
};
use dynamo_multimodal::token_layout::apply_layout;
use dynamo_multimodal::{MmError, Result};
use serde_json::{Value, json};

// Trimmed from nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16 config.json.
const CONFIG: &str = r#"{
    "architectures": ["NemotronH_Omni_Reasoning_V3"],
    "model_type": "nemotron_h_omni",
    "downsample_ratio": 0.5, "force_image_size": 512, "image_tag_type": "internvl",
    "img_context_token": "<image>", "img_context_token_id": 18,
    "norm_mean": [0.48145466, 0.4578275, 0.40821073],
    "norm_std": [0.26862954, 0.26130258, 0.27577711],
    "patch_size": 16, "sound_config": null, "use_thumbnail": false,
    "video_context_token": "<video>", "video_context_token_id": null,
    "video_pruning_rate": 0.7,
    "vision_config": {
        "image_size": 224, "max_num_patches": 13312, "min_num_patches": 1024,
        "model_type": "radio", "patch_size": 16, "video_temporal_patch_size": 2
    }
}"#;
// The checkpoint's preprocessor_config.json.
const PREPROCESSOR: &str = r#"{
    "auto_map": {
        "AutoImageProcessor": "image_processing_nemotron_h_omni.NemotronH_Omni_Reasoning_V3ImageProcessor",
        "AutoProcessor": "processing_nemotron_h_omni.NemotronH_Omni_Reasoning_V3Processor"
    },
    "downsample_ratio": 0.5,
    "image_processor_type": "NemotronH_Omni_Reasoning_V3ImageProcessor",
    "max_model_len": 16384, "max_num_patches": 13312, "min_num_patches": 1024,
    "norm_mean": [0.48145466, 0.4578275, 0.40821073],
    "norm_std": [0.26862954, 0.26130258, 0.27577711],
    "patch_size": 16, "rescale_factor": 0.00392156862745098,
    "video_maintain_aspect_ratio": true, "video_target_num_patches": 1024
}"#;
// Trimmed from tokenizer.json, which lists 1000 added tokens beside the vocabulary.
const TOKENIZER: &str = r#"{
    "version": "1.0",
    "added_tokens": [
        {"id": 0, "content": "<unk>", "special": true},
        {"id": 18, "content": "<image>", "special": true},
        {"id": 19, "content": "<img>", "special": true},
        {"id": 20, "content": "</img>", "special": true}
    ],
    "model": {"type": "BPE"}
}"#;

const IMAGE: i32 = 18;
const TEXT: i32 = 1000;

fn sizes_fixture() -> Value {
    common::read_json(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/nemotron_vl/sizes.json"),
    )
}

fn planner(spec: &Value, max_model_len: u64) -> NemotronVlProcessor {
    let mut spec = common::nemotron_vl_spec(spec);
    spec["max_model_len"] = max_model_len.into();
    match serde_json::from_value(spec).unwrap() {
        ProcessorSpec::NemotronVl(spec) => NemotronVlProcessor::new(spec).unwrap(),
        other => panic!("{other:?}"),
    }
}

fn resolve(name: &str, config: &Value, pre: &Value, tokenizer: &Value) -> Result<NemotronVlSpec> {
    resolve_files(
        name,
        &[
            ("config.json", config),
            ("preprocessor_config.json", pre),
            ("tokenizer.json", tokenizer),
        ],
    )
}

fn resolve_files(name: &str, files: &[(&str, &Value)]) -> Result<NemotronVlSpec> {
    let dir = std::env::temp_dir().join(format!("mm-nemotron-vl-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (file, json) in files {
        std::fs::write(dir.join(file), json.to_string()).unwrap();
    }
    let spec = spec_from_model_dir(&dir);
    std::fs::remove_dir_all(&dir).unwrap();
    spec.map(|spec| match spec {
        ProcessorSpec::NemotronVl(spec) => spec,
        _ => panic!("expected a Nemotron VL spec"),
    })
}

fn video() -> NemotronVlVideoSpec {
    NemotronVlVideoSpec {
        temporal_patch_size: 2,
        target_num_patches: 1024,
        maintain_aspect_ratio: true,
        image_size: 224,
        pruning_rate: 0.0,
        pruned_tokens: NemotronVlPrunedTokens::Spread,
        missing_fps: NemotronVlMissingFps::Omit,
        placeholder: "<video>".into(),
        prompt: NemotronVlVideoPrompt::SplitSpans,
    }
}

/// A fixture spec, which holds the image fields, with `video`.
fn with_video(spec: &Value, video: NemotronVlVideoSpec) -> NemotronVlSpec {
    NemotronVlSpec {
        video: Some(video),
        ..common::parse_nemotron_vl_spec(spec)
    }
}

fn parsed() -> [Value; 3] {
    [CONFIG, PREPROCESSOR, TOKENIZER].map(|json| serde_json::from_str(json).unwrap())
}

#[test]
fn model_dir_resolves_the_per_image_spec_and_text_aware_differs_in_five_fields() {
    let fixture = sizes_fixture();
    let [config, pre, tokenizer] = parsed();
    let spec = resolve("hf", &config, &pre, &tokenizer).unwrap();
    assert_eq!(spec, with_video(&fixture["hf_spec"], video()));

    // What SGLang resolved under `--context-length 16384`: config.json has no
    // `video_target_num_patches`, its `video_pruning_rate` is 0.7, and the loader
    // applies the EXIF orientation.
    let sglang_video = NemotronVlVideoSpec {
        target_num_patches: 0,
        pruning_rate: 0.7,
        missing_fps: NemotronVlMissingFps::Zero,
        ..video()
    };
    let sglang = NemotronVlSpec {
        tile_rule: NemotronVlTileRule::NativeRound,
        request_budget: NemotronVlBudget::TextAware,
        max_model_len: 16384,
        video: Some(sglang_video.clone()),
        exif_transpose: true,
        ..spec.clone()
    };
    assert_eq!(sglang, with_video(&fixture["sglang_spec"], sglang_video));
    assert!(build_processor(ProcessorSpec::NemotronVl(sglang)).is_ok());

    // The NVFP4 checkpoint's preprocessor_config.json adds one key.
    let mut nvfp4 = pre.clone();
    nvfp4["_downsample_factor"] = 2.into();
    assert_eq!(resolve("nvfp4", &config, &nvfp4, &tokenizer).unwrap(), spec);

    // The ids are in no config file, so the two-file entry point names the other one.
    let Err(MmError::Unsupported { message, .. }) = spec_from_hf_configs(CONFIG, PREPROCESSOR)
    else {
        panic!("the two-file entry point must refuse");
    };
    assert!(message.contains("spec_from_model_dir"), "{message}");
}

/// transformers 5.19.0 loads the `image_processor` object of processor_config.json
/// when there is one, and `save_pretrained` writes only that file.
#[test]
fn model_dir_reads_the_processor_file_that_transformers_loads() {
    let fixture = sizes_fixture();
    let [config, pre, tokenizer] = parsed();
    let hf_spec = with_video(&fixture["hf_spec"], video());
    let nested = |image_processor: &Value| {
        json!({
            "audio_hop_length": 160, "audio_sampling_rate": 16000, "audio_subsampling_factor": 8,
            "image_processor": image_processor,
            "processor_class": "NemotronH_Omni_Reasoning_V3Processor",
            "video_temporal_patch_dim": 2
        })
    };
    let files = |processor: &Value, flat: bool| {
        let mut files = vec![
            ("config.json", config.clone()),
            ("processor_config.json", processor.clone()),
            ("tokenizer.json", tokenizer.clone()),
        ];
        if flat {
            files.push(("preprocessor_config.json", pre.clone()));
        }
        files
    };
    let resolve = |name: &str, processor: &Value, flat: bool| {
        let files = files(processor, flat);
        let files: Vec<(&str, &Value)> = files.iter().map(|(file, json)| (*file, json)).collect();
        resolve_files(name, &files)
    };

    // The shipped shape, and the shape of a saved processor.
    assert_eq!(resolve("both", &nested(&pre), true).unwrap(), hf_spec);
    assert_eq!(resolve("nested", &nested(&pre), false).unwrap(), hf_spec);

    // HF with this nested value gives 1280x720 a 672x384 tile of 252 tokens.
    let mut short = pre.clone();
    short["max_model_len"] = 260.into();
    let spec = resolve("nested-260", &nested(&short), false).unwrap();
    assert_eq!(spec.max_model_len, 260);
    let plan = NemotronVlProcessor::new(spec).unwrap();
    assert_eq!(
        triple(&plan.plan_images(&[], &[(1280, 720)]).unwrap()[0]),
        json!([672, 384, 252])
    );
    // A flat file that says 16384 beside it: transformers loads the nested value.
    assert_eq!(
        resolve("differ", &nested(&short), true)
            .unwrap()
            .max_model_len,
        260
    );
    // The nested object is the one checked for knobs that cannot be honored.
    let mut rescaled = pre.clone();
    rescaled["rescale_factor"] = 0.5.into();
    assert!(matches!(
        resolve("rescaled", &nested(&rescaled), true),
        Err(MmError::Unsupported { .. })
    ));
}

/// SGLang's `internvl_utils.py`: two values that no fixture holds, and `sglang_requests`.
#[test]
fn text_aware_sizes_at_the_edges_of_the_budget() {
    let mut spec = sizes_fixture()["sglang_spec"].clone();
    // 3 text ids would leave the 1024 tokens the image needs; the fourth shrinks it.
    let plans = planner(&spec, 1027).plan_images(&[IMAGE, TEXT, TEXT, TEXT, TEXT], &[(1024, 1024)]);
    assert_eq!(triple(&plans.unwrap()[0]), json!([992, 992, 961]));
    // A thin image over its budget: the loop raises its maximum above `max_num_patches`.
    for request in sizes_fixture()["sglang_requests"].as_array().unwrap() {
        let sizes: Vec<(u32, u32)> = serde_json::from_value(request["sizes"].clone()).unwrap();
        let text = vec![TEXT; request["text_tokens"].as_u64().unwrap() as usize];
        let ids = [vec![IMAGE; sizes.len()], text].concat();
        let plans = planner(&spec, request["max_model_len"].as_u64().unwrap())
            .plan_images(&ids, &sizes)
            .unwrap();
        let plans: Value = plans.iter().map(triple).collect();
        assert_eq!(plans, request["plans"], "{request}");
    }
    // A maximum below the minimum: the minimum sets the first scale, the maximum the last.
    spec["max_num_patches"] = 64.into();
    let plans = planner(&spec, 16384).plan_images(&[], &[(1059, 1684)]);
    assert_eq!(triple(&plans.unwrap()[0]), json!([96, 128, 12]));
}

#[test]
fn refuses_knobs_it_cannot_honor() {
    let [config, pre, tokenizer] = parsed();
    for (knob, value) in [
        ("do_resize", json!(true)),
        ("rescale_factor", json!(0.5)),
        ("downsample_ratio", json!(0.25)),
        ("_downsample_factor", json!(4)),
        (
            "image_processor_type",
            json!("NemotronH_Nano_Omni_Reasoning_V3ImageProcessor"),
        ),
    ] {
        let mut pre = pre.clone();
        pre[knob] = value;
        assert!(
            matches!(
                resolve("knob", &config, &pre, &tokenizer),
                Err(MmError::Unsupported { .. })
            ),
            "{knob}"
        );
    }
    for knob in ["max_model_len", "min_num_patches", "norm_mean"] {
        let mut pre = pre.clone();
        pre.as_object_mut().unwrap().remove(knob);
        assert!(
            matches!(
                resolve("missing", &config, &pre, &tokenizer),
                Err(MmError::InvalidInput { .. })
            ),
            "{knob}"
        );
    }
}

/// Video knobs are read as SGLang reads them, and one that SGLang would read
/// another way turns video off without failing images.
#[test]
fn video_knobs_never_fail_images() {
    let [config, pre, tokenizer] = parsed();
    let images = |spec: &NemotronVlSpec| NemotronVlSpec {
        video: None,
        ..spec.clone()
    };
    let spec = resolve("video", &config, &pre, &tokenizer).unwrap();
    let vision = |edit: &dyn Fn(&mut Value)| {
        let mut config = config.clone();
        edit(&mut config);
        resolve("video-knob", &config, &pre, &tokenizer).unwrap()
    };
    let image_size = |spec: NemotronVlSpec| spec.video.unwrap().image_size;
    assert_eq!(
        image_size(vision(
            &|c| c["vision_config"]["image_size"] = json!([256, 256])
        )),
        256
    );
    // SGLang falls back to force_image_size, then to its default 512.
    let forced = vision(&|c| {
        c["vision_config"]
            .as_object_mut()
            .unwrap()
            .remove("image_size");
        c["force_image_size"] = json!(448);
    });
    assert_eq!(image_size(forced), 448);
    let neither = vision(&|c| {
        c["vision_config"]
            .as_object_mut()
            .unwrap()
            .remove("image_size");
        c.as_object_mut().unwrap().remove("force_image_size");
    });
    assert_eq!(image_size(neither.clone()), 512);
    assert_eq!(images(&neither), images(&spec));
    // SGLang defaults a missing temporal size to 1 and would pair frames differently.
    let edits: [fn(&mut Value); 3] = [
        |c| {
            let vision = c["vision_config"].as_object_mut().unwrap();
            vision.remove("video_temporal_patch_size");
        },
        |c| c["vision_config"]["video_temporal_patch_size"] = json!(3),
        |c| c["vision_config"]["image_size"] = json!("224"),
    ];
    for edit in edits {
        let resolved = vision(&edit);
        assert_eq!(resolved, images(&spec));
        assert!(build_processor(ProcessorSpec::NemotronVl(resolved)).is_ok());
    }
    // The HF processor writes every token, so the resolver never reads the rate.
    for rate in [Value::Null, json!(1.0), json!(-0.1)] {
        assert_eq!(vision(&|c| c["video_pruning_rate"] = rate.clone()), spec);
    }
    // Both files agree on 1-frame groups, which the processor refuses.
    let mut one = config.clone();
    one["vision_config"]["video_temporal_patch_size"] = json!(1);
    let processor = json!({"image_processor": pre, "video_temporal_patch_dim": 1});
    let resolved = resolve_files(
        "video-t1",
        &[
            ("config.json", &one),
            ("preprocessor_config.json", &pre),
            ("processor_config.json", &processor),
            ("tokenizer.json", &tokenizer),
        ],
    )
    .unwrap();
    assert_eq!(resolved, images(&spec));
    assert!(build_processor(ProcessorSpec::NemotronVl(resolved)).is_ok());
    let mut odd = pre.clone();
    odd["video_target_num_patches"] = json!("many");
    assert_eq!(
        resolve("video-pre", &config, &odd, &tokenizer).unwrap(),
        images(&spec)
    );
}

/// SGLang sizes from config.json and HF from preprocessor_config.json, so a
/// checkpoint where they differ has no spec that serves both.
#[test]
fn refuses_checkpoints_whose_files_disagree() {
    let [config, pre, tokenizer] = parsed();
    let invalid = |config: &Value, tokenizer: &Value| {
        assert!(
            matches!(
                resolve("drift", config, &pre, tokenizer),
                Err(MmError::InvalidInput { .. })
            ),
            "{config} {tokenizer}"
        );
    };
    for (field, value) in [
        ("patch_size", json!(14)),
        ("min_num_patches", json!(256)),
        ("max_num_patches", Value::Null),
    ] {
        let mut config = config.clone();
        config["vision_config"][field] = value;
        invalid(&config, &tokenizer);
    }
    for (field, value) in [
        ("downsample_ratio", json!(0.25)),
        ("norm_std", json!([0.5, 0.5, 0.5])),
        ("img_context_token_id", json!(17)),
    ] {
        let mut config = config.clone();
        config[field] = value;
        invalid(&config, &tokenizer);
    }
    let mut no_end_token = tokenizer.clone();
    no_end_token["added_tokens"].as_array_mut().unwrap().pop();
    invalid(&config, &no_end_token);

    let mut renamed = config.clone();
    renamed["img_end_token"] = "<different>".into();
    assert!(matches!(
        resolve("renamed", &renamed, &pre, &tokenizer),
        Err(MmError::Unsupported { .. })
    ));
}

fn triple(plan: &NemotronVlImagePlan) -> Value {
    json!([
        plan.resized_width,
        plan.resized_height,
        plan.num_image_tokens
    ])
}

/// `_preprocess` of the HF remote code on blank images. Its sizing ignores the prompt.
#[test]
fn hf_requests_match_the_remote_code() {
    let fixture = sizes_fixture();
    for request in fixture["hf_requests"].as_array().unwrap() {
        let planner = planner(
            &fixture["hf_spec"],
            request["max_model_len"].as_u64().unwrap(),
        );
        let sizes: Vec<(u32, u32)> = serde_json::from_value(request["sizes"].clone()).unwrap();
        match (
            planner.plan_images(&[TEXT; 9000], &sizes),
            request.get("error"),
        ) {
            (Ok(plans), None) => {
                let triples: Value = plans.iter().map(triple).collect();
                assert_eq!(triples, request["plans"], "{request}");
                // The span of a lone image: its feature tokens, `<img>` and `</img>`.
                if let [(width, height)] = sizes[..] {
                    let image = MediaMetadata::Image { width, height };
                    let span = plans[0].num_image_tokens as usize + 2;
                    assert_eq!(planner.num_media_tokens(&image).unwrap(), span);
                }
            }
            (Err(MmError::InvalidInput { .. }), Some(_)) => {}
            (result, _) => panic!("{request}: {:?}", result.map_err(|e| e.to_string())),
        }
    }
}

/// The LCG `generate.py` draws its sweeps from.
struct Lcg(u64);

impl Lcg {
    fn below(&mut self, bound: u64) -> u64 {
        self.0 = (self.0.wrapping_mul(6364136223846793005)).wrapping_add(1442695040888963407);
        (self.0 >> 33) % bound
    }

    fn side(&mut self, max: &Value) -> u32 {
        1 + self.below(max.as_u64().unwrap()) as u32
    }
}

fn line(size: (u32, u32), plan: Option<&NemotronVlImagePlan>) -> String {
    let (width, height) = size;
    match plan {
        Some(plan) => format!(
            "{width} {height} {} {} {}",
            plan.resized_width, plan.resized_height, plan.num_image_tokens
        ),
        None => format!("{width} {height} error"),
    }
}

fn digest(lines: &[String]) -> Value {
    common::sha256(lines.join("\n").as_bytes()).into()
}

/// Random sizes and requests, digested: SGLang's `compute_budgeted_image_sizes`,
/// and HF's `_compute_target_patches` under the budget `_preprocess` gives it.
#[test]
fn sweeps_match_both_references() {
    let fixture = sizes_fixture();
    let at = |sizing: &str, max_model_len| planner(&fixture[sizing], max_model_len);
    let (sglang, hf) = (at("sglang_spec", 16384), at("hf_spec", 16384));
    let lone = |planner: &NemotronVlProcessor, size| {
        let plan = planner.plan_images(&[], &[size]).ok();
        line(size, plan.as_ref().map(|plans| &plans[0]))
    };

    // Lone images: all sizes, then thin ones, where SGLang clamps a side and HF raises.
    for name in ["single_image_sweep", "thin_image_sweep"] {
        let sweep = &fixture[name];
        let mut rng = Lcg(sweep["seed"].as_u64().unwrap());
        let (mut sglang_lines, mut hf_lines) = (Vec::new(), Vec::new());
        for _ in 0..sweep["count"].as_u64().unwrap() {
            let (long, short) = (
                rng.side(&sweep["max_long_side"]),
                rng.side(&sweep["max_short_side"]),
            );
            let size = if rng.below(2) == 1 {
                (short, long)
            } else {
                (long, short)
            };
            sglang_lines.push(lone(&sglang, size));
            hf_lines.push(lone(&hf, size));
        }
        assert_eq!(digest(&sglang_lines), sweep["sglang_sha256"], "{name}");
        assert_eq!(digest(&hf_lines), sweep["hf_sha256"], "{name}");
    }

    let sweep = &fixture["request_sweep"];
    let contexts: Vec<u64> = serde_json::from_value(sweep["contexts"].clone()).unwrap();
    let text = vec![TEXT; 16384 + 2000];
    let mut rng = Lcg(sweep["seed"].as_u64().unwrap());
    let (mut sglang_lines, mut hf_lines) = (Vec::new(), Vec::new());
    for _ in 0..sweep["count"].as_u64().unwrap() {
        let count = 1 + rng.below(sweep["max_images"].as_u64().unwrap());
        let sizes: Vec<(u32, u32)> = (0..count)
            .map(|_| (rng.side(&sweep["max_side"]), rng.side(&sweep["max_side"])))
            .collect();
        let max_model_len = contexts[rng.below(contexts.len() as u64) as usize];
        let text_tokens = rng.below(max_model_len + 2000) as usize;
        for (lines, planner, input_ids) in [
            (
                &mut sglang_lines,
                at("sglang_spec", max_model_len),
                &text[..text_tokens],
            ),
            (&mut hf_lines, at("hf_spec", max_model_len), &[][..]),
        ] {
            let plans = planner.plan_images(input_ids, &sizes).unwrap();
            let images: Vec<String> = (sizes.iter().zip(&plans))
                .map(|(&size, plan)| line(size, Some(plan)))
                .collect();
            lines.push(format!(
                "{max_model_len} {text_tokens} | {}",
                images.join(" | ")
            ));
        }
    }
    assert_eq!(digest(&sglang_lines), sweep["sglang_sha256"]);
    assert_eq!(digest(&hf_lines), sweep["hf_sha256"]);
}

/// SGLang's processor on blank images (`sglang_cases`): what a router computes
/// from the sizes alone, with `layout_from_metadata` and `apply_layout`.
#[test]
fn text_aware_cases_match_from_sizes() {
    let mut failures = Vec::new();
    for case in sizes_fixture()["sglang_cases"].as_array().unwrap() {
        let input_ids: Vec<i32> = (case["input_ids"].as_array().unwrap().iter())
            .flat_map(|run| {
                let id = run[0].as_i64().unwrap() as i32;
                std::iter::repeat_n(id, run[1].as_u64().unwrap() as usize)
            })
            .collect();
        let sizes: Vec<(u32, u32)> = serde_json::from_value(case["images"].clone()).unwrap();
        match (
            from_sizes(&common::nemotron_vl_spec(&case["spec"]), &input_ids, &sizes),
            case.get("error"),
        ) {
            (Ok(actual), None) if actual == case["expected"] => {}
            // Every refusal of these cases is a placeholder count that differs from the images.
            (Err(MmError::InvalidInput { .. }), Some(_)) => {}
            (outcome, _) => failures.push(format!(
                "{}: {:?}",
                case["name"],
                outcome.map_err(|error| error.to_string())
            )),
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

fn from_sizes(spec: &Value, input_ids: &[i32], sizes: &[(u32, u32)]) -> Result<Value> {
    let family = processor_from_spec(&spec.to_string())?;
    let metadata: Vec<MediaMetadata> = (sizes.iter())
        .map(|&(width, height)| MediaMetadata::Image { width, height })
        .collect();
    let layout = family.layout_from_metadata(input_ids, &metadata)?;
    let counts: Vec<usize> = (common::layout_counts(&layout).iter())
        .map(|&(features, _)| features)
        .collect();
    // The request decides each image's span, so the per-item count is refused.
    for image in &metadata {
        assert!(matches!(
            family.num_media_tokens(image),
            Err(MmError::Unsupported { .. })
        ));
    }
    let plans =
        planner(spec, spec["max_model_len"].as_u64().unwrap()).plan_images(input_ids, sizes)?;
    let planned: Vec<usize> = (plans.iter())
        .map(|plan| plan.num_image_tokens as usize)
        .collect();
    assert_eq!(planned, counts);
    let expanded = apply_layout(input_ids, &layout, &counts, usize::MAX)?;
    // SGLang's offsets are the `<image>` run; the crate's also span `<img>` and `</img>`.
    let offsets: Vec<[u32; 2]> = (expanded.feature_ranges.iter())
        .zip(&expanded.offsets)
        .map(|(ranges, &(start, end))| {
            assert_eq!((ranges.len(), &ranges[0]), (1, &(start + 1..end)));
            [start + 1, end - 1]
        })
        .collect();
    Ok(json!({
        "input_ids_sha256": common::sha256_le(expanded.input_ids.iter().map(|id| id.to_le_bytes())),
        "num_input_ids": expanded.input_ids.len(),
        "offsets": offsets,
        "num_tokens": counts,
        "feature_shapes": (plans.iter())
            .map(|plan| json!([1, 3, plan.resized_height, plan.resized_width]))
            .collect::<Vec<_>>(),
    }))
}

#[test]
fn hf_sizing_is_metadata_only_and_other_modalities_are_unsupported() {
    let fixture = sizes_fixture();
    let spec = |name: &str| common::nemotron_vl_spec(&fixture[name]).to_string();
    let hf = processor_from_spec(&spec("hf_spec")).unwrap();
    let image = DecodedMedia::Image {
        rgb: vec![0; 64 * 32 * 3],
        height: 32,
        width: 64,
    };
    assert!(matches!(
        hf.process_items(&[IMAGE], std::slice::from_ref(&image)),
        Err(MmError::Unsupported { .. })
    ));
    let metadata = MediaMetadata::Image {
        width: 64,
        height: 32,
    };
    assert!(hf.layout_from_metadata(&[IMAGE], &[metadata]).is_ok());

    let sglang = processor_from_spec(&spec("sglang_spec")).unwrap();
    // One image alone has no request to size it by, so both sizings refuse it.
    for family in [&hf, &sglang] {
        let Err(MmError::Unsupported { message, .. }) = family.process_item(&image) else {
            panic!("process_item must be unsupported");
        };
        assert!(message.contains("process_items"), "{message}");
    }
    assert_eq!(sglang.process_items(&[IMAGE], &[image]).unwrap().len(), 1);
    for media in [
        MediaMetadata::Video {
            width: 640,
            height: 360,
            num_frames: 8,
        },
        MediaMetadata::Audio {
            num_samples: 16000,
            sample_rate: 16000,
        },
    ] {
        assert!(matches!(
            sglang.num_media_tokens(&media),
            Err(MmError::Unsupported { .. })
        ));
        assert!(matches!(
            sglang.layout_from_metadata(&[IMAGE], &[media]),
            Err(MmError::Unsupported { .. })
        ));
    }
}

#[test]
fn rejects_invalid_specs_sizes_and_buffers() {
    let spec = common::nemotron_vl_spec(&sizes_fixture()["sglang_spec"]);
    let with = |field: &str, value: Value| {
        let mut spec = spec.clone();
        spec[field] = value;
        processor_from_spec(&spec.to_string()).map(|_| ())
    };
    for (field, value) in [
        ("downsample_factor", json!(4)),
        // SGLang's InternVL tile path.
        ("min_num_patches", json!(0)),
    ] {
        assert!(
            matches!(with(field, value), Err(MmError::Unsupported { .. })),
            "{field}"
        );
    }
    for (field, value) in [
        ("patch_size", json!(0)),
        // SGLang itself uses 8192 when `--context-length` is not set.
        ("max_model_len", json!(0)),
        ("image_end_token_id", json!(-1)),
        ("image_std", json!([0.0, 1.0, 1.0])),
    ] {
        assert!(
            matches!(with(field, value), Err(MmError::InvalidInput { .. })),
            "{field}"
        );
    }

    let family = processor_from_spec(&spec.to_string()).unwrap();
    // SGLang checks the placeholder count before it sizes anything.
    let image = DecodedMedia::Image {
        rgb: vec![0; 64 * 64 * 3],
        height: 64,
        width: 64,
    };
    for input_ids in [&[IMAGE, IMAGE][..], &[TEXT]] {
        assert!(matches!(
            family.process_items(input_ids, std::slice::from_ref(&image)),
            Err(MmError::InvalidInput { .. })
        ));
    }
    for (height, width, rgb) in [(0, 1, vec![]), (1, 0, vec![]), (2, 2, vec![0; 11])] {
        assert!(matches!(
            family.process_items(&[IMAGE], &[DecodedMedia::Image { rgb, height, width }]),
            Err(MmError::InvalidInput { .. })
        ));
    }
    let empty = MediaMetadata::Image {
        width: 0,
        height: 7,
    };
    assert!(matches!(
        family.layout_from_metadata(&[IMAGE], &[empty]),
        Err(MmError::InvalidInput { .. })
    ));
    // Above 2^53 patches Python's int division is not an f64 division.
    let mut spec = spec;
    spec["patch_size"] = 1.into();
    let family = processor_from_spec(&spec.to_string()).unwrap();
    let huge = MediaMetadata::Image {
        width: u32::MAX,
        height: u32::MAX,
    };
    assert!(matches!(
        family.layout_from_metadata(&[IMAGE], &[huge]),
        Err(MmError::LimitExceeded { .. })
    ));
}

/// The fixtures' `sizing` key is provenance; a spec with it is refused, so it
/// never gets the default profile.
#[test]
fn refuses_the_sizing_key() {
    let fixture = sizes_fixture();
    let Err(error @ MmError::InvalidInput { .. }) =
        processor_from_spec(&fixture["hf_spec"].to_string())
    else {
        panic!("a spec with sizing must be refused");
    };
    assert_eq!(
        std::error::Error::source(&error).unwrap().to_string(),
        "unknown field `sizing`, expected one of `image_token_id`, `image_start_token_id`, \
         `image_end_token_id`, `patch_size`, `downsample_factor`, `min_num_patches`, \
         `max_num_patches`, `max_model_len`, `image_mean`, `image_std`, `tile_rule`, \
         `request_budget`, `video`, `exif_transpose`"
    );
    // Without `sizing` and the rule fields, a spec is the HF profile.
    let mut bare = fixture["hf_spec"].clone();
    bare.as_object_mut().unwrap().remove("sizing");
    let [bare, hf] = [&bare, &fixture["hf_spec"]].map(common::parse_nemotron_vl_spec);
    assert_eq!(bare, hf);
}

#[test]
fn refuses_profiles_that_no_parity_table_covers() {
    let fixture = sizes_fixture();
    let sglang = with_video(
        &fixture["sglang_spec"],
        NemotronVlVideoSpec {
            pruning_rate: 0.7,
            missing_fps: NemotronVlMissingFps::Zero,
            ..video()
        },
    );
    let hf = with_video(&fixture["hf_spec"], video());
    let video_with = |spec: &NemotronVlSpec, edit: &dyn Fn(&mut NemotronVlVideoSpec)| {
        let mut spec = spec.clone();
        edit(spec.video.as_mut().unwrap());
        spec
    };
    let uncovered = [
        NemotronVlSpec {
            tile_rule: NemotronVlTileRule::ClosestPatch,
            ..sglang.clone()
        },
        NemotronVlSpec {
            request_budget: NemotronVlBudget::Strict,
            video: None,
            ..sglang.clone()
        },
        NemotronVlSpec {
            request_budget: NemotronVlBudget::PerImage,
            video: None,
            ..sglang.clone()
        },
        video_with(&sglang, &|video| {
            video.missing_fps = NemotronVlMissingFps::Refuse
        }),
        video_with(&sglang, &|video| {
            video.pruned_tokens = NemotronVlPrunedTokens::FirstGroup
        }),
        video_with(&hf, &|video| {
            video.prompt = NemotronVlVideoPrompt::InlineReplacement
        }),
        video_with(&hf, &|video| video.missing_fps = NemotronVlMissingFps::Zero),
    ];
    for spec in uncovered {
        let Err(MmError::Unsupported { message, .. }) = NemotronVlProcessor::new(spec.clone())
        else {
            panic!("{spec:?} must be refused");
        };
        assert!(message.contains("tile_rule, request_budget"), "{message}");
    }
    // The HF processor writes every token.
    let pruned = video_with(&hf, &|video| video.pruning_rate = 0.7);
    let Err(MmError::Unsupported { message, .. }) = NemotronVlProcessor::new(pruned) else {
        panic!("per_image with pruning must be refused");
    };
    assert!(message.contains("pruning_rate"), "{message}");
    // Without pruning, `pruned_tokens` places no token.
    let unpruned = video_with(&sglang, &|video| {
        video.pruning_rate = 0.0;
        video.pruned_tokens = NemotronVlPrunedTokens::FirstGroup;
    });
    assert!(NemotronVlProcessor::new(unpruned).is_ok());
}

#[test]
fn video_placeholder_comes_from_config() {
    let [mut config, pre, mut tokenizer] = parsed();
    let placeholder = |config: &Value, tokenizer: &Value| {
        resolve("placeholder", config, &pre, tokenizer)
            .unwrap()
            .video
            .map(|video| video.placeholder)
    };
    config["video_context_token"] = "<clip>".into();
    assert_eq!(placeholder(&config, &tokenizer).as_deref(), Some("<clip>"));
    config
        .as_object_mut()
        .unwrap()
        .remove("video_context_token");
    assert_eq!(placeholder(&config, &tokenizer).as_deref(), Some("<video>"));
    // SGLang splices a placeholder that is one token, and an empty one puts every
    // video at the prompt start; neither is mirrored.
    for refused in [Value::Null, "".into(), "<image>".into()] {
        config["video_context_token"] = refused;
        assert_eq!(placeholder(&config, &tokenizer), None);
    }
    config["video_context_token"] = "<clip>".into();
    for vocab in [json!({"<clip>": 7}), json!([["<clip>", 0.0]])] {
        tokenizer["model"]["vocab"] = vocab;
        assert_eq!(placeholder(&config, &tokenizer), None);
    }
}

/// Words of a toy vocabulary, split at whitespace.
struct Words(&'static [(i32, &'static str)]);

impl TextEncoder for Words {
    fn encode(&self, text: &str) -> Result<Vec<i32>> {
        Ok(text
            .split_whitespace()
            .map(|word| self.0.iter().find(|(_, w)| *w == word).unwrap().0)
            .collect())
    }

    fn decode(&self, ids: &[i32]) -> Result<String> {
        let word = |id: &i32| self.0.iter().find(|(i, _)| i == id).unwrap().1;
        Ok(ids.iter().map(word).collect::<Vec<_>>().join(" "))
    }
}

/// An encoder that cannot decode.
struct EncodeOnly;

impl TextEncoder for EncodeOnly {
    fn encode(&self, _text: &str) -> Result<Vec<i32>> {
        Ok(Vec::new())
    }
}

#[test]
fn rewrite_prompt_puts_image_at_each_video_placeholder() {
    let [config, pre, tokenizer] = parsed();
    let spec = resolve("rewrite", &config, &pre, &tokenizer).unwrap();
    let image = spec.image_token_id;
    let processor = NemotronVlProcessor::new(spec).unwrap();
    let words = Words(&[(1, "<s>"), (2, "hi"), (3, "<video>"), (4, "there")]);
    let rewrite = |ids: &[i32], media: &[Modality]| processor.rewrite_prompt(ids, media, &words);
    let two = [Modality::Video, Modality::Video];
    assert_eq!(
        rewrite(&[1, 2, 3, 4, 3], &two).unwrap(),
        Some(vec![1, 2, image, 4, image])
    );
    // A placeholder past the request's videos stays text, as in Python.
    assert_eq!(
        rewrite(&[1, 2, 3, 4, 3], &[Modality::Video]).unwrap(),
        Some(vec![1, 2, image, 4, 3])
    );
    assert_eq!(
        rewrite(&[2, 4], &[Modality::Video]).unwrap(),
        Some(vec![2, 4])
    );
    assert_eq!(rewrite(&[1, 2, 3], &[Modality::Image]).unwrap(), None);
    assert!(matches!(
        processor.rewrite_prompt(&[1, 3], &[Modality::Video], &EncodeOnly),
        Err(MmError::Unsupported { .. })
    ));
}

// Trimmed from nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16 config.json.
const NANO_CONFIG: &str = r#"{
    "architectures": ["NemotronH_Nano_Omni_Reasoning_V3"],
    "model_type": "NemotronH_Nano_Omni_Reasoning_V3",
    "downsample_ratio": 0.5, "force_image_size": 512, "image_tag_type": "internvl",
    "img_context_token": "<image>", "img_context_token_id": 18,
    "img_start_token": "<img>", "img_end_token": "</img>",
    "llm_config": {"max_position_embeddings": 262144},
    "norm_mean": [0.48145466, 0.4578275, 0.40821073],
    "norm_std": [0.26862954, 0.26130258, 0.27577711],
    "patch_size": 16, "use_thumbnail": true,
    "video_context_token": "<video>", "video_context_token_id": 131081,
    "video_pruning_rate": 0.7,
    "vision_config": {
        "args": {"max_num_patches": 13312, "min_num_patches": 1024},
        "max_num_patches": 13312, "min_num_patches": 1024, "patch_size": 16,
        "video_maintain_aspect_ratio": true, "video_target_num_patches": 1024,
        "video_temporal_patch_size": 2
    }
}"#;
// The BF16 checkpoint's preprocessor_config.json.
const NANO_PREPROCESSOR: &str = r#"{
    "image_processor_type": "NemotronH_Nano_Omni_Reasoning_V3ImageProcessor",
    "auto_map": {
        "AutoImageProcessor": "image_processing.NemotronH_Nano_Omni_Reasoning_V3ImageProcessor",
        "AutoVideoProcessor": "video_processing.NemotronH_Nano_Omni_Reasoning_V3VideoProcessor",
        "AutoProcessor": "processing.NemotronH_Nano_Omni_Reasoning_V3Processor"
    },
    "patch_size": 16, "downsample_ratio": 0.5,
    "norm_mean": [0.48145466, 0.4578275, 0.40821073],
    "norm_std": [0.26862954, 0.26130258, 0.27577711],
    "min_num_patches": 1024, "max_num_patches": 13312, "max_model_len": 16384
}"#;

fn nano_omni_fixture() -> Value {
    common::read_json(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/nemotron_vl/nano_omni_sizes.json"),
    )
}

fn nano_parsed() -> [Value; 3] {
    [NANO_CONFIG, NANO_PREPROCESSOR, TOKENIZER].map(|json| serde_json::from_str(json).unwrap())
}

/// vLLM's processor cache passes the whole prompt with only the items that it
/// lacks. An item then sizes as in a prompt that holds it alone.
#[test]
fn process_items_sizes_the_items_it_gets() {
    let processor = NemotronVlProcessor::new(nano_spec()).unwrap();
    let image = DecodedMedia::Image {
        rgb: (0..96 * 64 * 3).map(|i| (i % 251) as u8).collect(),
        height: 64,
        width: 96,
    };
    let [whole, alone] = [&[IMAGE, TEXT, IMAGE][..], &[IMAGE, TEXT]].map(|ids| {
        let mut items = processor
            .process_items(ids, std::slice::from_ref(&image))
            .unwrap();
        let item = items.remove(0);
        let TensorData::Bf16(pixels) = item.feature.data else {
            unreachable!("Nemotron pixels are bf16")
        };
        (item.feature_token_count, item.feature.shape, pixels)
    });
    assert_eq!((whole.0, &whole.1[..]), (280, &[1120, 768][..]));
    assert_eq!(whole, alone);
}

fn nano_spec() -> NemotronVlSpec {
    let spec = common::nemotron_vl_spec(&nano_omni_fixture()["vllm_spec"]);
    match serde_json::from_value(spec).unwrap() {
        ProcessorSpec::NemotronVl(spec) => NemotronVlSpec {
            video: Some(nano_video()),
            ..spec
        },
        other => panic!("{other:?}"),
    }
}

/// What vLLM reads from `vision_config`; the rate is its launch flag.
fn nano_video() -> NemotronVlVideoSpec {
    NemotronVlVideoSpec {
        temporal_patch_size: 2,
        target_num_patches: 1024,
        maintain_aspect_ratio: true,
        image_size: 0,
        pruning_rate: 0.0,
        pruned_tokens: NemotronVlPrunedTokens::FirstGroup,
        missing_fps: NemotronVlMissingFps::Refuse,
        placeholder: "<video>".into(),
        prompt: NemotronVlVideoPrompt::InlineReplacement,
    }
}

/// vLLM reads the geometry from config.json and never reads
/// preprocessor_config.json, which holds InternVL tile knobs in FP8 and NVFP4.
#[test]
fn nano_omni_model_dir_resolves_the_strict_budget_spec() {
    let [config, pre, tokenizer] = nano_parsed();
    let spec = resolve("nano", &config, &pre, &tokenizer).unwrap();
    let vllm = nano_spec();
    assert_eq!(spec, vllm);

    let mut tiles = pre.clone();
    let knobs = tiles.as_object_mut().unwrap();
    for knob in ["min_num_patches", "max_num_patches", "max_model_len"] {
        knobs.remove(knob);
    }
    knobs.extend([
        ("image_size".to_owned(), json!(512)),
        ("max_num_tiles".to_owned(), json!(12)),
        ("use_thumbnail".to_owned(), json!(true)),
    ]);
    assert_eq!(
        resolve("nano-fp8", &config, &tiles, &tokenizer).unwrap(),
        spec
    );

    let Err(MmError::Unsupported { message, .. }) =
        spec_from_hf_configs(NANO_CONFIG, NANO_PREPROCESSOR)
    else {
        panic!("the two-file entry point must refuse");
    };
    assert!(message.contains("spec_from_model_dir"), "{message}");
}

/// vLLM reads neither processor file, so a file the crate does not select
/// refuses nothing.
#[test]
fn nano_omni_reads_only_the_selected_image_settings() {
    let [config, pre, tokenizer] = nano_parsed();
    let vllm = nano_spec();
    let dir = std::env::temp_dir().join(format!("mm-nano-omni-files-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).unwrap();
    std::fs::write(dir.join("preprocessor_config.json"), pre.to_string()).unwrap();
    std::fs::write(dir.join("processor_config.json"), "{").unwrap();
    let bad_processor_file = spec_from_model_dir(&dir);
    let nested = json!({"image_processor": pre});
    std::fs::write(dir.join("processor_config.json"), nested.to_string()).unwrap();
    std::fs::write(dir.join("preprocessor_config.json"), [0xff, 0xfe]).unwrap();
    let bad_flat_file = spec_from_model_dir(&dir);
    std::fs::remove_dir_all(&dir).unwrap();
    for (name, resolved) in [
        ("bad processor_config.json", bad_processor_file),
        ("bad preprocessor_config.json", bad_flat_file),
    ] {
        match resolved {
            Ok(ProcessorSpec::NemotronVl(spec)) => assert_eq!(spec, vllm, "{name}"),
            other => panic!("{name}: {other:?}"),
        }
    }
}

/// vLLM reads neither processor file, so a directory without one resolves as
/// one with an empty `preprocessor_config.json`.
#[test]
fn nano_omni_resolves_without_a_processor_file() {
    let [config, _, tokenizer] = nano_parsed();
    let vllm = nano_spec();
    let empty = resolve("nano-empty", &config, &json!({}), &tokenizer).unwrap();
    assert_eq!(empty, vllm);
    let files = [("config.json", &config), ("tokenizer.json", &tokenizer)];
    assert_eq!(resolve_files("nano-no-file", &files).unwrap(), empty);
}

/// vLLM's video defaults: no aspect ratio, also for a null flag, one frame per group, which the
/// crate does not plan, and no frame target, which sizes frames by the image tile.
#[test]
fn nano_omni_video_takes_vllm_s_vision_config() {
    let [config, pre, tokenizer] = nano_parsed();
    let video = |knob: &str, value: Option<Value>| {
        let mut config = config.clone();
        let vision = config["vision_config"].as_object_mut().unwrap();
        match value {
            Some(value) => vision.insert(knob.into(), value),
            None => vision.remove(knob),
        };
        resolve("nano-video", &config, &pre, &tokenizer)
            .unwrap()
            .video
    };
    for flag in [None, Some(Value::Null)] {
        assert_eq!(
            video("video_maintain_aspect_ratio", flag),
            Some(NemotronVlVideoSpec {
                maintain_aspect_ratio: false,
                ..nano_video()
            })
        );
    }
    for (knob, value) in [
        ("video_temporal_patch_size", None),
        ("video_target_num_patches", None),
        ("video_target_img_size", Some(json!(512))),
        ("video_maintain_aspect_ratio", Some(json!("yes"))),
    ] {
        assert_eq!(video(knob, value), None, "{knob}");
    }
}

#[test]
fn nano_omni_refuses_what_vllm_would_size_another_way() {
    let [config, pre, tokenizer] = nano_parsed();
    let resolve = |config: &Value, pre: &Value, tokenizer: &Value| {
        resolve("nano-refuse", config, pre, tokenizer)
    };
    let edited = |json: &Value, edit: &dyn Fn(&mut Value)| {
        let mut json = json.clone();
        edit(&mut json);
        json
    };
    let quarter = |json: &mut Value| json["downsample_ratio"] = json!(0.25);
    let unsupported = [
        (
            config.clone(),
            edited(&pre, &|p| {
                p["image_processor_type"] = json!("NemotronH_Omni_Reasoning_V3ImageProcessor")
            }),
        ),
        (
            config.clone(),
            edited(&pre, &|p| p["do_resize"] = json!(true)),
        ),
        // vLLM's InternVL tile path.
        (
            edited(&config, &|c| {
                let args = c["vision_config"]["args"].as_object_mut().unwrap();
                args.remove("min_num_patches");
            }),
            pre.clone(),
        ),
        (edited(&config, &quarter), edited(&pre, &quarter)),
    ];
    for (config, pre) in &unsupported {
        assert!(
            matches!(
                resolve(config, pre, &tokenizer),
                Err(MmError::Unsupported { .. })
            ),
            "{pre}"
        );
    }
    let mut no_end_token = tokenizer.clone();
    no_end_token["added_tokens"].as_array_mut().unwrap().pop();
    let invalid = [
        (
            config.clone(),
            edited(&pre, &|p| p["min_num_patches"] = json!(256)),
            &tokenizer,
        ),
        (edited(&config, &quarter), pre.clone(), &tokenizer),
        (
            edited(&config, &|c| c["llm_config"] = json!({})),
            pre.clone(),
            &tokenizer,
        ),
        (config.clone(), pre.clone(), &no_end_token),
    ];
    for (config, pre, tokenizer) in &invalid {
        assert!(
            matches!(
                resolve(config, pre, tokenizer),
                Err(MmError::InvalidInput { .. })
            ),
            "{config} {pre}"
        );
    }
}

/// `compute_params` of vLLM 0.34.0's tiler on images that have only a size.
#[test]
fn strict_budget_requests_match_vllm() {
    let fixture = nano_omni_fixture();
    for request in fixture["vllm_requests"].as_array().unwrap() {
        let planner = planner(
            &fixture["vllm_spec"],
            request["max_model_len"].as_u64().unwrap(),
        );
        let sizes: Vec<(u32, u32)> = serde_json::from_value(request["sizes"].clone()).unwrap();
        match (planner.plan_images(&[], &sizes), request.get("error")) {
            (Ok(plans), None) => {
                let triples: Value = plans.iter().map(triple).collect();
                assert_eq!(triples, request["plans"], "{request}");
            }
            (Err(MmError::InvalidInput { .. }), Some(_)) => {}
            (result, _) => panic!("{request}: {:?}", result.map_err(|e| e.to_string())),
        }
    }
}

/// The counts that Dynamo's in-tree Nano Omni counter pins; vLLM 0.34.0 gives them too.
#[test]
fn strict_budget_gives_dynamos_in_tree_counts() {
    let spec = nano_omni_fixture()["vllm_spec"].clone();
    let tokens = |max_model_len, sizes: &[(u32, u32)]| -> Vec<u32> {
        let plans = planner(&spec, max_model_len).plan_images(&[], sizes);
        plans
            .unwrap()
            .iter()
            .map(|plan| plan.num_image_tokens)
            .collect()
    };
    for (size, count) in [
        ((224, 224), 256),
        ((64, 32), 276),
        ((512, 512), 256),
        ((1000, 500), 512),
        ((500, 1000), 512),
        ((1024, 1024), 1024),
        ((1536, 1536), 2304),
        ((1920, 1080), 2040),
    ] {
        assert_eq!(tokens(262144, &[size]), [count], "{size:?}");
    }
    // Three 1080p images in 4096 tokens, with no text and with 10 text tokens.
    assert_eq!(tokens(4096, &[(1920, 1080); 3]), [1323; 3]);
    assert_eq!(tokens(4096, &[(1920, 1080)]), [2040]);
    assert_eq!(tokens(4086, &[(1920, 1080); 3]), [1344; 3]);
}

#[test]
fn context_per_call_matches_a_rebuilt_spec() {
    let ids = [vec![IMAGE; 3], vec![TEXT; 4000]].concat();
    let sizes = [(1920, 1080); 3];
    let media = sizes.map(|(width, height)| MediaMetadata::Image { width, height });
    // vLLM counts no text; SGLang subtracts the 4000 text tokens.
    for (spec, budgets) in [
        (
            &nano_omni_fixture()["vllm_spec"],
            [(4086, 1344), (262144, 2040)],
        ),
        (
            &sizes_fixture()["sglang_spec"],
            [(8192, 1323), (16384, 2040)],
        ),
    ] {
        let one = planner(spec, 100_000);
        for (max_model_len, count) in budgets {
            let rebuilt = planner(spec, max_model_len.into());
            for plans in [
                one.plan_images_with_context(&ids, &sizes, max_model_len),
                rebuilt.plan_images(&ids, &sizes),
            ] {
                let tokens: Vec<u32> = plans
                    .unwrap()
                    .iter()
                    .map(|plan| plan.num_image_tokens)
                    .collect();
                assert_eq!(tokens, [count; 3]);
            }
            let [actual, expected] = [
                one.layout_with_context(&ids, &media, max_model_len)
                    .unwrap(),
                rebuilt.layout_from_metadata(&ids, &media).unwrap(),
            ]
            .each_ref()
            .map(common::layout_counts);
            assert_eq!(actual, expected);
        }
    }
    let sglang = planner(&sizes_fixture()["sglang_spec"], 16384);
    assert!(matches!(
        sglang.plan_images_with_context(&ids, &sizes[..1], 0),
        Err(MmError::InvalidInput { .. })
    ));
}

/// A router plans the whole request: `request_budget = strict` has no per-item
/// count, makes image pixels, and plans video only with the spec's video settings.
#[test]
fn strict_budget_plans_the_request_from_metadata() {
    let spec = nano_spec();
    let processor = NemotronVlProcessor::new(spec.clone()).unwrap();
    assert!(processor.capabilities().supports(Modality::Video));
    let image = MediaMetadata::Image {
        width: 1920,
        height: 1080,
    };
    assert!(matches!(
        processor.num_media_tokens(&image),
        Err(MmError::Unsupported { .. })
    ));
    let layout = processor
        .layout_from_metadata(&[TEXT, IMAGE, TEXT], &[image])
        .unwrap();
    assert_eq!(common::layout_counts(&layout), [(2040, 2)]);
    let pixels = DecodedMedia::Image {
        rgb: vec![0; 4 * 4 * 3],
        height: 4,
        width: 4,
    };
    // 4x4 grows to `min_num_patches`: a 512x512 tile of 1024 patches.
    let items = processor.process_items(&[IMAGE], &[pixels]).unwrap();
    assert_eq!(items[0].feature.shape, [1024, 768]);
    let images_only = NemotronVlProcessor::new(NemotronVlSpec {
        video: None,
        ..spec.clone()
    })
    .unwrap();
    assert!(!images_only.capabilities().supports(Modality::Video));
    assert!(matches!(
        images_only.plan_video(224, 224, 2),
        Err(MmError::Unsupported { .. })
    ));
    assert!(matches!(
        NemotronVlProcessor::new(NemotronVlSpec {
            tile_rule: NemotronVlTileRule::NativeRound,
            ..spec
        }),
        Err(MmError::Unsupported { .. })
    ));
}

/// vLLM's tiler on random sizes and requests, digested as `generate.py` digests them.
#[test]
fn strict_budget_sweeps_match_vllm() {
    let fixture = nano_omni_fixture();
    let spec = &fixture["vllm_spec"];
    let lone = planner(spec, spec["max_model_len"].as_u64().unwrap());
    for name in ["single_image_sweep", "thin_image_sweep"] {
        let sweep = &fixture[name];
        let mut rng = Lcg(sweep["seed"].as_u64().unwrap());
        let lines: Vec<String> = (0..sweep["count"].as_u64().unwrap())
            .map(|_| {
                let (long, short) = (
                    rng.side(&sweep["max_long_side"]),
                    rng.side(&sweep["max_short_side"]),
                );
                let size = if rng.below(2) == 1 {
                    (short, long)
                } else {
                    (long, short)
                };
                let plan = lone.plan_images(&[], &[size]).ok();
                line(size, plan.as_ref().map(|plans| &plans[0]))
            })
            .collect();
        assert_eq!(digest(&lines), sweep["vllm_sha256"], "{name}");
    }

    let sweep = &fixture["request_sweep"];
    let contexts: Vec<u64> = serde_json::from_value(sweep["contexts"].clone()).unwrap();
    let mut rng = Lcg(sweep["seed"].as_u64().unwrap());
    let lines: Vec<String> = (0..sweep["count"].as_u64().unwrap())
        .map(|_| {
            let count = 1 + rng.below(sweep["max_images"].as_u64().unwrap());
            let sizes: Vec<(u32, u32)> = (0..count)
                .map(|_| (rng.side(&sweep["max_side"]), rng.side(&sweep["max_side"])))
                .collect();
            let max_model_len = contexts[rng.below(contexts.len() as u64) as usize];
            match planner(spec, max_model_len).plan_images(&[], &sizes) {
                Ok(plans) => {
                    let images: Vec<String> = (sizes.iter().zip(&plans))
                        .map(|(&size, plan)| line(size, Some(plan)))
                        .collect();
                    format!("{max_model_len} | {}", images.join(" | "))
                }
                Err(_) => format!("{max_model_len} | error"),
            }
        })
        .collect();
    assert_eq!(digest(&lines), sweep["vllm_sha256"]);
}
