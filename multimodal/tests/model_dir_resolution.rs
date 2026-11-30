// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `resolve_model_dir` against the files entry, one checkpoint per family.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use dynamo_multimodal::MmError;
use dynamo_multimodal::processor::PositionOutput;
use dynamo_multimodal::registry::{
    HostFacts, MediaTokenIds, PositionKind, ProcessorSpec, ResizeOwner, build_processor,
    glm5_next_pixel_spec, resolve_model_dir, spec_from_hf_configs, spec_from_model_dir,
};
use serde_json::{Value, json};

/// A model directory under the temp dir, removed on drop.
struct ModelDir(PathBuf);

impl ModelDir {
    fn new(files: &[(&str, &Value)]) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "mm-resolve-model-dir-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        for (name, json) in files {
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

fn fixture(path: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(path);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// `MediaTokenIds` as `(image, video, image_start, image_end)`.
type Ids = (i32, Option<i32>, Option<i32>, Option<i32>);

fn ids(ids: MediaTokenIds) -> Ids {
    (ids.image, ids.video, ids.image_start, ids.image_end)
}

struct Family {
    name: &'static str,
    files: Vec<(&'static str, Value)>,
    positions: PositionKind,
    resize: ResizeOwner,
    token_ids: Ids,
}

impl Family {
    fn dir(&self) -> ModelDir {
        let files: Vec<_> = self
            .files
            .iter()
            .map(|(name, json)| (*name, json))
            .collect();
        ModelDir::new(&files)
    }

    fn config(&self) -> &Value {
        &self
            .files
            .iter()
            .find(|(name, _)| *name == "config.json")
            .unwrap()
            .1
    }
}

// Trimmed from Qwen/Qwen2.5-VL-7B-Instruct.
fn qwen25_vl() -> Family {
    Family {
        name: "qwen2_5_vl",
        files: vec![
            (
                "config.json",
                json!({
                    "architectures": ["Qwen2_5_VLForConditionalGeneration"],
                    "model_type": "qwen2_5_vl", "image_token_id": 151655,
                    "video_token_id": 151656, "vision_start_token_id": 151652,
                    "vision_end_token_id": 151653, "vision_config": {"patch_size": 14}
                }),
            ),
            (
                "preprocessor_config.json",
                json!({
                    "min_pixels": 3136, "max_pixels": 12845056,
                    "patch_size": 14, "temporal_patch_size": 2, "merge_size": 2,
                    "image_mean": [0.48145466, 0.4578275, 0.40821073],
                    "image_std": [0.26862954, 0.26130258, 0.27577711],
                    "image_processor_type": "Qwen2VLImageProcessor",
                    "processor_class": "Qwen2_5_VLProcessor"
                }),
            ),
        ],
        positions: PositionKind::MRope,
        resize: ResizeOwner::ImageProcessor,
        token_ids: (151655, Some(151656), Some(151652), Some(151653)),
    }
}

// Trimmed from Qwen/Qwen3-VL-8B-Instruct, video included.
fn qwen3_vl() -> Family {
    let mean_std = json!([0.5, 0.5, 0.5]);
    Family {
        name: "qwen3_vl",
        files: vec![
            (
                "config.json",
                json!({
                    "architectures": ["Qwen3VLForConditionalGeneration"],
                    "model_type": "qwen3_vl", "image_token_id": 151655,
                    "video_token_id": 151656, "vision_start_token_id": 151652,
                    "vision_end_token_id": 151653,
                    "vision_config": {"patch_size": 16, "temporal_patch_size": 2}
                }),
            ),
            (
                "preprocessor_config.json",
                json!({
                    "size": {"longest_edge": 16777216, "shortest_edge": 65536},
                    "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
                    "image_mean": mean_std, "image_std": mean_std,
                    "processor_class": "Qwen3VLProcessor",
                    "image_processor_type": "Qwen2VLImageProcessorFast"
                }),
            ),
            (
                "video_preprocessor_config.json",
                json!({
                    "size": {"longest_edge": 25165824, "shortest_edge": 4096},
                    "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
                    "image_mean": mean_std, "image_std": mean_std,
                    "processor_class": "Qwen3VLProcessor",
                    "video_processor_type": "Qwen3VLVideoProcessor"
                }),
            ),
        ],
        positions: PositionKind::MRope,
        resize: ResizeOwner::ImageProcessor,
        token_ids: (151655, Some(151656), Some(151652), Some(151653)),
    }
}

// Trimmed from zai-org/GLM-5.3-Flash, which ships only processor_config.json.
fn glm5_next() -> Family {
    let mean = json!([0.48145466, 0.4578275, 0.40821073]);
    let std = json!([0.26862954, 0.26130258, 0.27577711]);
    Family {
        name: "glm5_next",
        files: vec![
            (
                "config.json",
                json!({
                    "architectures": ["Glm5NextForConditionalGeneration"],
                    "model_type": "glm5_next",
                    "image_token_id": 154854, "image_start_token_id": 154830,
                    "image_end_token_id": 154831, "video_token_id": 154855,
                    "video_start_token_id": 154832, "video_end_token_id": 154833,
                    "text_config": {"model_type": "glm5_next_text"},
                    "vision_config": {
                        "model_type": "glm5_next_vision", "image_size": 448, "patch_size": 14,
                        "spatial_merge_size": 2, "temporal_patch_size": 2, "depth": 24
                    }
                }),
            ),
            (
                "processor_config.json",
                json!({
                    "image_processor": {
                        "do_rescale": true, "patch_expand_factor": 1, "merge_size": 2,
                        "image_mean": mean, "image_std": std,
                        "temporal_patch_size": 2, "patch_size": 14,
                        "min_image_tokens": 16, "max_image_tokens": 8000,
                        "image_processor_type": "Glm5NextImageProcessor"
                    },
                    "video_processor": {
                        "do_rescale": true, "video_processor_type": "Glm5NextVideoProcessor",
                        "patch_expand_factor": 1, "merge_size": 2,
                        "image_mean": mean, "image_std": std,
                        "temporal_patch_size": 2, "patch_size": 14,
                        "min_image_tokens": 16, "max_image_tokens": 240000, "fps": 2
                    },
                    "processor_class": "Glm5NextProcessor"
                }),
            ),
        ],
        positions: PositionKind::MRope,
        resize: ResizeOwner::ImageProcessor,
        // A video expands into image tokens.
        token_ids: (154854, Some(154854), Some(154830), Some(154831)),
    }
}

fn kimi_k3() -> Family {
    let checkpoint = &fixture("kimi_k3/family.json")["checkpoints"]["moonshotai/Kimi-K3"];
    Family {
        name: "kimi_k3",
        files: vec![
            ("config.json", checkpoint["config"].clone()),
            (
                "preprocessor_config.json",
                checkpoint["preprocessor_config"].clone(),
            ),
        ],
        positions: PositionKind::Rope1D,
        resize: ResizeOwner::Family,
        token_ids: (163605, None, None, None),
    }
}

// Trimmed from nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16.
fn nemotron_vl() -> Family {
    let mean = json!([0.48145466, 0.4578275, 0.40821073]);
    let std = json!([0.26862954, 0.26130258, 0.27577711]);
    Family {
        name: "nemotron_h_omni",
        files: vec![
            (
                "config.json",
                json!({
                    "architectures": ["NemotronH_Omni_Reasoning_V3"],
                    "model_type": "nemotron_h_omni",
                    "downsample_ratio": 0.5, "force_image_size": 512, "image_tag_type": "internvl",
                    "img_context_token": "<image>", "img_context_token_id": 18,
                    "norm_mean": mean, "norm_std": std,
                    "patch_size": 16, "sound_config": null, "use_thumbnail": false,
                    "video_context_token": "<video>", "video_context_token_id": null,
                    "video_pruning_rate": 0.7,
                    "vision_config": {
                        "image_size": 224, "max_num_patches": 13312, "min_num_patches": 1024,
                        "model_type": "radio", "patch_size": 16, "video_temporal_patch_size": 2
                    }
                }),
            ),
            (
                "preprocessor_config.json",
                json!({
                    "downsample_ratio": 0.5,
                    "image_processor_type": "NemotronH_Omni_Reasoning_V3ImageProcessor",
                    "max_model_len": 16384, "max_num_patches": 13312, "min_num_patches": 1024,
                    "norm_mean": mean, "norm_std": std,
                    "patch_size": 16, "rescale_factor": 0.00392156862745098,
                    "video_maintain_aspect_ratio": true, "video_target_num_patches": 1024
                }),
            ),
            (
                "tokenizer.json",
                json!({
                    "added_tokens": [
                        {"id": 18, "content": "<image>"},
                        {"id": 19, "content": "<img>"},
                        {"id": 20, "content": "</img>"},
                        {"id": 21, "content": "<video>"}
                    ],
                    "model": {"type": "BPE"}
                }),
            ),
        ],
        positions: PositionKind::Rope1D,
        resize: ResizeOwner::Family,
        // A video expands into image tokens.
        token_ids: (18, Some(18), Some(19), Some(20)),
    }
}

fn pixtral() -> Family {
    let checkpoint = &fixture("pixtral/geometry.json")["checkpoint"];
    Family {
        name: "mistral_large4",
        files: ["params.json", "processor_config.json", "config.json"]
            .map(|name| (name, checkpoint[name].clone()))
            .into(),
        positions: PositionKind::Rope1D,
        resize: ResizeOwner::ImageProcessor,
        token_ids: (10, None, None, None),
    }
}

fn muse_spark() -> Family {
    let checkpoint = &fixture("muse_spark/cases.json")["checkpoint"];
    Family {
        name: "muse_spark",
        files: vec![
            ("config.json", checkpoint["config"].clone()),
            (
                "processor_config.json",
                checkpoint["processor_config"].clone(),
            ),
            (
                "tokenizer.json",
                json!({"added_tokens": checkpoint["added_tokens"]}),
            ),
        ],
        positions: PositionKind::Rope1D,
        resize: ResizeOwner::Family,
        token_ids: (200092, None, Some(200080), Some(200081)),
    }
}

/// The checkpoint ships no processor file: its processor is SGLang code.
fn deepseek_v41_config() -> Value {
    json!({
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41", "image_token_id": 128815,
        "vision_config": {
            "patch_size": 14, "downsample_ratio": 2,
            "min_pixels": 3136, "max_image_tokens": 4096
        }
    })
}

fn deepseek_v41_dir() -> ModelDir {
    ModelDir::new(&[("config.json", &deepseek_v41_config())])
}

fn model_dir_families() -> [Family; 7] {
    [
        qwen25_vl(),
        qwen3_vl(),
        glm5_next(),
        kimi_k3(),
        nemotron_vl(),
        pixtral(),
        muse_spark(),
    ]
}

fn positions_kind(spec: ProcessorSpec) -> PositionKind {
    match build_processor(spec)
        .unwrap()
        .positions(4, &[], &[])
        .unwrap()
    {
        PositionOutput::Rope1D => PositionKind::Rope1D,
        PositionOutput::MRope { .. } => PositionKind::MRope,
        _ => panic!("unknown position scheme"),
    }
}

#[test]
fn every_model_dir_family_gives_the_files_entry_spec_and_its_facts() {
    for family in model_dir_families() {
        let dir = family.dir();
        let files_entry = spec_from_model_dir(&dir.0).unwrap();
        let resolved = resolve_model_dir(&dir.0).unwrap();
        let expected = match files_entry {
            // An engine needs pixels: the pixel spec, whose planner is the files entry's.
            ProcessorSpec::Glm5Next(planner) => {
                let config = family.config().to_string();
                let processor = family.files[1].1.to_string();
                let pixel = glm5_next_pixel_spec(&config, &processor).unwrap();
                assert_eq!(pixel.planner, planner);
                ProcessorSpec::Glm5NextImage(pixel)
            }
            spec => spec,
        };
        assert_eq!(
            format!("{:?}", resolved.spec),
            format!("{expected:?}"),
            "{}",
            family.name
        );
        let HostFacts {
            positions,
            token_ids,
            resize,
            ..
        } = resolved.host;
        assert_eq!(
            (positions, ids(token_ids), resize),
            (family.positions, family.token_ids, family.resize),
            "{}",
            family.name
        );
        assert_eq!(positions_kind(resolved.spec), positions, "{}", family.name);
    }
}

#[test]
fn a_config_key_outside_config_keys_changes_nothing() {
    for family in model_dir_families() {
        let resolved = resolve_model_dir(&family.dir().0).unwrap();
        let config = family.config().as_object().unwrap();
        for key in config.keys() {
            if resolved.host.config_keys.contains(&key.as_str()) {
                continue;
            }
            let mut files = family.files.clone();
            for (name, json) in &mut files {
                if *name == "config.json" {
                    json.as_object_mut().unwrap().remove(key);
                }
            }
            let family = Family {
                files,
                ..family_by_name(family.name)
            };
            let without = resolve_model_dir(&family.dir().0).unwrap();
            assert_eq!(
                (format!("{:?}", without.spec), without.host),
                (format!("{:?}", resolved.spec), resolved.host.clone()),
                "{}: {key}",
                family.name
            );
        }
    }
}

fn family_by_name(name: &str) -> Family {
    let families = model_dir_families();
    families
        .into_iter()
        .find(|family| family.name == name)
        .unwrap()
}

#[test]
fn deepseek_v41_resolves_from_config_alone() {
    let dir = deepseek_v41_dir();
    assert!(matches!(
        spec_from_model_dir(&dir.0),
        Err(MmError::InvalidInput { .. })
    ));
    let resolved = resolve_model_dir(&dir.0).unwrap();
    let from_config = spec_from_hf_configs(&deepseek_v41_config().to_string(), "{}").unwrap();
    assert_eq!(format!("{:?}", resolved.spec), format!("{from_config:?}"));
    assert_eq!(
        (resolved.host.positions, resolved.host.resize),
        (PositionKind::Rope1D, ResizeOwner::Family)
    );
    assert_eq!(resolved.host.token_ids.image, 128815);
    assert_eq!(positions_kind(resolved.spec), PositionKind::Rope1D);
}

#[test]
fn deepseek_v41_with_a_processor_file_keeps_the_files_entry() {
    let config = deepseek_v41_config();
    let knob = json!({"patch_size": 16});
    let dir = ModelDir::new(&[
        ("config.json", &config),
        ("preprocessor_config.json", &knob),
    ]);
    assert!(matches!(
        resolve_model_dir(&dir.0),
        Err(MmError::Unsupported { .. })
    ));
    let null = json!({"processor_class": null});
    let dir = ModelDir::new(&[
        ("config.json", &config),
        ("preprocessor_config.json", &null),
    ]);
    assert_eq!(
        format!("{:?}", resolve_model_dir(&dir.0).unwrap().spec),
        format!("{:?}", spec_from_model_dir(&dir.0).unwrap())
    );
}

#[test]
fn a_directory_without_a_family_is_refused() {
    let config = json!({"model_type": "llama"});
    let dir = ModelDir::new(&[("config.json", &config)]);
    assert!(resolve_model_dir(&dir.0).is_err());
    assert!(resolve_model_dir(Path::new("/nonexistent")).is_err());
}
