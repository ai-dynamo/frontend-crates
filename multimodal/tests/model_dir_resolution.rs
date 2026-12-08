// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `spec_from_model_dir` and `ProcessorSpec::model_facts`, one checkpoint per
//! family.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use dynamo_multimodal::MmError;
use dynamo_multimodal::models::nemotron_shortcut::NemotronShortcutSpec;
use dynamo_multimodal::models::qwen_vl::Resampler;
use dynamo_multimodal::processor::{DecodedMedia, PositionOutput};
use dynamo_multimodal::registry::PositionKind::{self, MRope, Rope1D};
use dynamo_multimodal::registry::ResizeOwner::{self, Family, ImageProcessor};
use dynamo_multimodal::registry::{
    MediaTokenIds, ProcessorSpec, build_processor, glm5_next_pixel_spec, spec_from_hf_configs,
    spec_from_model_dir,
};
use serde_json::{Value, json};

/// A model directory under the temp dir, removed on drop.
struct ModelDir(std::path::PathBuf);

impl ModelDir {
    fn new(files: &[(&str, Value)]) -> Self {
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

/// `(positions, resize, tensors, token ids)`.
type Facts = (PositionKind, ResizeOwner, bool, Ids);

struct Checkpoint {
    name: &'static str,
    files: Vec<(&'static str, Value)>,
    facts: Facts,
}

impl Checkpoint {
    fn dir(&self) -> ModelDir {
        ModelDir::new(&self.files)
    }
}

// Trimmed from Qwen/Qwen2.5-VL-7B-Instruct.
fn qwen25_vl() -> Checkpoint {
    Checkpoint {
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
        facts: (
            MRope,
            ImageProcessor,
            true,
            (151655, None, Some(151652), Some(151653)),
        ),
    }
}

// Trimmed from Qwen/Qwen3-VL-8B-Instruct, video included.
fn qwen3_vl() -> Checkpoint {
    let mean_std = json!([0.5, 0.5, 0.5]);
    Checkpoint {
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
        facts: (
            MRope,
            ImageProcessor,
            true,
            (151655, Some(151656), Some(151652), Some(151653)),
        ),
    }
}

// Trimmed from zai-org/GLM-5.3-Flash, which ships only processor_config.json.
fn glm5_next() -> Checkpoint {
    let mean = json!([0.48145466, 0.4578275, 0.40821073]);
    let std = json!([0.26862954, 0.26130258, 0.27577711]);
    Checkpoint {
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
        facts: (
            MRope,
            ImageProcessor,
            true,
            (154854, Some(154854), Some(154830), Some(154831)),
        ),
    }
}

fn kimi_k3() -> Checkpoint {
    let checkpoint = &fixture("kimi_k3/family.json")["checkpoints"]["moonshotai/Kimi-K3"];
    Checkpoint {
        name: "kimi_k3",
        files: vec![
            ("config.json", checkpoint["config"].clone()),
            (
                "preprocessor_config.json",
                checkpoint["preprocessor_config"].clone(),
            ),
        ],
        facts: (Rope1D, Family, true, (163605, None, None, None)),
    }
}

// Trimmed from nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16.
fn nemotron_vl() -> Checkpoint {
    let mean = json!([0.48145466, 0.4578275, 0.40821073]);
    let std = json!([0.26862954, 0.26130258, 0.27577711]);
    Checkpoint {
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
                        {"id": 20, "content": "</img>"}
                    ],
                    "model": {"type": "BPE"}
                }),
            ),
        ],
        // HF sizing counts tokens only.
        facts: (Rope1D, Family, false, (18, Some(18), Some(19), Some(20))),
    }
}

fn pixtral() -> Checkpoint {
    let checkpoint = &fixture("pixtral/geometry.json")["checkpoint"];
    Checkpoint {
        name: "mistral_large4",
        files: ["params.json", "processor_config.json", "config.json"]
            .map(|name| (name, checkpoint[name].clone()))
            .into(),
        facts: (Rope1D, ImageProcessor, true, (10, None, None, Some(13))),
    }
}

fn nemotron_shortcut() -> Checkpoint {
    let checkpoint = &fixture("nemotron_shortcut/checkpoint.json")["checkpoint"];
    Checkpoint {
        name: "nemotron4",
        files: ["config.json", "processor_config.json", "tokenizer.json"]
            .map(|name| (name, checkpoint[name].clone()))
            .into(),
        facts: (Rope1D, Family, true, (18, Some(18), None, Some(19))),
    }
}

fn muse_spark() -> Checkpoint {
    let checkpoint = &fixture("muse_spark/cases.json")["checkpoint"];
    Checkpoint {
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
        facts: (
            Rope1D,
            Family,
            true,
            (200092, None, Some(200080), Some(200081)),
        ),
    }
}

fn inkling() -> Checkpoint {
    let checkpoint = fixture("inkling/checkpoint.json");
    Checkpoint {
        name: "inkling_mm_model",
        files: ["config.json", "processor_config.json"]
            .map(|name| (name, checkpoint[name].clone()))
            .into(),
        // SGLang's placeholder when config.json names no image_token_id.
        facts: (Rope1D, Family, true, (-101, None, None, None)),
    }
}

fn glm5_next_without_pixel_knobs() -> Checkpoint {
    let mut checkpoint = glm5_next();
    let image = &mut checkpoint.files[1].1["image_processor"];
    image.as_object_mut().unwrap().remove("image_mean");
    checkpoint.name = "glm5_next without pixel knobs";
    checkpoint.facts = (
        Rope1D,
        Family,
        false,
        (154854, None, Some(154830), Some(154831)),
    );
    checkpoint
}

/// The checkpoint ships no processor file: its processor is code.
fn deepseek_v41() -> Checkpoint {
    Checkpoint {
        name: "deepseek_v41",
        files: vec![(
            "config.json",
            json!({
                "architectures": ["DeepseekV41ForCausalLM"],
                "model_type": "deepseek_v41", "image_token_id": 128815,
                "vision_config": {
                    "patch_size": 14, "downsample_ratio": 2,
                    "min_pixels": 3136, "max_image_tokens": 4096
                }
            }),
        )],
        facts: (Rope1D, Family, true, (128815, None, None, None)),
    }
}

fn qwen3_omni() -> Checkpoint {
    // Trimmed from Qwen/Qwen3-Omni-30B-A3B-Instruct.
    Checkpoint {
        name: "qwen3_omni_moe",
        files: vec![
            (
                "config.json",
                json!({
                    "model_type": "qwen3_omni_moe",
                    "thinker_config": {
                        "image_token_id": 151655, "video_token_id": 151656,
                        "vision_start_token_id": 151652, "vision_end_token_id": 151653,
                        "model_type": "qwen3_omni_moe_thinker",
                        "vision_config": {"patch_size": 16, "spatial_merge_size": 2}
                    }
                }),
            ),
            (
                "preprocessor_config.json",
                json!({
                    "feature_extractor_type": "WhisperFeatureExtractor", "feature_size": 128,
                    "image_mean": [0.5, 0.5, 0.5], "image_processor_type": "Qwen2VLImageProcessor",
                    "image_std": [0.5, 0.5, 0.5], "max_pixels": 12845056, "merge_size": 2,
                    "min_pixels": 3136, "patch_size": 16,
                    "processor_class": "Qwen3OmniMoeProcessor", "temporal_patch_size": 2
                }),
            ),
        ],
        facts: (
            MRope,
            ImageProcessor,
            true,
            (151655, None, Some(151652), Some(151653)),
        ),
    }
}

fn kimi_k25() -> Checkpoint {
    // Trimmed from moonshotai/Kimi-K2.5.
    Checkpoint {
        name: "kimi_k25",
        files: vec![
            (
                "config.json",
                json!({"model_type": "kimi_k25", "media_placeholder_token_id": 163605}),
            ),
            (
                "preprocessor_config.json",
                json!({
                    "auto_map": {
                        "AutoProcessor": "kimi_k25_processor.KimiK25Processor",
                        "AutoImageProcessor": "kimi_k25_vision_processing.KimiK25VisionProcessor"
                    },
                    "media_proc_cfg": {
                        "in_patch_limit": 16384, "patch_size": 14,
                        "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
                        "merge_kernel_size": 2, "fixed_output_tokens": null,
                        "patch_limit_on_one_side": 512, "in_patch_limit_each_frame": 4096,
                        "in_patch_limit_video": null, "sample_fps": 2.0,
                        "max_num_frames_each_video": null, "temporal_merge_kernel_size": 4,
                        "timestamp_mode": "hh:mm:ss.fff",
                        "config_type": "media_proc.processors.moonvit.MoonViTMediaProcessorConfig"
                    }
                }),
            ),
        ],
        facts: (Rope1D, Family, true, (163605, None, None, None)),
    }
}

fn llava() -> Checkpoint {
    // Trimmed from llava-hf/llava-1.5-7b-hf.
    Checkpoint {
        name: "llava",
        files: vec![
            (
                "config.json",
                json!({
                    "image_token_index": 32000, "model_type": "llava",
                    "vision_config": {
                        "image_size": 336, "model_type": "clip_vision_model", "patch_size": 14
                    },
                    "vision_feature_layer": -2, "vision_feature_select_strategy": "default"
                }),
            ),
            (
                "preprocessor_config.json",
                json!({
                    "crop_size": {"height": 336, "width": 336},
                    "do_center_crop": true, "do_convert_rgb": true, "do_normalize": true,
                    "do_rescale": true, "do_resize": true,
                    "image_mean": [0.48145466, 0.4578275, 0.40821073],
                    "image_processor_type": "CLIPImageProcessor",
                    "image_std": [0.26862954, 0.26130258, 0.27577711],
                    "processor_class": "LlavaProcessor", "resample": 3,
                    "rescale_factor": 0.00392156862745098, "size": {"shortest_edge": 336}
                }),
            ),
        ],
        facts: (Rope1D, ImageProcessor, true, (32000, None, None, None)),
    }
}

fn phi3_v() -> Checkpoint {
    // Trimmed from microsoft/Phi-3.5-vision-instruct.
    let token = |id: i32, content: &str| json!({"id": id, "content": content});
    Checkpoint {
        name: "phi3_v",
        files: vec![
            ("config.json", json!({"model_type": "phi3_v"})),
            (
                "preprocessor_config.json",
                json!({
                    "auto_map": {
                        "AutoImageProcessor": "processing_phi3_v.Phi3VImageProcessor",
                        "AutoProcessor": "processing_phi3_v.Phi3VProcessor"
                    },
                    "do_convert_rgb": true,
                    "image_mean": [0.48145466, 0.4578275, 0.40821073],
                    "image_processor_type": "Phi3VImageProcessor",
                    "image_std": [0.26862954, 0.26130258, 0.27577711],
                    "num_crops": 4, "num_img_tokens": 144, "processor_class": "Phi3VProcessor"
                }),
            ),
            (
                "tokenizer.json",
                json!({"added_tokens": [token(32010, "<|user|>"), token(32044, "<|image|>")]}),
            ),
        ],
        facts: (Rope1D, Family, true, (32044, None, None, None)),
    }
}

fn llava_next() -> Checkpoint {
    // Trimmed from llava-hf/llava-v1.6-mistral-7b-hf.
    let pinpoints = json!([[336, 672], [672, 336], [672, 672], [1008, 336], [336, 1008]]);
    Checkpoint {
        name: "llava_next",
        files: vec![
            (
                "config.json",
                json!({
                    "image_grid_pinpoints": pinpoints, "image_token_index": 32000,
                    "model_type": "llava_next",
                    "vision_config": {
                        "image_size": 336, "model_type": "clip_vision_model", "patch_size": 14
                    },
                    "vision_feature_layer": -2, "vision_feature_select_strategy": "default"
                }),
            ),
            (
                "preprocessor_config.json",
                json!({
                    "aspect_ratio_setting": "anyres", "crop_size": {"height": 336, "width": 336},
                    "do_center_crop": true, "do_convert_rgb": true, "do_normalize": true,
                    "do_pad": true, "do_rescale": true, "do_resize": true,
                    "image_grid_pinpoints": pinpoints,
                    "image_mean": [0.48145466, 0.4578275, 0.40821073],
                    "image_processor_type": "LlavaNextImageProcessor",
                    "image_std": [0.26862954, 0.26130258, 0.27577711],
                    "processor_class": "LlavaNextProcessor", "resample": 3,
                    "rescale_factor": 0.00392156862745098, "size": {"shortest_edge": 336}
                }),
            ),
        ],
        facts: (Rope1D, ImageProcessor, true, (32000, None, None, None)),
    }
}

fn llama4() -> Checkpoint {
    // Trimmed from meta-llama/Llama-4-Scout-17B-16E-Instruct.
    let token = |id: i32, content: &str| json!({"id": id, "content": content});
    Checkpoint {
        name: "llama4",
        files: vec![
            (
                "config.json",
                json!({
                    "model_type": "llama4", "image_token_index": 200092,
                    "vision_config": {"patch_size": 14, "pixel_shuffle_ratio": 0.5}
                }),
            ),
            (
                "preprocessor_config.json",
                json!({
                    "do_convert_rgb": true, "do_normalize": true, "do_rescale": true,
                    "do_resize": true, "image_mean": [0.5, 0.5, 0.5],
                    "image_processor_type": "Llama4ImageProcessorFast",
                    "image_std": [0.5, 0.5, 0.5], "max_patches": 16,
                    "processor_class": "Llama4Processor", "resample": 2,
                    "rescale_factor": 0.00392156862745098, "resize_to_max_canvas": false,
                    "size": {"height": 336, "width": 336}
                }),
            ),
            (
                "tokenizer.json",
                json!({"added_tokens": [
                    token(200080, "<|image_start|>"),
                    token(200081, "<|image_end|>"),
                    token(200084, "<|tile_x_separator|>"),
                    token(200085, "<|tile_y_separator|>"),
                    token(200090, "<|image|>"),
                    token(200092, "<|patch|>"),
                ]}),
            ),
        ],
        facts: (
            Rope1D,
            Family,
            true,
            (200092, None, Some(200080), Some(200081)),
        ),
    }
}

fn gemma4() -> Checkpoint {
    let token = |id: i32, content: &str| json!({"id": id, "content": content});
    // Trimmed from google/gemma-4-31B-it.
    Checkpoint {
        name: "gemma4",
        files: vec![
            (
                "config.json",
                json!({
                    "model_type": "gemma4", "image_token_id": 258880,
                    "boi_token_id": 255999, "eoi_token_id": 258882, "video_token_id": 258884
                }),
            ),
            (
                "processor_config.json",
                json!({
                    "image_processor": {
                        "do_convert_rgb": true, "do_normalize": false, "do_rescale": true,
                        "do_resize": true, "image_mean": [0, 0, 0],
                        "image_processor_type": "Gemma4ImageProcessor", "image_std": [1, 1, 1],
                        "max_soft_tokens": 280, "patch_size": 16, "pooling_kernel_size": 3,
                        "resample": 3, "rescale_factor": 0.00392156862745098
                    },
                    "image_seq_length": 280, "processor_class": "Gemma4Processor"
                }),
            ),
            (
                "tokenizer_config.json",
                json!({
                    "boi_token": "<|image>", "eoi_token": "<image|>", "image_token": "<|image|>",
                    "processor_class": "Gemma4Processor"
                }),
            ),
            (
                "tokenizer.json",
                json!({"added_tokens": [
                    token(255999, "<|image>"),
                    token(258880, "<|image|>"),
                    token(258882, "<image|>"),
                ]}),
            ),
        ],
        facts: (
            Rope1D,
            ImageProcessor,
            true,
            (258880, None, Some(255999), Some(258882)),
        ),
    }
}

fn checkpoints() -> [Checkpoint; 18] {
    [
        qwen25_vl(),
        qwen3_vl(),
        qwen3_omni(),
        glm5_next(),
        glm5_next_without_pixel_knobs(),
        deepseek_v41(),
        kimi_k3(),
        kimi_k25(),
        nemotron_vl(),
        pixtral(),
        nemotron_shortcut(),
        muse_spark(),
        inkling(),
        llava(),
        llava_next(),
        llama4(),
        phi3_v(),
        gemma4(),
    ]
}

/// The facts of `spec`, each checked against the processor that it builds.
fn checked_facts(name: &str, spec: &ProcessorSpec) -> Facts {
    let facts = spec.model_facts().unwrap();
    let processor = build_processor(spec.clone()).unwrap();
    let positions = match processor.positions(4, &[], &[]).unwrap() {
        PositionOutput::Rope1D => Rope1D,
        PositionOutput::MRope { .. } => MRope,
        _ => panic!("{name}: unknown position scheme"),
    };
    let image = DecodedMedia::Image {
        rgb: vec![128; 64 * 64 * 3],
        height: 64,
        width: 64,
    };
    let tensors = processor.capabilities().tensors();
    let makes_pixels = (processor.process_items(&[facts.token_ids.image], &[image])).is_ok();
    let takes_kernel = spec.clone().with_resampler(Resampler::Pil).is_ok();
    assert_eq!(
        (positions, makes_pixels, takes_kernel),
        (facts.positions, tensors, facts.resize == ImageProcessor),
        "{name}"
    );
    (facts.positions, facts.resize, tensors, ids(facts.token_ids))
}

#[test]
fn every_model_dir_family_gives_its_facts() {
    for checkpoint in checkpoints() {
        let spec = spec_from_model_dir(&checkpoint.dir().0).unwrap();
        let name = checkpoint.name;
        assert_eq!(checked_facts(name, &spec), checkpoint.facts, "{name}");
    }
}

#[test]
fn a_spec_from_json_gives_the_facts_of_its_fields() {
    let qwen = json!({
        "family": "qwen_vl", "image_token_id": 151655, "patch_size": 14, "merge_size": 2,
        "temporal_patch_size": 2, "min_pixels": 3136, "max_pixels": 12845056,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711]
    });
    let mut framed = qwen.clone();
    framed["vision_start_token_id"] = json!(151652);
    framed["vision_end_token_id"] = json!(151653);
    let glm = json!({
        "family": "glm5_next", "image_token_id": 154854, "video_token_id": 154855,
        "image_start_token_id": 154830, "image_end_token_id": 154831,
        "patch_size": 14, "merge_size": 2, "temporal_patch_size": 2,
        "patch_expand_factor": 1, "min_image_tokens": 16, "max_image_tokens": 8000
    });
    for (name, json, facts) in [
        (
            "qwen_vl",
            qwen,
            (MRope, ImageProcessor, true, (151655, None, None, None)),
        ),
        (
            "qwen_vl with vision ids",
            framed,
            (
                MRope,
                ImageProcessor,
                true,
                (151655, None, Some(151652), Some(151653)),
            ),
        ),
        (
            "glm5_next",
            glm,
            (
                Rope1D,
                Family,
                false,
                (154854, None, Some(154830), Some(154831)),
            ),
        ),
    ] {
        let spec = serde_json::from_value(json).unwrap();
        assert_eq!(checked_facts(name, &spec), facts, "{name}");
    }
}

/// The router counts with the planner and the engine with the pixel spec. The
/// pixel processor counts and lays out with its planner, so equal planners agree.
#[test]
fn glm5_next_pixel_spec_counts_as_its_count_only_planner() {
    let checkpoint = glm5_next();
    let config = checkpoint.files[0].1.to_string();
    let processor = checkpoint.files[1].1.to_string();
    let Ok(ProcessorSpec::Glm5NextImage(pixel)) = spec_from_model_dir(&checkpoint.dir().0) else {
        panic!("glm5_next does not resolve to the pixel spec");
    };
    assert_eq!(pixel, glm5_next_pixel_spec(&config, &processor).unwrap());
    let Ok(ProcessorSpec::Glm5Next(planner)) = spec_from_hf_configs(&config, &processor) else {
        panic!("glm5_next does not resolve to the count-only spec");
    };
    assert_eq!(pixel.planner, planner);
}

#[test]
fn a_malformed_id_or_an_unknown_processor_knob_is_refused() {
    let mut malformed = qwen25_vl();
    malformed.files[0].1["vision_start_token_id"] = json!("151652");
    let dir = spec_from_model_dir(&malformed.dir().0);
    assert!(matches!(dir, Err(MmError::InvalidInput { .. })));
    // A processor file is read even where config.json alone resolves.
    let mut deepseek = deepseek_v41();
    deepseek
        .files
        .push(("preprocessor_config.json", json!({"patch_size": 16})));
    let dir = spec_from_model_dir(&deepseek.dir().0);
    assert!(matches!(dir, Err(MmError::Unsupported { .. })));
}

#[test]
fn nemotron_shortcut_resolves_its_tokenizer_ids_and_refuses_unhonored_knobs() {
    let resolve = |edit: fn(&mut Checkpoint)| {
        let mut checkpoint = nemotron_shortcut();
        edit(&mut checkpoint);
        spec_from_model_dir(&checkpoint.dir().0)
    };
    let spec = |result: dynamo_multimodal::Result<ProcessorSpec>| match result.unwrap() {
        ProcessorSpec::NemotronShortcut(spec) => spec,
        _ => panic!("expected a nemotron_shortcut spec"),
    };
    let expected: NemotronShortcutSpec = serde_json::from_value(json!({
        "image_token_id": 18, "image_break_token_id": 20, "image_end_token_id": 19,
        "patch_size": 14, "spatial_merge_size": 2, "longest_edge": 2048,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
        // 1024 patches: 32 x 32 patches of 14 pixels.
        "video": {"video_token_id": 30, "temporal_patch_size": 2, "frame_size": 448}
    }))
    .unwrap();
    assert_eq!(spec(resolve(|_| {})), expected);
    // The processor passes its own patch size and the resize ignores `resample`.
    let overridden = resolve(|c| {
        c.files[1].1["image_processor"]["patch_size"] = json!(16);
        c.files[1].1["image_processor"]["resample"] = json!(3);
    });
    assert_eq!(spec(overridden), expected);
    // A video config that cannot be honored leaves video off, not the image spec.
    let no_video = NemotronShortcutSpec {
        video: None,
        ..expected.clone()
    };
    let disagree = resolve(|c| c.files[0].1["video_temporal_patch_size"] = json!(1));
    assert_eq!(spec(disagree), no_video);
    // vLLM rounds the frame side to the merge size: 1024 patches at merge 3 give 30.
    let merge3 = spec(resolve(|c| {
        c.files[0].1["spatial_merge_size"] = json!(3);
        c.files[1].1["spatial_merge_size"] = json!(3);
    }));
    assert_eq!(merge3.video.map(|video| video.frame_size), Some(30 * 14));
    let refused: [fn(&mut Checkpoint); 7] = [
        |c| c.files[0].1["image_token_id"] = json!(17),
        |c| c.files[0].1["spatial_merge_size"] = json!(1),
        |c| c.files[1].1["processor_class"] = json!("PixtralProcessor"),
        |c| c.files[1].1["image_token"] = json!("<missing>"),
        |c| c.files[1].1["image_processor"]["do_normalize"] = json!(false),
        |c| c.files[1].1["image_processor"]["rescale_factor"] = json!(0.5),
        |c| c.files[1].1["image_processor"]["size"]["height"] = json!(224),
    ];
    for edit in refused {
        assert!(resolve(edit).is_err());
    }
}
