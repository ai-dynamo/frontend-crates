// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `spec_from_model_dir` and `ProcessorSpec::model_facts`, one checkpoint per
//! family.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use dynamo_multimodal::MmError;
use dynamo_multimodal::models::minimax_m3::MiniMaxM3Spec;
use dynamo_multimodal::models::qwen_vl::Resampler;
use dynamo_multimodal::models::step3_vl::Step3VlSizing;
use dynamo_multimodal::processor::{DecodedMedia, MediaMetadata, PositionOutput};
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
        // `create_dir` fails on a directory that an earlier run with the same id left behind.
        let dir = loop {
            let dir = std::env::temp_dir().join(format!(
                "mm-resolve-model-dir-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match std::fs::create_dir(&dir) {
                Ok(()) => break dir,
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => panic!("{error}"),
            }
        };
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

fn inkling2() -> Checkpoint {
    let checkpoint = fixture("inkling2/checkpoint.json");
    Checkpoint {
        name: "inkling2_loop",
        files: ["config.json", "processor_config.json", "tokenizer.json"]
            .map(|name| (name, checkpoint[name].clone()))
            .into(),
        facts: (Rope1D, Family, false, (200054, None, None, None)),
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

/// The trimmed `config.json` and the `processor_config.json` of tencent/Hy4,
/// and its image and video tokens.
fn hy_v4_vl() -> Checkpoint {
    let file = |file: &str| fixture(&format!("hy_v4_vl/{file}"));
    let token = |id: i32, content: &str| json!({"id": id, "content": content});
    Checkpoint {
        name: "hy4",
        files: vec![
            ("config.json", file("config.json")),
            ("processor_config.json", file("processor_config.json")),
            (
                "tokenizer_config.json",
                json!({
                    "image_start_token": "<｜hy_image▁start:opensource｜>",
                    "image_end_token": "<｜hy_image▁end:opensource｜>",
                    "image_token": "<｜hy_image▁pad:opensource｜>",
                    "processor_class": "HYV4VLProcessor"
                }),
            ),
            (
                "tokenizer.json",
                json!({"added_tokens": [
                    token(120118, "<｜hy_image▁start:opensource｜>"),
                    token(120119, "<｜hy_image▁end:opensource｜>"),
                    token(120120, "<｜hy_image▁pad:opensource｜>"),
                    token(120121, "<｜hy_image▁newline:opensource｜>"),
                    token(120122, "<｜hy_video▁start:opensource｜>"),
                    token(120123, "<｜hy_video▁end:opensource｜>"),
                    token(120124, "<｜hy_video▁pad:opensource｜>"),
                ]}),
            ),
        ],
        facts: (
            MRope,
            ImageProcessor,
            true,
            (120120, None, Some(120118), Some(120119)),
        ),
    }
}

/// The `<im_patch>`, `<im_start>`, `<im_end>`, `<patch_start>`, `<patch_end>` and
/// `<patch_newline>` ids of stepfun-ai/step3, Step-3.7-Flash and Step-5-Preview.
const STEP3_IDS: [i32; 6] = [128001, 128000, 128002, 128003, 128005, 128004];

/// A Step3-VL family checkpoint, trimmed to `files` and the tokenizer's `ids`, with
/// the vision geometry of the real checkpoints unless `config.json` sets it.
fn step3(name: &'static str, ids: [i32; 6], mut files: Vec<(&'static str, Value)>) -> Checkpoint {
    for (_, config) in files.iter_mut().filter(|(file, _)| *file == "config.json") {
        let config = config.as_object_mut().unwrap();
        config
            .entry("understand_projector_stride")
            .or_insert(json!(2));
        let vision = config.entry("vision_config").or_insert(json!({}));
        vision
            .as_object_mut()
            .unwrap()
            .entry("patch_size")
            .or_insert(json!(14));
    }
    let names = [
        "<im_patch>",
        "<im_start>",
        "<im_end>",
        "<patch_start>",
        "<patch_end>",
        "<patch_newline>",
    ];
    let added: Vec<Value> = (ids.iter().zip(names))
        .map(|(id, content)| json!({"id": id, "content": content}))
        .collect();
    files.push(("tokenizer.json", json!({"added_tokens": added})));
    Checkpoint {
        name,
        files,
        facts: (Rope1D, Family, true, (ids[0], None, None, Some(ids[2]))),
    }
}

fn step3_remote() -> Value {
    json!({"auto_map": {"AutoProcessor": "processing_step3.Step3VLProcessor"}})
}

fn step3_checkpoints() -> [Checkpoint; 4] {
    [
        // stepfun-ai/step3: the class in processor_config.json.
        step3(
            "step3_vl",
            STEP3_IDS,
            vec![
                (
                    "config.json",
                    json!({"model_type": "step3_vl", "image_token_id": 128001, "auto_map": {"AutoConfig": "configuration_step3.Step3VLConfig"}}),
                ),
                ("processor_config.json", step3_remote()),
            ],
        ),
        // stepfun-ai/Step-3.7-Flash: the class in config.json.
        step3(
            "step3p7",
            STEP3_IDS,
            vec![(
                "config.json",
                json!({"model_type": "step3p7", "image_token_id": 128001, "auto_map": {"AutoConfig": "configuration_step3p7.Step3p7Config", "AutoProcessor": "processing_step3.Step3VLProcessor"}}),
            )],
        ),
        // stepfun-ai/Step-5-Preview ships no processor.
        step3(
            "step5_vl",
            STEP3_IDS,
            vec![(
                "config.json",
                json!({"model_type": "step5_vl", "image_token_id": 128001}),
            )],
        ),
        // stepfun-ai/Step3-VL-10B: Qwen3's vocabulary.
        step3(
            "step_robotics",
            [151679, 151680, 151681, 151689, 151690, 151691],
            vec![
                (
                    "config.json",
                    json!({"model_type": "step_robotics", "image_token_id": 151679, "auto_map": {"AutoConfig": "configuration_step_vl.StepRoboticsConfig"}}),
                ),
                ("processor_config.json", step3_remote()),
            ],
        ),
    ]
}

fn minimax_m3() -> Checkpoint {
    let checkpoint = fixture("minimax_m3/checkpoint.json");
    Checkpoint {
        name: "minimax_m3",
        files: ["config.json", "preprocessor_config.json", "tokenizer.json"]
            .map(|name| (name, checkpoint[name].clone()))
            .into(),
        facts: (
            Rope1D,
            Family,
            false,
            (200025, None, Some(200029), Some(200030)),
        ),
    }
}

fn checkpoints() -> [Checkpoint; 20] {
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
        muse_spark(),
        inkling(),
        inkling2(),
        llava(),
        llava_next(),
        llama4(),
        phi3_v(),
        gemma4(),
        hy_v4_vl(),
        minimax_m3(),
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
    for checkpoint in checkpoints().into_iter().chain(step3_checkpoints()) {
        let spec = spec_from_model_dir(&checkpoint.dir().0).unwrap();
        let name = checkpoint.name;
        assert_eq!(checked_facts(name, &spec), checkpoint.facts, "{name}");
    }
}

/// transformers loads a tokenizer.json row that repeats a key, and serde refuses a repeated
/// key only in a field that the reader names.
#[test]
fn a_tokenizer_row_that_repeats_an_unread_key_resolves() {
    let gemma4_row = r#""content":"<|image>""#;
    for (checkpoint, from, to) in [
        (
            gemma4(),
            gemma4_row,
            format!(r#"{gemma4_row},"single_word":true,"single_word":false"#),
        ),
        (
            minimax_m3(),
            r#""special":true"#,
            r#""special":true,"special":true"#.to_owned(),
        ),
    ] {
        let dir = checkpoint.dir();
        let path = dir.0.join("tokenizer.json");
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains(from), "{}", checkpoint.name);
        std::fs::write(&path, text.replace(from, &to)).unwrap();
        let spec = spec_from_model_dir(&dir.0).unwrap();
        assert_eq!(checked_facts(checkpoint.name, &spec), checkpoint.facts);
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
fn step3_vl_refuses_a_checkpoint_its_processor_does_not_serve() {
    let config = json!({"model_type": "step3_vl", "image_token_id": 128001});
    let remote = |name| json!({"auto_map": {"AutoProcessor": name}});
    for (config, processor) in [
        (
            config.clone(),
            remote("processing_step3.Step3VLProcessorV2"),
        ),
        (
            config.clone(),
            remote("other_processing_step3.Step3VLProcessor"),
        ),
        (
            config.clone(),
            json!({"processor_class": 42, "auto_map": step3_remote()["auto_map"]}),
        ),
        (config, json!({"processor_class": "LlavaProcessor"})),
        // AutoConfig runs remote code, which can pick any processor.
        (
            json!({"model_type": "step3_vl", "image_token_id": 128001, "auto_map": {"AutoConfig": "custom_step3.CustomStep3Config"}}),
            step3_remote(),
        ),
        (
            json!({"model_type": "step5_vl", "image_token_id": 128001, "auto_map": {"AutoConfig": "configuration_step3.Step3VLConfig"}}),
            json!({}),
        ),
        // Without the remote code, transformers serves step3p7 with Step3p7Processor.
        (
            json!({"model_type": "step3p7", "image_token_id": 128001}),
            json!({}),
        ),
        (
            json!({"model_type": "step5_vl", "image_token_id": 128001, "vision_config": {"enable_patch": null}}),
            json!({}),
        ),
        (
            json!({"model_type": "step3_vl", "image_token_id": 128002}),
            step3_remote(),
        ),
        (json!({"model_type": "step3_vl"}), step3_remote()),
        // The model sizes its features from the geometry; the processor hard-codes them.
        (
            json!({"model_type": "step3_vl", "image_token_id": 128001, "understand_projector_stride": 1}),
            step3_remote(),
        ),
        (
            json!({"model_type": "step3_vl", "image_token_id": 128001, "vision_config": {"patch_size": 16}}),
            step3_remote(),
        ),
        // The config class keeps an explicit null, which the vision tower cannot use.
        (
            json!({"model_type": "step3_vl", "image_token_id": 128001, "vision_config": {"patch_size": null}}),
            step3_remote(),
        ),
    ] {
        let files = vec![
            ("config.json", config.clone()),
            ("processor_config.json", processor.clone()),
        ];
        let resolved = spec_from_model_dir(&step3("step3_vl", STEP3_IDS, files).dir().0);
        assert!(
            matches!(resolved, Err(MmError::Unsupported { .. })),
            "{config} {processor}: {resolved:?}"
        );
    }
    // AutoProcessor takes the class from the video settings when
    // preprocessor_config.json is absent.
    let mut flash = step3_checkpoints()[1].files.clone();
    flash.push((
        "video_preprocessor_config.json",
        json!({"processor_class": "LlavaProcessor"}),
    ));
    let resolved = spec_from_model_dir(&step3("step3p7", STEP3_IDS, flash).dir().0);
    assert!(
        matches!(resolved, Err(MmError::Unsupported { .. })),
        "{resolved:?}"
    );
    // AutoProcessor fails on a file it reads that is not a JSON object.
    for settings in ["{", "[]", "null"] {
        let flash = step3_checkpoints()[1].dir();
        std::fs::write(flash.0.join("video_preprocessor_config.json"), settings).unwrap();
        let resolved = spec_from_model_dir(&flash.0);
        assert!(
            matches!(resolved, Err(MmError::InvalidInput { .. })),
            "{settings}: {resolved:?}"
        );
    }
    let base = step3_checkpoints()[0].dir();
    std::fs::write(base.0.join("tokenizer_config.json"), "[]").unwrap();
    let resolved = spec_from_model_dir(&base.0);
    assert!(
        matches!(resolved, Err(MmError::InvalidInput { .. })),
        "{resolved:?}"
    );
    // The ids are in tokenizer.json, which config.json alone does not give.
    let resolved = spec_from_hf_configs(&json!({"model_type": "step5_vl"}).to_string(), "{}");
    assert!(
        matches!(&resolved, Err(MmError::Unsupported { message, .. }) if message.contains("tokenizer.json")),
        "{resolved:?}"
    );
    // The worker tokenizes the expanded markers, so this token would merge two of them.
    let mut merged = step3_checkpoints()[0].files.clone();
    for (_, tokenizer) in merged
        .iter_mut()
        .filter(|(file, _)| *file == "tokenizer.json")
    {
        let added = tokenizer["added_tokens"].as_array_mut().unwrap();
        added.push(json!({"id": 128100, "content": "<im_patch><im_patch>"}));
    }
    let resolved = spec_from_model_dir(&ModelDir::new(&merged).0);
    assert!(
        matches!(&resolved, Err(MmError::Unsupported { message, .. }) if message.contains("image marker")),
        "{resolved:?}"
    );
    // transformers adds added_tokens_decoder, and its version may pick a companion file.
    for tokenizer_config in [
        json!({"added_tokens_decoder": {"128100": {"content": "<im_patch><im_patch>"}}}),
        json!({"added_tokens_decoder": {"128100": {"content": "<im_patch>"}}}),
        json!({"fast_tokenizer_files": ["assets/tokenizer.5.0.0.json"]}),
    ] {
        let mut files = step3_checkpoints()[0].files.clone();
        files.push(("tokenizer_config.json", tokenizer_config));
        let resolved = spec_from_model_dir(&ModelDir::new(&files).0);
        assert!(
            matches!(&resolved, Err(MmError::Unsupported { .. })),
            "{resolved:?}"
        );
    }
    // With a marker in the base vocabulary, transformers 5.19 encodes it as plain text.
    for vocab in [json!({"<im_patch>": 127999}), json!({"<im_patch>": 128001})] {
        let mut files = step3_checkpoints()[0].files.clone();
        for (_, tokenizer) in files
            .iter_mut()
            .filter(|(file, _)| *file == "tokenizer.json")
        {
            tokenizer["model"] = json!({"type": "BPE", "vocab": vocab.clone()});
        }
        let resolved = spec_from_model_dir(&ModelDir::new(&files).0);
        assert!(
            matches!(&resolved, Err(MmError::Unsupported { .. })),
            "{vocab}: {resolved:?}"
        );
    }
    // The published checkpoints repeat the markers there with the same ids.
    let mut files = step3_checkpoints()[0].files.clone();
    let same = json!({"added_tokens_decoder": {"128001": {"content": "<im_patch>"}}, "fast_tokenizer_files": []});
    files.push(("tokenizer_config.json", same));
    let resolved = spec_from_model_dir(&ModelDir::new(&files).0);
    assert!(resolved.is_ok(), "{resolved:?}");
}

#[test]
fn a_vllm_host_sets_vllm_sizing() {
    let [_, mut flash, ..] = step3_checkpoints();
    let mut spec = spec_from_model_dir(&flash.dir().0).unwrap();
    let image = MediaMetadata::Image {
        width: 728,
        height: 728,
    };
    let tokens = |spec: &ProcessorSpec| {
        (build_processor(spec.clone()).unwrap())
            .num_media_tokens(&image)
            .unwrap()
    };
    assert_eq!(tokens(&spec), 171);
    if let ProcessorSpec::Step3Vl(step3) = &mut spec {
        step3.sizing = Step3VlSizing::Vllm;
    }
    assert_eq!(tokens(&spec), 504);
    // The checkpoint's processor cuts patches whatever the flag says; vLLM's port reads it.
    for (_, config) in flash
        .files
        .iter_mut()
        .filter(|(file, _)| *file == "config.json")
    {
        config["vision_config"]["enable_patch"] = json!(false);
    }
    let mut spec = spec_from_model_dir(&flash.dir().0).unwrap();
    let refused = build_processor(spec.clone()).err();
    assert!(
        matches!(refused, Some(MmError::InvalidInput { .. })),
        "{refused:?}"
    );
    if let ProcessorSpec::Step3Vl(step3) = &mut spec {
        step3.sizing = Step3VlSizing::Vllm;
    }
    assert_eq!(tokens(&spec), 171);
}

#[test]
fn step3_vl_sizing_follows_the_checkpoint_processor() {
    let sizing = |checkpoint: &Checkpoint| match spec_from_model_dir(&checkpoint.dir().0) {
        Ok(ProcessorSpec::Step3Vl(spec)) => (spec.sizing, spec.enable_patch),
        other => panic!("{}: {other:?}", checkpoint.name),
    };
    let [base, flash, step5, robotics] = step3_checkpoints();
    for checkpoint in [&base, &flash, &robotics] {
        assert_eq!(sizing(checkpoint), (Step3VlSizing::Hf, true));
    }
    // No processor of its own: vLLM's port, which reads enable_patch.
    assert_eq!(sizing(&step5), (Step3VlSizing::Vllm, true));
    // A class in processor_config.json ends the search before the image and video files.
    let named =
        json!({"processor_class": "Step3VLProcessor", "auto_map": step3_remote()["auto_map"]});
    let config = json!({"model_type": "step3_vl", "image_token_id": 128001});
    let named = step3(
        "step3_vl",
        STEP3_IDS,
        vec![("config.json", config), ("processor_config.json", named)],
    )
    .dir();
    std::fs::write(named.0.join("video_preprocessor_config.json"), "{").unwrap();
    std::fs::write(named.0.join("preprocessor_config.json"), "{").unwrap();
    let resolved = spec_from_model_dir(&named.0);
    assert!(
        matches!(&resolved, Ok(ProcessorSpec::Step3Vl(spec)) if spec.sizing == Step3VlSizing::Hf),
        "{resolved:?}"
    );
    // Without a class, AutoProcessor reads the image file and fails on it.
    let remote = step3_checkpoints()[0].dir();
    std::fs::write(remote.0.join("preprocessor_config.json"), "{").unwrap();
    let resolved = spec_from_model_dir(&remote.0);
    assert!(
        matches!(&resolved, Err(MmError::InvalidInput { .. })),
        "{resolved:?}"
    );
    // transformers has no class of that name, so AutoProcessor finds no processor.
    let bare = json!({"model_type": "step5_vl", "image_token_id": 128001, "processor_class": "Step3VLProcessor"});
    let bare = step3("step5_vl", STEP3_IDS, vec![("config.json", bare)]);
    assert_eq!(sizing(&bare), (Step3VlSizing::Vllm, true));
    // The vision config classes default patch_size to 14.
    let unset = step3_checkpoints()[0].dir();
    let config = json!({"model_type": "step3_vl", "image_token_id": 128001, "understand_projector_stride": 2});
    std::fs::write(unset.0.join("config.json"), config.to_string()).unwrap();
    let resolved = spec_from_model_dir(&unset.0);
    assert!(
        matches!(&resolved, Ok(ProcessorSpec::Step3Vl(spec)) if spec.sizing == Step3VlSizing::Hf),
        "{resolved:?}"
    );
    let off = json!({"model_type": "step5_vl", "image_token_id": 128001, "vision_config": {"enable_patch": false}});
    let step5 = step3("step5_vl", STEP3_IDS, vec![("config.json", off)]);
    assert_eq!(sizing(&step5), (Step3VlSizing::Vllm, false));
}

fn minimax_m3_spec(files: &[(&str, Value)]) -> dynamo_multimodal::Result<MiniMaxM3Spec> {
    match spec_from_model_dir(&ModelDir::new(files).0)? {
        ProcessorSpec::MiniMaxM3(spec) => Ok(spec),
        _ => panic!("minimax_m3_vl resolves to another spec"),
    }
}

#[test]
fn minimax_m3_resolves_to_the_table_spec() {
    let table = fixture("mm_parity/minimax-m3.json")["spec_shared"].clone();
    let Ok(ProcessorSpec::MiniMaxM3(table)) = serde_json::from_value(table) else {
        panic!("the table spec is not a minimax_m3 spec");
    };
    assert_eq!(minimax_m3_spec(&minimax_m3().files).unwrap(), table);
}

/// The layout that transformers `save_pretrained` writes: processor_config.json holds the
/// image processor and the processor's `auto_map`.
#[test]
fn minimax_m3_resolves_a_saved_processor_config() {
    let mut checkpoint = minimax_m3();
    let (_, image_processor) = checkpoint.files.remove(1);
    let processor = json!({
        "auto_map": {"AutoProcessor": image_processor["auto_map"]["AutoProcessor"]},
        "image_processor": image_processor,
        "processor_class": "MiniMaxVLProcessor",
    });
    checkpoint.files.push(("processor_config.json", processor));
    assert_eq!(
        minimax_m3_spec(&checkpoint.files).unwrap(),
        minimax_m3_spec(&minimax_m3().files).unwrap()
    );
}

/// With trust_remote_code, `AutoProcessor` takes the remote reference of the files it reads up
/// to the first class. Without one, transformers 5.19.0 loads `MiniMaxM3VLProcessor`.
#[test]
fn minimax_m3_resolves_only_the_remote_processor() {
    let stock = minimax_m3_spec(&minimax_m3().files).unwrap();
    let selector = |remote: Value| {
        (
            "tokenizer_config.json",
            json!({"auto_map": {"AutoProcessor": remote}}),
        )
    };
    let unclassed = || {
        let mut checkpoint = minimax_m3();
        let image_processor = checkpoint.files[1].1.as_object_mut().unwrap();
        image_processor.remove("processor_class");
        checkpoint
    };
    let mut tokenizer_null = unclassed();
    tokenizer_null.files.push(selector(json!(null)));
    let mut model_null = unclassed();
    model_null.files[0].1["auto_map"]["AutoProcessor"] = json!(null);
    let mut nested = unclassed();
    let (_, image_processor) = nested.files.remove(1);
    let processor = json!({"image_processor": image_processor, "video_processor": image_processor});
    nested.files.push(("processor_config.json", processor));
    for checkpoint in [tokenizer_null, model_null, nested] {
        let refused = minimax_m3_spec(&checkpoint.files);
        assert!(
            matches!(refused, Err(MmError::Unsupported { .. })),
            "{refused:?}"
        );
    }
    let mut shadowed = minimax_m3();
    shadowed.files.push(selector(json!(null)));
    let mut tokenizer_remote = unclassed();
    let auto_map = tokenizer_remote.files[1].1["auto_map"]
        .as_object_mut()
        .unwrap();
    auto_map.remove("AutoProcessor");
    let remote = json!("processing_minimax.MiniMaxVLProcessor");
    tokenizer_remote.files.push(selector(remote));
    for checkpoint in [shadowed, unclassed(), tokenizer_remote] {
        assert_eq!(minimax_m3_spec(&checkpoint.files).unwrap(), stock);
    }
}

/// Without an `image_processor_type` in the image settings, `AutoImageProcessor` takes the
/// `config.json` entry, even a null one. Without a remote reference, transformers 5.19.0 loads
/// its own `MiniMaxM3VLImageProcessor`.
#[test]
fn minimax_m3_resolves_only_the_remote_image_processor() {
    let stock = minimax_m3_spec(&minimax_m3().files).unwrap();
    let model_null = || {
        let mut checkpoint = minimax_m3();
        checkpoint.files[0].1["auto_map"]["AutoImageProcessor"] = json!(null);
        checkpoint
    };
    let unmapped = || {
        let mut checkpoint = minimax_m3();
        let auto_map = checkpoint.files[1].1["auto_map"].as_object_mut().unwrap();
        auto_map.remove("AutoImageProcessor");
        checkpoint
    };
    let mut nested = model_null();
    let (_, image_processor) = nested.files.remove(1);
    let processor = json!({
        "auto_map": {"AutoProcessor": image_processor["auto_map"]["AutoProcessor"]},
        "processor_class": "MiniMaxVLProcessor",
        "image_processor": image_processor,
        "video_processor": image_processor,
    });
    nested.files.push(("processor_config.json", processor));
    let mut untyped = model_null();
    untyped.files[1].1["image_processor_type"] = json!(null);
    for checkpoint in [model_null(), nested, untyped, unmapped()] {
        let refused = minimax_m3_spec(&checkpoint.files);
        assert!(
            matches!(refused, Err(MmError::Unsupported { .. })),
            "{refused:?}"
        );
    }
    let mut typed = model_null();
    typed.files[1].1["image_processor_type"] = json!("MiniMaxM3VLImageProcessor");
    let mut model_remote = unmapped();
    let remote = json!("image_processor.MiniMaxM3VLImageProcessor");
    model_remote.files[0].1["auto_map"]["AutoImageProcessor"] = remote;
    for checkpoint in [typed, model_remote] {
        assert_eq!(minimax_m3_spec(&checkpoint.files).unwrap(), stock);
    }
}

/// transformers lets these tokenizer_config.json keys change the image count or the
/// tokenizer, so the resolver refuses them.
#[test]
fn minimax_m3_refuses_tokenizer_config_overrides() {
    for (key, value) in [
        ("max_pixels", json!(60367)),
        ("max_pixels", json!(null)),
        ("input_data_format", json!("channels_last")),
        ("fast_tokenizer_files", json!(["tokenizer.5.0.0.json"])),
        ("split_special_tokens", json!(true)),
        (
            "added_tokens_decoder",
            json!({"200025": {"content": "]<]image[>[", "single_word": true}}),
        ),
        (
            "added_tokens_decoder",
            json!({"200029": {"content": "]<]start of image[>[", "lstrip": true}}),
        ),
        (
            "added_tokens_decoder",
            json!({"200030": {"content": "]<]end of image[>[", "rstrip": true}}),
        ),
        ("max_length", json!(6)),
        ("truncation", json!(true)),
        ("padding", json!("max_length")),
        ("tokenizer_file", json!("alt.json")),
        (
            "added_tokens_decoder",
            json!({"200061": {"content": "]<]image[>[Describe"}}),
        ),
        (
            "additional_special_tokens",
            json!(["]<]start of image[>[Describe"]),
        ),
        ("tokenizer_class", json!("RobertaTokenizer")),
        (
            "auto_map",
            json!({"AutoTokenizer": [null, "tokenization_alt.RobertaTokenizer"]}),
        ),
        (
            "auto_map",
            json!(["tokenization_alt.RobertaTokenizer", null]),
        ),
    ] {
        let mut checkpoint = minimax_m3();
        checkpoint
            .files
            .push(("tokenizer_config.json", json!({ key: value })));
        let refused = minimax_m3_spec(&checkpoint.files);
        assert!(
            matches!(refused, Err(MmError::Unsupported { .. })),
            "{key}: {refused:?}"
        );
    }
    // Without added_tokens_decoder, transformers also reads special_tokens_map.json, and it
    // adds the tokens that either file names.
    let mut checkpoint = minimax_m3();
    let named = |token: &str| json!({"additional_special_tokens": [token]});
    checkpoint
        .files
        .push(("tokenizer_config.json", named("]<]image[>[Describe")));
    checkpoint
        .files
        .push(("special_tokens_map.json", named("benign")));
    let refused = minimax_m3_spec(&checkpoint.files);
    assert!(matches!(refused, Err(MmError::Unsupported { .. })));
    let decoder = json!({"200025": {"content": "]<]image[>[", "special": true}});
    for (key, value) in [
        ("max_length", json!(6)),
        ("max_pixels", json!(3136)),
        ("add_bos_token", json!(true)),
        ("add_eos_token", json!(true)),
    ] {
        let mut checkpoint = minimax_m3();
        let legacy = ("special_tokens_map.json", json!({ key: value }));
        checkpoint.files.push(legacy);
        let refused = minimax_m3_spec(&checkpoint.files);
        assert!(
            matches!(refused, Err(MmError::Unsupported { .. })),
            "{key}: {refused:?}"
        );
        let config = (
            "tokenizer_config.json",
            json!({"added_tokens_decoder": decoder}),
        );
        checkpoint.files.push(config);
        assert_eq!(
            minimax_m3_spec(&checkpoint.files).unwrap(),
            minimax_m3_spec(&minimax_m3().files).unwrap()
        );
    }
    let mut checkpoint = minimax_m3();
    let legacy = json!({"bos_token": {"content": "]~b]", "special": true}, "eos_token": "[e~["});
    checkpoint.files.push(("special_tokens_map.json", legacy));
    let config = json!({
        "tokenizer_class": "PreTrainedTokenizerFast",
        "auto_map": {"AutoProcessor": "processing_minimax.MiniMaxVLProcessor"},
    });
    checkpoint.files.push(("tokenizer_config.json", config));
    assert_eq!(
        minimax_m3_spec(&checkpoint.files).unwrap(),
        minimax_m3_spec(&minimax_m3().files).unwrap()
    );
}

#[test]
fn minimax_m3_refuses_a_file_it_cannot_honor() {
    let edits = [
        (1, &["do_resize"][..], json!(false), "unsupported"),
        (1, &["do_resize"], json!(null), "unsupported"),
        (1, &["temporal_patch_size"], json!(0), "unsupported"),
        (1, &["temporal_patch_size"], json!(4), "unsupported"),
        (
            0,
            &["configuration_files"],
            json!(["config.5.19.0.json"]),
            "unsupported",
        ),
        (1, &["temporal_patch_size"], json!(null), "unsupported"),
        (1, &["patch_size"], json!(null), "unsupported"),
        (1, &["merge_size"], json!(null), "unsupported"),
        (1, &["max_pixels"], json!(null), "unsupported"),
        (
            1,
            &["input_data_format"],
            json!("channels_last"),
            "unsupported",
        ),
        (
            1,
            &["processor_class"],
            json!("Qwen2VLProcessor"),
            "unsupported",
        ),
        (
            1,
            &["auto_map", "AutoImageProcessor"],
            json!("other.ImageProcessor"),
            "unsupported",
        ),
        (
            0,
            &["vision_config", "patch_size"],
            json!(16),
            "unsupported",
        ),
        (
            0,
            &["img_token_compression_config", "spatial_merge_size"],
            json!(3),
            "unsupported",
        ),
        (
            0,
            &["vision_config", "spatial_merge_size"],
            json!(3),
            "unsupported",
        ),
        (
            0,
            &["vision_config", "temporal_patch_size"],
            json!(4),
            "unsupported",
        ),
        (
            2,
            &["model", "vocab", "]<]image[>["],
            json!(199999),
            "invalid",
        ),
        (
            0,
            &["vision_config", "num_channels"],
            json!(1),
            "unsupported",
        ),
        (0, &["image_token_index"], json!(200026), "invalid"),
        (0, &["image_token_id"], json!(200012), "invalid"),
        (
            2,
            &["truncation"],
            json!({"direction": "Right", "max_length": 6, "strategy": "LongestFirst", "stride": 0}),
            "unsupported",
        ),
        (
            2,
            &["padding"],
            json!({"strategy": {"Fixed": 16}, "direction": "Left", "pad_to_multiple_of": null,
                   "pad_id": 0, "pad_type_id": 0, "pad_token": "<pad>"}),
            "unsupported",
        ),
        (
            2,
            &["post_processor"],
            json!({"type": "TemplateProcessing",
                   "single": [{"SpecialToken": {"id": "]~b]", "type_id": 0}},
                              {"Sequence": {"id": "A", "type_id": 0}}],
                   "pair": [{"Sequence": {"id": "A", "type_id": 0}},
                            {"Sequence": {"id": "B", "type_id": 1}}],
                   "special_tokens": {"]~b]": {"id": "]~b]", "ids": [200019], "tokens": ["]~b]"]}}}),
            "unsupported",
        ),
        (
            2,
            &["post_processor"],
            json!({"type": "ByteLevel", "cls": ["[CLS]", 101], "sep": ["[SEP]", 102]}),
            "unsupported",
        ),
        (1, &["max_pixels"], json!(0), "invalid"),
    ];
    for (file, path, value, kind) in edits {
        let mut checkpoint = minimax_m3();
        let mut target = &mut checkpoint.files[file].1;
        for key in path {
            target = &mut target[*key];
        }
        *target = value;
        let refused = minimax_m3_spec(&checkpoint.files);
        let matched = match kind {
            "unsupported" => matches!(refused, Err(MmError::Unsupported { .. })),
            _ => matches!(refused, Err(MmError::InvalidInput { .. })),
        };
        assert!(matched, "{path:?}: {refused:?}");
    }
    // The image, start and end markers, in that order.
    for (marker, flag) in [(0, "single_word"), (1, "lstrip"), (2, "rstrip")] {
        let mut checkpoint = minimax_m3();
        checkpoint.files[2].1["added_tokens"][marker][flag] = json!(true);
        let refused = minimax_m3_spec(&checkpoint.files);
        assert!(
            matches!(refused, Err(MmError::Unsupported { .. })),
            "{flag}"
        );
    }
    let mut checkpoint = minimax_m3();
    let added = checkpoint.files[2].1["added_tokens"]
        .as_array_mut()
        .unwrap();
    added.push(json!({"id": 200061, "content": "]<]end of image[>[Describe"}));
    let refused = minimax_m3_spec(&checkpoint.files);
    assert!(matches!(refused, Err(MmError::Unsupported { .. })));
    // Without an AutoConfig reference, the transformers vision config defaults patch_size to 14.
    let mut native = minimax_m3();
    native.files[0]
        .1
        .as_object_mut()
        .unwrap()
        .remove("auto_map");
    let vision = native.files[0].1["vision_config"].as_object_mut().unwrap();
    vision.remove("patch_size");
    assert_eq!(
        minimax_m3_spec(&native.files).unwrap(),
        minimax_m3_spec(&minimax_m3().files).unwrap()
    );
    native.files[1].1["patch_size"] = json!(32);
    let refused = minimax_m3_spec(&native.files);
    assert!(
        matches!(refused, Err(MmError::Unsupported { .. })),
        "{refused:?}"
    );
    // The checkpoint's config class gives vision_config no patch default.
    for model_type in [None, Some("siglip_vision_model")] {
        let mut checkpoint = minimax_m3();
        let vision = checkpoint.files[0].1["vision_config"]
            .as_object_mut()
            .unwrap();
        vision.remove("patch_size");
        if let Some(model_type) = model_type {
            vision.insert("model_type".into(), json!(model_type));
        }
        let refused = minimax_m3_spec(&checkpoint.files);
        assert!(
            matches!(refused, Err(MmError::Unsupported { .. })),
            "{model_type:?}: {refused:?}"
        );
    }
    // Without an AutoConfig reference, the transformers config takes the image id from the
    // alias `image_token_id`, whatever the order of the keys.
    let mut checkpoint = minimax_m3();
    checkpoint.files[0]
        .1
        .as_object_mut()
        .unwrap()
        .remove("auto_map");
    checkpoint.files[0].1["image_token_id"] = json!(200012);
    let refused = minimax_m3_spec(&checkpoint.files);
    assert!(
        matches!(refused, Err(MmError::InvalidInput { .. })),
        "{refused:?}"
    );
    checkpoint.files[0].1["image_token_id"] = json!(200025);
    assert_eq!(
        minimax_m3_spec(&checkpoint.files).unwrap(),
        minimax_m3_spec(&minimax_m3().files).unwrap()
    );
    let mut checkpoint = minimax_m3();
    checkpoint.files[2].1["model"]["vocab"]["]<]image[>["] = json!(199999);
    checkpoint.files[0].1["image_token_index"] = json!(199999);
    let spec = minimax_m3_spec(&checkpoint.files).unwrap();
    assert_eq!(spec.image_token_id, 199999);
    // tokenizers loads an added token that the vocabulary lacks at the next id from the
    // vocabulary size up, whatever id tokenizer.json declares.
    let mut checkpoint = minimax_m3();
    checkpoint.files[2].1["model"]["vocab"] = json!({"a": 0});
    checkpoint.files[2].1["added_tokens"][1]["id"] = json!(220000);
    checkpoint.files[0].1["image_token_index"] = json!(1);
    let spec = minimax_m3_spec(&checkpoint.files).unwrap();
    let ids = [
        spec.image_token_id,
        spec.image_start_token_id,
        spec.image_end_token_id,
    ];
    assert_eq!(ids, [1, 2, 3]);
    checkpoint.files[2].1["model"]["vocab"] = json!({"a": 1});
    let refused = minimax_m3_spec(&checkpoint.files);
    assert!(matches!(refused, Err(MmError::InvalidInput { .. })));
    // A ByteLevel post-processor adds no token.
    let mut checkpoint = minimax_m3();
    checkpoint.files[2].1["post_processor"] = json!({"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": false, "use_regex": true});
    assert_eq!(
        minimax_m3_spec(&checkpoint.files).unwrap(),
        minimax_m3_spec(&minimax_m3().files).unwrap()
    );
    // The vision tower packs 2 frames when config.json leaves temporal_patch_size out.
    let mut checkpoint = minimax_m3();
    let merge = json!({"image_token_compression_method": "patch_merge", "spatial_merge_size": 2});
    checkpoint.files[0].1["img_token_compression_config"] = merge.clone();
    checkpoint.files[0].1["vision_config"]["img_token_compression_config"] = merge;
    assert!(minimax_m3_spec(&checkpoint.files).is_ok());
    checkpoint.files[1].1["temporal_patch_size"] = json!(4);
    let refused = minimax_m3_spec(&checkpoint.files);
    assert!(matches!(refused, Err(MmError::Unsupported { .. })));
    let checkpoint = minimax_m3();
    let [config, processor] = [0, 1].map(|file| checkpoint.files[file].1.to_string());
    let refused = spec_from_hf_configs(&config, &processor);
    assert!(matches!(refused, Err(MmError::Unsupported { .. })));
}
