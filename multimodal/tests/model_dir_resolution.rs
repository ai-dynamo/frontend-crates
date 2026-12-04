// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `spec_from_model_dir` and `ProcessorSpec::model_facts`, one checkpoint per
//! family.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use dynamo_multimodal::MmError;
use dynamo_multimodal::models::qwen_vl::Resampler;
use dynamo_multimodal::processor::{
    DecodedMedia, MediaMetadata, MmFamilyProcessor, PositionOutput,
};
use dynamo_multimodal::registry::{
    MediaTokenIds, PositionKind, ProcessorSpec, ResizeOwner, build_processor, glm5_next_pixel_spec,
    spec_from_hf_configs, spec_from_model_dir,
};
use dynamo_multimodal::token_layout::apply_layout;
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

struct Family {
    name: &'static str,
    files: Vec<(&'static str, Value)>,
    positions: PositionKind,
    resize: ResizeOwner,
    tensors: bool,
    token_ids: Ids,
}

impl Family {
    fn dir(&self) -> ModelDir {
        ModelDir::new(&self.files)
    }

    fn file(&self, name: &str) -> &Value {
        &self.files.iter().find(|(file, _)| *file == name).unwrap().1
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
        tensors: true,
        token_ids: (151655, None, Some(151652), Some(151653)),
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
        tensors: true,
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
        tensors: true,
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
        tensors: true,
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
                        {"id": 20, "content": "</img>"}
                    ],
                    "model": {"type": "BPE"}
                }),
            ),
        ],
        positions: PositionKind::Rope1D,
        resize: ResizeOwner::Family,
        // HF sizing counts tokens only.
        tensors: false,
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
        tensors: true,
        token_ids: (10, None, None, Some(13)),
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
        tensors: true,
        token_ids: (200092, None, Some(200080), Some(200081)),
    }
}

fn inkling() -> Family {
    let checkpoint = fixture("inkling/checkpoint.json");
    Family {
        name: "inkling_mm_model",
        files: ["config.json", "processor_config.json"]
            .map(|name| (name, checkpoint[name].clone()))
            .into(),
        positions: PositionKind::Rope1D,
        resize: ResizeOwner::Family,
        tensors: true,
        // SGLang's placeholder when config.json names no image_token_id.
        token_ids: (-101, None, None, None),
    }
}

/// The checkpoint ships no processor file: its processor is code.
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

fn qwen3_omni() -> Family {
    // Trimmed from Qwen/Qwen3-Omni-30B-A3B-Instruct.
    Family {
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
        positions: PositionKind::MRope,
        resize: ResizeOwner::ImageProcessor,
        tensors: true,
        token_ids: (151655, None, Some(151652), Some(151653)),
    }
}

fn kimi_k25() -> Family {
    // Trimmed from moonshotai/Kimi-K2.5.
    Family {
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
        positions: PositionKind::Rope1D,
        resize: ResizeOwner::Family,
        tensors: true,
        token_ids: (163605, None, None, None),
    }
}

fn llava() -> Family {
    // Trimmed from llava-hf/llava-1.5-7b-hf.
    Family {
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
        positions: PositionKind::Rope1D,
        resize: ResizeOwner::ImageProcessor,
        tensors: true,
        token_ids: (32000, None, None, None),
    }
}

fn llama4() -> Family {
    // Trimmed from meta-llama/Llama-4-Scout-17B-16E-Instruct.
    let token = |id: i32, content: &str| json!({"id": id, "content": content});
    Family {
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
        positions: PositionKind::Rope1D,
        resize: ResizeOwner::Family,
        tensors: true,
        token_ids: (200092, None, Some(200080), Some(200081)),
    }
}

fn model_dir_families() -> [Family; 12] {
    [
        qwen25_vl(),
        qwen3_vl(),
        qwen3_omni(),
        glm5_next(),
        kimi_k3(),
        kimi_k25(),
        nemotron_vl(),
        pixtral(),
        muse_spark(),
        inkling(),
        llava(),
        llama4(),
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

fn tensors(spec: ProcessorSpec) -> bool {
    build_processor(spec).unwrap().capabilities().tensors()
}

fn makes_pixels(spec: ProcessorSpec, image_token_id: i32) -> bool {
    let image = DecodedMedia::Image {
        rgb: vec![128; 64 * 64 * 3],
        height: 64,
        width: 64,
    };
    let processor = build_processor(spec).unwrap();
    processor.process_items(&[image_token_id], &[image]).is_ok()
}

#[test]
fn every_model_dir_family_gives_its_facts() {
    for family in model_dir_families() {
        let spec = spec_from_model_dir(&family.dir().0).unwrap();
        let facts = spec.model_facts().unwrap();
        assert_eq!(
            (
                facts.positions,
                facts.resize,
                tensors(spec.clone()),
                ids(facts.token_ids)
            ),
            (
                family.positions,
                family.resize,
                family.tensors,
                family.token_ids
            ),
            "{}",
            family.name
        );
        assert_eq!(
            positions_kind(spec.clone()),
            facts.positions,
            "{}",
            family.name
        );
        assert_eq!(
            makes_pixels(spec.clone(), facts.token_ids.image),
            family.tensors,
            "{}",
            family.name
        );
        assert_eq!(
            spec.with_resampler(Resampler::Pil).is_ok(),
            facts.resize == ResizeOwner::ImageProcessor,
            "{}",
            family.name
        );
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
    let facts = |json: &Value| {
        let spec: ProcessorSpec = serde_json::from_value(json.clone()).unwrap();
        let facts = spec.model_facts().unwrap();
        (facts.positions, facts.resize, ids(facts.token_ids))
    };
    assert_eq!(
        facts(&qwen),
        (
            PositionKind::MRope,
            ResizeOwner::ImageProcessor,
            (151655, None, None, None)
        )
    );
    let mut framed = qwen.clone();
    framed["vision_start_token_id"] = json!(151652);
    framed["vision_end_token_id"] = json!(151653);
    assert_eq!(
        facts(&framed),
        (
            PositionKind::MRope,
            ResizeOwner::ImageProcessor,
            (151655, None, Some(151652), Some(151653))
        )
    );
    let glm = json!({
        "family": "glm5_next", "image_token_id": 154854, "video_token_id": 154855,
        "image_start_token_id": 154830, "image_end_token_id": 154831,
        "patch_size": 14, "merge_size": 2, "temporal_patch_size": 2,
        "patch_expand_factor": 1, "min_image_tokens": 16, "max_image_tokens": 8000
    });
    assert_eq!(
        facts(&glm),
        (
            PositionKind::Rope1D,
            ResizeOwner::Family,
            (154854, None, Some(154830), Some(154831))
        )
    );
}

/// The router counts with the planner. The engine builds the pixel spec. The
/// two must give the same layout for every image.
#[test]
fn glm5_next_pixel_spec_counts_as_its_count_only_planner() {
    let family = glm5_next();
    let (config, processor) = (
        family.file("config.json").to_string(),
        family.file("processor_config.json").to_string(),
    );
    let count_only = spec_from_hf_configs(&config, &processor).unwrap();
    let pixel = spec_from_model_dir(&family.dir().0).unwrap();
    assert_eq!(
        format!("{pixel:?}"),
        format!(
            "{:?}",
            ProcessorSpec::Glm5NextImage(glm5_next_pixel_spec(&config, &processor).unwrap())
        )
    );
    let (ProcessorSpec::Glm5Next(planner), ProcessorSpec::Glm5NextImage(image)) =
        (&count_only, &pixel)
    else {
        panic!("glm5_next resolves to {count_only:?} and {pixel:?}");
    };
    assert_eq!(&image.planner, planner);
    let count_only = build_processor(count_only).unwrap();
    let pixel = build_processor(pixel).unwrap();
    let mut seed = 7u64;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        u32::try_from(seed >> 33).unwrap() % 6000 + 1
    };
    let mut sizes = vec![
        (1, 1),
        (28, 28),
        (448, 448),
        (1920, 1080),
        (8, 8000),
        (20000, 20000),
    ];
    sizes.extend((0..200).map(|_| (next(), next())));
    for (width, height) in sizes {
        let image = MediaMetadata::Image { width, height };
        assert_eq!(
            format!("{:?}", count_only.num_media_tokens(&image)),
            format!("{:?}", pixel.num_media_tokens(&image)),
            "{width}x{height}"
        );
    }
    let input_ids = [1, 154854, 2, 154854, 3];
    let media = [
        MediaMetadata::Image {
            width: 640,
            height: 480,
        },
        MediaMetadata::Image {
            width: 1280,
            height: 720,
        },
    ];
    let expand = |processor: &dyn MmFamilyProcessor| {
        let layout = processor.layout_from_metadata(&input_ids, &media).unwrap();
        let counts = media.map(|item| processor.num_media_tokens(&item).unwrap());
        apply_layout(&input_ids, &layout, &counts, usize::MAX)
            .unwrap()
            .input_ids
    };
    assert_eq!(expand(count_only.as_ref()), expand(pixel.as_ref()));
}

#[test]
fn glm5_next_without_pixel_knobs_keeps_the_count_only_spec() {
    let mut family = glm5_next();
    let processor = &mut family.files[1].1;
    processor["image_processor"]
        .as_object_mut()
        .unwrap()
        .remove("image_mean");
    let spec = spec_from_model_dir(&family.dir().0).unwrap();
    assert!(matches!(spec, ProcessorSpec::Glm5Next(_)));
    let facts = spec.model_facts().unwrap();
    assert_eq!(
        (
            facts.positions,
            facts.resize,
            tensors(spec.clone()),
            ids(facts.token_ids)
        ),
        (
            PositionKind::Rope1D,
            ResizeOwner::Family,
            false,
            (154854, None, Some(154830), Some(154831))
        )
    );
    assert!(!makes_pixels(spec, facts.token_ids.image));
}

#[test]
fn deepseek_v41_resolves_from_config_alone() {
    let config = deepseek_v41_config();
    let spec = spec_from_model_dir(&ModelDir::new(&[("config.json", config.clone())]).0).unwrap();
    let from_config = spec_from_hf_configs(&config.to_string(), "{}").unwrap();
    assert_eq!(format!("{spec:?}"), format!("{from_config:?}"));
    let facts = spec.model_facts().unwrap();
    assert_eq!(
        (
            facts.positions,
            facts.resize,
            tensors(spec.clone()),
            ids(facts.token_ids)
        ),
        (
            PositionKind::Rope1D,
            ResizeOwner::Family,
            true,
            (128815, None, None, None)
        )
    );
    assert_eq!(positions_kind(spec.clone()), PositionKind::Rope1D);
    assert!(makes_pixels(spec, 128815));
}

#[test]
fn deepseek_v41_with_a_processor_file_reads_it() {
    let config = deepseek_v41_config();
    let knob = json!({"patch_size": 16});
    let dir = ModelDir::new(&[
        ("config.json", config.clone()),
        ("preprocessor_config.json", knob),
    ]);
    assert!(matches!(
        spec_from_model_dir(&dir.0),
        Err(MmError::Unsupported { .. })
    ));
    let null = json!({"processor_class": null});
    let dir = ModelDir::new(&[
        ("config.json", config.clone()),
        ("preprocessor_config.json", null.clone()),
    ]);
    assert_eq!(
        format!("{:?}", spec_from_model_dir(&dir.0).unwrap()),
        format!(
            "{:?}",
            spec_from_hf_configs(&config.to_string(), &null.to_string()).unwrap()
        )
    );
}

#[test]
fn a_malformed_token_id_is_refused() {
    let mut family = qwen25_vl();
    family.files[0].1["vision_start_token_id"] = json!("151652");
    assert!(matches!(
        spec_from_model_dir(&family.dir().0),
        Err(MmError::InvalidInput { .. })
    ));
}
