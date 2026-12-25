// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_multimodal::MmError;
use dynamo_multimodal::models::glm5_next::{Glm5NextSpec, Glm5NextVideoPrompt};
use dynamo_multimodal::models::qwen_vl::Resampler;
use dynamo_multimodal::processor::{DecodedMedia, MediaMetadata, Modality, TextEncoder};
use dynamo_multimodal::registry::{
    ProcessorSpec, build_processor, glm5_next_pixel_spec, processor_from_spec,
    spec_from_hf_configs, spec_from_model_dir,
};
use dynamo_multimodal::token_layout::apply_layout;

// Trimmed from zai-org/GLM-5.3-Flash config.json.
const GLM53_CONFIG: &str = r#"{
    "architectures": ["Glm5NextForConditionalGeneration"],
    "model_type": "glm5_next",
    "image_token_id": 154854, "image_start_token_id": 154830, "image_end_token_id": 154831,
    "video_token_id": 154855, "video_start_token_id": 154832, "video_end_token_id": 154833,
    "text_config": {"model_type": "glm5_next_text"},
    "vision_config": {
        "model_type": "glm5_next_vision", "image_size": 448, "patch_size": 14,
        "spatial_merge_size": 2, "temporal_patch_size": 2, "depth": 24
    }
}"#;
// zai-org/GLM-5.3-Flash processor_config.json: the checkpoint ships no
// preprocessor_config.json, only this nested transformers v5 file.
const GLM53_PROCESSOR_CONFIG: &str = r#"{
    "image_processor": {
        "do_rescale": true, "patch_expand_factor": 1, "merge_size": 2,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
        "temporal_patch_size": 2, "patch_size": 14,
        "min_image_tokens": 16, "max_image_tokens": 8000,
        "image_processor_type": "Glm5NextImageProcessor"
    },
    "video_processor": {
        "do_rescale": true, "video_processor_type": "Glm5NextVideoProcessor",
        "patch_expand_factor": 1, "merge_size": 2,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
        "temporal_patch_size": 2, "patch_size": 14,
        "min_image_tokens": 16, "max_image_tokens": 240000, "fps": 2
    },
    "processor_class": "Glm5NextProcessor"
}"#;

const BEGIN_OF_IMAGE: i32 = 154830;
const IMAGE: i32 = 154854;
const END_OF_IMAGE: i32 = 154831;

fn glm_spec(config: &str, pre: &str) -> dynamo_multimodal::Result<Glm5NextSpec> {
    spec_from_hf_configs(config, pre).map(|spec| match spec {
        ProcessorSpec::Glm5Next(spec) => spec,
        _ => panic!("expected GLM spec"),
    })
}

fn image_processor_object() -> serde_json::Value {
    serde_json::from_str::<serde_json::Value>(GLM53_PROCESSOR_CONFIG).unwrap()["image_processor"]
        .clone()
}

#[test]
fn resolves_the_checkpoint_from_nested_and_flat_processor_configs() {
    let flat = image_processor_object().to_string();
    for pre in [GLM53_PROCESSOR_CONFIG, flat.as_str()] {
        let spec = glm_spec(GLM53_CONFIG, pre).unwrap();
        assert_eq!(spec.image_token_id, IMAGE);
        assert_eq!(spec.video_token_id, Some(154855));
        assert_eq!(
            (
                spec.geometry.patch_size,
                spec.geometry.merge_size,
                spec.geometry.temporal_patch_size,
                spec.geometry.patch_expand_factor,
            ),
            (14, 2, 2, 1)
        );
        assert_eq!(
            (
                spec.geometry.min_image_tokens,
                spec.geometry.max_image_tokens
            ),
            (16, 8000)
        );
        let family = build_processor(ProcessorSpec::Glm5Next(spec)).unwrap();
        let image = MediaMetadata::Image {
            width: 1024,
            height: 768,
        };
        assert_eq!(family.num_media_tokens(&image).unwrap(), 1036);
    }
}

#[test]
fn layout_expands_only_the_image_placeholder() {
    let family = build_processor(ProcessorSpec::Glm5Next(
        glm_spec(GLM53_CONFIG, GLM53_PROCESSOR_CONFIG).unwrap(),
    ))
    .unwrap();
    let media =
        [(448, 448), (13, 15)].map(|(width, height)| MediaMetadata::Image { width, height });
    let counts = media
        .iter()
        .map(|item| family.num_media_tokens(item).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(counts, [256, 20]);
    // Two chat-template image blocks around text, as the renderer emits them.
    let ids = [
        7,
        BEGIN_OF_IMAGE,
        IMAGE,
        END_OF_IMAGE,
        8,
        BEGIN_OF_IMAGE,
        IMAGE,
        END_OF_IMAGE,
        9,
    ];
    let layout = family.layout_from_metadata(&ids, &media).unwrap();
    let expanded = apply_layout(&ids, &layout, &counts, 512).unwrap();
    let expected = [
        vec![7, BEGIN_OF_IMAGE],
        vec![IMAGE; 256],
        vec![END_OF_IMAGE, 8, BEGIN_OF_IMAGE],
        vec![IMAGE; 20],
        vec![END_OF_IMAGE, 9],
    ]
    .concat();
    assert_eq!(expanded.input_ids, expected);
    assert_eq!(expanded.offsets, [(2, 257), (261, 280)]);
    for (ranges, expected) in expanded.feature_ranges.iter().zip([2..258, 261..281]) {
        assert_eq!(ranges.len(), 1);
        assert_eq!(ranges[0], expected);
    }
    // A placeholder count that does not match the media list is an error,
    // not a best-effort assignment.
    assert!(
        family
            .layout_from_metadata(&[BEGIN_OF_IMAGE, IMAGE, END_OF_IMAGE], &media)
            .is_err()
    );
}

#[test]
fn prompts_with_the_video_placeholder_are_refused() {
    let family = build_processor(ProcessorSpec::Glm5Next(
        glm_spec(GLM53_CONFIG, GLM53_PROCESSOR_CONFIG).unwrap(),
    ))
    .unwrap();
    let media = [MediaMetadata::Image {
        width: 448,
        height: 448,
    }];
    let ids = [BEGIN_OF_IMAGE, IMAGE, END_OF_IMAGE, 154832, 154855, 154833];
    assert!(matches!(
        family.layout_from_metadata(&ids, &media),
        Err(MmError::Unsupported { .. })
    ));
    let video = MediaMetadata::Video {
        width: 448,
        height: 448,
        num_frames: 16,
    };
    assert!(matches!(
        family.num_media_tokens(&video),
        Err(MmError::Unsupported { .. })
    ));
    // Without a declared video id the planner cannot detect video prompts;
    // the layout still succeeds and the consumer owns that gate.
    let mut config: serde_json::Value = serde_json::from_str(GLM53_CONFIG).unwrap();
    config.as_object_mut().unwrap().remove("video_token_id");
    let spec = glm_spec(&config.to_string(), GLM53_PROCESSOR_CONFIG).unwrap();
    assert_eq!(spec.video_token_id, None);
}

#[test]
fn serialized_spec_keeps_pixel_execution_and_other_modalities_unsupported() {
    let family = processor_from_spec(
        r#"{
            "family": "glm5_next", "image_token_id": 154854, "video_token_id": 154855,
            "patch_size": 14, "merge_size": 2, "temporal_patch_size": 2,
            "patch_expand_factor": 1, "min_image_tokens": 16, "max_image_tokens": 8000
        }"#,
    )
    .unwrap();
    let image = DecodedMedia::Image {
        rgb: vec![],
        height: 42,
        width: 42,
    };
    assert!(matches!(
        family.process_item(&image),
        Err(MmError::Unsupported { .. })
    ));
    assert!(matches!(
        family.layout(&[IMAGE], &[]),
        Err(MmError::Unsupported { .. })
    ));
    let audio = MediaMetadata::Audio {
        num_samples: 16000,
        sample_rate: 16000,
    };
    assert!(matches!(
        family.layout_from_metadata(&[IMAGE], &[audio]),
        Err(MmError::Unsupported { .. })
    ));
    // Every geometry knob is required in the serialized spec too.
    assert!(
        processor_from_spec(
            r#"{"family": "glm5_next", "image_token_id": 154854, "patch_size": 14,
                "merge_size": 2, "temporal_patch_size": 2, "patch_expand_factor": 1,
                "min_image_tokens": 16}"#
        )
        .is_err()
    );
}

#[test]
fn serialized_spec_refuses_a_video_expand_factor() {
    let spec = |factor: u32| {
        format!(
            r#"{{
                "family": "glm5_next", "image_token_id": 154854, "video_token_id": 154855,
                "patch_size": 14, "merge_size": 2, "temporal_patch_size": 2,
                "patch_expand_factor": 1, "min_image_tokens": 16, "max_image_tokens": 8000,
                "video": {{
                    "image_start_token_id": 154830, "image_end_token_id": 154831,
                    "fps": 2.0, "max_frames": 2048,
                    "patch_size": 14, "merge_size": 2, "temporal_patch_size": 2,
                    "patch_expand_factor": {factor}, "min_image_tokens": 16,
                    "max_image_tokens": 240000,
                    "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]
                }}
            }}"#
        )
    };
    assert!(processor_from_spec(&spec(1)).is_ok());
    assert!(matches!(
        processor_from_spec(&spec(2)),
        Err(MmError::Unsupported { .. })
    ));
}

#[test]
fn refuses_knobs_that_change_or_hide_the_canvas() {
    let unsupported = |pre: &serde_json::Value| {
        assert!(
            matches!(
                glm_spec(GLM53_CONFIG, &pre.to_string()),
                Err(MmError::Unsupported { .. })
            ),
            "{pre}"
        );
    };
    let mut off = image_processor_object();
    off["do_resize"] = false.into();
    unsupported(&off);
    let mut null_resize = image_processor_object();
    null_resize["do_resize"] = serde_json::Value::Null;
    unsupported(&null_resize);
    let mut foreign = image_processor_object();
    foreign["image_processor_type"] = "Qwen2VLImageProcessor".into();
    unsupported(&foreign);
    let mut pixel_bounds = image_processor_object();
    pixel_bounds["max_pixels"] = 12845056.into();
    unsupported(&pixel_bounds);
    let mut cropped = image_processor_object();
    cropped["do_center_crop"] = true.into();
    unsupported(&cropped);
    let mut nested: serde_json::Value = serde_json::from_str(GLM53_PROCESSOR_CONFIG).unwrap();
    nested["audio_processor"] = serde_json::json!({"sampling_rate": 16000});
    unsupported(&nested);

    // Pixel-only knobs and the PIL processor variant do not move the canvas.
    let mut accepted = image_processor_object();
    accepted["resample"] = 2.into();
    accepted["do_convert_rgb"] = true.into();
    accepted["do_center_crop"] = serde_json::Value::Null;
    accepted["size"] = serde_json::json!({"longest_edge": 1});
    accepted["image_processor_type"] = "Glm5NextImageProcessorPil".into();
    assert!(glm_spec(GLM53_CONFIG, &accepted.to_string()).is_ok());
}

#[test]
fn refuses_missing_geometry_bad_ids_and_vision_config_drift() {
    let invalid = |config: &str, pre: &serde_json::Value| {
        assert!(
            matches!(
                glm_spec(config, &pre.to_string()),
                Err(MmError::InvalidInput { .. })
            ),
            "{pre}"
        );
    };
    let mut null_budget = image_processor_object();
    null_budget["max_image_tokens"] = serde_json::Value::Null;
    invalid(GLM53_CONFIG, &null_budget); // no inferred HF class defaults
    let mut missing = image_processor_object();
    missing.as_object_mut().unwrap().remove("min_image_tokens");
    invalid(GLM53_CONFIG, &missing);
    let mut zero = image_processor_object();
    zero["max_image_tokens"] = 0.into();
    invalid(GLM53_CONFIG, &zero);

    let pre = image_processor_object();
    let mut config: serde_json::Value = serde_json::from_str(GLM53_CONFIG).unwrap();
    config.as_object_mut().unwrap().remove("image_token_id");
    invalid(&config.to_string(), &pre);
    let mut config: serde_json::Value = serde_json::from_str(GLM53_CONFIG).unwrap();
    config["video_token_id"] = (-1).into();
    invalid(&config.to_string(), &pre);
    let mut config: serde_json::Value = serde_json::from_str(GLM53_CONFIG).unwrap();
    config["vision_config"]["patch_size"] = 16.into();
    invalid(&config.to_string(), &pre);
    let mut config: serde_json::Value = serde_json::from_str(GLM53_CONFIG).unwrap();
    config["vision_config"]["spatial_merge_size"] = 1.into();
    invalid(&config.to_string(), &pre);
    let mut config: serde_json::Value = serde_json::from_str(GLM53_CONFIG).unwrap();
    config["vision_config"]["in_channels"] = 4.into();
    invalid(&config.to_string(), &pre);

    let mut config: serde_json::Value = serde_json::from_str(GLM53_CONFIG).unwrap();
    config["configuration_files"] = serde_json::json!(["config.5.19.0.json"]);
    assert!(matches!(
        glm_spec(&config.to_string(), GLM53_PROCESSOR_CONFIG),
        Err(MmError::Unsupported { .. })
    ));

    let mut renamed: serde_json::Value = serde_json::from_str(GLM53_CONFIG).unwrap();
    renamed["model_type"] = "glm4v".into();
    assert!(matches!(
        spec_from_hf_configs(&renamed.to_string(), GLM53_PROCESSOR_CONFIG),
        Err(MmError::Unsupported { .. })
    ));
}

/// The transformers config class builds the vision tower with patch 14, merge 2
/// and temporal patch 2 when `vision_config` omits them.
#[test]
fn an_omitted_vision_field_takes_the_class_default() {
    for model_type in ["glm5_next", "glm_loop"] {
        for (field, knob, other) in [
            ("patch_size", "patch_size", 16),
            ("spatial_merge_size", "merge_size", 1),
            ("temporal_patch_size", "temporal_patch_size", 1),
        ] {
            let mut config: serde_json::Value = serde_json::from_str(GLM53_CONFIG).unwrap();
            config["model_type"] = model_type.into();
            let vision = config["vision_config"].as_object_mut().unwrap();
            vision.remove(field);
            let config = config.to_string();
            let with = |part: &str| {
                let mut pre: serde_json::Value =
                    serde_json::from_str(GLM53_PROCESSOR_CONFIG).unwrap();
                pre[part][knob] = other.into();
                pre.to_string()
            };
            let pixels = glm5_next_pixel_spec(&config, GLM53_PROCESSOR_CONFIG).unwrap();
            assert!(pixels.planner.video.is_some(), "{model_type} {field}");
            assert!(
                matches!(
                    glm_spec(&config, &with("image_processor")),
                    Err(MmError::InvalidInput { .. })
                ),
                "{model_type} {field}"
            );
            let video = with("video_processor");
            let planner = glm_spec(&config, &video).unwrap();
            assert_eq!(planner.video, None, "{model_type} {field}");
            assert!(
                glm5_next_pixel_spec(&config, &video).is_err(),
                "{model_type} {field}"
            );
        }
    }
}

#[test]
fn model_dir_resolution_reads_the_nested_entry_first() {
    let dir = std::env::temp_dir().join(format!("mm-glm5-next-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), GLM53_CONFIG).unwrap();
    std::fs::write(dir.join("processor_config.json"), GLM53_PROCESSOR_CONFIG).unwrap();
    let ProcessorSpec::Glm5NextImage(spec) = spec_from_model_dir(&dir).unwrap() else {
        panic!("expected the GLM pixel spec");
    };
    assert_eq!(spec.planner.geometry.max_image_tokens, 8000);
    // transformers v5 loads the nested entry before a flat preprocessor_config.json.
    let mut stale = image_processor_object();
    stale["max_image_tokens"] = 1000.into();
    std::fs::write(dir.join("preprocessor_config.json"), stale.to_string()).unwrap();
    let ProcessorSpec::Glm5NextImage(spec) = spec_from_model_dir(&dir).unwrap() else {
        panic!("expected the GLM pixel spec");
    };
    assert_eq!(spec.planner.geometry.max_image_tokens, 8000);
    assert!(spec.planner.video.is_some());
    std::fs::remove_dir_all(&dir).unwrap();
}
#[test]
fn the_checkpoint_resolves_to_the_planner_with_its_video_part() {
    let spec = glm_spec(GLM53_CONFIG, GLM53_PROCESSOR_CONFIG).unwrap();
    let video = spec.video.clone().unwrap();
    assert_eq!(
        (video.image_start_token_id, video.image_end_token_id),
        (BEGIN_OF_IMAGE, END_OF_IMAGE)
    );
    assert_eq!((video.fps, video.max_frames), (2.0, 2048));
    assert!(!video.pre_sampled);
    assert_eq!(
        (
            video.geometry.min_image_tokens,
            video.geometry.max_image_tokens
        ),
        (16, 240000)
    );
    assert_eq!(video.image_mean, [0.48145466, 0.4578275, 0.40821073]);
    assert_eq!(video.image_std, [0.26862954, 0.261_302_6, 0.275_777_1]);
    let planner = build_processor(ProcessorSpec::Glm5Next(spec.clone())).unwrap();
    assert!(!planner.capabilities().supports(Modality::Video));

    let pixels = glm5_next_pixel_spec(GLM53_CONFIG, GLM53_PROCESSOR_CONFIG).unwrap();
    assert_eq!(pixels.planner, spec);
    assert_eq!(pixels.resample, Resampler::AtenU8);
    assert_eq!(pixels.image_mean, [0.48145466, 0.4578275, 0.40821073]);
    let family = build_processor(ProcessorSpec::Glm5NextImage(pixels)).unwrap();
    assert!(family.capabilities().supports(Modality::Video));

    // Transformers 5.19 loads `Glm5NextImageProcessor` for a checkpoint that
    // declares the PIL class, unless the host passes `backend="pil"`.
    let mut pil: serde_json::Value = serde_json::from_str(GLM53_PROCESSOR_CONFIG).unwrap();
    pil["image_processor"]["image_processor_type"] = "Glm5NextImageProcessorPil".into();
    let pixels = glm5_next_pixel_spec(GLM53_CONFIG, &pil.to_string()).unwrap();
    assert_eq!(pixels.resample, Resampler::AtenU8);
}

#[test]
fn pixel_knobs_gate_only_the_pixel_spec() {
    let mut bilinear = image_processor_object();
    bilinear["resample"] = 2.into();
    let planner = glm_spec(GLM53_CONFIG, &bilinear.to_string()).unwrap();
    assert_eq!(planner.geometry.max_image_tokens, 8000);
    assert!(matches!(
        glm5_next_pixel_spec(GLM53_CONFIG, &bilinear.to_string()),
        Err(MmError::Unsupported { .. })
    ));
    // A flat image file gives the image settings only, so video stays off.
    assert!(glm5_next_pixel_spec(GLM53_CONFIG, &image_processor_object().to_string()).is_ok());
    let mut no_mean = image_processor_object();
    no_mean.as_object_mut().unwrap().remove("image_mean");
    assert!(glm_spec(GLM53_CONFIG, &no_mean.to_string()).is_ok());
    assert!(matches!(
        glm5_next_pixel_spec(GLM53_CONFIG, &no_mean.to_string()),
        Err(MmError::InvalidInput { .. })
    ));
    for knob in ["do_rescale", "rescale_factor", "do_normalize", "resample"] {
        let mut null = image_processor_object();
        null[knob] = serde_json::Value::Null;
        assert!(glm_spec(GLM53_CONFIG, &null.to_string()).is_ok(), "{knob}");
        assert!(
            matches!(
                glm5_next_pixel_spec(GLM53_CONFIG, &null.to_string()),
                Err(MmError::Unsupported { .. })
            ),
            "{knob}"
        );
    }
}

#[test]
fn a_video_block_without_frame_sampling_has_no_frame_rule() {
    let mut pre: serde_json::Value = serde_json::from_str(GLM53_PROCESSOR_CONFIG).unwrap();
    for off in [false.into(), serde_json::Value::Null] {
        pre["video_processor"]["do_sample_frames"] = off;
        let spec = glm_spec(GLM53_CONFIG, &pre.to_string()).unwrap();
        assert!(spec.video.as_ref().unwrap().pre_sampled);
        assert_eq!(ProcessorSpec::Glm5Next(spec).frame_rule().unwrap(), None);
    }
    let spec = glm_spec(GLM53_CONFIG, GLM53_PROCESSOR_CONFIG).unwrap();
    assert!(
        ProcessorSpec::Glm5Next(spec)
            .frame_rule()
            .unwrap()
            .is_some()
    );
}

#[test]
fn an_unhonored_video_block_leaves_video_off() {
    let with = |key: &str, value: serde_json::Value| {
        let mut pre: serde_json::Value = serde_json::from_str(GLM53_PROCESSOR_CONFIG).unwrap();
        pre["video_processor"][key] = value;
        pre.to_string()
    };
    for pre in [
        with("video_processor_type", "Qwen3VLVideoProcessor".into()),
        with("max_duration", 30.into()),
        with("do_normalize", false.into()),
        with("do_normalize", serde_json::Value::Null),
        with("do_rescale", serde_json::Value::Null),
        with("rescale_factor", serde_json::Value::Null),
        with("resample", serde_json::Value::Null),
        with("resize_mode", "pad".into()),
        with("fps", serde_json::Value::Null),
        with("merge_size", 1.into()),
        with("patch_expand_factor", 2.into()),
        with("do_sample_frames", 7.into()),
    ] {
        let planner = glm_spec(GLM53_CONFIG, &pre).unwrap();
        assert_eq!(planner.video, None, "{pre}");
        assert!(glm5_next_pixel_spec(GLM53_CONFIG, &pre).is_err(), "{pre}");
    }
    let mut not_object: serde_json::Value = serde_json::from_str(GLM53_PROCESSOR_CONFIG).unwrap();
    not_object["video_processor"] = 7.into();
    assert_eq!(
        glm_spec(GLM53_CONFIG, &not_object.to_string())
            .unwrap()
            .video,
        None
    );
}

/// The ids of the video text, and those of the decoded prompt when the host can decode.
struct Ids(Vec<i32>, Option<Vec<i32>>);

impl TextEncoder for Ids {
    fn decode(&self, _ids: &[i32]) -> dynamo_multimodal::Result<String> {
        let decoded = self.1.as_ref().map(|_| "decoded prompt".to_string());
        decoded.ok_or_else(|| MmError::unsupported("cannot decode"))
    }

    fn encode(&self, text: &str) -> dynamo_multimodal::Result<Vec<i32>> {
        if text == "decoded prompt" {
            return Ok(self.1.clone().unwrap());
        }
        assert_eq!(
            text,
            "<|begin_of_video|><|begin_of_image|><|image|><|end_of_image|>0.0 seconds\
             <|begin_of_image|><|image|><|end_of_image|>1.0 seconds<|end_of_video|>"
        );
        Ok(self.0.clone())
    }
}

#[test]
fn a_video_layout_refuses_a_tokenizer_that_differs_from_the_spec() {
    let pixels = glm5_next_pixel_spec(GLM53_CONFIG, GLM53_PROCESSOR_CONFIG).unwrap();
    let family = build_processor(ProcessorSpec::Glm5NextImage(pixels)).unwrap();
    let video = DecodedMedia::Video {
        rgb: vec![0; 4 * 112 * 112 * 3],
        height: 112,
        width: 112,
        frame_indices: vec![0, 2, 4, 6],
        fps: 4.0,
    };
    let prompt = [154832, 154855, 154833];
    let items = family.process_items(&prompt, &[video]).unwrap();
    let layout = |prompt: &[i32], ids: &[i32]| {
        let text = Ids(ids.to_vec(), Some(prompt.to_vec()));
        family.layout_with_text(prompt, &items, &text)
    };

    let (zero, one) = ([15, 13, 15, 6486], [16, 13, 15, 6486]);
    let group = [BEGIN_OF_IMAGE, IMAGE, END_OF_IMAGE];
    let shipped = [&[154832][..], &group, &zero, &group, &one, &[154833]].concat();
    let layout_of_shipped = layout(&prompt, &shipped).unwrap();
    let expanded = apply_layout(&prompt, &layout_of_shipped, &[32], usize::MAX).unwrap();
    let frame = [&[BEGIN_OF_IMAGE][..], &[IMAGE; 16], &[END_OF_IMAGE]].concat();
    assert_eq!(
        expanded.input_ids,
        [&[154832][..], &frame, &zero, &frame, &one, &[154833]].concat()
    );
    assert_eq!(expanded.feature_ranges, vec![vec![2..18, 24..40]]);

    let swap = |from: i32| -> Vec<i32> {
        let other = |&id: &i32| if id == from { 154840 } else { id };
        shipped.iter().map(other).collect()
    };
    // One token for `<|end_of_image|>0`, ` seconds<|begin_of_image|>`,
    // `<|begin_of_video|><|begin_of_image|>` and ` seconds<|end_of_video|>`.
    let merge = |at: usize, id: i32| [&shipped[..at], &[id], &shipped[at + 2..]].concat();
    let refused = |prompt: &[i32], ids: &[i32]| {
        assert!(
            matches!(layout(prompt, ids), Err(MmError::Unsupported { .. })),
            "{prompt:?} {ids:?}"
        );
    };
    for ids in [
        swap(BEGIN_OF_IMAGE),
        swap(IMAGE),
        swap(END_OF_IMAGE),
        merge(3, 154856),
        merge(7, 154856),
        merge(0, 154856),
        merge(14, 154856),
        vec![],
    ] {
        refused(&prompt, &ids);
    }
    // The prompt has the delimiter's other id when a merged token takes its id.
    refused(&[154856, 154855, 154833], &merge(0, 154832));
    refused(&[154832, 154855, 154856], &merge(14, 154833));
    refused(&[154855], &shipped);

    // An added token `café`, whose decoded text encodes to two ids, and no decoder.
    let prompt = [154856, 154832, 154855, 154833];
    assert!(layout(&prompt, &shipped).is_ok());
    for decoded in [Some(vec![68296, 5691, 154832, 154855, 154833]), None] {
        let text = Ids(shipped.clone(), decoded.clone());
        assert!(
            matches!(
                family.layout_with_text(&prompt, &items, &text),
                Err(MmError::Unsupported { .. })
            ),
            "{decoded:?}"
        );
    }

    let mut pixels = glm5_next_pixel_spec(GLM53_CONFIG, GLM53_PROCESSOR_CONFIG).unwrap();
    pixels.planner.video.as_mut().unwrap().prompt = Glm5NextVideoPrompt::Splice;
    let family = build_processor(ProcessorSpec::Glm5NextImage(pixels)).unwrap();
    let layout = family
        .layout_with_text(&prompt, &items, &Ids(shipped.clone(), None))
        .unwrap();
    let expanded = apply_layout(&prompt, &layout, &[32], usize::MAX).unwrap();
    assert_eq!(expanded.input_ids[..2], [154856, 154832]);
    assert_eq!(expanded.feature_ranges, vec![vec![3..19, 25..41]]);
}
