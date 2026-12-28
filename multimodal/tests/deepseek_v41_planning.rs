// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_multimodal::MmError;
use dynamo_multimodal::models::deepseek_v41::{
    DeepseekV41GeometrySpec, DeepseekV41Processor, DeepseekV41Spec,
};
use dynamo_multimodal::processor::{DecodedMedia, MediaMetadata, MmFamilyProcessor, TensorData};
use dynamo_multimodal::registry::{
    ProcessorSpec, build_processor, processor_from_spec, spec_from_hf_configs, spec_from_model_dir,
};
use dynamo_multimodal::token_layout::apply_layout;

// Mathematical settings, not serving defaults; geometry is covered by the
// existing pinned SGLang fixtures in deepseek_v41_geometry.rs.
fn config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "deepseek_v41", "image_token_id": 100,
        "vision_patch_size": 14, "vision_downsample_ratio": 3,
        "vision_min_pixels": 0, "vision_max_n_token": 1024
    })
}

fn spec(config: &serde_json::Value) -> DeepseekV41Spec {
    let ProcessorSpec::DeepseekV41(spec) = spec_from_hf_configs(&config.to_string(), "{}").unwrap()
    else {
        panic!("expected DSV4.1 spec");
    };
    spec
}

/// deepseek-ai/DeepSeek-V4.1-Flash ships no processor file: SGLang reads
/// only `config.json`.
#[test]
fn model_dir_resolution_needs_only_config_json() {
    let dir = std::env::temp_dir().join(format!("mm-deepseek-v41-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), config().to_string()).unwrap();
    let resolved = spec_from_model_dir(&dir);
    std::fs::remove_dir_all(&dir).unwrap();
    let Ok(ProcessorSpec::DeepseekV41(resolved)) = resolved else {
        panic!("expected DSV4.1 spec");
    };
    assert_eq!(format!("{resolved:?}"), format!("{:?}", spec(&config())));
}

#[test]
fn resolves_flat_and_nested_configs_for_both_model_aliases() {
    for model_type in ["deepseek_v4", "deepseek_v41"] {
        let mut flat = config();
        flat["model_type"] = model_type.into();
        let nested = serde_json::json!({
            "model_type": model_type, "image_token_id": 100,
            // Optional root metadata must not suppress nested geometry.
            "vision_max_wh_ratio": null,
            "vision_config": {
                "patch_size": 14, "downsample_ratio": 3,
                "min_pixels": 0, "max_image_tokens": 1024
            }
        });
        for config in [flat, nested] {
            let processor = DeepseekV41Processor::new(spec(&config)).unwrap();
            let plan = processor.plan_image(84, 126).unwrap();
            assert_eq!(
                plan.token_types().collect::<Vec<_>>(),
                [0, 1, 1, 2, 1, 1, 2, 1, 1, 2, 3]
            );
        }
    }
}

#[test]
fn layouts_include_boundaries_and_keep_adjacent_items_distinct() {
    let processor = build_processor(ProcessorSpec::DeepseekV41(spec(&config()))).unwrap();
    let media = [(84, 126), (42, 42)].map(|(width, height)| MediaMetadata::Image { width, height });
    let counts = media
        .iter()
        .map(|item| processor.num_media_tokens(item).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(counts, [11, 4]);
    for (ids, expected, offsets) in [
        (
            vec![7, 100, 8, 100, 9],
            [vec![7], vec![100; 11], vec![8], vec![100; 4], vec![9]].concat(),
            vec![(1, 11), (13, 16)],
        ),
        (vec![100, 100], vec![100; 15], vec![(0, 10), (11, 14)]),
    ] {
        let layout = processor.layout_from_metadata(&ids, &media).unwrap();
        let expanded = apply_layout(&ids, &layout, &counts, expected.len()).unwrap();
        assert_eq!(expanded.input_ids, expected);
        assert_eq!(expanded.offsets, offsets);
        // Learned boundary/separator embeddings occupy the entire image span.
        for (ranges, (start, end)) in expanded.feature_ranges.iter().zip(offsets) {
            assert_eq!(ranges.len(), 1);
            assert_eq!(ranges[0], start..end + 1);
        }
    }
}

#[test]
fn pixel_items_carry_the_grid_as_scalar_kwargs() {
    let processor = build_processor(ProcessorSpec::DeepseekV41(spec(&config()))).unwrap();
    let image = DecodedMedia::Image {
        rgb: vec![200; 84 * 126 * 3],
        height: 126,
        width: 84,
    };
    let item = processor.process_item(&image).unwrap();
    assert_eq!(item.feature.shape, [54, 3, 14, 14]);
    assert_eq!(item.feature_token_count, 11);
    for ((name, tensor), expected) in item.aux.iter().zip([("n_vit_h", 9), ("n_vit_w", 6)]) {
        assert_eq!(name, expected.0);
        assert!(tensor.shape.is_empty(), "the model reads {name} as an int");
        assert!(matches!(&tensor.data, TensorData::I64(v) if v[..] == [expected.1]));
    }
}

#[test]
fn refuses_a_spec_whose_canvas_no_buffer_holds() {
    let processor = DeepseekV41Processor::new(DeepseekV41Spec {
        image_token_id: 100,
        geometry: DeepseekV41GeometrySpec {
            vision_patch_size: 1 << 31,
            vision_downsample_ratio: 1,
            vision_min_pixels: 0,
            vision_max_n_token: 4,
            vision_max_wh_ratio: None,
        },
        exif_transpose: false,
    })
    .unwrap();
    // A 2^31-square canvas for a 1x1 image: refused before the resize allocates it.
    let image = DecodedMedia::Image {
        rgb: vec![0; 3],
        height: 1,
        width: 1,
    };
    assert!(matches!(
        processor.process_item(&image),
        Err(MmError::LimitExceeded { .. })
    ));
}

#[test]
fn serialized_spec_refuses_bad_buffers_and_other_modalities() {
    let mut json = config();
    json["family"] = "deepseek_v41".into();
    let processor = processor_from_spec(&json.to_string()).unwrap();
    let image = DecodedMedia::Image {
        rgb: vec![],
        height: 42,
        width: 42,
    };
    assert!(matches!(
        processor.process_item(&image),
        Err(MmError::InvalidInput { .. })
    ));
    assert!(matches!(
        processor.layout(&[100], &[]),
        Err(MmError::InvalidInput { .. })
    ));
    // The checkpoint's `load_image` raises Pillow's "height and width must be
    // > 0" for both: the padded resize rounds the short side to 0.
    for (width, height) in [(100_000, 1), (1, 100_000)] {
        let image = DecodedMedia::Image {
            rgb: vec![0; width * height * 3],
            height,
            width,
        };
        assert!(matches!(
            processor.process_item(&image),
            Err(MmError::InvalidInput { .. })
        ));
        let media = MediaMetadata::Image {
            width: width as u32,
            height: height as u32,
        };
        assert!(matches!(
            processor.num_media_tokens(&media),
            Err(MmError::InvalidInput { .. })
        ));
        assert!(matches!(
            processor.layout_from_metadata(&[100], &[media]),
            Err(MmError::InvalidInput { .. })
        ));
    }
    let video = DecodedMedia::Video {
        rgb: vec![0; 3],
        height: 1,
        width: 1,
        frame_indices: vec![0],
        fps: 1.0,
    };
    assert!(matches!(
        processor.process_item(&video),
        Err(MmError::Unsupported { .. })
    ));
    let audio = MediaMetadata::Audio {
        num_samples: 16000,
        sample_rate: 16000,
    };
    assert!(matches!(
        processor.layout_from_metadata(&[100], &[audio]),
        Err(MmError::Unsupported { .. })
    ));
}

#[test]
fn refuses_missing_settings_bad_ids_and_ambiguous_config_inheritance() {
    let invalid = |config: &serde_json::Value| {
        assert!(
            matches!(
                spec_from_hf_configs(&config.to_string(), "{}"),
                Err(MmError::InvalidInput { .. })
            ),
            "{config}"
        );
    };
    for value in [
        serde_json::json!(-1),
        serde_json::json!(i64::from(i32::MAX) + 1),
    ] {
        let mut config = config();
        config["image_token_id"] = value;
        invalid(&config);
    }
    let mut missing = config();
    missing.as_object_mut().unwrap().remove("vision_min_pixels");
    invalid(&missing); // no inferred checkpoint defaults
    let mut mixed = config();
    mixed["vision_config"] = mixed.clone();
    mixed
        .as_object_mut()
        .unwrap()
        .remove("vision_downsample_ratio");
    invalid(&mixed); // an explicit flat patch size forbids cross-level inheritance
    assert!(matches!(
        spec_from_hf_configs(&config().to_string(), r#"{"do_resize":false}"#),
        Err(MmError::Unsupported { .. })
    ));
    let mut renamed = config();
    renamed["model_type"] = "deepseek_v3".into();
    assert!(matches!(
        spec_from_hf_configs(&renamed.to_string(), "{}"),
        Err(MmError::Unsupported { .. })
    ));
}
