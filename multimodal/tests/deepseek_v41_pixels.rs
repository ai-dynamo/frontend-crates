// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! DeepSeek-V4.1 pixel-path checks that the replay in `mm_parity.rs` does not
//! make: pixel and metadata planning agree, and canvases Pillow cannot fill.

mod common;

use dynamo_multimodal::MmError;
use dynamo_multimodal::processor::{
    DecodedMedia, MediaMetadata, MmFamilyProcessor, ProcessedItem, TensorData,
};
use dynamo_multimodal::registry::processor_from_spec;
use serde_json::{Value, json};

/// The checkpoint's spec, as the parity table records it.
fn fixture_spec() -> Value {
    common::table("deepseek-v4.1-flash.json")["cases"][0]["spec"].clone()
}

fn process(family: &dyn MmFamilyProcessor, width: usize, height: usize) -> ProcessedItem {
    let rgb = vec![200; width * height * 3];
    family
        .process_item(&DecodedMedia::Image { rgb, height, width })
        .unwrap()
}

fn aux(item: &ProcessedItem, name: &str) -> i64 {
    let (_, tensor) = item.aux.iter().find(|(aux, _)| aux == name).unwrap();
    let TensorData::I64(values) = &tensor.data else {
        panic!("{name} is i64");
    };
    assert!(
        tensor.shape.is_empty() && values.len() == 1,
        "{name} is a scalar"
    );
    values[0]
}

#[test]
fn pixel_items_match_metadata_planning() {
    for overrides in [
        json!({}),
        json!({"vision_min_pixels": 0}),
        json!({"vision_max_wh_ratio": 2.0}),
        json!({"vision_max_n_token": 64}),
    ] {
        let mut spec = fixture_spec();
        spec.as_object_mut()
            .unwrap()
            .extend(overrides.as_object().unwrap().clone());
        let family = processor_from_spec(&spec.to_string()).unwrap();
        for (width, height) in [
            (1, 1),
            (13, 15),
            (84, 126),
            (300, 24),
            (24, 300),
            (900, 700),
        ] {
            let item = process(family.as_ref(), width, height);
            let (vit_h, vit_w) = (aux(&item, "n_vit_h"), aux(&item, "n_vit_w"));
            let patches = usize::try_from(vit_h * vit_w).unwrap();
            assert_eq!(
                item.feature.shape,
                [patches, 3, 14, 14],
                "{width}x{height} {overrides}"
            );
            let TensorData::Bf16(bits) = &item.feature.data else {
                panic!("the feature is bfloat16");
            };
            assert_eq!(bits.len(), patches * 3 * 14 * 14);
            let metadata = MediaMetadata::Image {
                width: width as u32,
                height: height as u32,
            };
            assert_eq!(
                item.feature_token_count,
                family.num_media_tokens(&metadata).unwrap(),
                "{width}x{height} {overrides}"
            );
        }
    }
}

#[test]
fn refuses_a_canvas_that_leaves_the_image_no_rows_or_columns() {
    let family = processor_from_spec(&fixture_spec().to_string()).unwrap();
    // The checkpoint's `load_image` raises Pillow's "height and width must be
    // > 0" for both: the padded resize rounds the short side to 0.
    for (width, height) in [(100_000, 1), (1, 100_000)] {
        let image = DecodedMedia::Image {
            rgb: vec![0; width * height * 3],
            height,
            width,
        };
        assert!(
            matches!(
                family.process_item(&image),
                Err(MmError::InvalidInput { .. })
            ),
            "{width}x{height}"
        );
    }
    // Rounds to one row; the reference gives 3 x 3063 patches.
    let item = process(family.as_ref(), 60_000, 1);
    assert_eq!((aux(&item, "n_vit_h"), aux(&item, "n_vit_w")), (3, 3063));
    assert_eq!(item.feature.shape, [9189, 3, 14, 14]);
}
