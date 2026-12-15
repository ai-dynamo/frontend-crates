// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Each registry entry against its family: the reference prompts of the
//! parity tables for images, and the processor's own reading of a prompt for
//! the image, video and audio specs that no table covers.

mod common;

use std::path::Path;

use dynamo_multimodal::engine_fields::EngineField;
use dynamo_multimodal::image::decode::DecodeLimits;
use dynamo_multimodal::models::glm5_next::{Glm5NextImageSpec, Glm5NextVideoBudget};
use dynamo_multimodal::processor::{
    DecodedMedia, MediaMetadata, Modality, ProcessedItem, Tensor, TensorData,
};
use dynamo_multimodal::registry::{Marker, ProcessorSpec, build_processor, spec_from_model_dir};

/// In each parity case, the reference prompt holds the image entry's marker
/// once per image. The layout of each table's first decoded case finds no
/// image once the markers are gone, and the first item of that case binds
/// the fields in the golden list. An image decodes to RGBA only when the entry
/// reads alpha. A family with no image entry binds no field.
#[test]
fn image_entries_mark_and_bind_the_reference_cases() {
    let mut bound = Vec::new();
    'tables: for path in common::tables() {
        let table = common::read_json(&path);
        let name = path.file_stem().unwrap().to_string_lossy().into_owned();
        let cases = table["cases"].as_array().unwrap();
        let mut rgba = false;
        let mut reads_alpha = false;
        let mut laid_out = false;
        // The cases that the reference and the crate both serve.
        let served = |case: &&serde_json::Value| {
            case.get("expected").is_some() && case.get("rust_error").is_none()
        };
        for case in cases.iter().filter(served) {
            let label = format!("{name} {}", case["name"]);
            let spec: ProcessorSpec =
                serde_json::from_value(common::case_spec(&table, case)).unwrap();
            let entry = spec.entry(Modality::Image);
            let family = build_processor(spec).unwrap();
            let Ok(entry) = entry else {
                let fields = family.engine_fields(item(Modality::Image, Vec::new()));
                assert!(fields.is_err(), "{label}");
                bound.push(format!("{name}: no entry"));
                continue 'tables;
            };
            reads_alpha = entry.reads_alpha;
            let images = case["images"].as_array().unwrap();
            let marks = |id: i32| match entry.marker {
                Marker::Id(marker) => id == marker,
                _ => id < 0,
            };
            let expected: Vec<i32> = (1..=images.len() as i32)
                .map(|k| match entry.marker {
                    Marker::Id(id) => id,
                    _ => -k,
                })
                .collect();
            let input_ids: Vec<i32> = serde_json::from_value(case["input_ids"].clone()).unwrap();
            let (marked, unmarked): (Vec<i32>, Vec<i32>) =
                input_ids.iter().partition(|&&id| marks(id));
            assert_eq!(marked, expected, "{label}");

            // mm_parity owns the cases whose images the crate refuses to decode.
            let Ok(media) = (images.iter())
                .map(|image| {
                    let bytes = common::image(image.as_str().unwrap());
                    family.decode_image(&bytes, &DecodeLimits::default())
                })
                .collect::<dynamo_multimodal::Result<Vec<DecodedMedia>>>()
            else {
                continue;
            };
            rgba |= (media.iter()).any(|media| matches!(media, DecodedMedia::ImageRgba { .. }));
            if std::mem::replace(&mut laid_out, true) {
                continue;
            }
            let text = common::KimiK3Text::from_table(&table["text_table"]);
            let items = family.process_items(&input_ids, &media).unwrap();
            let layout = |ids: &[i32]| {
                if table["replay"] == "metadata" {
                    let metadata: Vec<MediaMetadata> = (media.iter())
                        .map(|media| match media {
                            DecodedMedia::Image { height, width, .. } => MediaMetadata::Image {
                                width: *width as u32,
                                height: *height as u32,
                            },
                            _ => unreachable!("{label}: the metadata tables hold RGB images"),
                        })
                        .collect();
                    family
                        .layout_from_metadata_with_text(ids, &metadata, &text)
                        .map(drop)
                } else {
                    family.layout_with_text(ids, &items, &text).map(drop)
                }
            };
            layout(&input_ids).unwrap_or_else(|error| panic!("{label}: {error}"));
            assert!(
                layout(&unmarked).is_err(),
                "{label}: a layout without markers"
            );
            let fields = (items.into_iter())
                .map(|item| family.engine_fields(item))
                .collect::<dynamo_multimodal::Result<Vec<_>>>()
                .unwrap();
            let fields = describe(&fields[0]);
            bound.push(format!("{name} {:?}: {fields}", entry.marker));
        }
        assert!(laid_out, "{name}: no case decodes");
        assert_eq!(
            rgba, reads_alpha,
            "{name}: reads_alpha and the decoded images"
        );
    }
    assert_eq!(
        bound,
        [
            "deepseek-v4.1-flash Id(129264): llm_grid Batched cpu i64[2] = [12, 15], patches_per_image Batched i64[] = [1548], patches Flat bf16[1548, 3, 14, 14], types Flat cpu i64[194] weighted sum 20562, types_per_image Batched i64[] = [194], vit_grid Batched cpu i64[2] = [36, 43]",
            "gemma-4-12B Id(258880): pixel_position_ids Batched i64[280, 2] weighted sum 1316805, pixel_values Batched f32[280, 6912]",
            "gemma-4-31B-it Id(258880): pixel_position_ids Batched i64[2520, 2] weighted sum 330995475, pixel_values Batched f32[2520, 768]",
            "glm-5.3-flash Id(154854): image_grid_thw Batched cpu i64[3] = [1, 8, 10], patches_per_image Batched i64[] = [80], pixel_values Flat f32[80, 1176]",
            "hy4: no entry",
            "inkling-2-mini: no entry",
            "inkling-small: no entry",
            "kimi-k2.5 Id(163605): grid_thws Batched cpu i64[3] = [1, 6, 8], patches_per_image Batched i64[] = [48], pixel_values Flat f32[48, 3, 14, 14]",
            "kimi-k3 Id(163605): grid_thws Batched cpu i64[3] = [1, 6, 8], patches_per_image Batched i64[] = [48], pixel_values Flat f32[48, 3, 14, 14]",
            "llama-4-scout Id(200090): aspect_ratios Batched cpu i64[2] = [1, 1], patches_per_image Batched cpu i64[] = [1], pixel_values Flat bf16[1, 3, 336, 336]",
            "llava-1.5 Id(32000): pixel_values Batched f32[3, 336, 336]",
            "llava-v1.6-mistral-7b Id(32000): image_sizes Batched cpu i64[2] = [80, 96], pixel_values Batched f32[3, 3, 336, 336]",
            "mistral-large-4: no entry",
            "nemotron-3-nano-omni: no entry",
            "nemotron-3.5-super-vl: no entry",
            "phi-3.5-vision Ordinal(32044): image_sizes Batched cpu i64[2] = [672, 672], pixel_values Batched f32[5, 3, 336, 336]",
            "qwen2-vl Id(900): image_grid_thw Batched cpu i64[3] = [1, 6, 8], patches_per_image Batched i64[] = [48], pixel_values Flat f32[48, 1176]",
            "qwen3-omni Id(151655): image_grid_thw Batched cpu i64[3] = [1, 4, 6], patches_per_image Batched i64[] = [24], pixel_values Flat f32[24, 1536]",
            "step-3.7-flash Id(128001): num_patches Batched cpu i64[] = [0], patch_newline_mask Flat cpu i64[0] = [], patch_pixel_values Flat f32[0, 3, 504, 504], pixel_values Batched f32[3, 728, 728]",
            "step3 Id(128001): num_patches Batched cpu i64[] = [0], patch_newline_mask Flat cpu i64[0] = [], patch_pixel_values Flat f32[0, 3, 504, 504], pixel_values Batched f32[3, 728, 728]",
        ]
    );
}

/// Each entry of a spec marks what its processor reads as that modality. A
/// spec has no entry for a modality that its processor does not take, nor a
/// video entry when its video id equals its image id, and GLM-5.3-Flash has a
/// video entry only under the `PerVideo` budget.
#[test]
fn entries_mark_what_the_processor_reads() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let glm = common::read_json(&fixtures.join("glm5_next_video/short_clip/case.json"));
    let glm: Glm5NextImageSpec = serde_json::from_value(glm["spec"].clone()).unwrap();
    let mut glm_per_video = glm.clone();
    glm_per_video.planner.video.as_mut().unwrap().budget = Glm5NextVideoBudget::PerVideo;
    let mut glm_same_ids = glm_per_video.clone();
    glm_same_ids.planner.video_token_id = Some(glm_same_ids.planner.image_token_id);
    let qwen = spec_from_model_dir(&fixtures.join("qwen3_vl_video/models/qwen3_5")).unwrap();
    let mut qwen_same_ids = qwen.clone();
    let ProcessorSpec::QwenVl(spec) = &mut qwen_same_ids else {
        unreachable!()
    };
    spec.video.as_mut().unwrap().video_token_id = spec.image_token_id;
    let muse_image = common::muse_spark_fixture("cases.json")["spec"].clone();
    let muse_image = serde_json::from_value(muse_image).unwrap();
    let specs = [
        ("qwen3_5", qwen),
        ("qwen3_5 same ids", qwen_same_ids),
        ("glm5_next split", ProcessorSpec::Glm5NextImage(glm)),
        (
            "glm5_next per_video",
            ProcessorSpec::Glm5NextImage(glm_per_video),
        ),
        (
            "glm5_next same ids",
            ProcessorSpec::Glm5NextImage(glm_same_ids),
        ),
        ("muse_spark", ProcessorSpec::MuseSpark(muse_image)),
        (
            "muse_spark_omni",
            ProcessorSpec::MuseSparkOmni(common::muse_spark_audio_spec()),
        ),
    ];
    let mut entries = Vec::new();
    for (label, spec) in specs {
        let family = build_processor(spec.clone()).unwrap();
        for modality in [Modality::Image, Modality::Video, Modality::Audio] {
            let entry = spec.entry(modality);
            if !family.capabilities().supports(modality) {
                assert!(entry.is_err(), "{label} {modality:?}");
                continue;
            }
            let Ok(entry) = entry else {
                entries.push(format!("{label} {modality:?}: none"));
                continue;
            };
            if let Marker::Id(id) = entry.marker {
                assert_eq!(
                    family.placeholder_modalities(&[id]).unwrap(),
                    [modality],
                    "{label}"
                );
            }
            entries.push(format!("{label} {modality:?}: {entry:?}"));
        }
    }
    assert_eq!(
        entries,
        [
            "qwen3_5 Image: ModalityEntry { marker: Id(248056), reads_alpha: false, sample_rate: None }",
            "qwen3_5 Video: ModalityEntry { marker: Id(248057), reads_alpha: false, sample_rate: None }",
            "qwen3_5 same ids Image: ModalityEntry { marker: Id(248056), reads_alpha: false, sample_rate: None }",
            "qwen3_5 same ids Video: none",
            "glm5_next split Image: ModalityEntry { marker: Id(154854), reads_alpha: false, sample_rate: None }",
            "glm5_next split Video: none",
            "glm5_next per_video Image: ModalityEntry { marker: Id(154854), reads_alpha: false, sample_rate: None }",
            "glm5_next per_video Video: ModalityEntry { marker: Id(154855), reads_alpha: false, sample_rate: None }",
            "glm5_next same ids Image: ModalityEntry { marker: Id(154854), reads_alpha: false, sample_rate: None }",
            "glm5_next same ids Video: none",
            "muse_spark Image: ModalityEntry { marker: Id(200092), reads_alpha: false, sample_rate: None }",
            "muse_spark_omni Image: ModalityEntry { marker: Id(200092), reads_alpha: false, sample_rate: None }",
            "muse_spark_omni Video: none",
            "muse_spark_omni Audio: ModalityEntry { marker: Id(200038), reads_alpha: false, sample_rate: Some(24000) }",
        ]
    );
}

/// Each field of one item: name, layout, placement, dtype and shape. Integer
/// values print in full up to 8 of them, and as a position-weighted sum
/// beyond.
fn describe(fields: &[EngineField]) -> String {
    let fields: Vec<String> = (fields.iter())
        .map(|field| {
            let tensor = &field.value;
            let (dtype, values) = match &tensor.data {
                TensorData::F32(_) => ("f32", String::new()),
                TensorData::Bf16(_) => ("bf16", String::new()),
                TensorData::I64(values) if values.len() <= 8 => ("i64", format!(" = {values:?}")),
                TensorData::I64(values) => {
                    let sum: i64 = (values.iter()).zip(1..).map(|(value, k)| value * k).sum();
                    ("i64", format!(" weighted sum {sum}"))
                }
                _ => unreachable!(),
            };
            let cpu = if field.keep_on_cpu { " cpu" } else { "" };
            let (name, layout, shape) = (field.name, field.layout, &tensor.shape);
            format!("{name} {layout:?}{cpu} {dtype}{shape:?}{values}")
        })
        .collect();
    fields.join(", ")
}

/// An item of `modality` with a small feature and `aux`.
fn item(modality: Modality, aux: Vec<(String, Tensor)>) -> ProcessedItem {
    ProcessedItem {
        modality,
        feature_token_count: 6,
        feature: Tensor {
            shape: vec![6, 4],
            data: TensorData::F32(vec![0.0; 24]),
        },
        aux,
        geometry: None,
    }
}

/// Items that no parity table binds: Qwen video takes the video names, and
/// Muse Spark audio samples and image pixels are flat, with their counts on
/// the CPU. Muse Spark audio at another rate is refused.
#[test]
fn items_without_a_parity_table_bind() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let qwen = spec_from_model_dir(&fixtures.join("qwen3_vl_video/models/qwen3_5")).unwrap();
    let grid = Tensor {
        shape: vec![3],
        data: TensorData::I64(vec![1, 2, 3]),
    };
    let video = item(Modality::Video, vec![("video_grid_thw".into(), grid)]);
    let fields = build_processor(qwen).unwrap().engine_fields(video).unwrap();
    let mut bound = vec![format!("qwen3_5 video: {}", describe(&fields))];
    let muse =
        build_processor(ProcessorSpec::MuseSparkOmni(common::muse_spark_audio_spec())).unwrap();
    let clip = |sample_rate: u32| DecodedMedia::Audio {
        samples: vec![0.0; sample_rate as usize],
        sample_rate,
        channels: 1,
    };
    assert!(muse.process_item(&clip(16_000)).is_err());
    let fields = muse
        .engine_fields(muse.process_item(&clip(24_000)).unwrap())
        .unwrap();
    bound.push(format!("muse_spark_omni audio: {}", describe(&fields)));
    let image = DecodedMedia::Image {
        rgb: vec![128; 64 * 48 * 3],
        height: 48,
        width: 64,
    };
    let fields = muse
        .engine_fields(muse.process_item(&image).unwrap())
        .unwrap();
    bound.push(format!("muse_spark_omni image: {}", describe(&fields)));
    assert_eq!(
        bound,
        [
            "qwen3_5 video: video_grid_thw Batched cpu i64[3] = [1, 2, 3], patches_per_video Batched i64[] = [6], pixel_values_videos Flat f32[6, 4]",
            "muse_spark_omni audio: audio_sample_counts Batched cpu i64[] = [24000], audio_token_counts Batched cpu i64[] = [13], input_features Flat f32[24000]",
            "muse_spark_omni image: image_patch_counts Batched cpu i64[] = [6], image_pixel_counts Batched cpu i64[] = [14112], image_target_hw Batched cpu i64[2] = [56, 84], images Flat f32[14112]",
        ]
    );
}
