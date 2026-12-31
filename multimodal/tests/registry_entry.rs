// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Each registry entry against its family: the reference prompts of the
//! parity tables for images, and the processor's own reading of a prompt for
//! the image, video and audio specs that no table covers.

mod common;

use std::path::Path;

use dynamo_multimodal::engine_fields::{EngineField, FieldLayout};
use dynamo_multimodal::image::decode::{
    DecodeLimits, decode_rgb, decode_rgb_on_white, decode_rgb_smart,
};
use dynamo_multimodal::models::glm5_next::{Glm5NextImageSpec, Glm5NextVideoBudget};
use dynamo_multimodal::processor::{
    DecodedMedia, MediaMetadata, Modality, ProcessedItem, Tensor, TensorData,
};
use dynamo_multimodal::registry::{
    Marker, MediaSettings, ProcessorSpec, build_processor, spec_from_model_dir,
};

/// In each parity case, the reference prompt holds the image entry's marker
/// once per image, between the entry's `around` ids, and the model facts name
/// the same marker. The layout of each
/// table's first decoded case finds no image once the markers are gone, and
/// the first item of that case binds the fields in the golden list. An image
/// decodes to RGBA only when the entry reads alpha. A family with no image
/// entry binds no field. In a case of two or more images, each `Flat` field
/// has one shape past axis 0 in every item, so an engine can join the items.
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
            let image_marker = spec.model_facts().unwrap().image_marker;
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
            // The facts give a router the same marker without an entry.
            assert_eq!(image_marker, entry.marker, "{label}");
            let [before, after] = entry.around;
            for at in (0..input_ids.len()).filter(|&at| marks(input_ids[at])) {
                assert!(before.is_none_or(|id| input_ids[at - 1] == id), "{label}");
                assert!(after.is_none_or(|id| input_ids[at + 1] == id), "{label}");
            }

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
            if images.len() > 1 {
                let flat: Vec<Vec<_>> = (family.process_items(&input_ids, &media).unwrap())
                    .into_iter()
                    .map(|item| {
                        (family.engine_fields(item).unwrap().into_iter())
                            .filter(|field| field.layout == FieldLayout::Flat)
                            .map(|field| (field.name, field.value.shape[1..].to_vec()))
                            .collect()
                    })
                    .collect();
                assert!(
                    flat.windows(2).all(|pair| pair[0] == pair[1]),
                    "{label}: {flat:?}"
                );
            }
            if std::mem::replace(&mut laid_out, true) {
                continue;
            }
            let text = common::KimiK3Text::from_table(&table["text_table"]);
            let items = family.process_items(&input_ids, &media).unwrap();
            let layout = |ids: &[i32]| family.layout_with_text(ids, &items, &text).map(drop);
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
            "hy4 Id(120120): image_grid_thw Batched cpu i64[3] = [1, 4, 6], image_patch_counts Batched cpu i64[] = [24], pixel_values Flat f32[24, 768]",
            "inkling-2-mini Id(200054): vision_grid_thw Batched cpu i64[3] = [1, 2, 3], vision_original_thw Batched cpu i64[3] = [1, 80, 96], vision_pixels Flat f32[6, 40, 40, 3]",
            "inkling-small Id(-101): num_patches Batched cpu i64[] = [20], pixel_values Flat bf16[20, 2, 40, 40, 3]",
            "kimi-k2.5 Id(163605): grid_thws Batched cpu i64[3] = [1, 6, 8], patches_per_image Batched i64[] = [48], pixel_values Flat f32[48, 3, 14, 14]",
            "kimi-k3 Id(163605): grid_thws Batched cpu i64[3] = [1, 6, 8], patches_per_image Batched i64[] = [48], pixel_values Flat f32[48, 3, 14, 14]",
            "llama-4-scout Id(200090): aspect_ratios Batched cpu i64[2] = [1, 1], patches_per_image Batched cpu i64[] = [1], pixel_values Flat bf16[1, 3, 336, 336]",
            "llava-1.5 Id(32000): pixel_values Batched f32[3, 336, 336]",
            "llava-v1.6-mistral-7b Id(32000): image_sizes Batched cpu i64[2] = [80, 96], pixel_values Batched f32[3, 3, 336, 336]",
            "minimax-m3: no entry",
            "mistral-large-4 Id(10): image_sizes Batched cpu i64[2] = [84, 112], pixel_values Batched f32[3, 84, 112]",
            "nemotron-3-nano-omni Id(18): imgs_sizes List cpu i64[2] = [512, 512], num_tokens_per_image List cpu i64[] = [256], pixel_values_flat Flat bf16[1024, 768]",
            "nemotron-3.5-super-vl Id(18): pixel_values Batched bf16[3, 448, 640]",
            "phi-3.5-vision Ordinal(32044): image_sizes Batched cpu i64[2] = [672, 672], pixel_values Batched f32[5, 3, 336, 336]",
            "qwen2-vl Id(900): image_grid_thw Batched cpu i64[3] = [1, 6, 8], patches_per_image Batched i64[] = [48], pixel_values Flat f32[48, 1176]",
            "qwen3-omni Id(151655): image_grid_thw Batched cpu i64[3] = [1, 4, 6], patches_per_image Batched i64[] = [24], pixel_values Flat f32[24, 1536]",
            "step-3.7-flash Id(128001): num_patches Batched cpu i64[] = [0], patch_newline_mask Flat cpu i64[0] = [], patch_pixel_values Flat f32[0, 3, 504, 504], pixel_values Batched f32[3, 728, 728]",
            "step3 Id(128001): num_patches Batched cpu i64[] = [0], patch_newline_mask Flat cpu i64[0] = [], patch_pixel_values Flat f32[0, 3, 504, 504], pixel_values Batched f32[3, 728, 728]",
        ]
    );
}

/// The alpha facts of each image entry against what `decode_image` gives for
/// a transparent PNG: RGBA, the PNG's own pixels, when the entry reads alpha,
/// and RGB that no loader flatten gives when the entry flattens alpha. Each
/// family with an image entry: one served case of each parity table, Muse
/// Spark and Muse Spark Omni.
#[test]
fn alpha_facts_match_the_decoded_pixels() {
    let rgba: Vec<u8> = (0..64u32)
        .flat_map(|k| [200, 40, 80, (255 * (7 - k % 8) / 7) as u8])
        .collect();
    let mut png = Vec::new();
    (image::RgbaImage::from_raw(8, 8, rgba.clone()).unwrap())
        .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .unwrap();
    let limits = DecodeLimits::default();
    let loaders = [decode_rgb, decode_rgb_on_white, decode_rgb_smart]
        .map(|decode| decode(&png, &limits).unwrap().0);

    let mut specs = Vec::new();
    for path in common::tables() {
        let table = common::read_json(&path);
        let case = (table["cases"].as_array().unwrap().iter())
            .find(|case| case.get("expected").is_some() && case.get("rust_error").is_none())
            .unwrap();
        let name = path.file_stem().unwrap().to_string_lossy().into_owned();
        specs.push((
            name,
            serde_json::from_value(common::case_spec(&table, case)).unwrap(),
        ));
    }
    let muse = common::muse_spark_fixture("cases.json")["spec"].clone();
    specs.push((
        "muse_spark".into(),
        ProcessorSpec::MuseSpark(serde_json::from_value(muse).unwrap()),
    ));
    specs.push((
        "muse_spark_omni".into(),
        ProcessorSpec::MuseSparkOmni(common::muse_spark_audio_spec()),
    ));

    let mut flattens = Vec::new();
    for (label, spec) in specs {
        let Ok(entry) = spec.entry(Modality::Image) else {
            continue;
        };
        let decoded = (build_processor(spec).unwrap())
            .decode_image(&png, &limits)
            .unwrap_or_else(|error| panic!("{label}: {error}"));
        let facts = match decoded {
            DecodedMedia::ImageRgba { rgba: decoded, .. } => (true, decoded != rgba),
            DecodedMedia::Image { rgb, .. } => (false, !loaders.contains(&rgb)),
            _ => unreachable!(),
        };
        assert_eq!((entry.reads_alpha, entry.flattens_alpha), facts, "{label}");
        if entry.flattens_alpha {
            flattens.push(label);
        }
    }
    assert_eq!(flattens, ["inkling-2-mini"]);
}

/// Each entry of a spec marks what its processor reads as that modality, and
/// an image at an image entry's marker lays out, by item and by metadata. A
/// spec has no entry for a modality that its processor does not take, nor a
/// video entry when its video id equals its image id. GLM-5.3-Flash then has
/// no image entry either. HY4-VL and Gemma 4 mark a video with its own id,
/// HY4-VL between its own start and end ids. HY4-VL has no entry whose start
/// or end id is a placeholder id, because the layout counts that id as a
/// second item. Inkling 2 has an image entry only at the 40x40 cells and the
/// marker ids of vLLM's worker, or at a negative placeholder.
#[test]
fn entries_mark_what_the_processor_reads() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let glm = common::read_json(&fixtures.join("glm5_next_video/short_clip/case.json"));
    let glm: Glm5NextImageSpec = serde_json::from_value(glm["spec"].clone()).unwrap();
    let mut glm_split = glm.clone();
    glm_split.planner.video.as_mut().unwrap().budget = Glm5NextVideoBudget::Split;
    let mut glm_same_ids = glm.clone();
    glm_same_ids.planner.video_token_id = Some(glm_same_ids.planner.image_token_id);
    let qwen = spec_from_model_dir(&fixtures.join("qwen3_vl_video/models/qwen3_5")).unwrap();
    let mut qwen_same_ids = qwen.clone();
    let ProcessorSpec::QwenVl(spec) = &mut qwen_same_ids else {
        unreachable!()
    };
    spec.video.as_mut().unwrap().video_token_id = spec.image_token_id;
    let muse_image = common::muse_spark_fixture("cases.json")["spec"].clone();
    let muse_image = serde_json::from_value(muse_image).unwrap();
    let hy4 = common::read_json(&fixtures.join("hy_v4_vl_video/checkpoints.json"))["spec"].clone();
    let mut hy4_video_start = hy4.clone();
    hy4_video_start["video"]["video_start_token_id"] = hy4["image_token_id"].clone();
    let mut hy4_image_end = hy4.clone();
    hy4_image_end["image_end_token_id"] = hy4["video"]["video_token_id"].clone();
    let [hy4, hy4_video_start, hy4_image_end] = [hy4, hy4_video_start, hy4_image_end]
        .map(|spec| serde_json::from_value::<ProcessorSpec>(spec).unwrap());
    let declined = hy4_image_end.entry(Modality::Image).unwrap_err();
    assert_eq!(declined.to_string(), "this spec has no Image entry");
    let gemma4 = common::read_json(&fixtures.join("gemma4_video/checkpoints.json"));
    let gemma4: ProcessorSpec = serde_json::from_value(gemma4["spec"].clone()).unwrap();
    let inkling2 = |image_token_id: i32, cell: u32| {
        serde_json::from_value(serde_json::json!({
            "family": "inkling2", "image_token_id": image_token_id,
            "content_image_id": 200005, "patch_height": cell, "patch_width": cell,
        }))
        .unwrap()
    };
    let specs = [
        ("qwen3_5", qwen),
        ("qwen3_5 same ids", qwen_same_ids),
        ("glm5_next", ProcessorSpec::Glm5NextImage(glm)),
        ("glm5_next split", ProcessorSpec::Glm5NextImage(glm_split)),
        (
            "glm5_next same ids",
            ProcessorSpec::Glm5NextImage(glm_same_ids),
        ),
        ("muse_spark", ProcessorSpec::MuseSpark(muse_image)),
        (
            "muse_spark_omni",
            ProcessorSpec::MuseSparkOmni(common::muse_spark_audio_spec()),
        ),
        ("hy4", hy4),
        ("hy4 video start pad", hy4_video_start),
        ("gemma4", gemma4),
        ("inkling2 marker ids", inkling2(200005, 40)),
        ("inkling2 32px", inkling2(200054, 32)),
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
                if modality == Modality::Image {
                    let image = DecodedMedia::Image {
                        rgb: vec![128; 112 * 112 * 3],
                        height: 112,
                        width: 112,
                    };
                    let item = family.process_item(&image).unwrap();
                    let count = item.feature_token_count;
                    let by_item = common::layout_counts(&family.layout(&[id], &[item]).unwrap());
                    let size = MediaMetadata::Image {
                        width: 112,
                        height: 112,
                    };
                    let by_size = (family.layout_from_metadata(&[id], &[size]))
                        .unwrap_or_else(|e| panic!("{label}: {e}"));
                    assert_eq!(by_item, common::layout_counts(&by_size), "{label}");
                    let features: Vec<usize> = by_item.iter().map(|(n, _)| *n).collect();
                    assert_eq!(features, [count], "{label}");
                }
            }
            entries.push(format!("{label} {modality:?}: {entry:?}"));
        }
    }
    assert_eq!(
        entries,
        [
            "qwen3_5 Image: ModalityEntry { marker: Id(248056), reads_alpha: false, flattens_alpha: false, sample_rate: None, count_depends_on_request: false, around: [None, None] }",
            "qwen3_5 Video: ModalityEntry { marker: Id(248057), reads_alpha: false, flattens_alpha: false, sample_rate: None, count_depends_on_request: false, around: [None, None] }",
            "qwen3_5 same ids Image: ModalityEntry { marker: Id(248056), reads_alpha: false, flattens_alpha: false, sample_rate: None, count_depends_on_request: false, around: [None, None] }",
            "qwen3_5 same ids Video: none",
            "glm5_next Image: ModalityEntry { marker: Id(154854), reads_alpha: false, flattens_alpha: false, sample_rate: None, count_depends_on_request: false, around: [None, None] }",
            "glm5_next Video: ModalityEntry { marker: Id(154855), reads_alpha: false, flattens_alpha: false, sample_rate: None, count_depends_on_request: false, around: [None, None] }",
            "glm5_next split Image: ModalityEntry { marker: Id(154854), reads_alpha: false, flattens_alpha: false, sample_rate: None, count_depends_on_request: false, around: [None, None] }",
            "glm5_next split Video: ModalityEntry { marker: Id(154855), reads_alpha: false, flattens_alpha: false, sample_rate: None, count_depends_on_request: true, around: [None, None] }",
            "glm5_next same ids Image: none",
            "glm5_next same ids Video: none",
            "muse_spark Image: ModalityEntry { marker: Id(200092), reads_alpha: false, flattens_alpha: false, sample_rate: None, count_depends_on_request: false, around: [None, None] }",
            "muse_spark_omni Image: ModalityEntry { marker: Id(200092), reads_alpha: false, flattens_alpha: false, sample_rate: None, count_depends_on_request: false, around: [None, None] }",
            "muse_spark_omni Video: ModalityEntry { marker: Id(200091), reads_alpha: false, flattens_alpha: false, sample_rate: None, count_depends_on_request: false, around: [None, None] }",
            "muse_spark_omni Audio: ModalityEntry { marker: Id(200038), reads_alpha: false, flattens_alpha: false, sample_rate: Some(24000), count_depends_on_request: false, around: [None, None] }",
            "hy4 Image: ModalityEntry { marker: Id(120120), reads_alpha: false, flattens_alpha: false, sample_rate: None, count_depends_on_request: false, around: [Some(120118), Some(120119)] }",
            "hy4 Video: ModalityEntry { marker: Id(120124), reads_alpha: false, flattens_alpha: false, sample_rate: None, count_depends_on_request: false, around: [Some(120122), Some(120123)] }",
            "hy4 video start pad Image: ModalityEntry { marker: Id(120120), reads_alpha: false, flattens_alpha: false, sample_rate: None, count_depends_on_request: false, around: [Some(120118), Some(120119)] }",
            "hy4 video start pad Video: none",
            "gemma4 Image: ModalityEntry { marker: Id(258880), reads_alpha: false, flattens_alpha: false, sample_rate: None, count_depends_on_request: false, around: [None, None] }",
            "gemma4 Video: ModalityEntry { marker: Id(258884), reads_alpha: false, flattens_alpha: false, sample_rate: None, count_depends_on_request: false, around: [None, None] }",
            "inkling2 marker ids Image: none",
            "inkling2 32px Image: none",
        ]
    );
    let negative: ProcessorSpec = inkling2(-101, 40);
    assert_eq!(
        negative.entry(Modality::Image).unwrap().marker,
        Marker::Id(-101)
    );
}

/// The layout finds media by id alone, so a media id that names a vision
/// wrapper would count that wrapper as an item.
#[test]
fn qwen_media_ids_name_no_vision_wrapper() {
    let dir =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3_vl_video/models/qwen3_5");
    let size = MediaMetadata::Image {
        width: 256,
        height: 256,
    };
    for wrapper in [248053, 248054] {
        // The resolver leaves video off and keeps images.
        let settings: MediaSettings = serde_json::from_value(serde_json::json!({
            "image": {"config_patches": {"config.json": {"video_token_id": wrapper}}}
        }))
        .unwrap();
        let images_only = settings.specs(&dir).image.unwrap().spec;
        images_only.entry(Modality::Image).unwrap();
        assert!(images_only.entry(Modality::Video).is_err(), "{wrapper}");
        let layout = (build_processor(images_only).unwrap())
            .layout_from_metadata(&[248053, 248056, 248054], &[size])
            .unwrap();
        assert_eq!(common::layout_counts(&layout), [(64, 0)], "{wrapper}");

        let mut spec = spec_from_model_dir(&dir).unwrap();
        let ProcessorSpec::QwenVl(qwen) = &mut spec else {
            unreachable!()
        };
        qwen.image_token_id = wrapper;
        for modality in [Modality::Image, Modality::Video] {
            assert!(spec.entry(modality).is_err(), "{wrapper} {modality:?}");
        }
        assert!(build_processor(spec).is_err(), "{wrapper}");
    }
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
            let (name, layout, shape) = (&field.name, field.layout, &tensor.shape);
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
/// Muse Spark audio samples, image pixels and video frames are flat, with
/// their counts on the CPU. Muse Spark audio at another rate is refused.
/// HY4-VL video binds its patches and timestamps flat, as vLLM's own binder
/// does, with its grid and counts on the CPU.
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
    let video = DecodedMedia::Video {
        rgb: vec![128; 4 * 56 * 56 * 3],
        height: 56,
        width: 56,
        frame_indices: vec![0, 1, 2, 3],
        fps: 2.0,
    };
    let fields = muse
        .engine_fields(muse.process_item(&video).unwrap())
        .unwrap();
    bound.push(format!("muse_spark_omni video: {}", describe(&fields)));
    let hy4 = common::read_json(&fixtures.join("hy_v4_vl_video/checkpoints.json"));
    let hy4 = build_processor(serde_json::from_value(hy4["spec"].clone()).unwrap()).unwrap();
    let video = DecodedMedia::Video {
        rgb: vec![128; 2 * 64 * 64 * 3],
        height: 64,
        width: 64,
        frame_indices: vec![0, 1],
        fps: 2.0,
    };
    let fields = hy4
        .engine_fields(hy4.process_item(&video).unwrap())
        .unwrap();
    bound.push(format!("hy4 video: {}", describe(&fields)));
    assert_eq!(
        bound,
        [
            "qwen3_5 video: video_grid_thw Batched cpu i64[3] = [1, 2, 3], patches_per_video Batched i64[] = [6], pixel_values_videos Flat f32[6, 4]",
            "muse_spark_omni audio: audio_sample_counts Batched cpu i64[] = [24000], audio_token_counts Batched cpu i64[] = [13], input_features Flat f32[24000]",
            "muse_spark_omni image: image_patch_counts Batched cpu i64[] = [6], image_pixel_counts Batched cpu i64[] = [14112], image_target_hw Batched cpu i64[2] = [56, 84], images Flat f32[14112]",
            "muse_spark_omni video: video_frame_counts Batched cpu i64[] = [4], video_patch_counts Batched cpu i64[] = [8], video_target_hw Batched cpu i64[2] = [56, 56], videos Flat f32[37632]",
            "hy4 video: pixel_values_videos Flat f32[32, 768], video_grid_thw Batched cpu i64[3] = [2, 4, 4], video_patch_counts Batched cpu i64[] = [32], video_timestamp_counts Batched cpu i64[] = [2], video_timestamps Flat cpu f32[2]",
        ]
    );
}

/// Gemma 4 video binds its frames and positions flat, and each frame's soft
/// tokens and time on the CPU.
#[test]
fn gemma4_video_binds() {
    let checkpoints = common::read_json(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gemma4_video/checkpoints.json"),
    );
    let spec = serde_json::from_value(checkpoints["spec"].clone()).unwrap();
    let gemma4 = build_processor(spec).unwrap();
    let video = DecodedMedia::Video {
        rgb: vec![128; 2 * 64 * 64 * 3],
        height: 64,
        width: 64,
        frame_indices: vec![0, 12],
        fps: 24.0,
    };
    let fields = gemma4
        .engine_fields(gemma4.process_item(&video).unwrap())
        .unwrap();
    assert_eq!(
        describe(&fields),
        "pixel_position_ids_videos Flat i64[2, 630, 2] weighted sum 34330740, pixel_values_videos Flat f32[2, 630, 768], video_frame_counts Batched cpu i64[] = [2], video_num_soft_tokens Batched cpu i64[2] = [64, 64], video_timestamps Batched cpu f32[2]"
    );
    let TensorData::F32(seconds) = &fields[4].value.data else {
        panic!("video_timestamps is not f32");
    };
    assert_eq!(seconds, &[0.0, 0.5]);
}

/// Nemotron 3 Nano Omni has an image entry only under a profile with a pixel
/// path, vLLM's and SGLang's, and its images there share a request budget. Its
/// videos have no entry: vLLM's `rewrite_prompt_with_media` refuses them next to
/// images, and SGLang's writes the image marker for them.
#[test]
fn nemotron_omni_image_entries_need_a_pixel_path() {
    let case = common::read_json(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/nemotron_vl_video/sglang_target_1024_wide/case.json"),
    );
    let mut entries = Vec::new();
    for sizing in ["hf", "vllm", "sglang"] {
        let mut spec = case["spec"].clone();
        spec["sizing"] = sizing.into();
        let spec: ProcessorSpec = serde_json::from_value(common::nemotron_vl_spec(&spec)).unwrap();
        for modality in [Modality::Image, Modality::Video] {
            let entry = spec.entry(modality).ok();
            entries.push(format!("{sizing} {modality:?}: {entry:?}"));
        }
    }
    assert_eq!(
        entries,
        [
            "hf Image: None",
            "hf Video: None",
            "vllm Image: Some(ModalityEntry { marker: Id(18), reads_alpha: false, flattens_alpha: false, sample_rate: None, count_depends_on_request: true, around: [None, None] })",
            "vllm Video: None",
            "sglang Image: Some(ModalityEntry { marker: Id(18), reads_alpha: false, flattens_alpha: false, sample_rate: None, count_depends_on_request: true, around: [None, None] })",
            "sglang Video: None",
        ]
    );
}

/// Qwen3-ASR audio: a clip lays out at the entry's marker, and binds its
/// padded features and mask, and its valid frame count on the CPU.
#[cfg(feature = "audio")]
#[test]
fn qwen3_asr_audio_binds() {
    use dynamo_multimodal::models::qwen3_asr::Qwen3AsrSpec;
    let spec = ProcessorSpec::Qwen3Asr(Qwen3AsrSpec {
        audio_token_id: 151676,
        audio_start_id: 151669,
        audio_end_id: 151670,
    });
    let entry = spec.entry(Modality::Audio).unwrap();
    let family = build_processor(spec).unwrap();
    let clip = DecodedMedia::Audio {
        samples: vec![0.0; 16_000],
        sample_rate: 16_000,
        channels: 1,
    };
    let item = family.process_item(&clip).unwrap();
    let layout = family
        .layout(&[151669, 151676, 151670], std::slice::from_ref(&item))
        .unwrap();
    assert_eq!(
        common::layout_counts(&layout),
        [(item.feature_token_count, 0)]
    );
    let fields = family.engine_fields(item).unwrap();
    assert_eq!(
        format!("{entry:?}: {}", describe(&fields)),
        "ModalityEntry { marker: Id(151676), reads_alpha: false, flattens_alpha: false, sample_rate: Some(16000), count_depends_on_request: false, around: [None, None] }: audio_feature_lengths Batched cpu i64[] = [100], feature_attention_mask Batched cpu i64[3000] weighted sum 5050, input_audio_features Batched f32[128, 3000]"
    );
}

/// vLLM's renderer writes Inkling 2's `<|content_image|>` without the image
/// entry's marker after it. `rewrite_prompt` adds the marker, so each parity
/// prompt in vLLM's form, and with one image in each form, becomes the chat
/// template's form. The template form stays as it is. The image entry names
/// `<|content_image|>` as the id before the marker.
#[test]
fn inkling2_rewrite_marks_vllm_prompts() {
    const CONTENT_IMAGE: i32 = 200005;
    let table = common::table("inkling-2-mini.json");
    let text = common::KimiK3Text::from_table(&table["text_table"]);
    for case in table["cases"].as_array().unwrap() {
        let label = &case["name"];
        let mut spec = common::case_spec(&table, case);
        spec["content_image_id"] = CONTENT_IMAGE.into();
        let spec: ProcessorSpec = serde_json::from_value(spec).unwrap();
        let entry = spec.entry(Modality::Image).unwrap();
        assert_eq!(entry.around, [Some(CONTENT_IMAGE), None], "{label}");
        let Marker::Id(marker) = entry.marker else {
            unreachable!("{label}: Inkling 2 marks an image by id")
        };
        let family = build_processor(spec).unwrap();
        let template: Vec<i32> = serde_json::from_value(case["input_ids"].clone()).unwrap();
        let seeded =
            |at: usize| template[at] == marker && at > 0 && template[at - 1] == CONTENT_IMAGE;
        let vllm: Vec<i32> = (0..template.len())
            .filter(|&at| !seeded(at))
            .map(|at| template[at])
            .collect();
        let first = (0..template.len()).find(|&at| seeded(at)).unwrap();
        let mixed = [&template[..first], &template[first + 1..]].concat();
        let modalities = vec![Modality::Image; case["images"].as_array().unwrap().len()];
        let rewrite = |ids: &[i32]| family.rewrite_prompt(ids, &modalities, &text).unwrap();
        assert_eq!(rewrite(&template), None, "{label}");
        for ids in [&vllm, &mixed] {
            assert_eq!(rewrite(ids).as_ref(), Some(&template), "{label}");
        }
    }
}

/// Each table's spec decodes an image with an EXIF turn as is, with
/// `exif_transpose` false and with it true: `refused` where the spec refuses
/// the key, and `oriented` where `exif_oriented` holds, which is where the
/// decode turns.
#[test]
fn exif_transpose_turns_the_decode_and_exif_oriented_follows() {
    let bytes = common::image("rgba_raw_exif6_56x48.png");
    let mut specs: Vec<(String, serde_json::Value)> = (common::tables().iter())
        .map(|path| {
            let table = common::read_json(path);
            let name = path.file_stem().unwrap().to_string_lossy().into_owned();
            (name, common::case_spec(&table, &table["cases"][0]))
        })
        .collect();
    let mut muse = common::muse_spark_fixture("cases.json")["spec"].clone();
    muse["family"] = "muse_spark".into();
    specs.push(("muse-spark".to_owned(), muse));
    let mut lines = Vec::new();
    for (name, spec) in specs {
        let mut decodes = Vec::new();
        for flag in [None, Some(false), Some(true)] {
            let mut spec = spec.clone();
            if let Some(flag) = flag {
                spec["exif_transpose"] = flag.into();
            }
            let Ok(spec) = serde_json::from_value::<ProcessorSpec>(spec) else {
                decodes.push("refused".to_owned());
                continue;
            };
            let oriented = spec.exif_oriented();
            let family = build_processor(spec).unwrap();
            let (height, width) = match family.decode_image(&bytes, &DecodeLimits::default()) {
                Ok(
                    DecodedMedia::Image { height, width, .. }
                    | DecodedMedia::ImageRgba { height, width, .. },
                ) => (height, width),
                Ok(_) => panic!("{name}: not an image"),
                Err(error) => panic!("{name}: {error}"),
            };
            decodes.push(format!(
                "{height}x{width}{}",
                if oriented { " oriented" } else { "" }
            ));
        }
        lines.push(format!("{name}: {}", decodes.join(", ")));
    }
    let mut omni = common::muse_spark_audio_spec();
    omni.image.exif_transpose = true;
    assert!(ProcessorSpec::MuseSparkOmni(omni).exif_oriented());
    assert_eq!(
        lines,
        [
            "deepseek-v4.1-flash: 48x56, 48x56, 56x48 oriented",
            "gemma-4-12B: 56x48 oriented, 56x48 oriented, 56x48 oriented",
            "gemma-4-31B-it: 56x48 oriented, 56x48 oriented, 56x48 oriented",
            "glm-5.3-flash: 56x48 oriented, 56x48 oriented, 56x48 oriented",
            "hy4: 56x48 oriented, 56x48 oriented, 56x48 oriented",
            "inkling-2-mini: 48x56, refused, refused",
            "inkling-small: 48x56, 48x56, 56x48 oriented",
            "kimi-k2.5: 48x56, 48x56, 56x48 oriented",
            "kimi-k3: 48x56, 48x56, 56x48 oriented",
            "llama-4-scout: 56x48 oriented, 56x48 oriented, 56x48 oriented",
            "llava-1.5: 56x48 oriented, 56x48 oriented, 56x48 oriented",
            "llava-v1.6-mistral-7b: 56x48 oriented, 56x48 oriented, 56x48 oriented",
            "minimax-m3: 56x48 oriented, refused, refused",
            "mistral-large-4: 48x56, 48x56, 56x48 oriented",
            "nemotron-3-nano-omni: 56x48 oriented, 56x48 oriented, 56x48 oriented",
            "nemotron-3.5-super-vl: 56x48 oriented, 48x56, 56x48 oriented",
            "phi-3.5-vision: 56x48 oriented, 56x48 oriented, 56x48 oriented",
            "qwen2-vl: 56x48 oriented, 48x56, 56x48 oriented",
            "qwen3-omni: 56x48 oriented, 48x56, 56x48 oriented",
            "step-3.7-flash: 56x48 oriented, 56x48 oriented, 56x48 oriented",
            "step3: 56x48 oriented, 56x48 oriented, 56x48 oriented",
            "muse-spark: 48x56, 48x56, 56x48 oriented",
        ]
    );
}
