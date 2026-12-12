// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Each registry entry against its family: the reference prompts of the
//! parity tables for images, and the processor's own reading of a prompt for
//! the image, video and audio specs that no table covers.

mod common;

use std::path::Path;

use dynamo_multimodal::image::decode::DecodeLimits;
use dynamo_multimodal::models::glm5_next::Glm5NextImageSpec;
use dynamo_multimodal::processor::{DecodedMedia, MediaMetadata, Modality};
use dynamo_multimodal::registry::{
    Marker, ModalityEntry, ProcessorSpec, build_processor, spec_from_model_dir,
};

/// In each parity case, the reference prompt holds the image entry's marker
/// once per image. The layout of each table's first case finds no image once
/// the markers are gone. An image decodes to RGBA only when the entry reads
/// alpha.
#[test]
fn image_entries_mark_the_reference_prompts() {
    for path in common::tables() {
        let table = common::read_json(&path);
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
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
            let entry = spec
                .entry(Modality::Image)
                .unwrap_or_else(|error| panic!("{label}: {error}"));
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
            let marked: Vec<i32> = input_ids.iter().copied().filter(|&id| marks(id)).collect();
            assert_eq!(marked, expected, "{label}");

            let family = build_processor(spec).unwrap();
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
            for media in &media {
                let is_rgba = matches!(media, DecodedMedia::ImageRgba { .. });
                assert!(
                    !is_rgba || entry.reads_alpha,
                    "{label}: an image decodes to RGBA"
                );
                rgba |= is_rgba;
            }
            if std::mem::replace(&mut laid_out, true) {
                continue;
            }
            let unmarked: Vec<i32> = input_ids.iter().copied().filter(|&id| !marks(id)).collect();
            let text = common::KimiK3Text::from_table(&table["text_table"]);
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
                    let items = family.process_items(&input_ids, &media).unwrap();
                    family.layout_with_text(ids, &items, &text).map(drop)
                }
            };
            layout(&input_ids).unwrap_or_else(|error| panic!("{label}: {error}"));
            assert!(
                layout(&unmarked).is_err(),
                "{label}: a layout without markers"
            );
        }
        assert!(laid_out, "{name}: no case decodes");
        assert_eq!(
            rgba, reads_alpha,
            "{name}: reads_alpha and the decoded images"
        );
    }
}

/// Each entry of a spec marks what its processor reads as that modality, and
/// the spec has an entry for each modality that its processor takes.
#[test]
fn entries_mark_what_the_processor_reads() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let glm = common::read_json(&fixtures.join("glm5_next_video/short_clip/case.json"));
    let glm: Glm5NextImageSpec = serde_json::from_value(glm["spec"].clone()).unwrap();
    let muse_image = common::muse_spark_fixture("cases.json")["spec"].clone();
    let muse_image = serde_json::from_value(muse_image).unwrap();
    let specs = [
        (
            "qwen3_5",
            spec_from_model_dir(&fixtures.join("qwen3_vl_video/models/qwen3_5")).unwrap(),
        ),
        ("glm5_next video", ProcessorSpec::Glm5NextImage(glm)),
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
            let takes = family.capabilities().supports(modality);
            assert_eq!(entry.is_ok(), takes, "{label} {modality:?}");
            let Ok(
                entry @ ModalityEntry {
                    marker: Marker::Id(id),
                    ..
                },
            ) = entry
            else {
                continue;
            };
            assert_eq!(
                family.placeholder_modalities(&[id]).unwrap(),
                [modality],
                "{label}"
            );
            entries.push(format!("{label} {modality:?}: {entry:?}"));
        }
    }
    assert_eq!(
        entries,
        [
            "qwen3_5 Image: ModalityEntry { marker: Id(248056), reads_alpha: false, sample_rate: None }",
            "qwen3_5 Video: ModalityEntry { marker: Id(248057), reads_alpha: false, sample_rate: None }",
            "glm5_next video Image: ModalityEntry { marker: Id(154854), reads_alpha: false, sample_rate: None }",
            "glm5_next video Video: ModalityEntry { marker: Id(154855), reads_alpha: false, sample_rate: None }",
            "muse_spark Image: ModalityEntry { marker: Id(200092), reads_alpha: false, sample_rate: None }",
            "muse_spark_omni Image: ModalityEntry { marker: Id(200092), reads_alpha: false, sample_rate: None }",
            "muse_spark_omni Video: ModalityEntry { marker: Id(200091), reads_alpha: false, sample_rate: None }",
            "muse_spark_omni Audio: ModalityEntry { marker: Id(200038), reads_alpha: false, sample_rate: Some(24000) }",
        ]
    );

    let muse =
        build_processor(ProcessorSpec::MuseSparkOmni(common::muse_spark_audio_spec())).unwrap();
    let clip = |sample_rate: u32| DecodedMedia::Audio {
        samples: vec![0.0; sample_rate as usize],
        sample_rate,
        channels: 1,
    };
    muse.process_item(&clip(24_000)).unwrap();
    assert!(muse.process_item(&clip(16_000)).is_err());
}

/// Qwen3-ASR reads its marker as audio, and takes audio at the entry's rate
/// alone.
#[cfg(feature = "audio")]
#[test]
fn qwen3_asr_entry_marks_what_its_layout_reads() {
    let spec: ProcessorSpec = serde_json::from_value(serde_json::json!({
        "family": "qwen3_asr", "audio_token_id": 2, "audio_start_id": 1, "audio_end_id": 3
    }))
    .unwrap();
    let entry = spec.entry(Modality::Audio).unwrap();
    assert_eq!(
        (entry.marker, entry.sample_rate),
        (Marker::Id(2), Some(16_000))
    );
    assert!(spec.entry(Modality::Image).is_err());
    let family = build_processor(spec).unwrap();
    let audio = MediaMetadata::Audio {
        num_samples: 16_000,
        sample_rate: 16_000,
    };
    family.layout_from_metadata(&[1, 2, 3], &[audio]).unwrap();
    assert!(family.layout_from_metadata(&[1, 3], &[audio]).is_err());
    let clip = |sample_rate: u32| DecodedMedia::Audio {
        samples: vec![0.0; sample_rate as usize],
        sample_rate,
        channels: 1,
    };
    family.process_item(&clip(16_000)).unwrap();
    assert!(family.process_item(&clip(24_000)).is_err());
}
