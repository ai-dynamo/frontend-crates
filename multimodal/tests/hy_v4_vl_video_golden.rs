// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! HY4-VL video golden replay: each stage must hash as the fixtures
//! `tests/fixtures/hy_v4_vl_video/generate.py` records from HF's
//! `HYV4VLProcessor` and `HYV4VLModel.get_rope_index`. The `hy4` and
//! `hy4_flash` cases resolve their spec with `spec_from_model_dir`. A resized
//! video's frames are pinned on their own, so a mismatch names the stage.

use dynamo_multimodal::image::resize::{Resample, resize_rgb};
use dynamo_multimodal::models::hy_v4_vl::{HyV4VlProcessor, HyV4VlSpec};
use dynamo_multimodal::processor::{
    DecodedMedia, MediaMetadata, Modality, PositionOutput, ProcessedItem, TensorData,
};
use dynamo_multimodal::registry::{ProcessorSpec, build_processor, spec_from_model_dir};
use dynamo_multimodal::token_layout;

const CASES: [&str; 5] = [
    "downscale_4f",
    "video_image_video",
    "hy4_video",
    "hy4_image_video",
    "hy4_flash_budget_4f",
];

#[derive(serde::Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
enum Media {
    Image {
        shape: [usize; 2],
        seed: u64,
    },
    /// `resized_blake3` is absent when the frames keep their size.
    Video {
        shape: [usize; 3],
        seed: u64,
        resized_blake3: Option<String>,
    },
}

#[derive(serde::Deserialize)]
struct Case {
    spec: Option<HyV4VlSpec>,
    model_dir: Option<String>,
    media: Vec<Media>,
    prompt_ids: Vec<i32>,
    input_ids: Vec<i32>,
    image_grids: Vec<Vec<i64>>,
    video_grids: Vec<Vec<i64>>,
    mrope_delta: i64,
    pixel_values_blake3: Option<String>,
    pixel_values_videos_blake3: String,
    mrope_blake3: String,
}

/// The generator's `noise`: byte `i` is `(((i + seed) * 2654435761) >> 20) & 255`.
fn noise(len: usize, seed: u64) -> Vec<u8> {
    (0..len as u64)
        .map(|i| ((i + seed).wrapping_mul(2_654_435_761) >> 20) as u8)
        .collect()
}

fn digest(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}

/// The items of `modality`: their grids, and the blake3 of their f32 features.
fn features(items: &[ProcessedItem], modality: Modality) -> (Vec<Vec<i64>>, String) {
    let name = match modality {
        Modality::Video => "video_grid_thw",
        _ => "image_grid_thw",
    };
    let (mut grids, mut bytes) = (Vec::new(), Vec::new());
    for item in items.iter().filter(|item| item.modality == modality) {
        let [(aux, grid)] = item.aux.as_slice() else {
            panic!("one aux tensor");
        };
        let (TensorData::F32(values), TensorData::I64(thw)) = (&item.feature.data, &grid.data)
        else {
            panic!("feature or grid dtype");
        };
        assert_eq!((aux.as_str(), grid.shape.as_slice()), (name, &[3][..]));
        let rows = thw.iter().product::<i64>() as usize;
        assert_eq!(
            (item.feature.shape.as_slice(), values.len()),
            (&[rows, 768][..], rows * 768)
        );
        grids.push(thw.clone());
        bytes.extend(values.iter().flat_map(|v| v.to_le_bytes()));
    }
    (grids, digest(&bytes))
}

#[test]
fn video_pipeline_matches_golden_fixtures() {
    let root =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hy_v4_vl_video");
    for name in CASES {
        let json = std::fs::read(root.join(name).join("case.json")).unwrap();
        let case: Case = serde_json::from_slice(&json).unwrap();
        let spec = match (case.spec, &case.model_dir) {
            (Some(spec), None) => spec,
            (None, Some(dir)) => match spec_from_model_dir(&root.join(dir)).unwrap() {
                ProcessorSpec::HyV4Vl(spec) => spec,
                _ => panic!("{name}: expected an HY4-VL spec"),
            },
            _ => panic!("{name}: needs one of spec and model_dir"),
        };
        let sizing = HyV4VlProcessor::new(spec.clone()).unwrap();
        let resample = Resample::from(spec.video.as_ref().unwrap().resample);
        let family = build_processor(ProcessorSpec::HyV4Vl(spec)).unwrap();

        let mut items = Vec::new();
        let mut metadata = Vec::new();
        for media in &case.media {
            let (decoded, meta) = match media {
                Media::Image {
                    shape: [h, w],
                    seed,
                } => (
                    DecodedMedia::Image {
                        rgb: noise(h * w * 3, *seed),
                        height: *h,
                        width: *w,
                    },
                    MediaMetadata::Image {
                        width: *w as u32,
                        height: *h as u32,
                    },
                ),
                Media::Video {
                    shape: [t, h, w],
                    seed,
                    resized_blake3,
                } => {
                    let (t, h, w) = (*t, *h, *w);
                    let rgb = noise(t * h * w * 3, *seed);
                    let (th, tw) = sizing.video_frame_size(h, w, t).unwrap();
                    match resized_blake3 {
                        Some(want) => {
                            let frames: Vec<u8> = (rgb.chunks_exact(h * w * 3))
                                .flat_map(|frame| resize_rgb(frame, h, w, th, tw, resample))
                                .collect();
                            assert_eq!(&digest(&frames), want, "{name}: resized frames");
                        }
                        None => assert_eq!((th, tw), (h, w), "{name}: frame size"),
                    }
                    let video = DecodedMedia::Video {
                        rgb,
                        height: h,
                        width: w,
                        frame_indices: (0..t as u64).collect(),
                        fps: 1.0,
                    };
                    let meta = MediaMetadata::Video {
                        width: w as u32,
                        height: h as u32,
                        num_frames: t as u32,
                    };
                    (video, meta)
                }
            };
            items.push(
                family
                    .process_item(&decoded)
                    .unwrap_or_else(|e| panic!("{name}: {e}")),
            );
            metadata.push(meta);
        }
        let (image_grids, pixel_values) = features(&items, Modality::Image);
        assert_eq!(image_grids, case.image_grids, "{name}: image_grid_thw");
        if let Some(want) = &case.pixel_values_blake3 {
            assert_eq!(&pixel_values, want, "{name}: pixel_values");
        }
        let (video_grids, pixel_values_videos) = features(&items, Modality::Video);
        assert_eq!(video_grids, case.video_grids, "{name}: video_grid_thw");
        assert_eq!(
            pixel_values_videos, case.pixel_values_videos_blake3,
            "{name}: pixel_values_videos"
        );

        let layout = family.layout(&case.prompt_ids, &items).unwrap();
        let counts: Vec<usize> = items.iter().map(|item| item.feature_token_count).collect();
        let expanded = token_layout::apply_layout(&case.prompt_ids, &layout, &counts, usize::MAX)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(expanded.input_ids, case.input_ids, "{name}: input_ids");
        let counted: Vec<usize> = (metadata.iter())
            .map(|meta| family.num_media_tokens(meta).unwrap())
            .collect();
        assert_eq!(counted, counts, "{name}: num_media_tokens");
        let pixel_free = family
            .layout_from_metadata(&case.prompt_ids, &metadata)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let from_metadata =
            token_layout::apply_layout(&case.prompt_ids, &pixel_free, &counted, usize::MAX)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(
            (
                &from_metadata.input_ids,
                &from_metadata.offsets,
                &from_metadata.feature_ranges
            ),
            (
                &expanded.input_ids,
                &expanded.offsets,
                &expanded.feature_ranges
            ),
            "{name}: layout_from_metadata"
        );

        let PositionOutput::MRope { positions, delta } = family
            .positions_with_features(
                expanded.input_ids.len(),
                &expanded.offsets,
                &expanded.feature_ranges,
                &items,
            )
            .unwrap()
        else {
            panic!("{name}: expected M-RoPE");
        };
        let mrope: Vec<u8> = positions.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(digest(&mrope), case.mrope_blake3, "{name}: mrope");
        assert_eq!(delta, case.mrope_delta, "{name}: mrope delta");
    }
}
