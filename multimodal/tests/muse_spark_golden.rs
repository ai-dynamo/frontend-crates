// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Muse Spark Omni parity with SGLang's Python CPU path, bit for bit:
//! `tests/fixtures/muse_spark/generate.py` records `cases.json` (corpus
//! images and two drawn images through `process_mm_data_async`) and
//! `sizes.json` (`find_resize_target` over a size sweep).
//! `generate_video.py` records `video.json` (`_video_frames` and
//! `preprocess_video` over drawn frames), and `generate_audio.py` records
//! `audio.json` (`preprocess_audio` over drawn PCM, and the audio placeholder
//! expansion and feature runs over token ids).

mod common;

use std::collections::VecDeque;
use std::path::Path;

use dynamo_multimodal::image::decode::DecodeLimits;
use dynamo_multimodal::models::muse_spark::{
    MuseSparkAudioSpec, MuseSparkOmniSpec, MuseSparkProcessor, MuseSparkSpec,
};
use dynamo_multimodal::processor::{
    DecodedMedia, Geometry, MediaMetadata, MmFamilyProcessor, Modality, TensorData, TextEncoder,
};
use dynamo_multimodal::registry::{ProcessorSpec, processor_from_spec, spec_from_model_dir};
use dynamo_multimodal::{MmError, token_layout};
use serde_json::{Value, json};

fn fixture(name: &str) -> Value {
    common::read_json(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/muse_spark")
            .join(name),
    )
}

/// Cases that SGLang serves and the crate refuses with `InvalidInput`; the
/// test fails when one starts to pass.
const KNOWN_GAPS: [(&str, &str); 0] = [];

#[test]
fn cases_match_sglang_cpu_path() {
    let fixture = fixture("cases.json");
    let family = processor_from_spec(&fixture["spec"].to_string()).unwrap();
    let failures: Vec<String> = (fixture["cases"].as_array().unwrap().iter())
        .filter_map(|case| {
            let name = case["name"].as_str().unwrap();
            let gap = KNOWN_GAPS.iter().find(|(gap, _)| *gap == name);
            match (replay(family.as_ref(), case), case.get("expected"), gap) {
                (Err(MmError::InvalidInput { .. }), Some(_), Some(_)) => None,
                (outcome, _, Some((_, reason))) => Some(format!(
                    "{name}: known gap ({reason}), but the crate gives {outcome:?}"
                )),
                (Ok(actual), Some(expected), None) if actual == *expected => None,
                (Ok(actual), Some(expected), None) => {
                    Some(format!("{name}: rust {actual} != python {expected}"))
                }
                (Ok(_), None, None) => {
                    Some(format!("{name}: SGLang refuses it: {}", case["error"]))
                }
                (Err(error), Some(_), None) => Some(format!("{name}: {error}")),
                (Err(_), None, None) => None,
            }
        })
        .collect();
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

/// The fields `generate.py` records, computed through the public API.
fn replay(family: &dyn MmFamilyProcessor, case: &Value) -> dynamo_multimodal::Result<Value> {
    let input_ids: Vec<i32> = (case["input_ids"].as_array().unwrap().iter())
        .map(|id| id.as_i64().unwrap() as i32)
        .collect();
    let mut media = Vec::new();
    for name in case["images"].as_array().into_iter().flatten() {
        media.push(family.decode_image(
            &common::image(name.as_str().unwrap()),
            &DecodeLimits::default(),
        )?);
    }
    media.extend(case["draw"].as_array().into_iter().flatten().map(draw));
    let items = family.process_items(&input_ids, &media)?;
    let layout = family.layout(&input_ids, &items)?;
    let tokens: Vec<usize> = items.iter().map(|item| item.feature_token_count).collect();
    let expanded = token_layout::apply_layout(&input_ids, &layout, &tokens, usize::MAX)?;
    Ok(json!({
        "num_input_ids": expanded.input_ids.len(),
        "input_ids_sha256": common::sha256_le(expanded.input_ids.iter().map(|id| id.to_le_bytes())),
        // SGLang's offsets are the <|patch|> run, without the start and end ids.
        "offsets": (expanded.feature_ranges.iter())
            .map(|ranges| {
                assert_eq!(ranges.len(), 1);
                [ranges[0].start, ranges[0].end - 1]
            })
            .collect::<Vec<_>>(),
        "feature_shapes": items.iter().map(|item| &item.feature.shape).collect::<Vec<_>>(),
        "feature_dtypes": (items.iter())
            .map(|item| match item.feature.data {
                TensorData::F32(_) => "float32",
                _ => "other",
            })
            .collect::<Vec<_>>(),
        "feature_sha256": (items.iter())
            .map(|item| {
                let TensorData::F32(values) = &item.feature.data else {
                    panic!("features are f32");
                };
                common::sha256_le(values.iter().map(|v| v.to_le_bytes()))
            })
            .collect::<Vec<_>>(),
        "token_counts": tokens,
    }))
}

/// `corpus.py::draw` for `rgb`: integer noise.
fn draw(recipe: &Value) -> DecodedMedia {
    let size = |key: &str| recipe[key].as_u64().unwrap() as usize;
    assert_eq!(recipe["kind"], "rgb");
    let (width, height, seed) = (size("width"), size("height"), size("seed") as u64);
    let rgb = (0..(height * width * 3) as u64)
        .map(|i| {
            let v = i
                .wrapping_add(seed.wrapping_mul(0x9E37_79B9))
                .wrapping_mul(2_654_435_761);
            ((v & 0xFFFF_FFFF) >> 24) as u8
        })
        .collect();
    DecodedMedia::Image { rgb, height, width }
}

/// `[width, height, target_width, target_height, tokens]` of SGLang's
/// `find_resize_target`, the least-distance fallback included.
#[test]
fn grids_match_find_resize_target_over_a_size_sweep() {
    let sizes = fixture("sizes.json");
    let spec: MuseSparkSpec = serde_json::from_value(sizes["spec"].clone()).unwrap();
    let family = MuseSparkProcessor::new(spec).unwrap();
    let rows = sizes["rows"].as_array().unwrap();
    for row in rows {
        let [width, height, target_width, target_height, tokens] =
            core::array::from_fn(|i| row[i].as_u64().unwrap() as u32);
        let (grid_rows, grid_cols) = family.grid(width, height).unwrap();
        assert_eq!(
            (grid_cols * 28, grid_rows * 28, grid_rows * grid_cols),
            (target_width, target_height, tokens),
            "{width}x{height}"
        );
        let image = MediaMetadata::Image { width, height };
        assert_eq!(
            family.num_media_tokens(&image).unwrap(),
            tokens as usize + 2
        );
    }
    assert!(rows.len() > 2000, "{}", rows.len());
}

/// A spec written as a struct literal of its nine image fields.
#[test]
fn image_spec_builds_from_its_struct_literal() {
    let spec = MuseSparkSpec {
        image_token_id: 200092,
        image_start_token_id: 200080,
        image_end_token_id: 200081,
        patch_size: 14,
        merge_size: 2,
        min_image_tokens: 1,
        max_image_tokens: 4096,
        image_mean: [0.5; 3],
        image_std: [0.5; 3],
    };
    let Ok(ProcessorSpec::MuseSpark(recorded)) =
        serde_json::from_value(fixture("cases.json")["spec"].clone())
    else {
        panic!("an image spec is ProcessorSpec::MuseSpark");
    };
    assert_eq!(spec, recorded);
    assert!(MuseSparkProcessor::new(spec).is_ok());
}

/// The checkpoint's files, with `tokenizer.json` cut to its added tokens. A
/// file whose value an edit sets to null is not written.
fn checkpoint_dir(name: &str, edit: impl FnOnce(&mut Value)) -> std::path::PathBuf {
    let mut checkpoint = fixture("cases.json")["checkpoint"].clone();
    edit(&mut checkpoint);
    let dir = std::env::temp_dir().join(format!("mm-muse-spark-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let files = [
        ("config.json", checkpoint["config"].clone()),
        (
            "processor_config.json",
            checkpoint["processor_config"].clone(),
        ),
        (
            "tokenizer.json",
            json!({"added_tokens": checkpoint["added_tokens"]}),
        ),
    ];
    for (file, value) in files.into_iter().filter(|(_, value)| !value.is_null()) {
        std::fs::write(dir.join(file), value.to_string()).unwrap();
    }
    dir
}

fn resolve(name: &str, edit: fn(&mut Value)) -> dynamo_multimodal::Result<ProcessorSpec> {
    let dir = checkpoint_dir(name, edit);
    let resolved = spec_from_model_dir(&dir);
    std::fs::remove_dir_all(&dir).unwrap();
    resolved
}

/// SGLang reads `vision_config` and the tokenizer's ids, not the image
/// processor file, so a checkpoint without one, or with other knobs in it,
/// resolves to the same spec.
#[test]
fn checkpoint_resolves_to_the_recorded_spec() {
    let recorded: MuseSparkSpec =
        serde_json::from_value(fixture("cases.json")["spec"].clone()).unwrap();
    for (name, edit) in [
        ("shipped", (|_| {}) as fn(&mut Value)),
        ("knobs", |c| {
            c["processor_config"]["image_processor"]["max_image_tokens"] = json!(2048)
        }),
        ("no-file", |c| c["processor_config"] = Value::Null),
        // SGLang takes <|patch|> from the tokenizer, not this id.
        ("config-id", |c| c["config"]["image_token_id"] = json!(1)),
        // `MuseSparkVisionConfig` fills an omitted cell with 14 and 2.
        ("no-merge-size", |c| {
            (c["config"]["vision_config"].as_object_mut().unwrap()).remove("merge_size");
        }),
        ("no-patch-size", |c| {
            (c["config"]["vision_config"].as_object_mut().unwrap()).remove("patch_size");
        }),
        ("no-vision-config", |c| {
            c["config"].as_object_mut().unwrap().remove("vision_config");
        }),
    ] {
        let Ok(ProcessorSpec::MuseSpark(spec)) = resolve(name, edit) else {
            panic!("{name}: expected a Muse Spark spec");
        };
        assert_eq!(spec, recorded, "{name}");
    }
}

/// Nor does it read `preprocessor_config.json`, so a malformed one is ignored.
#[test]
fn checkpoint_ignores_a_preprocessor_file() {
    let dir = checkpoint_dir("preprocessor", |_| {});
    std::fs::write(dir.join("preprocessor_config.json"), "{").unwrap();
    let resolved = spec_from_model_dir(&dir);
    std::fs::remove_dir_all(&dir).unwrap();
    let Ok(ProcessorSpec::MuseSpark(spec)) = resolved else {
        panic!("expected a Muse Spark spec, got {resolved:?}");
    };
    let recorded: MuseSparkSpec =
        serde_json::from_value(fixture("cases.json")["spec"].clone()).unwrap();
    assert_eq!(spec, recorded);
}

/// SGLang cannot serve the checkpoint without them either.
#[test]
fn checkpoint_without_its_ids_is_refused() {
    let resolved = resolve("token", |c| {
        (c["added_tokens"].as_array_mut().unwrap())
            .retain(|token| token["content"] != "<|image_start|>")
    });
    assert!(matches!(resolved, Err(MmError::InvalidInput { .. })));
}

fn video_ids(c: &mut Value) {
    let tokens = c["added_tokens"].as_array_mut().unwrap();
    for (id, content) in [
        (200091, "<|video|>"),
        (200082, "<|vid_start|>"),
        (200083, "<|vid_end|>"),
        (200087, "<|vid_frame_separator|>"),
    ] {
        tokens.push(json!({"id": id, "content": content}));
    }
}

/// SGLang's video values: the checkpoint's `video_processor` entry, else
/// `PreprocessConfig`'s defaults. `fps` null or 0 keeps every frame.
#[test]
fn checkpoint_resolves_its_video_values() {
    fn shipped(c: &mut Value) {
        video_ids(c);
        c["processor_config"]["video_processor"] = json!({
            "fps": 2.0, "num_frames": 600, "max_video_frame_tokens": 256,
            "frame_timestamp_format": "Time: {timestamp:.2f}s"
        });
    }
    let video = |name: &str, edit: fn(&mut Value)| match resolve(name, edit) {
        Ok(ProcessorSpec::MuseSparkOmni(spec)) => spec.video,
        _ => panic!("{name}: expected a Muse Spark spec"),
    };
    assert_eq!(video("video", shipped), video_spec().video);
    let defaults = video("video-defaults", video_ids).unwrap();
    assert_eq!(
        (
            defaults.sampling_fps,
            defaults.max_frames,
            defaults.max_tokens_per_frame,
            defaults.timestamp_format.as_str(),
        ),
        (Some(2.0), 96, 144, "Time: {s:.1f}s")
    );
    for (name, edit) in [
        (
            "video-fps-null",
            (|c| {
                shipped(c);
                c["processor_config"]["video_processor"]["fps"] = Value::Null;
            }) as fn(&mut Value),
        ),
        ("video-fps-zero", |c| {
            shipped(c);
            c["processor_config"]["video_processor"]["fps"] = json!(0);
        }),
    ] {
        assert_eq!(video(name, edit).unwrap().sampling_fps, None, "{name}");
    }
}

/// A malformed video setting turns video off and leaves images on; a missing
/// one takes the default.
#[test]
fn checkpoint_with_malformed_video_settings_serves_images() {
    let recorded: MuseSparkSpec =
        serde_json::from_value(fixture("cases.json")["spec"].clone()).unwrap();
    let spec = |name: &str, resolved| match resolved {
        Ok(ProcessorSpec::MuseSpark(spec)) => spec,
        resolved => panic!("{name}: expected a Muse Spark spec, got {resolved:?}"),
    };
    for (name, edit) in [
        (
            "patch-temporal-null",
            (|c| {
                video_ids(c);
                c["config"]["vision_config"]["patch_temporal"] = Value::Null;
            }) as fn(&mut Value),
        ),
        ("video-entry-null", |c| {
            video_ids(c);
            c["processor_config"]["video_processor"] = Value::Null;
        }),
        ("video-entry-list", |c| {
            video_ids(c);
            c["processor_config"]["video_processor"] = json!([]);
        }),
    ] {
        assert_eq!(spec(name, resolve(name, edit)), recorded, "{name}");
    }
    let dir = checkpoint_dir("processor-invalid", video_ids);
    std::fs::write(dir.join("processor_config.json"), "{").unwrap();
    let resolved = spec_from_model_dir(&dir);
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(spec("processor-invalid", resolved), recorded);

    for (name, edit) in [
        (
            "no-processor-file",
            (|c| {
                video_ids(c);
                c["processor_config"] = Value::Null;
            }) as fn(&mut Value),
        ),
        ("no-patch-temporal", |c| {
            video_ids(c);
            (c["config"]["vision_config"].as_object_mut().unwrap()).remove("patch_temporal");
        }),
    ] {
        let Ok(ProcessorSpec::MuseSparkOmni(spec)) = resolve(name, edit) else {
            panic!("{name}: expected a Muse Spark spec with video");
        };
        let video = spec.video.unwrap();
        assert_eq!(
            (
                video.patch_temporal,
                video.sampling_fps,
                video.max_frames,
                video.max_tokens_per_frame,
                video.timestamp_format.as_str(),
            ),
            (2, Some(2.0), 96, 144, "Time: {s:.1f}s"),
            "{name}"
        );
    }
}

/// The three image ids that `tokenizer` resolves to.
fn ids_from_tokenizer(name: &str, tokenizer: Value) -> (i32, i32, i32) {
    let dir = checkpoint_dir(name, |_| {});
    std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).unwrap();
    let resolved = spec_from_model_dir(&dir);
    std::fs::remove_dir_all(&dir).unwrap();
    let Ok(ProcessorSpec::MuseSpark(spec)) = resolved else {
        panic!("{name}: expected a Muse Spark spec");
    };
    (
        spec.image_token_id,
        spec.image_start_token_id,
        spec.image_end_token_id,
    )
}

/// `convert_tokens_to_ids` also reads the base vocabulary.
#[test]
fn ids_resolve_from_the_base_vocabulary() {
    let tokenizer = json!({
        "added_tokens": [],
        "model": {
            "type": "WordLevel",
            "vocab": {"<unk>": 0, "<|patch|>": 1, "<|image_start|>": 2, "<|image_end|>": 3},
            "unk_token": "<unk>"
        }
    });
    assert_eq!(ids_from_tokenizer("vocab", tokenizer), (1, 2, 3));
}

/// `added_tokens` is optional in `tokenizer.json`.
#[test]
fn ids_resolve_without_added_tokens() {
    let tokenizer = json!({
        "model": {
            "type": "WordLevel",
            "vocab": {"<unk>": 0, "<|patch|>": 1, "<|image_start|>": 2, "<|image_end|>": 3},
            "unk_token": "<unk>"
        }
    });
    assert_eq!(ids_from_tokenizer("no-added", tokenizer), (1, 2, 3));
}

/// A Unigram vocabulary is a list, and a piece's id is its index.
#[test]
fn ids_resolve_from_a_unigram_vocabulary() {
    let tokenizer = json!({
        "added_tokens": [],
        "model": {
            "type": "Unigram",
            "unk_id": 0,
            "vocab": [
                ["<unk>", 0.0],
                ["<|patch|>", -1.0],
                ["<|image_start|>", -2.0],
                ["<|image_end|>", -3.0]
            ]
        }
    });
    assert_eq!(ids_from_tokenizer("unigram", tokenizer), (1, 2, 3));
}

/// The checkpoint's video values, as `generate_video.py` sets them.
fn video_spec() -> MuseSparkOmniSpec {
    let spec = serde_json::from_value(json!({
        "family": "muse_spark",
        "image_token_id": 200092, "image_start_token_id": 200080, "image_end_token_id": 200081,
        "patch_size": 14, "merge_size": 2, "min_image_tokens": 1, "max_image_tokens": 4096,
        "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
        "video": {
            "video_token_id": 200091, "video_start_token_id": 200082, "video_end_token_id": 200083,
            "frame_separator_token_id": 200087, "patch_temporal": 2, "sampling_fps": 2.0,
            "max_frames": 600, "max_tokens_per_frame": 256,
            "timestamp_format": "Time: {timestamp:.2f}s"
        }
    }));
    let Ok(ProcessorSpec::MuseSparkOmni(spec)) = spec else {
        panic!("a spec with video is ProcessorSpec::MuseSparkOmni");
    };
    spec
}

#[test]
fn video_spec_gives_the_video_token_id_in_its_facts() {
    let facts = ProcessorSpec::MuseSparkOmni(video_spec())
        .model_facts()
        .unwrap();
    assert_eq!(facts.token_ids.video, Some(200091));
}

/// `_video_frames` over decoder inputs: the frames to decode, the last one
/// repeated up to one clip.
#[test]
fn video_frames_match_sglang() {
    let video = video_spec().video.unwrap();
    for case in fixture("video.json")["indices"].as_array().unwrap() {
        let (total, fps) = (
            case["total"].as_u64().unwrap(),
            case["fps"].as_f64().unwrap(),
        );
        let frames = video.frame_indices(total, fps).unwrap();
        let expected: Vec<u64> = serde_json::from_value(case["frames"].clone()).unwrap();
        assert_eq!(frames, expected, "{total} frames at {fps} fps");
    }
}

/// The timestamp text a video's layout asks the host to encode.
struct Recorder(std::sync::Mutex<Vec<String>>);

impl TextEncoder for Recorder {
    fn encode(&self, text: &str) -> dynamo_multimodal::Result<Vec<i32>> {
        self.0.lock().unwrap().push(text.to_owned());
        Ok(vec![1, 2])
    }
}

#[test]
fn video_features_match_sglang() {
    let spec = video_spec();
    let sampler = spec.video.clone().unwrap();
    let family = MuseSparkProcessor::omni(spec).unwrap();
    for case in fixture("video.json")["videos"].as_array().unwrap() {
        let (total, fps) = (
            case["total"].as_u64().unwrap(),
            case["fps"].as_f64().unwrap(),
        );
        let (h, w) = (
            case["h"].as_u64().unwrap() as usize,
            case["w"].as_u64().unwrap() as usize,
        );
        let indices = sampler.frame_indices(total, fps).unwrap();
        // `generate_video.py`'s drawn frame `i` of a `total`-frame video.
        let rgb: Vec<u8> = (indices.iter())
            .flat_map(|&i| {
                (0..h).flat_map(move |y| {
                    (0..w).flat_map(move |x| {
                        (0..3).map(move |c| {
                            ((total + i * 7 + y as u64 * 3 + x as u64 * 5 + c * 11) % 256) as u8
                        })
                    })
                })
            })
            .collect();
        let media = DecodedMedia::Video {
            rgb,
            height: h,
            width: w,
            frame_indices: indices,
            fps,
        };
        let item = family.process_item(&media).unwrap();
        let TensorData::F32(values) = &item.feature.data else {
            panic!("float32 pixels");
        };
        let Some(Geometry::TimedGrid { grid, timestamps }) = &item.geometry else {
            panic!("a timed grid");
        };
        let text = Recorder(Default::default());
        let ids = [7, 200091, 8];
        let layout = family
            .layout_with_text(&ids, std::slice::from_ref(&item), &text)
            .unwrap();
        let expanded =
            token_layout::apply_layout(&ids, &layout, &[item.feature_token_count], usize::MAX)
                .unwrap();
        let clips = timestamps.len();
        let per_clip = (grid[1] * grid[2]) as usize;
        assert_eq!(
            json!({
                "shape": item.feature.shape,
                "sha256": common::sha256_le(values.iter().map(|v| v.to_le_bytes())),
                "patches_per_clip": per_clip,
                "timestamps": timestamps,
                "text": text.0.into_inner().unwrap(),
            }),
            json!({
                "shape": case["shape"],
                "sha256": case["sha256"],
                "patches_per_clip": case["patches_per_clip"],
                "timestamps": case["timestamps"],
                "text": case["text"],
            }),
            "{total} frames of {w}x{h}"
        );
        // <|vid_start|>, per clip a separator after the first, 2 timestamp ids
        // and the clip's run, then <|vid_end|>, between the prompt's 2 ids.
        assert_eq!(
            expanded.input_ids.len(),
            2 + 2 + clips * (2 + per_clip) + clips - 1
        );
        assert_eq!(expanded.feature_ranges[0].len(), clips);
    }
}

/// `video_spec` with the checkpoint's audio values, as `audio.json` records them.
fn audio_spec() -> MuseSparkOmniSpec {
    let audio = fixture("audio.json");
    let id = |key: &str| i32::try_from(audio["ids"][key].as_i64().unwrap()).unwrap();
    MuseSparkOmniSpec {
        audio: Some(MuseSparkAudioSpec {
            audio_token_id: id("audio"),
            audio_start_token_id: id("audio_start"),
            audio_end_token_id: id("audio_end"),
            samples_per_token: u32::try_from(audio["samples_per_token"].as_u64().unwrap()).unwrap(),
        }),
        ..video_spec()
    }
}

/// `preprocess_audio` over drawn PCM, and the audio spans that
/// `_process_pretokenized` expands and `_build_output` finds.
#[test]
fn audio_matches_sglang() {
    let fixture = fixture("audio.json");
    let samples_per_token = fixture["samples_per_token"].as_u64().unwrap();
    let family = MuseSparkProcessor::omni(audio_spec()).unwrap();
    for case in fixture["waveforms"].as_array().unwrap() {
        let channels = case["channels"].as_u64().unwrap() as usize;
        let frames = case["frames"].as_u64().unwrap() as usize;
        let samples = (0..frames)
            .flat_map(|n| (0..channels).map(move |c| (n * 7919 + c * 104_729) % 2001))
            .map(|v| (v as i64 - 1000) as f32 / 1000.0)
            .collect();
        let item = family
            .process_item(&DecodedMedia::Audio {
                samples,
                sample_rate: MuseSparkAudioSpec::SAMPLE_RATE,
                channels: channels as u16,
            })
            .unwrap();
        let TensorData::F32(values) = &item.feature.data else {
            panic!("audio is f32");
        };
        assert_eq!(
            json!({
                "tokens": item.feature_token_count,
                "shape": item.feature.shape,
                "sha256": common::sha256_le(values.iter().map(|v| v.to_le_bytes())),
            }),
            json!({"tokens": case["tokens"], "shape": case["shape"], "sha256": case["sha256"]}),
            "{channels} x {frames}"
        );
    }
    let image = MediaMetadata::Image {
        width: 56,
        height: 56,
    };
    assert_eq!(family.num_media_tokens(&image).unwrap(), 4 + 2);
    for case in fixture["prompts"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let ids: Vec<i32> = serde_json::from_value(case["input_ids"].clone()).unwrap();
        let mut audios: VecDeque<u64> = serde_json::from_value(case["audios"].clone()).unwrap();
        let expanded = (|| {
            let media: Vec<MediaMetadata> = (family.placeholder_modalities(&ids)?.iter())
                .map(|modality| match modality {
                    Modality::Audio => MediaMetadata::Audio {
                        num_samples: audios.pop_front().unwrap() * samples_per_token,
                        sample_rate: MuseSparkAudioSpec::SAMPLE_RATE,
                    },
                    _ => image,
                })
                .collect();
            let counts = (media.iter())
                .map(|item| Ok(family.num_media_tokens(item)? - 2))
                .collect::<dynamo_multimodal::Result<Vec<_>>>()?;
            let layout = family.layout_from_metadata(&ids, &media)?;
            token_layout::apply_layout(&ids, &layout, &counts, usize::MAX)
        })();
        match (expanded, case.get("expanded")) {
            (Ok(prompt), Some(want)) => {
                assert_eq!(json!(prompt.input_ids), *want, "{name}");
                let mut runs: Vec<[u32; 2]> = (prompt.feature_ranges.iter().flatten())
                    .map(|run| [run.start, run.end])
                    .collect();
                runs.sort_unstable();
                assert_eq!(json!(runs), case["runs"], "{name}");
            }
            (Err(MmError::InvalidInput { .. }), None) => {}
            (outcome, _) => panic!(
                "{name}: rust {:?}, python {case}",
                outcome.map(|prompt| prompt.input_ids)
            ),
        }
    }
}

/// SGLang's audio values: the tokenizer's three audio ids, and the product of
/// `audio_config.patch_sizes`, 1920 when omitted. A missing delimiter turns
/// audio off, as it does in SGLang.
#[test]
fn checkpoint_resolves_its_audio_values() {
    fn audio_ids(c: &mut Value) {
        let tokens = c["added_tokens"].as_array_mut().unwrap();
        for (id, content) in [
            (200038, "<|audio|>"),
            (201463, "<|soft_audio_start|>"),
            (201464, "<|soft_audio_end|>"),
        ] {
            tokens.push(json!({"id": id, "content": content}));
        }
    }
    let audio = |name: &str, edit: fn(&mut Value)| match resolve(name, edit) {
        Ok(ProcessorSpec::MuseSparkOmni(spec)) => spec.audio,
        Ok(ProcessorSpec::MuseSpark(_)) => None,
        _ => panic!("{name}: expected a Muse Spark spec"),
    };
    assert_eq!(audio("audio", audio_ids), audio_spec().audio);
    let sized = audio("audio-patch-sizes", |c| {
        audio_ids(c);
        c["config"]["audio_config"] = json!({"patch_sizes": [2, 3]});
    });
    assert_eq!(sized.unwrap().samples_per_token, 6);
    let delimiter = audio("audio-no-delimiter", |c| {
        audio_ids(c);
        (c["added_tokens"].as_array_mut().unwrap())
            .retain(|token| token["content"] != "<|soft_audio_end|>");
    });
    assert_eq!(delimiter, None);
}

/// A video or audio id set that the crate cannot use, with an id past i32 or
/// an id that repeats an image id, turns off only its own modality.
#[test]
fn unusable_video_or_audio_ids_leave_images_on() {
    let cases = fixture("cases.json");
    let recorded: MuseSparkSpec = serde_json::from_value(cases["spec"].clone()).unwrap();
    let audio = json!({
        "<|audio|>": 200038, "<|soft_audio_start|>": 201463, "<|soft_audio_end|>": 201464
    });
    let video = json!({
        "<|video|>": 200091, "<|vid_start|>": 200082, "<|vid_end|>": 200083,
        "<|vid_frame_separator|>": 200087
    });
    for (name, markers, marker, id) in [
        ("audio-past-i32", &audio, "<|audio|>", 2_147_483_648u32),
        ("audio-repeats-image", &audio, "<|audio|>", 200092),
        ("video-past-i32", &video, "<|video|>", 2_147_483_648),
        ("video-repeats-image", &video, "<|vid_start|>", 200080),
    ] {
        let mut vocab = markers.clone();
        vocab[marker] = json!(id);
        vocab["<unk>"] = json!(0);
        let tokenizer = json!({
            "added_tokens": cases["checkpoint"]["added_tokens"],
            "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"}
        });
        let dir = checkpoint_dir(name, |_| {});
        std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).unwrap();
        let resolved = spec_from_model_dir(&dir);
        std::fs::remove_dir_all(&dir).unwrap();
        let Ok(ProcessorSpec::MuseSpark(spec)) = resolved else {
            panic!("{name}: expected images alone, got {resolved:?}");
        };
        assert_eq!(spec, recorded, "{name}");
    }
}
