// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Muse Spark Omni parity with SGLang's Python CPU path, bit for bit:
//! `tests/fixtures/muse_spark/generate.py` records `cases.json` (corpus
//! images and two drawn images through `process_mm_data_async`) and
//! `sizes.json` (`find_resize_target` over a size sweep).

mod common;

use std::path::Path;

use dynamo_multimodal::image::decode::DecodeLimits;
use dynamo_multimodal::models::muse_spark::{MuseSparkProcessor, MuseSparkSpec};
use dynamo_multimodal::processor::{DecodedMedia, MediaMetadata, MmFamilyProcessor, TensorData};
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
/// test fails when one starts to pass. The decode table has the same gap.
const KNOWN_GAPS: [(&str, &str); 1] = [(
    "gray16",
    "the crate rejects 16-bit samples, which Pillow's convert(\"RGB\") clips",
)];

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

/// The checkpoint's files, with `tokenizer.json` cut to its added tokens.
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
    for (file, value) in files {
        std::fs::write(dir.join(file), value.to_string()).unwrap();
    }
    dir
}

/// The nested `processor_config.json` the checkpoint ships, and a flat
/// `preprocessor_config.json` beside it, which the resolver reads first.
#[test]
fn checkpoint_resolves_to_the_recorded_spec() {
    let recorded: MuseSparkSpec =
        serde_json::from_value(fixture("cases.json")["spec"].clone()).unwrap();
    for flat in [false, true] {
        // SGLang's minimum, written out, resolves like an absent one.
        let dir = checkpoint_dir(&format!("spec-{flat}"), |c| {
            c["processor_config"]["image_processor"]["min_image_tokens"] = json!(1)
        });
        if flat {
            let knobs = &fixture("cases.json")["checkpoint"]["processor_config"]["image_processor"];
            std::fs::write(dir.join("preprocessor_config.json"), knobs.to_string()).unwrap();
        }
        let resolved = spec_from_model_dir(&dir);
        std::fs::remove_dir_all(&dir).unwrap();
        let ProcessorSpec::MuseSpark(spec) = resolved.unwrap() else {
            panic!("expected a Muse Spark spec");
        };
        assert_eq!(spec, recorded, "flat: {flat}");
    }
}

/// A knob SGLang ignores must hold the value SGLang applies, and the
/// `<|patch|>` id must be the config's `image_token_id`.
#[test]
fn checkpoint_drift_is_refused() {
    let refused = |name: &str, edit: fn(&mut Value)| {
        let dir = checkpoint_dir(name, edit);
        let resolved = spec_from_model_dir(&dir);
        std::fs::remove_dir_all(&dir).unwrap();
        resolved.err().unwrap()
    };
    for (name, edit) in [
        (
            "max",
            (|c: &mut Value| {
                c["processor_config"]["image_processor"]["max_image_tokens"] = json!(2048)
            }) as fn(&mut Value),
        ),
        ("resample", |c| {
            c["processor_config"]["image_processor"]["resample"] = json!(3)
        }),
        ("mean", |c| {
            c["processor_config"]["image_processor"]["image_mean"] = json!([0.48, 0.45, 0.4])
        }),
        ("patch", |c| {
            c["processor_config"]["image_processor"]["patch_size"] = json!(16)
        }),
        ("unknown", |c| {
            c["processor_config"]["image_processor"]["min_pixels"] = json!(3136)
        }),
        ("min", |c| {
            c["processor_config"]["image_processor"]["min_image_tokens"] = json!(2)
        }),
    ] {
        assert!(
            matches!(refused(name, edit), MmError::Unsupported { .. }),
            "{name}"
        );
    }
    let error = refused("token", |c| c["config"]["image_token_id"] = json!(200091));
    assert!(matches!(error, MmError::InvalidInput { .. }), "{error}");
}
