// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What the integration tests share: fixture paths, the generators' noise
//! media, digests in the fixtures' byte order, and the per-item counts of a
//! token layout.

// Each test binary compiles this module and uses a part of it.
#![allow(dead_code)]

use std::path::{Path, PathBuf};

use dynamo_multimodal::models::muse_spark::{MuseSparkAudioSpec, MuseSparkOmniSpec};
use dynamo_multimodal::models::nemotron_vl::NemotronVlSpec;
use dynamo_multimodal::processor::{ExpansionPart, Segment, TextEncoder, TokenLayout};
use dynamo_multimodal::registry::ProcessorSpec;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

pub fn mm_parity() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mm_parity")
}

pub fn image(name: &str) -> Vec<u8> {
    let path = mm_parity().join("images").join(name);
    std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

/// A model table, by file name.
pub fn table(name: &str) -> Value {
    read_json(&mm_parity().join(name))
}

/// The decode stage tables, which hold Pillow's output and the crate's own.
pub const DECODE_TABLES: [&str; 4] = [
    "decode.json",
    "decode_crate.json",
    "decode_channels.json",
    "decode_channels_crate.json",
];

/// Every `*.json` in `mm_parity` but the decode stage tables.
pub fn tables() -> Vec<PathBuf> {
    let mut tables: Vec<PathBuf> = (std::fs::read_dir(mm_parity()).unwrap())
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
        .filter(|path| !DECODE_TABLES.iter().any(|name| path.ends_with(name)))
        .collect();
    tables.sort();
    tables
}

/// The spec of a table case: `spec_shared`, which holds the spec fields every
/// case has, under the case's own fields.
pub fn case_spec(table: &Value, case: &Value) -> Value {
    let mut spec = table.get("spec_shared").cloned().unwrap_or(json!({}));
    (spec.as_object_mut().unwrap()).extend(case["spec"].as_object().unwrap().clone());
    if spec["family"] == "nemotron_vl" {
        nemotron_vl_spec(&spec)
    } else {
        spec
    }
}

pub fn muse_spark_fixture(name: &str) -> Value {
    read_json(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/muse_spark")
            .join(name),
    )
}

/// The checkpoint's video values, as `generate_video.py` sets them.
pub fn muse_spark_video_spec() -> MuseSparkOmniSpec {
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

/// [`muse_spark_video_spec`] with the checkpoint's audio values, as `audio.json` records them.
pub fn muse_spark_audio_spec() -> MuseSparkOmniSpec {
    let audio = muse_spark_fixture("audio.json");
    let id = |key: &str| i32::try_from(audio["ids"][key].as_i64().unwrap()).unwrap();
    MuseSparkOmniSpec {
        audio: Some(MuseSparkAudioSpec {
            audio_token_id: id("audio"),
            audio_start_token_id: id("audio_start"),
            audio_end_token_id: id("audio_end"),
            samples_per_token: u32::try_from(audio["samples_per_token"].as_u64().unwrap()).unwrap(),
        }),
        ..muse_spark_video_spec()
    }
}

pub fn read_json(path: &Path) -> Value {
    let text =
        std::fs::read_to_string(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

/// A Nemotron VL fixture spec with its `sizing` provenance key replaced by the
/// rule fields of that profile. `hf` also sets the video `pruning_rate` to 0,
/// because the HF processor writes every token.
pub fn nemotron_vl_spec(spec: &Value) -> Value {
    let mut spec = spec.clone();
    let Some(sizing) = spec.as_object_mut().and_then(|spec| spec.remove("sizing")) else {
        return spec;
    };
    let (tile_rule, request_budget, video) = match sizing.as_str() {
        Some("hf") => (
            "closest_patch",
            "per_image",
            json!({"pruning_rate": 0.0, "missing_fps": "omit", "prompt": "split_spans"}),
        ),
        Some("sglang") => (
            "native_round",
            "text_aware",
            json!({"pruned_tokens": "spread", "missing_fps": "zero", "prompt": "split_spans"}),
        ),
        Some("vllm") => (
            "closest_patch",
            "strict",
            json!({"pruned_tokens": "first_group", "missing_fps": "refuse", "prompt": "inline_replacement"}),
        ),
        _ => panic!("unknown sizing {sizing}"),
    };
    spec["tile_rule"] = tile_rule.into();
    spec["request_budget"] = request_budget.into();
    if let (Some(fields), Value::Object(video)) =
        (spec.get_mut("video").and_then(Value::as_object_mut), video)
    {
        fields.extend(video);
    }
    spec
}

/// [`nemotron_vl_spec`] parsed by the registry, which removes the `family` tag.
pub fn parse_nemotron_vl_spec(spec: &Value) -> NemotronVlSpec {
    match serde_json::from_value(nemotron_vl_spec(spec)).unwrap() {
        ProcessorSpec::NemotronVl(spec) => spec,
        other => panic!("{other:?}"),
    }
}

/// The generators' `noise`: byte `i` is `(((i + seed) * 2654435761) >> 20) & 255`.
pub fn noise(len: usize, seed: u64) -> Vec<u8> {
    (0..len as u64)
        .map(|i| ((i + seed).wrapping_mul(2_654_435_761) >> 20) as u8)
        .collect()
}

pub fn digest(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}

pub fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// SHA-256 of little-endian words, as the fixtures hash `f32` features, `i32`
/// ids, `i64` positions and bfloat16 bits (`u16`).
pub fn sha256_le<const N: usize>(words: impl IntoIterator<Item = [u8; N]>) -> String {
    sha256(&words.into_iter().flatten().collect::<Vec<u8>>())
}

/// Per media item, in prompt order: the `Feature` positions (what
/// `apply_layout` takes) and the `Literal` ids of its expansion.
pub fn layout_counts(layout: &TokenLayout) -> Vec<(usize, usize)> {
    (layout.segments.iter())
        .filter_map(|segment| match segment {
            Segment::Media { expansion, .. } => Some(expansion.iter().fold(
                (0, 0),
                |(features, literals), part| match part {
                    ExpansionPart::Feature { n, .. } => (features + n, literals),
                    ExpansionPart::Literal(ids) | ExpansionPart::Embedded(ids) => {
                        (features, literals + ids.len())
                    }
                    _ => panic!("an expansion part this helper does not count"),
                },
            )),
            Segment::Text(_) => None,
        })
        .collect()
}

/// The Kimi-K3 tokenizer on the text its image expansion prints, from a
/// `text_table`: the ids of the markers, `image `, `x`, and every 1 to 3 digit
/// string. The tokenizer splits a number into groups of 3 digits from the
/// left; `families/kimi_k3.py` checks that rule over 60000 sizes.
#[derive(Default, serde::Deserialize)]
pub struct KimiK3Text {
    begin: Vec<i32>,
    by: Vec<i32>,
    content: Vec<i32>,
    end: Vec<i32>,
    digits: Vec<i32>,
}

impl KimiK3Text {
    pub fn from_table(table: &Value) -> Self {
        serde_json::from_value::<Option<Self>>(table.clone())
            .unwrap()
            .unwrap_or_default()
    }

    fn number(&self, number: &str) -> Vec<i32> {
        (number.as_bytes().chunks(3))
            .map(|group| {
                let value: usize = std::str::from_utf8(group).unwrap().parse().unwrap();
                self.digits[[0, 10, 110][group.len() - 1] + value]
            })
            .collect()
    }
}

impl TextEncoder for KimiK3Text {
    fn encode(&self, text: &str) -> dynamo_multimodal::Result<Vec<i32>> {
        match text {
            "<|media_begin|>" => return Ok(self.begin[..1].to_vec()),
            "<|media_content|>" => return Ok(self.content.clone()),
            "<|media_end|>" => return Ok(self.end.clone()),
            _ => {}
        }
        let size = (text.strip_prefix("<|media_begin|>image "))
            .and_then(|size| size.strip_suffix("<|media_content|>"))
            .and_then(|size| size.split_once('x'));
        let Some((width, height)) = size else {
            panic!("no ids for {text:?}");
        };
        Ok([
            self.begin.clone(),
            self.number(width),
            self.by.clone(),
            self.number(height),
            self.content.clone(),
        ]
        .concat())
    }
}
