// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What the integration tests share: fixture paths, digests in the fixtures'
//! byte order, and the per-item counts of a token layout.

// Each test binary compiles this module and uses a part of it.
#![allow(dead_code)]

use std::path::{Path, PathBuf};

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
                    ExpansionPart::Literal(ids) => (features, literals + ids.len()),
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
