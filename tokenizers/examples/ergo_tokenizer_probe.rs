// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Metadata-only JSONL probe for comparing a local Ergo tokenizer with native SP.

use std::io::{self, BufRead};

use anyhow::Context as _;
use dynamo_tokenizers::{
    EncodeSegment, ErgoTokenizer,
    traits::{Decoder, Encoder},
};
use serde_json::{Value, json};

fn main() -> anyhow::Result<()> {
    let path = std::env::args()
        .nth(1)
        .context("expected tokenizer.model path")?;
    let tokenizer = ErgoTokenizer::from_file(&path)?;
    for line in io::stdin().lock().lines() {
        let line = line?;
        let request: Value = serde_json::from_str(&line)?;
        let output = if let Some(segments) = request.get("segments").and_then(Value::as_array) {
            let segments: anyhow::Result<Vec<_>> = segments
                .iter()
                .map(|segment| {
                    Ok(EncodeSegment::new(
                        segment["text"]
                            .as_str()
                            .context("segment text must be a string")?,
                        segment["allow_special"]
                            .as_bool()
                            .context("segment allow_special must be a bool")?,
                    ))
                })
                .collect();
            let encoded = tokenizer.encode_segments(&segments?)?;
            json!({"ids": encoded.token_ids(),
                   "decoded": tokenizer.decode(encoded.token_ids(), false)?.as_str()})
        } else if let Some(text) = request.get("text").and_then(Value::as_str) {
            let encoded = tokenizer.encode(text)?;
            json!({"ids": encoded.token_ids(),
                   "decoded": tokenizer.decode(encoded.token_ids(), false)?.as_str()})
        } else {
            let ids: Vec<u32> = serde_json::from_value(request["ids"].clone())?;
            let decoded = tokenizer.decode(&ids, false)?;
            json!({"decoded": decoded.as_str(), "partial": decoded.is_partial()})
        };
        println!("{output}");
    }
    Ok(())
}
