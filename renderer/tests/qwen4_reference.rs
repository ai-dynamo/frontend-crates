// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Differential check of the Qwen4 formatter and tiktoken profile against a
//! checkpoint's own Python reference (`encoding_qwen4.py`, `tokenization_qwen4.py`).
//!
//! The test needs a checkpoint, so it is ignored by default. Dump the reference output
//! with `qwen4_reference_cases.py` (next to this file), then run:
//!
//! ```text
//! QWEN4_REFERENCE_DIR=<checkpoint dir> QWEN4_REFERENCE_CASES=<cases.json> \
//!     cargo test -p dynamo-renderer --test qwen4_reference -- --ignored --nocapture
//! ```
//!
//! Every conversation must render to the reference's segment list and reject what the
//! reference rejects, and the tiktoken backend must turn those segments, and a set of
//! plain texts, into the reference's token ids; a text in which special tokens are
//! recognized must get the same ids from plain `encode`. The fastokens backend is held to the same
//! ids when it can load the vocabulary. The Rust tokenizer cuts a run longer than 400,000
//! characters, so the reference ids of such a run are taken piece by piece (`run_pieces`
//! in the generator).

use std::collections::HashMap;
use std::path::PathBuf;

use dynamo_renderer::dynamo_tokenizers::traits::Tokenizer;
use dynamo_renderer::dynamo_tokenizers::{EncodeSegment, FastTikTokenTokenizer, TikTokenTokenizer};
use dynamo_renderer::qwen4::Qwen4Formatter;
use dynamo_renderer::{OAIChatLikeRequest, OAIPromptFormatter};
use minijinja::Value as MiniValue;
use serde_json::Value;

/// Token ids the model card lists for its worked example.
const MODEL_CARD_IDS: [u32; 36] = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198,
    7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29, 248046, 198,
    248045, 74455, 198, 248068,
];

struct Request {
    messages: Value,
    tools: Option<Value>,
    args: HashMap<String, Value>,
    add_generation_prompt: bool,
}

impl Request {
    fn from_case(case: &Value) -> Self {
        let mut args = HashMap::new();
        for key in ["enable_thinking", "reasoning_effort", "preserve_thinking"] {
            if !case[key].is_null() {
                args.insert(key.to_string(), case[key].clone());
            }
        }
        Self {
            messages: case["messages"].clone(),
            tools: Some(case["tools"].clone()).filter(|tools| !tools.is_null()),
            args,
            add_generation_prompt: case["add_generation_prompt"].as_bool().unwrap(),
        }
    }
}

impl OAIChatLikeRequest for Request {
    fn model(&self) -> String {
        "qwen4".to_string()
    }

    fn messages(&self) -> MiniValue {
        MiniValue::from_serialize(&self.messages)
    }

    fn tools(&self) -> Option<MiniValue> {
        self.tools.as_ref().map(MiniValue::from_serialize)
    }

    fn should_add_generation_prompt(&self) -> bool {
        self.add_generation_prompt
    }

    fn chat_template_args(&self) -> Option<&HashMap<String, Value>> {
        Some(&self.args)
    }
}

fn clip(text: &str) -> String {
    let mut clipped: String = text.chars().take(100).collect();
    if clipped.len() < text.len() {
        clipped.push('…');
    }
    clipped
}

fn first_id_difference(actual: &[u32], expected: &[u32]) -> String {
    let at = actual
        .iter()
        .zip(expected)
        .position(|(actual, expected)| actual != expected)
        .unwrap_or_else(|| actual.len().min(expected.len()));
    let window =
        |ids: &[u32]| ids[at.saturating_sub(3).min(ids.len())..(at + 4).min(ids.len())].to_vec();
    format!(
        "lengths {} vs {}, first difference at {at}: {:?} vs {:?}",
        actual.len(),
        expected.len(),
        window(actual),
        window(expected)
    )
}

fn expected_ids(case: &Value) -> Vec<u32> {
    case["ids"]
        .as_array()
        .expect("case has ids")
        .iter()
        .map(|id| id.as_u64().unwrap() as u32)
        .collect()
}

#[test]
#[ignore = "needs a Qwen4 checkpoint: set QWEN4_REFERENCE_DIR and QWEN4_REFERENCE_CASES"]
fn formatter_and_tokenizer_match_the_python_reference() {
    let directory = PathBuf::from(
        std::env::var("QWEN4_REFERENCE_DIR").expect("set QWEN4_REFERENCE_DIR to the checkpoint"),
    );
    let cases = std::env::var("QWEN4_REFERENCE_CASES")
        .expect("set QWEN4_REFERENCE_CASES to the output of qwen4_reference_cases.py");
    let cases: Value = serde_json::from_str(&std::fs::read_to_string(cases).unwrap()).unwrap();

    let vocabulary = directory.join("tiktoken.model");
    let vocabulary = vocabulary.to_str().unwrap();
    let mut backends: Vec<(&str, Box<dyn Tokenizer>)> = vec![(
        "tiktoken",
        Box::new(TikTokenTokenizer::from_file_auto(vocabulary).unwrap()),
    )];
    // The fastokens backend derives a merge pair for every token from the ranks and
    // refuses a vocabulary with a token that no lower-ranked pair builds. It is compared
    // whenever it loads the checkpoint's vocabulary.
    match FastTikTokenTokenizer::from_file_auto(vocabulary) {
        Ok(tokenizer) => backends.push(("fastokens", Box::new(tokenizer))),
        Err(error) => println!("fastokens backend not compared: {error:#}"),
    }

    let mut checks = 0;
    let mut failures = Vec::new();
    let mut probes = Vec::new();

    let chat = cases["chat"].as_array().unwrap();
    for case in chat {
        let name = case["name"].as_str().unwrap();
        let report = if case["probe"].as_bool() == Some(true) {
            &mut probes
        } else {
            &mut failures
        };
        checks += 1;
        let rendered = Qwen4Formatter::default().render_prompt(&Request::from_case(case));

        if let Some(reference_error) = case["error"].as_str() {
            if let Ok(prompt) = &rendered {
                report.push(format!(
                    "{name}: the reference rejects it ({}), but it rendered {:?}",
                    clip(reference_error),
                    clip(prompt.as_str())
                ));
            }
            continue;
        }
        let prompt = match rendered {
            Ok(prompt) => prompt,
            Err(error) => {
                report.push(format!("{name}: the reference accepts it, got {error:#}"));
                continue;
            }
        };

        let segments = prompt.segments().expect("Qwen4 prompts are segmented");
        let expected: Vec<(&str, bool)> = case["segments"]
            .as_array()
            .unwrap()
            .iter()
            .map(|segment| (segment[0].as_str().unwrap(), segment[1].as_bool().unwrap()))
            .collect();
        let actual: Vec<(&str, bool)> = segments
            .iter()
            .map(|segment| (segment.text.as_str(), segment.allow_special))
            .collect();
        if actual != expected {
            let at = actual
                .iter()
                .zip(&expected)
                .position(|(actual, expected)| actual != expected)
                .unwrap_or_else(|| actual.len().min(expected.len()));
            let show = |segments: &[(&str, bool)]| {
                segments
                    .get(at)
                    .map(|(text, special)| format!("({:?}, {special})", clip(text)))
                    .unwrap_or_else(|| "<end>".to_string())
            };
            report.push(format!(
                "{name}: {} vs {} segments, first difference at {at}: {} vs {}",
                actual.len(),
                expected.len(),
                show(&actual),
                show(&expected)
            ));
            continue;
        }

        let expected = expected_ids(case);
        let encode_segments = prompt.encode_segments().unwrap();
        for (backend, tokenizer) in &backends {
            checks += 1;
            match tokenizer.encode_segments(&encode_segments) {
                Ok(encoding) if encoding.token_ids() == expected => {}
                Ok(encoding) => report.push(format!(
                    "{name} [{backend}]: {}",
                    first_id_difference(encoding.token_ids(), &expected)
                )),
                Err(error) => report.push(format!("{name} [{backend}]: {error:#}")),
            }
        }
        if name == "model_card_example" && expected != MODEL_CARD_IDS {
            report.push(format!(
                "{name}: the reference ids are not the model card's: {}",
                first_id_difference(&expected, &MODEL_CARD_IDS)
            ));
        }
    }

    let text = cases["text"].as_array().unwrap();
    for case in text {
        let content = case["text"].as_str().unwrap();
        let allow_special = case["allow_special"].as_bool().unwrap();
        let expected = expected_ids(case);
        let segment = [EncodeSegment::new(content, allow_special)];
        for (backend, tokenizer) in &backends {
            checks += 1;
            let label = format!(
                "text {:?} special={allow_special} [{backend}]",
                clip(content)
            );
            match tokenizer.encode_segments(&segment) {
                Ok(encoding) if encoding.token_ids() == expected => {
                    let decoded: String = tokenizer.decode(&expected, false).unwrap().into();
                    if decoded != content {
                        failures.push(format!("{label}: decodes to {:?}", clip(&decoded)));
                    }
                }
                Ok(encoding) => failures.push(format!(
                    "{label}: {}",
                    first_id_difference(encoding.token_ids(), &expected)
                )),
                Err(error) => failures.push(format!("{label}: {error:#}")),
            }
            // Plain encoding recognizes special tokens, like a segment that allows them.
            if allow_special {
                checks += 1;
                match tokenizer.encode(content) {
                    Ok(encoding) if encoding.token_ids() == expected => {}
                    Ok(encoding) => failures.push(format!(
                        "{label} plain: {}",
                        first_id_difference(encoding.token_ids(), &expected)
                    )),
                    Err(error) => failures.push(format!("{label} plain: {error:#}")),
                }
            }
        }
    }

    println!(
        "{} conversations, {} texts, {checks} checks, {} failures, {} probe differences",
        chat.len(),
        text.len(),
        failures.len(),
        probes.len()
    );
    for probe in &probes {
        println!("probe: {probe}");
    }
    assert!(
        failures.is_empty(),
        "{} of {checks} checks differ from the reference:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
