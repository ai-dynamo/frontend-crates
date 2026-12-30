// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Differential check of the INTELLECT-4 formatter against vLLM's renderer.
//!
//! `fixtures/intellect4_reference.json` holds chat requests with the prompt ids vLLM
//! renders for them, the ids' decoded text, or vLLM's rejection. Regenerate it with
//! `intellect4_reference_cases.py` (next to this file). The text check runs by default.
//! The id check needs the checkpoint's tokenizer, so it is ignored by default:
//!
//! ```text
//! INTELLECT4_TOKENIZER=<checkpoint dir>/tokenizer.json \
//!     cargo test -p dynamo-renderer --test intellect4_reference -- --ignored --nocapture
//! ```
//!
//! `INTELLECT4_REFERENCE_CASES` replaces the fixture with another file of that shape.

use std::collections::HashMap;

use dynamo_renderer::dynamo_tokenizers::traits::Tokenizer;
use dynamo_renderer::dynamo_tokenizers::{FastTokenizer, HuggingFaceTokenizer};
use dynamo_renderer::intellect4::Intellect4Formatter;
use dynamo_renderer::{OAIChatLikeRequest, OAIPromptFormatter, PromptRenderError};
use minijinja::Value as MiniValue;
use serde_json::Value;

struct Request {
    request: Value,
    args: HashMap<String, Value>,
}

impl Request {
    fn new(request: &Value) -> Self {
        let args = request["chat_template_kwargs"]
            .as_object()
            .map(|args| args.clone().into_iter().collect())
            .unwrap_or_default();
        Self {
            request: request.clone(),
            args,
        }
    }

    fn field(&self, key: &str) -> Option<MiniValue> {
        self.request.get(key).map(MiniValue::from_serialize)
    }
}

impl OAIChatLikeRequest for Request {
    fn model(&self) -> String {
        "intellect-4".to_string()
    }

    fn messages(&self) -> MiniValue {
        MiniValue::from_serialize(&self.request["messages"])
    }

    fn tools(&self) -> Option<MiniValue> {
        self.field("tools")
    }

    fn raw_tools(&self) -> Option<MiniValue> {
        self.field("tools")
    }

    fn tool_choice(&self) -> Option<MiniValue> {
        self.field("tool_choice")
    }

    fn reasoning_effort(&self) -> Option<MiniValue> {
        self.field("reasoning_effort")
    }

    fn should_add_generation_prompt(&self) -> bool {
        self.request["add_generation_prompt"].as_bool() != Some(false)
    }

    fn continue_final_message(&self) -> bool {
        self.request["continue_final_message"].as_bool() == Some(true)
    }

    fn chat_template_args(&self) -> Option<&HashMap<String, Value>> {
        Some(&self.args)
    }
}

fn cases() -> Vec<Value> {
    let text = match std::env::var("INTELLECT4_REFERENCE_CASES") {
        Ok(path) => std::fs::read_to_string(path).unwrap(),
        Err(_) => include_str!("fixtures/intellect4_reference.json").to_string(),
    };
    let cases: Value = serde_json::from_str(&text).unwrap();
    cases["cases"].as_array().unwrap().clone()
}

/// Renders a case. `Err` describes a disagreement over whether to reject it.
fn render(case: &Value) -> Result<Option<dynamo_renderer::RenderedPrompt>, String> {
    let rendered = Intellect4Formatter::default().render_prompt(&Request::new(&case["request"]));
    match (rendered, case.get("error")) {
        (Ok(prompt), None) => Ok(Some(prompt)),
        (Err(error), Some(_)) => match error.downcast_ref::<PromptRenderError>() {
            Some(PromptRenderError::InvalidRequest(_)) => Ok(None),
            None => Err(format!("not an invalid-request error: {error:#}")),
        },
        (Ok(_), Some(reference)) => Err(format!("vLLM rejects it ({reference}), but it rendered")),
        (Err(error), None) => Err(format!("vLLM accepts it, got {error:#}")),
    }
}

fn report(checks: usize, failures: &[String]) {
    assert!(
        failures.is_empty(),
        "{} of {checks} checks differ from vLLM:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn formatter_matches_the_reference_text() {
    let cases = cases();
    let mut failures = Vec::new();
    for case in &cases {
        let name = case["name"].as_str().unwrap();
        match render(case) {
            Ok(Some(prompt)) => {
                if let Some(expected) = case["text"].as_str()
                    && prompt.as_str() != expected
                {
                    failures.push(format!("{name}: {:?}\nvs {expected:?}", prompt.as_str()));
                }
            }
            Ok(None) => {}
            Err(difference) => failures.push(format!("{name}: {difference}")),
        }
    }
    report(cases.len(), &failures);
}

fn expected_ids(case: &Value) -> Vec<u32> {
    case["ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|id| id.as_u64().unwrap() as u32)
        .collect()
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

#[test]
#[ignore = "needs the INTELLECT-4 tokenizer: set INTELLECT4_TOKENIZER to its tokenizer.json"]
fn formatter_and_tokenizer_match_the_reference_ids() {
    let path = std::env::var("INTELLECT4_TOKENIZER")
        .expect("set INTELLECT4_TOKENIZER to the checkpoint's tokenizer.json");
    let backends: Vec<(&str, Box<dyn Tokenizer>)> = vec![
        (
            "hf",
            Box::new(HuggingFaceTokenizer::from_file(&path).unwrap()),
        ),
        (
            "fastokens",
            Box::new(FastTokenizer::from_file(&path).unwrap()),
        ),
    ];

    let cases = cases();
    let (mut checks, mut matched, mut rejected) = (0, 0, 0);
    let mut failures = Vec::new();
    for case in &cases {
        let name = case["name"].as_str().unwrap();
        checks += 1;
        let prompt = match render(case) {
            Ok(Some(prompt)) => prompt,
            Ok(None) => {
                rejected += 1;
                continue;
            }
            Err(difference) => {
                failures.push(format!("{name}: {difference}"));
                continue;
            }
        };
        let expected = expected_ids(case);
        let segments = prompt
            .encode_segments()
            .expect("INTELLECT-4 prompts are segmented");
        let mut same = true;
        for (backend, tokenizer) in &backends {
            match tokenizer.encode_segments(&segments) {
                Ok(encoding) if encoding.token_ids() == expected => {}
                Ok(encoding) => {
                    same = false;
                    failures.push(format!(
                        "{name} [{backend}]: {}",
                        first_id_difference(encoding.token_ids(), &expected)
                    ));
                }
                Err(error) => {
                    same = false;
                    failures.push(format!("{name} [{backend}]: {error:#}"));
                }
            }
        }
        matched += usize::from(same);
    }
    println!(
        "{} cases: {matched} rendered with identical ids on every backend, {rejected} rejected \
         by both, {} differences",
        cases.len(),
        failures.len()
    );
    report(checks, &failures);
}
