// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Every image-capable formatter must render tool-result images in the order
//! `media_message_order` reports, because Dynamo collects media in that order.
//! Check the protected `render_prompt()` used for tokenization. Each case puts
//! a text label before each image, so the label nearest each rendered
//! placeholder identifies the image that fills it.

use std::{cell::Cell, collections::HashMap, sync::Arc};

use dynamo_renderer::deepseek::v41::DeepSeekV41Formatter;
use dynamo_renderer::kimi_k3::KimiK3Formatter;
use dynamo_renderer::mistral::MistralFormatter;
use dynamo_renderer::{
    ChatTemplate, ContextMixins, OAIChatLikeRequest, OAIPromptFormatter, PromptFormatter,
};
use minijinja::Value;
use serde_json::json;

struct Family {
    name: &'static str,
    formatter: Arc<dyn OAIPromptFormatter>,
    placeholder: &'static str,
    /// Whether the out-of-order case renders tool results in call order.
    reorders: bool,
}

// Real chat templates, checked in verbatim from Hugging Face.
const TEMPLATES: &[(&str, &str, &str, &str, bool)] = &[
    // zai-org/GLM-5.3-Flash@eb9eb208eb0d988989d07a6a12d0fdeb5f52574a
    (
        "glm-5.3-flash",
        include_str!("fixtures/chat_templates/glm_5_3_flash.jinja"),
        "<|endoftext|>",
        "<|image|>",
        true,
    ),
    // Qwen/Qwen3-VL-8B-Instruct@0c351dd01ed87e9c1b53cbc748cba10e6187ff3b
    (
        "qwen3-vl",
        include_str!("fixtures/chat_templates/qwen3_vl.jinja"),
        "<|im_end|>",
        "<|image_pad|>",
        false,
    ),
    // nvidia/Qwen3.5-397B-A17B-NVFP4@12b28061efd8145b11226e4fab2528ee4f39ef09
    (
        "qwen3.5",
        include_str!("fixtures/chat_templates/qwen3_5.jinja"),
        "<|im_end|>",
        "<|image_pad|>",
        false,
    ),
    // Qwen/Qwen3.6-35B-A3B@345d467b117d1fd5eda9b879a5988de9ae5f47a7
    (
        "qwen3.6",
        include_str!("fixtures/chat_templates/qwen3_6.jinja"),
        "<|im_end|>",
        "<|image_pad|>",
        false,
    ),
    // Qwen/Qwen3.8-Flash-Next@812d96e10a0dd82b69d749e68693698cf6c36daa
    (
        "qwen3.8-flash-next",
        include_str!("fixtures/chat_templates/qwen3_8_flash_next.jinja"),
        "<|im_end|>",
        "<|image_pad|>",
        false,
    ),
    // nvidia/MiniMax-M3-NVFP4@901464083161bf8612a29ff7ad29914cd4ab4a85
    (
        "minimax-m3",
        include_str!("fixtures/chat_templates/minimax_m3.jinja"),
        "[e~[",
        "<]image[>",
        false,
    ),
    // MiniMaxAI/MiniMax-M3.1-Flash@54e4e69dfc452b1e94a426c24a4fdeeaa8e3ad5e
    (
        "minimax-m3.1-flash",
        include_str!("fixtures/chat_templates/minimax_m3_1_flash.jinja"),
        "[e~[",
        "<]image[>",
        false,
    ),
];

/// Every `OAIPromptFormatter` implementation, with how this test covers it.
/// Add new formatters here; `every_formatter_is_classified` enforces it.
const FORMATTERS: &[(&str, &str)] = &[
    (
        "HfTokenizerConfigJsonFormatter",
        "chat templates in TEMPLATES",
    ),
    ("KimiK3Formatter", "native: call order"),
    ("MistralFormatter", "native: call order"),
    ("DeepSeekV41Formatter", "native: call order"),
    (
        "InklingFormatter",
        "not applicable: rejects images in tool results",
    ),
    ("DeepSeekV4Formatter", "not applicable: renders no images"),
    ("DeepSeekV32Formatter", "not applicable: renders no images"),
    ("NoOpFormatter", "not applicable: renders no images"),
];

fn families() -> Vec<Family> {
    let mut families: Vec<Family> = TEMPLATES
        .iter()
        .map(|&(name, source, eos, placeholder, reorders)| {
            let config: ChatTemplate =
                serde_json::from_value(json!({"chat_template": source, "eos_token": eos})).unwrap();
            let PromptFormatter::OAI(formatter) =
                PromptFormatter::from_parts(config, ContextMixins::new(&[]), true).unwrap();
            Family {
                name,
                formatter,
                placeholder,
                reorders,
            }
        })
        .collect();
    let settings = json!({
        "reasoning_effort": {"type": "enum", "accepts_none": true, "default": "none", "values": ["none", "high"]},
        "json_schema": {"type": "json_schema", "accepts_none": false, "default": null}
    });
    let native: [(&str, Arc<dyn OAIPromptFormatter>, &str, bool); 3] = [
        (
            "kimi-k3",
            Arc::new(KimiK3Formatter::new(true)),
            "<|media_pad|>",
            true,
        ),
        (
            "mistral-v15",
            Arc::new(MistralFormatter::new(15, Some(&settings)).unwrap()),
            "[IMG]",
            true,
        ),
        (
            "deepseek-v4.1",
            Arc::new(DeepSeekV41Formatter),
            "<\u{ff5c}deepseek_image\u{ff5c}>",
            true,
        ),
    ];
    families.extend(
        native
            .into_iter()
            .map(|(name, formatter, placeholder, reorders)| Family {
                name,
                formatter,
                placeholder,
                reorders,
            }),
    );
    families
}

fn assistant(ids: &[&str]) -> serde_json::Value {
    json!({"role": "assistant", "content": "", "tool_calls": ids.iter().map(|id| json!({
        "id": id, "type": "function", "function": {"name": format!("fn_{id}"), "arguments": "{}"}
    })).collect::<Vec<_>>()})
}

/// One text label per image, plus a trailing label for an image-free result.
fn tool(id: &str, labels: &[&str]) -> serde_json::Value {
    let mut content: Vec<_> = labels
        .iter()
        .flat_map(|label| {
            [
                json!({"type": "text", "text": label}),
                json!({"type": "image_url", "image_url": {"url": format!("https://example.com/{label}.png")}}),
            ]
        })
        .collect();
    if content.is_empty() {
        content.push(json!({"type": "text", "text": format!("NOIMG_{id}")}));
    }
    json!({"role": "tool", "tool_call_id": id, "content": content})
}

fn cases() -> Vec<(&'static str, serde_json::Value)> {
    let user = json!({"role": "user", "content": "Call the tools."});
    let wait = json!({"role": "user", "content": "wait"});
    vec![
        // Calls [a, b, c]; results arrive c (2 images), a (1 image), b (none).
        (
            "out_of_order",
            json!([
                user,
                assistant(&["a", "b", "c"]),
                tool("c", &["IMG_C1", "IMG_C2"]),
                tool("a", &["IMG_A"]),
                tool("b", &[])
            ]),
        ),
        (
            "unknown_id",
            json!([
                user,
                assistant(&["a", "b"]),
                tool("b", &["IMG_B"]),
                tool("x", &["IMG_X"])
            ]),
        ),
        (
            "duplicate_id",
            json!([
                user,
                assistant(&["a", "b"]),
                tool("b", &["IMG_B1"]),
                tool("b", &["IMG_B2"])
            ]),
        ),
        (
            "interrupted_run",
            json!([
                user,
                assistant(&["a", "b"]),
                wait,
                tool("b", &["IMG_B"]),
                tool("a", &["IMG_A"])
            ]),
        ),
    ]
}

struct RawRequest(serde_json::Value);

impl OAIChatLikeRequest for RawRequest {
    fn model(&self) -> String {
        "test".into()
    }

    fn messages(&self) -> Value {
        Value::from_serialize(&self.0["messages"])
    }

    fn tools(&self) -> Option<Value> {
        self.0.get("tools").map(Value::from_serialize)
    }

    fn tool_choice(&self) -> Option<Value> {
        self.0.get("tool_choice").map(Value::from_serialize)
    }

    fn response_format(&self) -> Option<Value> {
        self.0.get("response_format").map(Value::from_serialize)
    }

    fn reasoning_effort(&self) -> Option<Value> {
        self.0.get("reasoning_effort").map(Value::from_serialize)
    }

    fn should_add_generation_prompt(&self) -> bool {
        true
    }
}

fn tools() -> serde_json::Value {
    json!(
        ["a", "b", "c", "x"].map(|id| json!({"type": "function", "function": {
            "name": format!("fn_{id}"), "description": "Return images.",
            "parameters": {"type": "object", "properties": {}}
        }}))
    )
}

fn image_labels(message: &serde_json::Value) -> Vec<String> {
    message_image_labels(message)
        .into_iter()
        .map(str::to_owned)
        .collect()
}

/// The label rendered most recently before each placeholder.
fn rendered_labels<S: AsRef<str>>(prompt: &str, placeholder: &str, labels: &[S]) -> Vec<String> {
    let mut events: Vec<(usize, Option<&str>)> = prompt
        .match_indices(placeholder)
        .map(|(position, _)| (position, None))
        .collect();
    for label in labels {
        let label = label.as_ref();
        events.extend(
            prompt
                .match_indices(label)
                .map(|(position, _)| (position, Some(label))),
        );
    }
    events.sort();
    let mut current = "<none>";
    let mut output = Vec::new();
    for (_, label) in events {
        match label {
            Some(label) => current = label,
            None => output.push(current.to_string()),
        }
    }
    output
}

#[test]
fn tool_result_images_render_in_media_message_order() {
    let mut failures = Vec::new();
    for family in families() {
        for (case, messages) in cases() {
            let typed: dynamo_protocols::types::CreateChatCompletionRequest =
                serde_json::from_value(
                    json!({"model": "test", "messages": messages, "tools": tools()}),
                )
                .unwrap();
            let raw = RawRequest(json!({"messages": messages, "tools": tools()}));
            for (kind, request) in [
                ("typed", &typed as &dyn OAIChatLikeRequest),
                ("raw", &raw as &dyn OAIChatLikeRequest),
            ] {
                let source = messages.as_array().unwrap();
                let order = family
                    .formatter
                    .media_message_order(request)
                    .unwrap_or_else(|| (0..source.len()).collect());
                let mut sorted = order.clone();
                sorted.sort();
                assert_eq!(
                    sorted,
                    (0..source.len()).collect::<Vec<_>>(),
                    "{}",
                    family.name
                );
                let expected: Vec<String> = order
                    .iter()
                    .flat_map(|&index| image_labels(&source[index]))
                    .collect();
                let all: Vec<String> = source.iter().flat_map(image_labels).collect();
                // A rejected request renders no prompt, so no image can be misplaced.
                let prompt = match family.formatter.render_prompt(request) {
                    Ok(prompt) => prompt,
                    Err(_) if case != "out_of_order" => continue,
                    Err(error) => {
                        failures.push(format!(
                            "{} {case} {kind}: render failed: {error:#}",
                            family.name
                        ));
                        continue;
                    }
                };
                let actual = rendered_labels(prompt.as_str(), family.placeholder, &all);
                if actual != expected {
                    failures.push(format!(
                        "{} {case} {kind}: placeholders {actual:?}, media order {expected:?}",
                        family.name
                    ));
                }
                if case == "out_of_order" && family.reorders != (expected != all) {
                    failures.push(format!(
                        "{} {case} {kind}: expected reorder={}, media order {expected:?}",
                        family.name, family.reorders
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn every_formatter_is_classified() {
    fn implementations(dir: &std::path::Path, found: &mut Vec<String>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                implementations(&path, found);
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                let source = std::fs::read_to_string(&path).unwrap();
                found.extend(
                    source
                        .lines()
                        .filter(|line| line.trim_start().starts_with("impl"))
                        .filter_map(|line| line.split("OAIPromptFormatter for ").nth(1))
                        .map(|rest| {
                            rest.split(|c: char| !c.is_alphanumeric() && c != '_')
                                .next()
                                .unwrap()
                                .to_string()
                        }),
                );
            }
        }
    }
    let mut found = Vec::new();
    implementations(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
        &mut found,
    );
    let unlisted: Vec<_> = found
        .iter()
        .filter(|name| !FORMATTERS.iter().any(|(listed, _)| listed == name))
        .collect();
    assert!(
        unlisted.is_empty(),
        "classify these formatters in FORMATTERS and cover them if they render images: {unlisted:?}"
    );
}

/// GLM's sort conditions are easy to get subtly wrong, so compare the hook
/// with the real template on generated histories.
#[test]
fn glm_media_order_matches_template_on_generated_histories() {
    let family = families()
        .into_iter()
        .find(|family| family.name == "glm-5.3-flash")
        .unwrap();
    // ponytail: fixed-seed LCG instead of a rand dependency.
    let mut seed = 0x2545_f491_4f6c_dd1d_u64;
    let mut next = |n: usize| {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) as usize % n
    };
    let ids = ["a", "b", "c", "d", ""];
    let mut reordered = 0;
    for case in 0..2000 {
        let mut messages = vec![json!({"role": "user", "content": "start"})];
        let mut image = 0;
        for _ in 0..1 + next(3) {
            // Mostly valid parallel calls, sometimes with an empty or repeated ID.
            let mut calls: Vec<&str> = ids[..4].to_vec();
            calls.truncate(1 + next(4));
            if next(8) == 0 {
                let slot = next(calls.len());
                calls[slot] = ids[next(ids.len())];
            }
            messages.push(assistant(&calls));
            if next(8) == 0 {
                messages.push(json!({"role": "user", "content": "interrupt"}));
            }
            // A shuffled subset of results, sometimes with a bad ID.
            let mut results = calls.clone();
            for i in (1..results.len()).rev() {
                results.swap(i, next(i + 1));
            }
            results.truncate(1 + next(results.len()));
            if next(8) == 0 {
                let slot = next(results.len());
                results[slot] = ids[next(ids.len())];
            }
            for id in results {
                let labels: Vec<String> = (0..next(3))
                    .map(|_| {
                        image += 1;
                        format!("IMG_{case}_{image}_")
                    })
                    .collect();
                let labels: Vec<&str> = labels.iter().map(String::as_str).collect();
                messages.push(tool(id, &labels));
            }
        }
        let request = RawRequest(json!({"messages": messages, "tools": tools()}));
        let order = family
            .formatter
            .media_message_order(&request)
            .unwrap_or_else(|| (0..messages.len()).collect());
        let expected: Vec<String> = order
            .iter()
            .flat_map(|&index| image_labels(&messages[index]))
            .collect();
        let all: Vec<String> = messages.iter().flat_map(image_labels).collect();
        reordered += usize::from(expected != all);
        let prompt = family.formatter.render_prompt(&request).unwrap();
        assert_eq!(
            rendered_labels(prompt.as_str(), family.placeholder, &all),
            expected,
            "{}",
            serde_json::to_string(&messages).unwrap()
        );
    }
    // Guard against a generator that never exercises the sort.
    assert!(
        reordered > 200,
        "only {reordered} histories reordered media"
    );
}

const GLM_TEMPLATE: &str = include_str!("fixtures/chat_templates/glm_5_3_flash.jinja");
// Tokenizer configuration and the complete added-token list from the same
// zai-org/GLM-5.3-Flash model as the checked-in published chat template:
// eb9eb208eb0d988989d07a6a12d0fdeb5f52574a. The tokenizer vocabulary/model is
// unnecessary here: only the declared spellings determine control shielding.
const GLM_TOKENIZER_CONFIG: &str = include_str!("fixtures/tokenizers/glm_5_3_flash_config.json");
const GLM_ADDED_TOKENS: &str = include_str!("fixtures/tokenizers/glm_5_3_flash_added_tokens.json");
const PERMUTATIONS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];
const LABELS: [&[&str]; 3] = [&["IMG_A1_", "IMG_A2_"], &["IMG_B1_"], &["IMG_C1_"]];

fn glm_formatter(source: &str) -> Arc<dyn OAIPromptFormatter> {
    glm_formatter_with_options(json!(source), true, true)
}

fn glm_formatter_with_options(
    templates: serde_json::Value,
    protect_control_literals: bool,
    exclude_tools_when_none: bool,
) -> Arc<dyn OAIPromptFormatter> {
    let mut config: serde_json::Value = serde_json::from_str(GLM_TOKENIZER_CONFIG).unwrap();
    config["chat_template"] = templates;
    let config = serde_json::from_value::<ChatTemplate>(config)
        .unwrap()
        .with_tokenizer_json(GLM_ADDED_TOKENS)
        .unwrap()
        .with_request_control_tokens_as_text(protect_control_literals);
    let PromptFormatter::OAI(formatter) =
        PromptFormatter::from_parts(config, ContextMixins::new(&[]), exclude_tools_when_none)
            .unwrap();
    formatter
}

fn request(first_id: &str, arrival: [usize; 3]) -> serde_json::Value {
    let ids = [first_id, "b", "c"];
    let names = ["camera_a", "camera_b", "camera_c"];
    let mut messages = vec![
        json!({"role": "user", "content": "Compare the camera images."}),
        json!({"role": "assistant", "content": "", "tool_calls": (0..3).map(|i| json!({
            "id": ids[i], "type": "function", "function": {
                "name": names[i], "arguments": "{}"
            }
        })).collect::<Vec<_>>()}),
    ];
    messages.extend(arrival.map(|i| {
        let content: Vec<_> = LABELS[i]
            .iter()
            .flat_map(|label| {
                [
                    json!({"type": "text", "text": label}),
                    json!({"type": "image_url", "image_url": {
                        "url": format!("https://example.com/{label}.png")
                    }}),
                ]
            })
            .collect();
        json!({"role": "tool", "tool_call_id": ids[i], "content": content})
    }));
    json!({"model": "test", "messages": messages, "tools": names.map(|name| json!({
        "type": "function", "function": {"name": name, "parameters": {
            "type": "object", "properties": {}
        }}
    }))})
}

/// The text label immediately before each actual template-generated image
/// placeholder provides an oracle independent of the media-order hook.
fn prompt_image_labels(prompt: &str, placeholder: &str) -> Vec<String> {
    let labels: Vec<_> = LABELS
        .iter()
        .flat_map(|labels| labels.iter().copied())
        .collect();
    rendered_labels(prompt, placeholder, &labels)
}

fn assert_alignment(
    formatter: &dyn OAIPromptFormatter,
    placeholder: &str,
    first_id: &str,
    expected_arrival_order: bool,
) {
    let mut failures = Vec::new();
    for arrival in PERMUTATIONS {
        let body = request(first_id, arrival);
        let typed: dynamo_protocols::types::CreateChatCompletionRequest =
            serde_json::from_value(body.clone()).unwrap();
        let raw = RawRequest(body.clone());
        let messages = body["messages"].as_array().unwrap();
        for (kind, request) in [
            ("typed", &typed as &dyn OAIChatLikeRequest),
            ("raw", &raw as &dyn OAIChatLikeRequest),
        ] {
            let prompt = formatter.render_prompt(request).unwrap();
            let slots = prompt_image_labels(prompt.as_str(), placeholder);
            // Ensure a drop/duplicate cannot make two empty lists pass.
            let mut labels = slots.clone();
            labels.sort();
            assert_eq!(labels, vec!["IMG_A1_", "IMG_A2_", "IMG_B1_", "IMG_C1_"]);
            let expected_order = if expected_arrival_order {
                arrival
            } else {
                [0, 1, 2]
            };
            assert_eq!(
                slots,
                expected_order
                    .into_iter()
                    .flat_map(|i| LABELS[i].iter().copied())
                    .collect::<Vec<_>>(),
                "unexpected rendered message order"
            );
            let order = formatter
                .media_message_order(request)
                .unwrap_or_else(|| (0..messages.len()).collect());
            let mut permutation = order.clone();
            permutation.sort();
            assert_eq!(permutation, (0..messages.len()).collect::<Vec<_>>());
            // Match how Dynamo visits source messages and their image parts.
            let images: Vec<_> = order
                .iter()
                .flat_map(|&i| messages[i]["content"].as_array().into_iter().flatten())
                .filter(|part| part["type"] == "image_url")
                .map(|part| {
                    part["image_url"]["url"]
                        .as_str()
                        .unwrap()
                        .strip_prefix("https://example.com/")
                        .unwrap()
                        .strip_suffix(".png")
                        .unwrap()
                })
                .collect();
            if slots != images {
                failures.push(format!(
                    "{kind}, id={first_id:?}, arrival={arrival:?}: prompt slots={slots:?}, supplied images={images:?}"
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn kimi_k3_images_match_render_prompt() {
    let formatter = KimiK3Formatter::new(true);
    for first_id in ["a", "a<think>"] {
        assert_alignment(&formatter, "<|media_pad|>", first_id, false);
    }
    assert_multi_round_alignment(&formatter, "<|media_pad|>", false);
}

fn assert_input_order_template(name: &str, source: &str, eos: &str, placeholder: &str) {
    let config: ChatTemplate =
        serde_json::from_value(json!({"chat_template": source, "eos_token": eos})).unwrap();
    let PromptFormatter::OAI(formatter) =
        PromptFormatter::from_parts(config, ContextMixins::new(&[]), true).unwrap();
    for first_id in ["a", "a<think>"] {
        assert_alignment(formatter.as_ref(), placeholder, first_id, true);
    }
    let body = multi_round_request();
    let typed: dynamo_protocols::types::CreateChatCompletionRequest =
        serde_json::from_value(body.clone()).unwrap();
    let raw = RawRequest(body);
    for request in [&typed as &dyn OAIChatLikeRequest, &raw] {
        assert!(
            formatter.media_message_order(request).is_none(),
            "{name} must retain its own input-order behavior"
        );
    }
    assert_multi_round_alignment(formatter.as_ref(), placeholder, true);
}

#[test]
fn qwen3_6_images_match_render_prompt() {
    assert_input_order_template(
        "Qwen3.6",
        include_str!("fixtures/chat_templates/qwen3_6.jinja"),
        "<|im_end|>",
        "<|image_pad|>",
    );
}

#[test]
fn minimax_m3_images_match_render_prompt() {
    assert_input_order_template(
        "MiniMax M3",
        include_str!("fixtures/chat_templates/minimax_m3.jinja"),
        "[e~[",
        "<]image[>",
    );
}

#[test]
fn muse_spark_open_images_match_render_prompt() {
    assert_input_order_template(
        "Muse Spark Open",
        include_str!("fixtures/muse_spark_open_deferred_tools.jinja"),
        "<|eot|>",
        "<|patch|>",
    );
}

struct WithTemplateArgs<'a> {
    inner: &'a dyn OAIChatLikeRequest,
    args: &'a HashMap<String, serde_json::Value>,
    add_generation_prompt: Option<bool>,
}

impl<'a> WithTemplateArgs<'a> {
    fn new(
        inner: &'a dyn OAIChatLikeRequest,
        args: &'a HashMap<String, serde_json::Value>,
    ) -> Self {
        Self {
            inner,
            args,
            add_generation_prompt: None,
        }
    }
}

impl OAIChatLikeRequest for WithTemplateArgs<'_> {
    fn model(&self) -> String {
        self.inner.model()
    }

    fn messages(&self) -> Value {
        self.inner.messages()
    }

    fn typed_messages(&self) -> Option<&[dynamo_protocols::types::ChatCompletionRequestMessage]> {
        self.inner.typed_messages()
    }

    fn tools(&self) -> Option<Value> {
        self.inner.tools()
    }

    fn tool_choice(&self) -> Option<Value> {
        self.inner.tool_choice()
    }

    fn response_format(&self) -> Option<Value> {
        self.inner.response_format()
    }

    fn reasoning_effort(&self) -> Option<Value> {
        self.inner.reasoning_effort()
    }

    fn should_add_generation_prompt(&self) -> bool {
        self.add_generation_prompt
            .unwrap_or_else(|| self.inner.should_add_generation_prompt())
    }

    fn chat_template_args(&self) -> Option<&HashMap<String, serde_json::Value>> {
        Some(self.args)
    }
}

fn message_image_labels(message: &serde_json::Value) -> Vec<&str> {
    message["content"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|part| part["type"] == "image_url")
        .map(|part| {
            part["image_url"]["url"]
                .as_str()
                .unwrap()
                .strip_prefix("https://example.com/")
                .unwrap()
                .strip_suffix(".png")
                .unwrap()
        })
        .collect()
}

/// Exercise each public request representation and ensure observation neither
/// changes prompt bytes nor loses/repeats a source message or image.
fn assert_body_alignment(
    formatter: &dyn OAIPromptFormatter,
    placeholder: &str,
    body: &serde_json::Value,
    expected: &[&str],
    args: &HashMap<String, serde_json::Value>,
) -> String {
    assert_body_alignment_with_context(formatter, placeholder, body, expected, args, None, None)
}

fn assert_body_alignment_with_context(
    formatter: &dyn OAIPromptFormatter,
    placeholder: &str,
    body: &serde_json::Value,
    expected: &[&str],
    args: &HashMap<String, serde_json::Value>,
    add_generation_prompt: Option<bool>,
    reference: Option<&dyn OAIPromptFormatter>,
) -> String {
    let typed: dynamo_protocols::types::CreateChatCompletionRequest =
        serde_json::from_value(body.clone()).unwrap();
    let raw = RawRequest(body.clone());
    let messages = body["messages"].as_array().unwrap();
    let all: Vec<_> = messages.iter().flat_map(message_image_labels).collect();
    let mut expected_inventory = expected.to_vec();
    let mut inventory = all.clone();
    expected_inventory.sort();
    inventory.sort();
    assert_eq!(expected_inventory, inventory);
    let mut rendered = None;
    for (kind, inner) in [
        ("typed", &typed as &dyn OAIChatLikeRequest),
        ("raw", &raw as &dyn OAIChatLikeRequest),
    ] {
        let mut request = WithTemplateArgs::new(inner, args);
        request.add_generation_prompt = add_generation_prompt;
        let prompt = formatter.render_prompt(&request).unwrap();
        if let Some(reference) = reference {
            assert_eq!(
                prompt.as_str(),
                reference.render_prompt(&request).unwrap().as_str(),
                "unexpected prompt bytes for {kind}"
            );
        }
        let slots = rendered_labels(prompt.as_str(), placeholder, &all);
        assert_eq!(slots, expected, "unexpected prompt image slots for {kind}");
        let order = formatter
            .media_message_order(&request)
            .unwrap_or_else(|| (0..messages.len()).collect());
        let mut permutation = order.clone();
        permutation.sort();
        assert_eq!(permutation, (0..messages.len()).collect::<Vec<_>>());
        let images: Vec<_> = order
            .iter()
            .flat_map(|&i| message_image_labels(&messages[i]))
            .collect();
        assert_eq!(slots, images, "wrong image collection order for {kind}");
        let after = formatter.render_prompt(&request).unwrap();
        assert_eq!(
            prompt.as_str(),
            after.as_str(),
            "observation changed prompt bytes"
        );
        rendered = Some(prompt.as_str().to_owned());
    }
    rendered.unwrap()
}

fn assert_glm_body_alignment(
    formatter: &dyn OAIPromptFormatter,
    body: &serde_json::Value,
    expected: &[&str],
    args: &HashMap<String, serde_json::Value>,
) -> String {
    assert_body_alignment(formatter, "<|image|>", body, expected, args)
}

#[test]
fn glm_selected_template_variant_controls_image_order() {
    let disabled = GLM_TEMPLATE.replace("namespace(can_sort=true)", "namespace(can_sort=false)");
    for default_sorts in [false, true] {
        for exclude_tools_when_none in [false, true] {
            let templates = json!([
                {"name": "default", "template": if default_sorts { GLM_TEMPLATE } else { &disabled }},
                {"name": "tool_use", "template": if default_sorts { &disabled } else { GLM_TEMPLATE }}
            ]);
            let formatter = glm_formatter_with_options(templates, true, exclude_tools_when_none);
            for has_tools in [false, true] {
                for none in [false, true] {
                    let mut body = request("a", [2, 1, 0]);
                    if !has_tools {
                        body.as_object_mut().unwrap().remove("tools");
                    }
                    if none {
                        body["tool_choice"] = json!("none");
                    }
                    let uses_tool_variant = has_tools && !(none && exclude_tools_when_none);
                    let sorts = default_sorts != uses_tool_variant;
                    let expected = if sorts {
                        ["IMG_A1_", "IMG_A2_", "IMG_B1_", "IMG_C1_"]
                    } else {
                        ["IMG_C1_", "IMG_B1_", "IMG_A1_", "IMG_A2_"]
                    };
                    assert_glm_body_alignment(
                        formatter.as_ref(),
                        &body,
                        &expected,
                        &HashMap::new(),
                    );
                }
            }
        }
    }
}

#[test]
fn glm_control_literal_policy_controls_image_order() {
    for protect in [false, true] {
        let formatter = glm_formatter_with_options(json!(GLM_TEMPLATE), protect, true);
        assert_alignment(formatter.as_ref(), "<|image|>", "a<think>", false);
    }
}

#[test]
fn glm_renamed_template_helper_keeps_image_order_and_prompt_bytes() {
    // A private helper's name is not a contract for whether the template sorts.
    let source = GLM_TEMPLATE.replace("tc_id_exists", "contains_call_id");
    assert!(!source.contains("tc_id_exists"));
    let original = glm_formatter(GLM_TEMPLATE);
    let renamed = glm_formatter(&source);
    for first_id in ["a", "a<think>"] {
        for arrival in PERMUTATIONS {
            let body = request(first_id, arrival);
            let order = [0, 1, 2];
            let expected: Vec<_> = order
                .into_iter()
                .flat_map(|i| LABELS[i].iter().copied())
                .collect();
            let before =
                assert_glm_body_alignment(original.as_ref(), &body, &expected, &HashMap::new());
            let after =
                assert_glm_body_alignment(renamed.as_ref(), &body, &expected, &HashMap::new());
            assert_eq!(before, after);
        }
    }
}

fn multi_round_request() -> serde_json::Value {
    let mut first = request("a", [2, 1, 0]);
    let mut second = request("a<think>", [2, 1, 0]);
    // Distinct source identities and labels make cross-round swaps observable.
    for message in second["messages"].as_array_mut().unwrap() {
        if let Some(calls) = message["tool_calls"].as_array_mut() {
            for call in calls {
                call["id"] = json!(format!("round2_{}", call["id"].as_str().unwrap()));
            }
        }
        if let Some(id) = message["tool_call_id"].as_str() {
            message["tool_call_id"] = json!(format!("round2_{id}"));
        }
        if let Some(parts) = message["content"].as_array_mut() {
            for part in parts {
                if let Some(text) = part["text"].as_str() {
                    part["text"] = json!(text.replace("IMG_", "ROUND2_"));
                }
                if let Some(url) = part["image_url"]["url"].as_str() {
                    part["image_url"]["url"] = json!(url.replace("IMG_", "ROUND2_"));
                }
            }
        }
    }
    let messages = first["messages"].as_array_mut().unwrap();
    messages.push(json!({"role": "assistant", "content": "I inspected the first cameras."}));
    messages.push(json!({"role": "user", "content": [
        {"type": "text", "text": "USER_IMAGE_"},
        {"type": "image_url", "image_url": {"url": "https://example.com/USER_IMAGE_.png"}}
    ]}));
    messages.extend(second["messages"].as_array().unwrap()[1..].iter().cloned());
    first
}

fn assert_multi_round_alignment(
    formatter: &dyn OAIPromptFormatter,
    placeholder: &str,
    expected_arrival_order: bool,
) {
    let expected = if expected_arrival_order {
        [
            "IMG_C1_",
            "IMG_B1_",
            "IMG_A1_",
            "IMG_A2_",
            "USER_IMAGE_",
            "ROUND2_C1_",
            "ROUND2_B1_",
            "ROUND2_A1_",
            "ROUND2_A2_",
        ]
    } else {
        [
            "IMG_A1_",
            "IMG_A2_",
            "IMG_B1_",
            "IMG_C1_",
            "USER_IMAGE_",
            "ROUND2_A1_",
            "ROUND2_A2_",
            "ROUND2_B1_",
            "ROUND2_C1_",
        ]
    };
    assert_body_alignment(
        formatter,
        placeholder,
        &multi_round_request(),
        &expected,
        &HashMap::from([("current_date".into(), json!("2026-12-04"))]),
    );
}

#[test]
fn glm_multiple_rounds_preserve_user_images_between_tool_runs() {
    assert_glm_body_alignment(
        glm_formatter(GLM_TEMPLATE).as_ref(),
        &multi_round_request(),
        &[
            "IMG_A1_",
            "IMG_A2_",
            "IMG_B1_",
            "IMG_C1_",
            "USER_IMAGE_",
            "ROUND2_A1_",
            "ROUND2_A2_",
            "ROUND2_B1_",
            "ROUND2_C1_",
        ],
        &HashMap::new(),
    );
}

#[test]
fn glm_shared_formatter_has_no_cross_request_order_state() {
    let formatter = glm_formatter(GLM_TEMPLATE);
    let mut workers = Vec::new();
    for i in 0..12 {
        let formatter = formatter.clone();
        workers.push(std::thread::spawn(move || {
            for iteration in 0..8 {
                let arrival = PERMUTATIONS[(i + iteration) % PERMUTATIONS.len()];
                let first_id = if i % 2 == 0 { "a" } else { "a<think>" };
                let body = request(first_id, arrival);
                let order = [0, 1, 2];
                let expected: Vec<_> = order
                    .into_iter()
                    .flat_map(|i| LABELS[i].iter().copied())
                    .collect();
                assert_glm_body_alignment(formatter.as_ref(), &body, &expected, &HashMap::new());
            }
        }));
    }
    for worker in workers {
        worker.join().unwrap();
    }
}

/// Count source-message conversion separately from probe-context argument reads.
struct ObservedTypedRequest {
    inner: dynamo_protocols::types::CreateChatCompletionRequest,
    add_generation_prompt: bool,
    json_override_reads: Cell<usize>,
    messages_reads: Cell<usize>,
    template_args_reads: Cell<usize>,
}

impl ObservedTypedRequest {
    fn new(body: serde_json::Value, add_generation_prompt: bool) -> Self {
        Self {
            inner: serde_json::from_value(body).unwrap(),
            add_generation_prompt,
            json_override_reads: Cell::new(0),
            messages_reads: Cell::new(0),
            template_args_reads: Cell::new(0),
        }
    }

    fn assert_no_conversion(&self, expected_args_reads: usize) {
        assert_eq!(
            self.json_override_reads.get(),
            0,
            "entered messages_to_json"
        );
        assert_eq!(self.messages_reads.get(), 0, "converted messages");
        assert_eq!(
            self.template_args_reads.get(),
            expected_args_reads,
            "unexpected template-args lookups"
        );
    }
}

impl OAIChatLikeRequest for ObservedTypedRequest {
    fn model(&self) -> String {
        self.inner.model()
    }

    fn messages(&self) -> Value {
        self.messages_reads.set(self.messages_reads.get() + 1);
        self.inner.messages()
    }

    fn template_messages_json_override(&self) -> Option<serde_json::Value> {
        self.json_override_reads
            .set(self.json_override_reads.get() + 1);
        None
    }

    fn typed_messages(&self) -> Option<&[dynamo_protocols::types::ChatCompletionRequestMessage]> {
        self.inner.typed_messages()
    }

    fn tools(&self) -> Option<Value> {
        self.inner.tools()
    }

    fn should_add_generation_prompt(&self) -> bool {
        self.add_generation_prompt
    }

    fn chat_template_args(&self) -> Option<&HashMap<String, serde_json::Value>> {
        self.template_args_reads
            .set(self.template_args_reads.get() + 1);
        None
    }
}

fn text_only_tool_history(content: serde_json::Value) -> serde_json::Value {
    let mut body = request("a", [2, 1, 0]);
    for message in body["messages"].as_array_mut().unwrap() {
        if message["role"] == "tool" {
            message["content"] = content.clone();
        }
    }
    body
}

#[test]
fn glm_guard_no_tools_skips_conversion_of_user_image() {
    let formatter = glm_formatter(GLM_TEMPLATE);
    let body = json!({"model": "test", "messages": [{"role": "user", "content": [
        {"type": "text", "text": "Describe the image."},
        {"type": "image_url", "image_url": {
            "url": "data:image/png;base64,AA=="
        }}
    ]}]});
    for generation in [false, true] {
        let request = ObservedTypedRequest::new(body.clone(), generation);
        assert!(formatter.media_message_order(&request).is_none());
        request.assert_no_conversion(0);
    }
}

#[test]
fn glm_guard_text_only_generation_skips_message_conversion() {
    let formatter = glm_formatter(GLM_TEMPLATE);
    for content in [
        json!("text result"),
        json!([{"type": "text", "text": "text result"}]),
        json!([]),
    ] {
        let request = ObservedTypedRequest::new(text_only_tool_history(content), true);
        assert_eq!(
            formatter.media_message_order(&request),
            Some(vec![0, 1, 4, 3, 2])
        );
        request.assert_no_conversion(4);
    }
}

#[test]
fn glm_guard_user_image_with_text_only_tool_results_skips_conversion() {
    let formatter = glm_formatter(GLM_TEMPLATE);
    let mut body = text_only_tool_history(json!("text result"));
    body["messages"][0]["content"] = json!([
        {"type": "text", "text": "USER_IMAGE_"},
        {"type": "image_url", "image_url": {"url": "https://example.com/USER_IMAGE_.png"}}
    ]);
    let request = ObservedTypedRequest::new(body, true);
    assert_eq!(
        formatter.media_message_order(&request),
        Some(vec![0, 1, 4, 3, 2])
    );
    request.assert_no_conversion(4);
    // The image in a non-tool turn remains in the same position when only
    // image-free tool turns move around it.
    let prompt = formatter.render_prompt(&request).unwrap();
    assert_eq!(prompt.as_str().matches("<|image|>").count(), 1);
    assert!(
        prompt
            .as_str()
            .contains("USER_IMAGE_<|begin_of_image|><|image|>")
    );
}

#[test]
fn glm_guard_text_only_continuation_preserves_final_message_order_check() {
    let formatter = glm_formatter(GLM_TEMPLATE);
    for content in [
        json!("text result"),
        json!([{"type": "text", "text": "text result"}]),
        json!([]),
    ] {
        let request = ObservedTypedRequest::new(text_only_tool_history(content), false);
        let order = formatter.media_message_order(&request).unwrap();
        assert_eq!(order, vec![0, 1, 4, 3, 2]);
        // Dynamo's continue_final_message guard must still be able to reject
        // a request whose final source turn renders before another turn.
        assert_ne!(order.last(), Some(&(order.len() - 1)));
        request.assert_no_conversion(4);
    }
}

#[test]
fn glm_guard_tool_media_modalities_still_observe_rendered_order() {
    let formatter = glm_formatter(GLM_TEMPLATE);
    for part in [
        json!({"type": "image_url", "image_url": {"url": "https://example.com/image.png"}}),
        json!({"type": "video_url", "video_url": {"url": "https://example.com/video.mp4"}}),
        json!({"type": "audio_url", "audio_url": {"url": "https://example.com/audio.wav"}}),
        json!({"type": "custom", "kind": "sensor", "fields": {"payload": "value"}}),
    ] {
        let mut body = text_only_tool_history(json!("text result"));
        body["messages"][2]["content"] = json!([part]);
        let request = ObservedTypedRequest::new(body, true);
        let order = formatter.media_message_order(&request).unwrap();
        assert_eq!(order, vec![0, 1, 4, 3, 2]);
        request.assert_no_conversion(4);
    }
}

#[test]
fn glm_ordinary_prompt_bytes_do_not_depend_on_result_arrival_order() {
    let formatter = glm_formatter(GLM_TEMPLATE);
    let sorted = request("a", [0, 1, 2]);
    let sorted_typed: dynamo_protocols::types::CreateChatCompletionRequest =
        serde_json::from_value(sorted.clone()).unwrap();
    let sorted_raw = RawRequest(sorted);
    for arrival in PERMUTATIONS {
        let body = request("a", arrival);
        let typed: dynamo_protocols::types::CreateChatCompletionRequest =
            serde_json::from_value(body.clone()).unwrap();
        let raw = RawRequest(body);
        for (actual, already_sorted) in [
            (
                &typed as &dyn OAIChatLikeRequest,
                &sorted_typed as &dyn OAIChatLikeRequest,
            ),
            (
                &raw as &dyn OAIChatLikeRequest,
                &sorted_raw as &dyn OAIChatLikeRequest,
            ),
        ] {
            assert_eq!(
                formatter.render_prompt(actual).unwrap().as_str(),
                formatter.render_prompt(already_sorted).unwrap().as_str(),
                "ordinary prompt changed for arrival={arrival:?}"
            );
        }
    }
}

#[test]
fn glm_typed_and_raw_hooks_match_both_rendering_paths() {
    let formatter = glm_formatter(GLM_TEMPLATE);
    for first_id in ["a", "a<think>"] {
        for arrival in PERMUTATIONS {
            let body = request(first_id, arrival);
            let typed: dynamo_protocols::types::CreateChatCompletionRequest =
                serde_json::from_value(body.clone()).unwrap();
            let raw = RawRequest(body.clone());
            let identity: Vec<_> = (0..body["messages"].as_array().unwrap().len()).collect();
            let typed_order = formatter
                .media_message_order(&typed)
                .unwrap_or_else(|| identity.clone());
            assert_eq!(
                typed_order,
                formatter.media_message_order(&raw).unwrap_or(identity)
            );
            let expected: Vec<_> = typed_order
                .iter()
                .flat_map(|&i| message_image_labels(&body["messages"][i]))
                .collect();
            for input in [
                &typed as &dyn OAIChatLikeRequest,
                &raw as &dyn OAIChatLikeRequest,
            ] {
                let bare = formatter.render(input).unwrap();
                let protected = formatter.render_prompt(input).unwrap();
                assert_eq!(prompt_image_labels(&bare, "<|image|>"), expected);
                assert_eq!(
                    prompt_image_labels(protected.as_str(), "<|image|>"),
                    expected
                );
                // The template doesn't print the IDs, so their control-literal
                // protection changes neither path's output once pre-sorted.
                assert_eq!(bare, protected.as_str());
            }
        }
    }
}

#[test]
fn non_glm_template_preserves_result_arrival_order() {
    let config: ChatTemplate = serde_json::from_value(json!({
        "chat_template": include_str!("fixtures/chat_templates/qwen3_vl.jinja"),
        "eos_token": "<|im_end|>"
    }))
    .unwrap();
    let PromptFormatter::OAI(formatter) =
        PromptFormatter::from_parts(config, ContextMixins::new(&[]), true).unwrap();
    for arrival in PERMUTATIONS {
        let body = request("a", arrival);
        let typed: dynamo_protocols::types::CreateChatCompletionRequest =
            serde_json::from_value(body.clone()).unwrap();
        let raw = RawRequest(body);
        let expected: Vec<_> = arrival
            .into_iter()
            .flat_map(|i| LABELS[i].iter().copied())
            .collect();
        for input in [
            &typed as &dyn OAIChatLikeRequest,
            &raw as &dyn OAIChatLikeRequest,
        ] {
            assert!(formatter.media_message_order(input).is_none());
            let prompt = formatter.render_prompt(input).unwrap();
            assert_eq!(
                prompt_image_labels(prompt.as_str(), "<|image_pad|>"),
                expected
            );
        }
    }
}

#[test]
fn glm_raw_packed_results_retain_main_limitations() {
    // Packed tool outputs cannot be represented by typed Chat messages. They
    // may be reordered *within* a message by Jinja, which a source-message
    // permutation cannot express. This deliberately records main's limitation;
    // the pre-sort fix must not pretend to solve it or introduce a new order.
    let mut body = request("a", [2, 1, 0]);
    body["messages"][3]["content"] = json!([{"id": "b", "output": "packed text result"}]);
    assert!(
        serde_json::from_value::<dynamo_protocols::types::CreateChatCompletionRequest>(
            body.clone()
        )
        .is_err()
    );
    let formatter = glm_formatter(GLM_TEMPLATE);
    let raw = RawRequest(body.clone());
    let order = formatter
        .media_message_order(&raw)
        .unwrap_or_else(|| (0..body["messages"].as_array().unwrap().len()).collect());
    assert_eq!(order, vec![0, 1, 2, 3, 4]);
    let expected_prompt = ["IMG_A1_", "IMG_A2_", "IMG_C1_"];
    for prompt in [
        formatter.render(&raw).unwrap(),
        formatter.render_prompt(&raw).unwrap().as_str().to_owned(),
    ] {
        assert_eq!(prompt_image_labels(&prompt, "<|image|>"), expected_prompt);
    }
    let supplied: Vec<_> = order
        .iter()
        .flat_map(|&i| message_image_labels(&body["messages"][i]))
        .collect();
    assert_eq!(supplied, ["IMG_C1_", "IMG_A1_", "IMG_A2_"]);
    assert_ne!(expected_prompt.as_slice(), supplied);
}

#[test]
fn glm_equivalent_sort_settings_preserve_their_behavior() {
    assert_eq!(GLM_TEMPLATE.matches("namespace(can_sort=true)").count(), 1);
    // MiniJinja accepts Boolean aliases, grouping, and trailing call commas.
    for (initializer, enabled) in [
        ("true", true),
        ("True", true),
        ("false", false),
        ("False", false),
    ] {
        let reference = glm_formatter(&GLM_TEMPLATE.replace(
            "namespace(can_sort=true)",
            &format!("namespace(can_sort={initializer})"),
        ));
        for value in [
            initializer.to_string(),
            format!("{initializer},"),
            format!("({initializer})"),
            format!("({initializer}),"),
            format!("(({initializer}))"),
            format!("(({initializer})),"),
        ] {
            let compact = format!("namespace(can_sort={value})");
            let spaced = compact
                .replace('(', "(\n    ")
                .replace(')', "\n)")
                .replace('=', " = ");
            for expression in [compact, spaced] {
                let formatter =
                    glm_formatter(&GLM_TEMPLATE.replace("namespace(can_sort=true)", &expression));
                let arrival = [2, 1, 0];
                let body = request("a", arrival);
                let expected_order = if enabled { [0, 1, 2] } else { arrival };
                let expected: Vec<_> = expected_order
                    .into_iter()
                    .flat_map(|i| LABELS[i].iter().copied())
                    .collect();
                let prompt = assert_glm_body_alignment(
                    formatter.as_ref(),
                    &body,
                    &expected,
                    &HashMap::new(),
                );
                assert_eq!(
                    prompt,
                    reference.render_prompt(&RawRequest(body)).unwrap().as_str(),
                    "initializer={expression:?}",
                );
            }
        }
    }
}

#[test]
fn glm_control_literal_shielding_preserves_string_id_match_decisions() {
    // These are schema-valid string fields, including malformed histories.
    // A marker/placeholder-looking *different* ID must never become a matching
    // one as a side effect of shielding; missing/duplicate matches keep arrival
    // order. Matching unique IDs, including marker prefixes, use call order.
    let cases = [
        (
            ["a<think>", "b</think>", "c<|observation|>"],
            ["a<think>", "b</think>", "c<|observation|>"],
            true,
        ),
        (
            ["<thi", "<tool_cal", "<|observatio"],
            ["<thi", "<tool_cal", "<|observatio"],
            true,
        ),
        (
            ["a<|user|>", "a__DYNAMO_CONTROL_LITERAL_0_", "c"],
            ["a<|user|>", "a__DYNAMO_CONTROL_LITERAL_0_", "c"],
            true,
        ),
        (
            ["<|assistant|>", "__DYNAMO_CONTROL_LITERALABCDEFGH_0_", "c"],
            ["<|assistant|>", "__DYNAMO_CONTROL_LITERALABCDEFGH_0_", "c"],
            true,
        ),
        (
            ["a<|user|>", "b", "c"],
            ["a__DYNAMO_CONTROL_LITERAL_0_", "b", "c"],
            false,
        ),
        (
            ["a<think>", "b", "c"],
            ["a<think>", "b", "unknown<|observation|>"],
            false,
        ),
        (["a<think>", "b", "c"], ["", "b", "c"], false),
        (
            ["duplicate<think>", "duplicate<think>", "c"],
            ["duplicate<think>", "duplicate<think>", "c"],
            false,
        ),
        (["a<think>", "b", "c"], ["b", "b", "c"], false),
        (["", "b", "c"], ["", "b", "c"], false),
    ];
    let formatter = glm_formatter(GLM_TEMPLATE);
    for (call_ids, result_ids, should_sort) in cases {
        for arrival in [[2, 1, 0], [1, 2, 0]] {
            let mut body = request("a", arrival);
            for (i, id) in call_ids.into_iter().enumerate() {
                body["messages"][1]["tool_calls"][i]["id"] = json!(id);
            }
            for (offset, i) in arrival.into_iter().enumerate() {
                body["messages"][offset + 2]["tool_call_id"] = json!(result_ids[i]);
            }
            let expected_order = if should_sort { [0, 1, 2] } else { arrival };
            let expected: Vec<_> = expected_order
                .into_iter()
                .flat_map(|i| LABELS[i].iter().copied())
                .collect();
            assert_glm_body_alignment(formatter.as_ref(), &body, &expected, &HashMap::new());
        }
    }
}

#[test]
fn glm_sort_detection_follows_template_behavior_not_spelling() {
    let base = "namespace(can_sort=true)";
    let enabled = [
        GLM_TEMPLATE.replace(base, "namespace(can_sort=true, seen=0)"),
        GLM_TEMPLATE.replace(base, "namespace(seen=0, can_sort=true)"),
        GLM_TEMPLATE.replace(base, "namespace(can_sort=not false)"),
        GLM_TEMPLATE.replace(base, "namespace(can_sort=1)"),
        GLM_TEMPLATE.replace(base, "namespace(can_sort=false or true)"),
        format!(
            "{{%- set sort_on = true -%}}{}",
            GLM_TEMPLATE.replace(base, "namespace(can_sort=sort_on)"),
        ),
        GLM_TEMPLATE.replace(base, "namespace(can_sort=enable_sort|default(true))"),
        GLM_TEMPLATE.replace(
            base,
            "namespace(can_sort=false) -%}{%- set ns_chk.can_sort = true",
        ),
        GLM_TEMPLATE.replace("ns_chk", "ns_ok"),
    ];
    let disabled = [
        GLM_TEMPLATE.replace(base, "namespace(can_sort=not true)"),
        GLM_TEMPLATE.replace(base, "namespace(can_sort=0)"),
        GLM_TEMPLATE.replace(base, "namespace(can_sort=false, seen=0)"),
        GLM_TEMPLATE.replace(base, "namespace(can_sort=true and false)"),
        GLM_TEMPLATE.replace(
            base,
            "namespace(can_sort=false) -%}{#- namespace(can_sort=true) -#}{%- set unused = 0",
        ),
    ];
    for (sources, arrival_order) in [(enabled.to_vec(), false), (disabled.to_vec(), true)] {
        for source in sources {
            let formatter = glm_formatter(&source);
            for first_id in ["a", "a<think>"] {
                assert_alignment(formatter.as_ref(), "<|image|>", first_id, arrival_order);
            }
        }
    }
}

#[test]
fn id_sorted_results_are_not_misclassified_as_call_order() {
    let source = r#"
{%- for m in messages | selectattr('role', 'equalto', 'tool') | sort(attribute='tool_call_id') -%}
    {%- if m.content is string -%}
        {{- m.content -}}
    {%- else -%}
        {%- for part in m.content -%}
            {%- if part.type == 'text' -%}
                {{- part.text -}}
            {%- elif part.type in ['image', 'image_url'] -%}
                {{- '<|image|>' -}}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}
{%- endfor -%}
"#;
    let formatter = glm_formatter(source);
    // Actual call order is b,a,c; results already arrive in lexical a,b,c
    // order. Therefore ID sorting keeps the original prompt/media pairing.
    let mut body = request("a", [0, 1, 2]);
    body["messages"][1]["tool_calls"]
        .as_array_mut()
        .unwrap()
        .swap(0, 1);
    assert_glm_body_alignment(
        formatter.as_ref(),
        &body,
        &["IMG_A1_", "IMG_A2_", "IMG_B1_", "IMG_C1_"],
        &HashMap::new(),
    );
}

#[test]
fn glm_request_context_controls_tool_result_sorting() {
    #[derive(Clone, Copy)]
    enum Context {
        ResponseFormat,
        ResponseFormatWithArgs,
        GenerationPrompt,
        ToolName,
        ToolCount,
    }

    let base = "namespace(can_sort=true)";
    let enabled_reference = glm_formatter(GLM_TEMPLATE);
    let disabled = GLM_TEMPLATE.replace(base, "namespace(can_sort=false)");
    let disabled_reference = glm_formatter(&disabled);
    for (context, predicate) in [
        (Context::ResponseFormat, "response_format is defined"),
        (
            Context::ResponseFormatWithArgs,
            "response_format is defined",
        ),
        (Context::GenerationPrompt, "not add_generation_prompt"),
        (Context::ToolName, "tools[0].function.name == 'camera_a'"),
        (Context::ToolCount, "(tools|length) > 2"),
    ] {
        let source = GLM_TEMPLATE.replace(base, &format!("namespace(can_sort={predicate})"));
        let formatter = glm_formatter(&source);
        for enabled in [true, false] {
            let mut body = request("a", [2, 1, 0]);
            let mut generation = true;
            match context {
                Context::ResponseFormat | Context::ResponseFormatWithArgs => {
                    if enabled {
                        body["response_format"] = json!({"type": "json_object"});
                    }
                }
                Context::GenerationPrompt => generation = !enabled,
                Context::ToolName => {
                    if !enabled {
                        body["tools"][0]["function"]["name"] = json!("other_camera");
                    }
                }
                Context::ToolCount => {
                    if !enabled {
                        body["tools"].as_array_mut().unwrap().truncate(2);
                    }
                }
            }
            let args = if matches!(context, Context::ResponseFormatWithArgs) {
                HashMap::from([
                    ("enable_thinking".to_owned(), json!(true)),
                    ("truncate_history_thinking".to_owned(), json!(false)),
                ])
            } else {
                HashMap::new()
            };
            let order = if enabled { [0, 1, 2] } else { [2, 1, 0] };
            let expected: Vec<_> = order
                .into_iter()
                .flat_map(|i| LABELS[i].iter().copied())
                .collect();
            let reference = if enabled {
                enabled_reference.as_ref()
            } else {
                disabled_reference.as_ref()
            };
            assert_body_alignment_with_context(
                formatter.as_ref(),
                "<|image|>",
                &body,
                &expected,
                &args,
                Some(generation),
                Some(reference),
            );
        }
    }
}

#[test]
fn glm_request_sort_probe_matches_render_context_precedence() {
    let base = "namespace(can_sort=true)";
    let disabled = GLM_TEMPLATE.replace(base, "namespace(can_sort=false)");
    let enabled_reference = glm_formatter(GLM_TEMPLATE);
    let disabled_reference = glm_formatter(&disabled);
    // Defined base fields win; an undefined field can fall through to args.
    for (predicate, key, first_value, second_value, enabled) in [
        (
            "not add_generation_prompt",
            "add_generation_prompt",
            json!(false),
            json!(true),
            false,
        ),
        ("tools is not none", "tools", json!(null), json!([]), true),
        (
            "bos_token != 'request_token'",
            "bos_token",
            json!("request_token"),
            json!("other_token"),
            true,
        ),
        (
            "eos_token == 'request_token'",
            "eos_token",
            json!("request_token"),
            json!("other_token"),
            false,
        ),
        (
            "unk_token != 'request_token'",
            "unk_token",
            json!("request_token"),
            json!("other_token"),
            true,
        ),
        (
            "response_format is defined",
            "response_format",
            json!(null),
            json!({"type": "json_object"}),
            true,
        ),
    ] {
        let formatter =
            glm_formatter(&GLM_TEMPLATE.replace(base, &format!("namespace(can_sort={predicate})")));
        for value in [first_value, second_value] {
            let args = HashMap::from([(key.to_owned(), value)]);
            let body = request("a<think>", [2, 1, 0]);
            let expected_order = if enabled { [0, 1, 2] } else { [2, 1, 0] };
            let expected: Vec<_> = expected_order
                .into_iter()
                .flat_map(|i| LABELS[i].iter().copied())
                .collect();
            let prompt = assert_glm_body_alignment(formatter.as_ref(), &body, &expected, &args);
            let raw = RawRequest(body);
            let reference_request = WithTemplateArgs::new(&raw, &args);
            let reference = if enabled {
                enabled_reference.as_ref()
            } else {
                disabled_reference.as_ref()
            };
            assert_eq!(
                prompt,
                reference
                    .render_prompt(&reference_request)
                    .unwrap()
                    .as_str(),
                "predicate={predicate:?}, args={args:?}",
            );
        }
    }
}

#[test]
fn glm_request_template_args_control_tool_result_sorting() {
    let base = "namespace(can_sort=true)";
    let disabled = GLM_TEMPLATE.replace(base, "namespace(can_sort=false)");
    let enabled_reference = glm_formatter(GLM_TEMPLATE);
    let disabled_reference = glm_formatter(&disabled);
    for default_enabled in [false, true] {
        let conditional = GLM_TEMPLATE.replace(
            base,
            &format!("namespace(can_sort=enable_sort|default({default_enabled}))"),
        );
        let opposite = if default_enabled {
            &disabled
        } else {
            GLM_TEMPLATE
        };
        for tool_use in [false, true] {
            let formatter = glm_formatter_with_options(
                json!([
                    {"name": "default", "template": if tool_use { opposite } else { &conditional }},
                    {"name": "tool_use", "template": if tool_use { &conditional } else { opposite }}
                ]),
                true,
                true,
            );
            for flag in [Some(true), Some(false), None] {
                let enabled = flag.unwrap_or(default_enabled);
                let args: HashMap<_, _> = flag
                    .into_iter()
                    .map(|value| ("enable_sort".to_owned(), json!(value)))
                    .collect();
                let reference = if enabled {
                    enabled_reference.as_ref()
                } else {
                    disabled_reference.as_ref()
                };
                let mut body = request("a", [2, 1, 0]);
                if !tool_use {
                    body.as_object_mut().unwrap().remove("tools");
                }
                let expected_order = if enabled { [0, 1, 2] } else { [2, 1, 0] };
                let expected: Vec<_> = expected_order
                    .into_iter()
                    .flat_map(|i| LABELS[i].iter().copied())
                    .collect();
                let prompt = assert_glm_body_alignment(formatter.as_ref(), &body, &expected, &args);
                let raw = RawRequest(body);
                let reference_request = WithTemplateArgs::new(&raw, &args);
                assert_eq!(
                    prompt,
                    reference
                        .render_prompt(&reference_request)
                        .unwrap()
                        .as_str(),
                    "default={default_enabled}, flag={flag:?}, tool_use={tool_use}",
                );
            }
        }
    }
}

#[test]
fn glm_request_probe_uses_effective_tool_description_shielding() {
    let source = GLM_TEMPLATE.replace(
        "namespace(can_sort=true)",
        "namespace(can_sort=probe_context|default(false) and tools[0].function.description != '<think>')",
    );
    let args = HashMap::from([("probe_context".to_owned(), json!(true))]);
    for protect in [false, true] {
        let formatter = glm_formatter_with_options(json!(&source), protect, true);
        let mut body = request("a", [2, 1, 0]);
        body["tools"][0]["function"]["description"] = json!("<think>");
        let expected_order = if protect { [0, 1, 2] } else { [2, 1, 0] };
        let expected: Vec<_> = expected_order
            .into_iter()
            .flat_map(|i| LABELS[i].iter().copied())
            .collect();
        assert_glm_body_alignment(formatter.as_ref(), &body, &expected, &args);

        let typed: dynamo_protocols::types::CreateChatCompletionRequest =
            serde_json::from_value(body.clone()).unwrap();
        let raw = RawRequest(body);
        let arrival: Vec<_> = [2, 1, 0]
            .into_iter()
            .flat_map(|i| LABELS[i].iter().copied())
            .collect();
        for inner in [
            &typed as &dyn OAIChatLikeRequest,
            &raw as &dyn OAIChatLikeRequest,
        ] {
            let request = WithTemplateArgs::new(inner, &args);
            // Bare render never shields the description, even when the
            // formatter's render_prompt configuration enables protection.
            let prompt = formatter.render(&request).unwrap();
            assert_eq!(prompt_image_labels(&prompt, "<|image|>"), arrival);
        }
    }
}

#[test]
fn glm_route_template_args_preserve_order_and_reasoning() {
    let formatter = glm_formatter(GLM_TEMPLATE);
    let expected = ["IMG_A1_", "IMG_A2_", "IMG_B1_", "IMG_C1_"];
    for (args, effort) in [
        (
            HashMap::from([
                ("enable_thinking".to_owned(), json!(true)),
                ("truncate_history_thinking".to_owned(), json!(false)),
            ]),
            "Max",
        ),
        (
            HashMap::from([
                ("reasoning_effort".to_owned(), json!("high")),
                ("thinking".to_owned(), json!(true)),
                ("enable_thinking".to_owned(), json!(true)),
            ]),
            "High",
        ),
    ] {
        for arrival in [[0, 1, 2], [2, 1, 0]] {
            let body = request("a", arrival);
            let prompt = assert_glm_body_alignment(formatter.as_ref(), &body, &expected, &args);
            assert!(prompt.contains(&format!("Reasoning Effort: {effort}")));
            let sorted = RawRequest(request("a", [0, 1, 2]));
            let sorted = WithTemplateArgs::new(&sorted, &args);
            assert_eq!(prompt, formatter.render_prompt(&sorted).unwrap().as_str());
        }
    }
}

#[test]
fn glm_scoped_and_included_sort_flags_remain_request_sensitive() {
    let base = "namespace(can_sort=true)";
    let self_default = format!(
        "{{%- set enable_sort = enable_sort|default(false) -%}}{}",
        GLM_TEMPLATE.replace(base, "namespace(can_sort=enable_sort)"),
    );
    let with_scope = format!(
        "{{%- with local_sort = enable_sort|default(false) -%}}{}{{%- endwith -%}}",
        GLM_TEMPLATE.replace(base, "namespace(can_sort=local_sort)"),
    );
    let sliced = GLM_TEMPLATE.replace(
        base,
        "namespace(can_sort=(sort_values|default([false]))[:1][0])",
    );
    let included = format!(
        "{{%- set sort_config = namespace(enabled=false) -%}}{{%- include 'sort_settings' -%}}{}",
        GLM_TEMPLATE.replace(base, "namespace(can_sort=sort_config.enabled)"),
    );
    let enabled_reference = glm_formatter(GLM_TEMPLATE);
    let disabled = GLM_TEMPLATE.replace(base, "namespace(can_sort=false)");
    let disabled_reference = glm_formatter(&disabled);
    for (name, key, source, partial) in [
        ("self-default", "enable_sort", self_default, None),
        ("with", "enable_sort", with_scope, None),
        ("slice", "sort_values", sliced, None),
        (
            "include",
            "enable_sort",
            included,
            Some("{%- set sort_config.enabled = enable_sort|default(false) -%}"),
        ),
    ] {
        let mut templates = vec![
            json!({"name": "default", "template": &source}),
            json!({"name": "tool_use", "template": &source}),
        ];
        if let Some(partial) = partial {
            templates.push(json!({"name": "sort_settings", "template": partial}));
        }
        let formatter = glm_formatter_with_options(json!(templates), true, true);
        for enabled in [true, false] {
            let value = if key == "sort_values" {
                json!([enabled])
            } else {
                json!(enabled)
            };
            let args = HashMap::from([(key.to_owned(), value)]);
            let reference = if enabled {
                enabled_reference.as_ref()
            } else {
                disabled_reference.as_ref()
            };
            for tool_use in [false, true] {
                let mut body = request("a", [2, 1, 0]);
                if !tool_use {
                    body.as_object_mut().unwrap().remove("tools");
                }
                let order = if enabled { [0, 1, 2] } else { [2, 1, 0] };
                let expected: Vec<_> = order
                    .into_iter()
                    .flat_map(|i| LABELS[i].iter().copied())
                    .collect();
                let prompt = assert_glm_body_alignment(formatter.as_ref(), &body, &expected, &args);
                let raw = RawRequest(body);
                let reference_request = WithTemplateArgs::new(&raw, &args);
                assert_eq!(
                    prompt,
                    reference
                        .render_prompt(&reference_request)
                        .unwrap()
                        .as_str(),
                    "source={name}, enabled={enabled}, tool_use={tool_use}",
                );
            }
        }
    }
}

#[test]
fn glm_request_sort_guards_preserve_continuation_order() {
    let source = GLM_TEMPLATE.replace(
        "namespace(can_sort=true)",
        "namespace(can_sort=enable_sort|default(false))",
    );
    let formatter = glm_formatter(&source);
    for enabled in [true, false] {
        let args = HashMap::from([("enable_sort".to_owned(), json!(enabled))]);
        for (arrival, unresolved) in [([0, 1, 2], false), ([2, 1, 0], false), ([2, 1, 0], true)] {
            let mut body = request("a<think>", arrival);
            for message in body["messages"].as_array_mut().unwrap() {
                if message["role"] == "tool" {
                    message["content"] = json!("text result");
                }
            }
            if unresolved {
                body["messages"][4]["tool_call_id"] = json!("unknown");
            }
            let observed = ObservedTypedRequest::new(body, false);
            let request = WithTemplateArgs::new(&observed, &args);
            let order = formatter
                .media_message_order(&request)
                .unwrap_or_else(|| (0..5).collect());
            let mut permutation = order.clone();
            permutation.sort();
            assert_eq!(permutation, vec![0, 1, 2, 3, 4]);
            let moves_final = enabled && !unresolved && arrival != [0, 1, 2];
            assert_eq!(
                order,
                if moves_final {
                    vec![0, 1, 4, 3, 2]
                } else {
                    vec![0, 1, 2, 3, 4]
                }
            );
            assert_eq!(order.last() == Some(&4), !moves_final);
            observed.assert_no_conversion(0);
        }
    }
}
