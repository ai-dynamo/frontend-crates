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
use dynamo_renderer::qwen4::Qwen4Formatter;
use dynamo_renderer::{
    ChatTemplate, ChatTemplateContentFormat, ContextMixins, MediaPlaceholders, OAIChatLikeRequest,
    OAIPromptFormatter, PromptFormatter,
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
    (
        "muse-spark-open",
        include_str!("fixtures/muse_spark_open_deferred_tools.jinja"),
        "<|eot|>",
        "<|patch|>",
        true,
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
    ("Qwen4Formatter", "native: call order"),
    ("ErgoFormatter", "not applicable: rejects non-text content"),
    (
        "InklingFormatter",
        "not applicable: rejects images in tool results",
    ),
    ("DeepSeekV4Formatter", "not applicable: renders no images"),
    ("DeepSeekV32Formatter", "not applicable: renders no images"),
    ("NoOpFormatter", "not applicable: renders no images"),
    (
        "WholeText",
        "wrapper: forwards the order of the native formatter it wraps",
    ),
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
    let native: [(&str, Arc<dyn OAIPromptFormatter>, &str, bool); 4] = [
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
        (
            "qwen4",
            Arc::new(Qwen4Formatter::new(true)),
            "<|image_pad|>",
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
    glm_formatter_with_content_format(
        templates,
        protect_control_literals,
        exclude_tools_when_none,
        ChatTemplateContentFormat::Auto,
    )
}

fn glm_formatter_with_content_format(
    templates: serde_json::Value,
    protect_control_literals: bool,
    exclude_tools_when_none: bool,
    content_format: ChatTemplateContentFormat,
) -> Arc<dyn OAIPromptFormatter> {
    let mut config: serde_json::Value = serde_json::from_str(GLM_TOKENIZER_CONFIG).unwrap();
    config["chat_template"] = templates;
    let config = serde_json::from_value::<ChatTemplate>(config)
        .unwrap()
        .with_tokenizer_json(GLM_ADDED_TOKENS)
        .unwrap()
        .with_request_control_tokens_as_text(protect_control_literals);
    let PromptFormatter::OAI(formatter) = PromptFormatter::from_parts_with_content_format(
        config,
        ContextMixins::new(&[]),
        exclude_tools_when_none,
        content_format,
    )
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
    let config: ChatTemplate = serde_json::from_value(json!({
        "chat_template": include_str!("fixtures/muse_spark_open_deferred_tools.jinja"),
        "eos_token": "<|eot|>",
    }))
    .unwrap();
    let PromptFormatter::OAI(formatter) =
        PromptFormatter::from_parts(config, ContextMixins::new(&[]), true).unwrap();
    for first_id in ["a", "a<think>"] {
        assert_alignment(formatter.as_ref(), "<|patch|>", first_id, false);
    }
    assert_multi_round_alignment(formatter.as_ref(), "<|patch|>", false);
}

#[test]
fn flagged_templates_keep_text_only_prompt_bytes() {
    let disabled = GLM_TEMPLATE.replace("namespace(can_sort=true)", "namespace(can_sort=false)");
    for source in [GLM_TEMPLATE, disabled.as_str()] {
        let formatter = glm_formatter(source);
        let reference = glm_formatter(&source.replace("tool_call_id", "id"));
        for as_parts in [false, true] {
            let mut body = request("a", [2, 1, 0]);
            for message in body["messages"].as_array_mut().unwrap().iter_mut().skip(2) {
                let text = format!("result for {}", message["tool_call_id"].as_str().unwrap());
                message["content"] = if as_parts {
                    json!([{"type": "text", "text": text}])
                } else {
                    json!(text)
                };
            }
            assert_text_only_prompt_matches_unpresorted_reference(
                formatter.as_ref(),
                reference.as_ref(),
                &body,
            );
        }
    }

    let source = include_str!("fixtures/muse_spark_open_deferred_tools.jinja");
    let make_formatter = |source: &str| {
        let config: ChatTemplate = serde_json::from_value(json!({
            "chat_template": source,
            "eos_token": "<|eot|>",
        }))
        .unwrap();
        let PromptFormatter::OAI(formatter) =
            PromptFormatter::from_parts(config, ContextMixins::new(&[]), true).unwrap();
        formatter
    };
    let formatter = make_formatter(source);
    let reference = make_formatter(&source.replace("tool_call_id", "id"));
    let mut body = request("a", [2, 1, 0]);
    for message in body["messages"].as_array_mut().unwrap().iter_mut().skip(2) {
        message["content"] = json!(format!(
            "result for {}",
            message["tool_call_id"].as_str().unwrap()
        ));
    }
    assert_text_only_prompt_matches_unpresorted_reference(
        formatter.as_ref(),
        reference.as_ref(),
        &body,
    );
}

struct WithTemplateArgs<'a> {
    inner: &'a dyn OAIChatLikeRequest,
    args: &'a HashMap<String, serde_json::Value>,
    add_generation_prompt: Option<bool>,
    messages_override: Option<serde_json::Value>,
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
            messages_override: None,
        }
    }
}

impl OAIChatLikeRequest for WithTemplateArgs<'_> {
    fn model(&self) -> String {
        self.inner.model()
    }

    fn messages(&self) -> Value {
        self.messages_override
            .as_ref()
            .map(Value::from_serialize)
            .unwrap_or_else(|| self.inner.messages())
    }

    fn template_messages_json_override(&self) -> Option<serde_json::Value> {
        self.messages_override
            .clone()
            .or_else(|| self.inner.template_messages_json_override())
    }

    fn typed_messages(&self) -> Option<&[dynamo_protocols::types::ChatCompletionRequestMessage]> {
        if self.messages_override.is_some() {
            None
        } else {
            self.inner.typed_messages()
        }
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

/// Exercise each public request representation and ensure the media-order hook
/// neither changes prompt bytes nor loses/repeats a source message or image.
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
    reference_body: Option<&serde_json::Value>,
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
    let mut ordered = body.clone();
    let ordered_messages = ordered["messages"].as_array_mut().unwrap();
    let mut start = 0;
    while start < ordered_messages.len() {
        if ordered_messages[start]["role"] != "tool" {
            start += 1;
            continue;
        }
        let end = start
            + ordered_messages[start..]
                .iter()
                .take_while(|message| message["role"] == "tool")
                .count();
        if ordered_messages[start..end]
            .iter()
            .all(|message| !message_image_labels(message).is_empty())
        {
            ordered_messages[start..end].sort_by_key(|message| {
                expected
                    .iter()
                    .position(|label| *label == message_image_labels(message)[0])
                    .unwrap()
            });
        }
        start = end;
    }
    let reference_body = reference_body.unwrap_or(&ordered);
    let reference_typed: dynamo_protocols::types::CreateChatCompletionRequest =
        serde_json::from_value(reference_body.clone()).unwrap();
    let reference_raw = RawRequest(reference_body.clone());
    let mut rendered = None;
    for (kind, inner, reference_inner) in [
        (
            "typed",
            &typed as &dyn OAIChatLikeRequest,
            &reference_typed as &dyn OAIChatLikeRequest,
        ),
        (
            "raw",
            &raw as &dyn OAIChatLikeRequest,
            &reference_raw as &dyn OAIChatLikeRequest,
        ),
    ] {
        let mut request = WithTemplateArgs::new(inner, args);
        request.add_generation_prompt = add_generation_prompt;
        let prompt = formatter.render_prompt(&request).unwrap();
        let mut reference = WithTemplateArgs::new(reference_inner, args);
        reference.add_generation_prompt = add_generation_prompt;
        assert_eq!(
            prompt.as_str(),
            formatter.render_prompt(&reference).unwrap().as_str(),
            "unexpected prompt bytes for {kind} compared with independently ordered input"
        );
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

/// These fixtures arrive with every three-result run reversed. Rendering the
/// same override with explicitly ordered input is an independent byte oracle:
/// conditions may inspect the first result, so a stock-template oracle is not
/// interchangeable with the override.
fn assert_presorted_glm_body_alignment(
    formatter: &dyn OAIPromptFormatter,
    body: &serde_json::Value,
    expected: &[&str],
    args: &HashMap<String, serde_json::Value>,
    generation: Option<bool>,
) -> String {
    let mut ordered = body.clone();
    let messages = ordered["messages"].as_array_mut().unwrap();
    let mut start = 0;
    while start < messages.len() {
        if messages[start]["role"] != "tool" {
            start += 1;
            continue;
        }
        let end = start
            + messages[start..]
                .iter()
                .take_while(|message| message["role"] == "tool")
                .count();
        messages[start..end].reverse();
        start = end;
    }
    assert_body_alignment_with_context(
        formatter,
        "<|image|>",
        body,
        expected,
        args,
        generation,
        Some(&ordered),
    )
}

fn assert_text_only_prompt_matches_unpresorted_reference(
    formatter: &dyn OAIPromptFormatter,
    reference: &dyn OAIPromptFormatter,
    body: &serde_json::Value,
) {
    // The reference template reads `id` instead of `tool_call_id`, bypassing
    // canonicalization while retaining the template's native matching logic.
    let typed: dynamo_protocols::types::CreateChatCompletionRequest =
        serde_json::from_value(body.clone()).unwrap();
    let raw = RawRequest(body.clone());
    let args = HashMap::new();
    for (kind, request) in [
        ("typed", &typed as &dyn OAIChatLikeRequest),
        ("raw", &raw as &dyn OAIChatLikeRequest),
    ] {
        let mut messages = if let Some(messages) = request.typed_messages() {
            dynamo_protocols::types::chat_messages_for_function_template(messages).unwrap()
        } else {
            body["messages"].clone()
        };
        for message in messages.as_array_mut().unwrap() {
            if message["role"] == "tool" {
                assert!(message_image_labels(message).is_empty());
                message["id"] = message["tool_call_id"].clone();
            }
        }
        let mut reference_request = WithTemplateArgs::new(request, &args);
        reference_request.messages_override = Some(messages);
        assert!(reference.media_message_order(&reference_request).is_none());
        assert_eq!(
            formatter.render(request).unwrap(),
            reference.render(&reference_request).unwrap(),
            "text-only {kind} input was presorted before rendering"
        );
        assert_eq!(
            formatter.render_prompt(request).unwrap().as_str(),
            reference
                .render_prompt(&reference_request)
                .unwrap()
                .as_str(),
            "text-only {kind} input was presorted before protected rendering"
        );
        // This conservative answer protects Dynamo's final-message guard even
        // when a flagged override leaves its text-only prompt in arrival order.
        assert_eq!(
            formatter.media_message_order(request),
            Some(vec![0, 1, 4, 3, 2])
        );
    }
}

#[test]
fn glm_selected_template_variants_presort_images_despite_sort_flags() {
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
                    assert_presorted_glm_body_alignment(
                        formatter.as_ref(),
                        &body,
                        &["IMG_A1_", "IMG_A2_", "IMG_B1_", "IMG_C1_"],
                        &HashMap::new(),
                        None,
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

/// Typed hooks borrow roles, IDs, and media variants without converting content.
struct ObservedTypedRequest {
    inner: dynamo_protocols::types::CreateChatCompletionRequest,
    add_generation_prompt: bool,
    json_override_reads: Cell<usize>,
    messages_reads: Cell<usize>,
}

impl ObservedTypedRequest {
    fn new(body: serde_json::Value, add_generation_prompt: bool) -> Self {
        Self {
            inner: serde_json::from_value(body).unwrap(),
            add_generation_prompt,
            json_override_reads: Cell::new(0),
            messages_reads: Cell::new(0),
        }
    }

    fn assert_no_conversion(&self) {
        assert_eq!(
            self.json_override_reads.get(),
            0,
            "entered messages_to_json"
        );
        assert_eq!(self.messages_reads.get(), 0, "converted messages");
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
        request.assert_no_conversion();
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
        request.assert_no_conversion();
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
    request.assert_no_conversion();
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
        request.assert_no_conversion();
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
        request.assert_no_conversion();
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
fn glm_equivalent_sort_settings_preserve_image_alignment() {
    assert_eq!(GLM_TEMPLATE.matches("namespace(can_sort=true)").count(), 1);
    // Every spelling remains a regression case, including disabled sorting:
    // eligible image results reach the template in call order in both modes.
    for initializer in ["true", "True", "false", "False"] {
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
                assert_presorted_glm_body_alignment(
                    formatter.as_ref(),
                    &request("a", [2, 1, 0]),
                    &["IMG_A1_", "IMG_A2_", "IMG_B1_", "IMG_C1_"],
                    &HashMap::new(),
                    None,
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
    for sources in [enabled.to_vec(), disabled.to_vec()] {
        for source in sources {
            let formatter = glm_formatter(&source);
            for first_id in ["a", "a<think>"] {
                assert_alignment(formatter.as_ref(), "<|image|>", first_id, false);
            }
        }
    }
}

const ID_ORDER_EMITTER: &str = r#"
{%- macro render(m) -%}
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
{%- endmacro -%}
{%- set results = messages | selectattr('role', 'equalto', 'tool') | list -%}
"#;

const ID_ORDER_LOOPS: [&str; 4] = [
    "{%- for m in results | sort(attribute='tool_call_id') -%}{{- render(m) -}}{%- endfor -%}",
    "{%- for m in results | sort(attribute='tool_call_id') | reverse -%}{{- render(m) -}}{%- endfor -%}",
    "{%- for group in results | groupby('tool_call_id') -%}{%- for m in group.list -%}{{- render(m) -}}{%- endfor -%}{%- endfor -%}",
    "{%- for id in results | map(attribute='tool_call_id') | sort -%}{%- for m in results if m.tool_call_id == id -%}{{- render(m) -}}{%- endfor -%}{%- endfor -%}",
];

const NON_TOOLS_FIRST: &str = "{%- for m in messages if m.role != 'tool' -%}{{- render(m) if m.content else '' -}}{%- endfor -%}";

fn id_order_source(loop_source: &str, non_tools_first: bool) -> String {
    format!(
        "{ID_ORDER_EMITTER}{}{loop_source}",
        if non_tools_first { NON_TOOLS_FIRST } else { "" }
    )
}

fn effective_order(
    formatter: &dyn OAIPromptFormatter,
    req: &dyn OAIChatLikeRequest,
    len: usize,
) -> Vec<usize> {
    formatter
        .media_message_order(req)
        .unwrap_or_else(|| (0..len).collect())
}

fn id_order_assertion(
    formatter: &dyn OAIPromptFormatter,
    body: &serde_json::Value,
    expected_order: &[usize],
    context: &str,
) {
    id_order_assertion_with_placeholder(formatter, body, expected_order, "<|image|>", context);
}

fn id_order_assertion_with_placeholder(
    formatter: &dyn OAIPromptFormatter,
    body: &serde_json::Value,
    expected_order: &[usize],
    placeholder: &str,
    context: &str,
) {
    let messages = body["messages"].as_array().unwrap();
    let all: Vec<_> = messages.iter().flat_map(image_labels).collect();
    let typed: dynamo_protocols::types::CreateChatCompletionRequest =
        serde_json::from_value(body.clone()).unwrap();
    let raw = RawRequest(body.clone());
    let mut numbered = body.clone();
    let mut number = 0;
    let mut numbered_by_message = Vec::new();
    for message in numbered["messages"].as_array_mut().unwrap() {
        let mut labels = Vec::new();
        if let Some(parts) = message["content"].as_array_mut() {
            for part in parts {
                if part["type"] == "image_url" {
                    let label = format!("[IMAGE_SLOT_{number:04}]");
                    number += 1;
                    *part = json!({"type": "text", "text": label});
                    labels.push(label);
                }
            }
        }
        numbered_by_message.push(labels);
    }
    let expected_numbered: Vec<_> = expected_order
        .iter()
        .flat_map(|&i| numbered_by_message[i].clone())
        .collect();
    let numbered_prompt = formatter.render_prompt(&RawRequest(numbered)).unwrap();
    let mut numbered_events: Vec<_> = numbered_by_message
        .iter()
        .flatten()
        .flat_map(|label| {
            numbered_prompt
                .as_str()
                .match_indices(label.as_str())
                .map(move |(at, _)| (at, label.clone()))
        })
        .collect();
    numbered_events.sort();
    assert_eq!(
        numbered_events
            .into_iter()
            .map(|(_, label)| label)
            .collect::<Vec<_>>(),
        expected_numbered,
        "{context}: numbered-image oracle"
    );
    for (kind, req) in [("typed", &typed as &dyn OAIChatLikeRequest), ("raw", &raw)] {
        let before = formatter.render_prompt(req).unwrap();
        let order = effective_order(formatter, req, messages.len());
        assert_eq!(
            order, expected_order,
            "{context}, {kind}: complete source permutation"
        );
        let images: Vec<_> = order
            .iter()
            .flat_map(|&i| image_labels(&messages[i]))
            .collect();
        assert_eq!(
            before.as_str().matches(placeholder).count(),
            all.len(),
            "{context}, {kind}: image inventory"
        );
        // Image-only inputs have no text labels; the numbered oracle above and
        // independently specified source permutation protect their ownership.
        if messages
            .iter()
            .filter_map(|m| m["content"].as_array())
            .flatten()
            .any(|p| p["type"] == "text")
        {
            assert_eq!(
                rendered_labels(before.as_str(), placeholder, &all),
                images,
                "{context}, {kind}: image ownership"
            );
        }
        assert_eq!(
            formatter.render_prompt(req).unwrap().as_str(),
            before.as_str(),
            "{context}, {kind}: hook changed prompt"
        );
    }
}

fn assert_id_order_matrix(
    source: &str,
    reverse: bool,
    placeholder: &str,
    image_modes: &[bool],
    arrivals: &[[usize; 3]],
    context: &str,
) {
    for protect in [false, true] {
        let formatter = glm_formatter_with_options(json!(source), protect, true);
        for &image_only in image_modes {
            for &arrival in arrivals {
                let mut body = request("a", arrival);
                body["messages"][1]["tool_calls"]
                    .as_array_mut()
                    .unwrap()
                    .swap(0, 1);
                if image_only {
                    for message in body["messages"].as_array_mut().unwrap().iter_mut().skip(2) {
                        message["content"]
                            .as_array_mut()
                            .unwrap()
                            .retain(|part| part["type"] == "image_url");
                    }
                }
                let ids = if reverse { [2, 1, 0] } else { [0, 1, 2] };
                let expected: Vec<_> = [0, 1]
                    .into_iter()
                    .chain(ids.map(|i| 2 + arrival.iter().position(|&j| j == i).unwrap()))
                    .collect();
                id_order_assertion_with_placeholder(
                    formatter.as_ref(),
                    &body,
                    &expected,
                    placeholder,
                    &format!(
                        "{context}, protect={protect}, image_only={image_only}, arrival={arrival:?}"
                    ),
                );
            }
        }
    }
}

#[test]
fn id_sorted_templates_align_media_with_prompt_order() {
    for (shape, loop_source) in ID_ORDER_LOOPS.iter().enumerate() {
        for non_tools_first in [false, true] {
            let source = id_order_source(loop_source, non_tools_first);
            let context = format!("shape={shape}, non_tools_first={non_tools_first}");
            assert_id_order_matrix(
                &source,
                shape == 1,
                "<|image|>",
                &[false, true],
                &PERMUTATIONS,
                &context,
            );
            assert_id_order_matrix(
                &format!("{source}{{%- set unused_id = results[0].tool_call_id -%}}"),
                shape == 1,
                "<|image|>",
                &[false],
                &[[2, 1, 0]],
                &format!("{context}, unused ID read"),
            );
        }
    }
}

fn id_order_image_source(
    loop_source: &str,
    non_tools_first: bool,
    image_output: &str,
    image_macro: &str,
    wrapper: (&str, &str),
) -> String {
    let source = id_order_source(loop_source, non_tools_first)
        .replace("{{- '<|image|>' -}}", image_output)
        .replace(
            "{{- render(m) -}}",
            &format!("{}{{{{- render(m) -}}}}{}", wrapper.0, wrapper.1),
        );
    format!("{image_macro}{source}")
}

#[test]
fn id_order_fixed_image_tokens_preserve_ownership() {
    let glm_image = "<|begin_of_image|><|image|><|end_of_image|>";
    let qwen_image = "<|vision_start|><|image_pad|><|vision_end|>";
    let cases = [
        ("GLM inline", glm_image, format!("{{{{- '{glm_image}' -}}}}"), String::new(), ("", "")),
        ("GLM raw", glm_image, glm_image.to_owned(), String::new(), ("", "")),
        ("GLM macro", glm_image, "{{- emit_image() -}}".into(), "{%- macro emit_image() -%}<|begin_of_image|>{{- '<|image|>' -}}<|end_of_image|>{%- endmacro -%}".into(), ("", "")),
        ("Qwen-VL", qwen_image, format!("{{{{- '{qwen_image}' -}}}}"), String::new(), ("", "")),
        ("LLaVA", "<image>", "{{- '<image>' -}}".into(), String::new(), ("", "")),
        ("XML wrapper", "<|image|>", "{{- '<|image|>' -}}".into(), String::new(), ("<tool_response>", "</tool_response>")),
        ("observation wrapper", "<|image|>", "{{- '<|image|>' -}}".into(), String::new(), ("<|observation|>", "")),
    ];
    for (name, token, output, image_macro, wrapper) in cases {
        for (shape, loop_source) in ID_ORDER_LOOPS.iter().enumerate() {
            for non_tools_first in [false, true] {
                let source = id_order_image_source(
                    loop_source,
                    non_tools_first,
                    &output,
                    &image_macro,
                    wrapper,
                );
                assert_id_order_matrix(
                    &source,
                    shape == 1,
                    token,
                    &[false],
                    &PERMUTATIONS,
                    &format!("{name}, shape={shape}, prefix={non_tools_first}"),
                );
            }
        }
    }
}

fn id_order_mixed_emitters_source(prefix_token: &str) -> String {
    let prefix_macro = ID_ORDER_EMITTER
        .split("{%- set results")
        .next()
        .unwrap()
        .replace("macro render(m)", "macro render_prefix(m)")
        .replace("'<|image|>'", &format!("'{prefix_token}'"));
    format!(
        "{prefix_macro}{}",
        id_order_source(ID_ORDER_LOOPS[0], true).replace("render(m) if", "render_prefix(m) if")
    )
}

fn id_order_ambiguous_image_sources() -> Vec<String> {
    let simple = id_order_source(ID_ORDER_LOOPS[0], false);
    let llava = simple.replace("'<|image|>'", "'<image>'");
    let glm = simple.replace(
        "'<|image|>'",
        "'<|begin_of_image|><|image|><|end_of_image|>'",
    );
    vec![
        format!("{simple}{{{{ '<|image|>' }}}}"),
        format!("{glm}{{{{ '<|image|>' }}}}"),
        format!("{llava}<im{{{{ 'age>' }}}}"),
        format!("{llava}<im {{#- join -#}} age>"),
        llava.replace("{{- render(m) -}}", "age>{{- render(m) -}}<im"),
        id_order_mixed_emitters_source("<image>"),
        simple.replace("{{- '<|image|>' -}}", "{{- '' -}}"),
        simple.replace("{{- '<|image|>' -}}", "{{- '  ' -}}"),
        format!(
            "{{% macro emit_image() %}}{{{{ '<|image|>' if add_generation_prompt else '' }}}}{{% endmacro %}}{}",
            simple.replace("{{- '<|image|>' -}}", "{{- emit_image() -}}")
        ),
        format!(
            "{{% macro emit_image() -%}}\n<image>\n{{%- endmacro %}}{}<image>",
            simple.replace("{{- '<|image|>' -}}", "{{- emit_image() -}}")
        ),
    ]
}

#[test]
fn id_order_mixed_emitters_keep_aligned_arrival_order() {
    // The omitted user-image token and trailing literal compensate: counts
    // match, so accepting the inferred non-tools-first order would swap images.
    let source = format!(
        "{}{{{{- 'IMG_U<|image|>' -}}}}",
        id_order_mixed_emitters_source("IGNORED")
    );
    let body = json!({"model": "test", "messages": [
        {"role": "user", "content": "Compare"}, assistant(&["a", "b", "c"]),
        tool("a", &["IMG_A"]), tool("b", &["IMG_B"]), tool("c", &["IMG_C"]),
        {"role": "user", "content": [{"type": "image_url", "image_url": {
            "url": "https://example.com/IMG_U.png"
        }}]}
    ]});
    let messages = body["messages"].as_array().unwrap();
    let images: Vec<_> = messages.iter().flat_map(image_labels).collect();
    assert_eq!(images, ["IMG_A", "IMG_B", "IMG_C", "IMG_U"]);
    let typed: dynamo_protocols::types::CreateChatCompletionRequest =
        serde_json::from_value(body.clone()).unwrap();
    let raw = RawRequest(body.clone());
    for protect in [false, true] {
        let formatter = glm_formatter_with_options(json!(source), protect, true);
        for (kind, req) in [
            ("typed", &typed as &dyn OAIChatLikeRequest),
            ("raw", &raw as &dyn OAIChatLikeRequest),
        ] {
            assert!(
                formatter.media_message_order(req).is_none(),
                "{kind}, protect={protect}: preserve aligned arrival order"
            );
            let prompt = formatter.render_prompt(req).unwrap();
            assert_eq!(prompt.as_str().matches("<|image|>").count(), 4);
            assert_eq!(
                rendered_labels(prompt.as_str(), "<|image|>", &images),
                images,
                "{kind}, protect={protect}: four slots retain image ownership"
            );
        }
    }
}

fn id_order_empty_bos_fragment_formatter() -> Arc<dyn OAIPromptFormatter> {
    let source = format!(
        "{}<i{{{{ bos_token }}}}ma{{{{ bos_token }}}}ge>",
        id_order_source(ID_ORDER_LOOPS[0], false).replace("'<|image|>'", "'<image>'")
    );
    let config: ChatTemplate =
        serde_json::from_value(json!({"chat_template": source, "bos_token": ""})).unwrap();
    let PromptFormatter::OAI(formatter) =
        PromptFormatter::from_parts(config, ContextMixins::new(&[]), true).unwrap();
    formatter
}

#[test]
fn id_order_ambiguous_image_emission_keeps_existing_hook() {
    for source in id_order_ambiguous_image_sources() {
        let formatter = glm_formatter(&source);
        let body = request("a", [2, 1, 0]);
        let typed: dynamo_protocols::types::CreateChatCompletionRequest =
            serde_json::from_value(body.clone()).unwrap();
        for req in [&typed as &dyn OAIChatLikeRequest, &RawRequest(body)] {
            assert!(formatter.media_message_order(req).is_none(), "{source}");
            formatter.render_prompt(req).unwrap();
        }
    }
    let formatter = id_order_empty_bos_fragment_formatter();
    let raw = RawRequest(request("a", [2, 1, 0]));
    assert!(formatter.media_message_order(&raw).is_none());
    assert_eq!(
        formatter
            .render_prompt(&raw)
            .unwrap()
            .as_str()
            .matches("<image>")
            .count(),
        5,
        "empty dynamic outputs can join three literal pieces into an extra image token"
    );
}

fn assert_forced_format_keeps_existing_hook(content_format: ChatTemplateContentFormat) {
    let source = id_order_source(ID_ORDER_LOOPS[0], false).replace(
        "part.type in ['image', 'image_url']",
        "part.type == 'image'",
    );
    let formatter = glm_formatter_with_content_format(json!(source), true, true, content_format);
    let body = request("a", [2, 1, 0]);
    let typed: dynamo_protocols::types::CreateChatCompletionRequest =
        serde_json::from_value(body.clone()).unwrap();
    for req in [&typed as &dyn OAIChatLikeRequest, &RawRequest(body)] {
        assert!(formatter.media_message_order(req).is_none());
        formatter.render_prompt(req).unwrap();
    }
}

#[test]
fn id_order_forced_string_format_keeps_existing_hook() {
    assert_forced_format_keeps_existing_hook(ChatTemplateContentFormat::String(
        MediaPlaceholders {
            image: "<media_{n}>".into(),
            ..Default::default()
        },
    ));
}

#[test]
fn id_order_forced_openai_format_keeps_existing_hook() {
    assert_forced_format_keeps_existing_hook(ChatTemplateContentFormat::OpenAi);
}

#[test]
fn id_order_filters_preserve_native_sort_and_tie_semantics() {
    for (filter, expected) in [
        ("sort(attribute='tool_call_id')", vec![3, 4, 2]),
        (
            "sort(attribute='tool_call_id', reverse=true)",
            vec![2, 3, 4],
        ),
        ("sort(attribute='tool_call_id') | reverse", vec![2, 4, 3]),
        (
            "sort(attribute='tool_call_id', case_sensitive=true)",
            vec![4, 2, 3],
        ),
        ("map(attribute='tool_call_id') | sort", vec![3, 4, 2]),
        (
            "map(attribute='tool_call_id') | sort(reverse=true)",
            vec![2, 3, 4],
        ),
        (
            "map(attribute='tool_call_id') | sort(case_sensitive=true)",
            vec![4, 2, 3],
        ),
        ("groupby('tool_call_id')", vec![3, 4, 2]),
        (
            "groupby(attribute='tool_call_id', case_sensitive=true)",
            vec![4, 2, 3],
        ),
    ] {
        let loop_source = if filter.starts_with("groupby") {
            format!(
                "{{% for g in results | {filter} %}}{{% for m in g.list %}}{{{{ render(m) }}}}{{% endfor %}}{{% endfor %}}"
            )
        } else if filter.starts_with("map") {
            format!(
                "{{% for id in results | {filter} %}}{{% for m in results if m.tool_call_id == id %}}{{{{ render(m) }}}}{{% endfor %}}{{% endfor %}}"
            )
        } else {
            format!("{{% for m in results | {filter} %}}{{{{ render(m) }}}}{{% endfor %}}")
        };
        let source = id_order_source(&loop_source, false);
        let body = json!({"model": "test", "messages": [
            {"role": "user", "content": "Compare"}, assistant(&["a", "B", "A"]),
            tool("B", &["IMG_B"]), tool("a", &["IMG_a"]), tool("A", &["IMG_A"])
        ]});
        let expected: Vec<_> = [0, 1].into_iter().chain(expected).collect();
        id_order_assertion(glm_formatter(&source).as_ref(), &body, &expected, filter);
    }
    for shape in [0, 2] {
        let body = json!({"model": "test", "messages": [
            {"role": "user", "content": "Compare"}, assistant(&["a", "b"]),
            tool("b", &["IMG_B"]), tool("a", &["IMG_A1"]), tool("a", &["IMG_A2"])
        ]});
        id_order_assertion(
            glm_formatter(&id_order_source(ID_ORDER_LOOPS[shape], false)).as_ref(),
            &body,
            &[0, 1, 3, 4, 2],
            "duplicate IDs remain stable",
        );
    }
}

#[test]
fn id_order_crosses_rounds_and_user_image_boundaries() {
    for (shape, loop_source) in ID_ORDER_LOOPS.iter().enumerate() {
        let source = id_order_source(loop_source, true);
        let formatter = glm_formatter(&source);
        let mut user_image = tool("unused", &["IMG_USER"]);
        user_image["role"] = json!("user");
        user_image.as_object_mut().unwrap().remove("tool_call_id");
        for user_at in [0, 3, 6] {
            let mut messages = vec![
                assistant(&["c", "a"]),
                tool("c", &["IMG_C"]),
                tool("a", &["IMG_A"]),
                assistant(&["d", "b"]),
                tool("d", &["IMG_D"]),
                tool("b", &["IMG_B"]),
            ];
            messages.insert(user_at, user_image.clone());
            let mut expected: Vec<_> = messages
                .iter()
                .enumerate()
                .filter_map(|(i, m)| (m["role"] != "tool").then_some(i))
                .collect();
            let mut tools: Vec<_> = messages
                .iter()
                .enumerate()
                .filter_map(|(i, m)| (m["role"] == "tool").then_some(i))
                .collect();
            tools.sort_by_key(|&i| messages[i]["tool_call_id"].as_str().unwrap());
            if shape == 1 {
                tools.reverse();
            }
            expected.extend(tools);
            id_order_assertion(
                formatter.as_ref(),
                &json!({"model": "test", "messages": messages}),
                &expected,
                &format!("shape={shape}, user_at={user_at}"),
            );
        }
    }
}

#[test]
fn id_order_reports_moved_final_text_for_continuation_guard() {
    for non_tools_first in [false, true] {
        let formatter = glm_formatter(&id_order_source(ID_ORDER_LOOPS[0], non_tools_first));
        let body = json!({"model": "test", "messages": [
            {"role": "user", "content": "Compare"}, assistant(&["b", "a"]),
            tool("b", &["IMG_B"]), tool("a", &["IMG_A"]),
            {"role": "assistant", "content": "Answer:"}
        ]});
        id_order_assertion(
            formatter.as_ref(),
            &body,
            &[0, 1, 4, 3, 2],
            "final text-only assistant moved",
        );
        let body = json!({"model": "test", "messages": [
            {"role": "user", "content": "Compare"}, assistant(&["c", "a", "b"]),
            tool("c", &["IMG_C"]), tool("a", &["IMG_A"]), tool("b", &[])
        ]});
        id_order_assertion(
            formatter.as_ref(),
            &body,
            &[0, 1, 3, 4, 2],
            "final text-only tool moved",
        );
        let body = json!({"model": "test", "messages": [
            {"role": "user", "content": "Compare"}, assistant(&["b", "a"]),
            tool("a", &["IMG_A"]), tool("b", &["IMG_B"])
        ]});
        assert!(
            formatter.media_message_order(&RawRequest(body)).is_none(),
            "an unmoved final message retains continuation acceptance"
        );
    }
}

fn id_order_harmless_sources() -> [String; 6] {
    let source = id_order_source(ID_ORDER_LOOPS[0], false);
    [
        source
            .replace("render", "emit")
            .replace("results", "answers")
            .replace("for m in", "for record in")
            .replace("(m)", "(record)")
            .replace("m.", "record."),
        source.replace(" | list", ""),
        source
            .replace(
                "results | sort",
                "messages | selectattr('role', 'equalto', 'tool') | list | sort",
            )
            .replace(
                "{%- set results = messages | selectattr('role', 'equalto', 'tool') | list -%}",
                "",
            ),
        format!(
            "{{% macro unused(x) %}}{{{{ x.content }}}}{{% endmacro %}}{{{{ bos_token }}}}{source}{{% if add_generation_prompt %}}assistant{{% endif %}}"
        ),
        format!("{source}{{% set unused = messages | sort(attribute='tool_call_id') %}}"),
        source
            .replace("{%-", "{% ")
            .replace("-%}", " %}")
            .replace("{{-", "{{ ")
            .replace("-}}", " }}"),
    ]
}

#[test]
fn id_order_harmless_template_variations_keep_ownership() {
    for varied in id_order_harmless_sources() {
        let body = request("a", [2, 1, 0]);
        id_order_assertion(
            glm_formatter(&varied).as_ref(),
            &body,
            &[0, 1, 4, 3, 2],
            &varied,
        );
    }
}

#[test]
fn id_order_unsupported_requests_keep_existing_hook() {
    for non_tools_first in [false, true] {
        let source = id_order_source(ID_ORDER_LOOPS[0], non_tools_first);
        let formatter = glm_formatter(&source);
        for first_id in ["a<|user|>", "a\0", "a<|use"] {
            let body = request(first_id, [2, 1, 0]);
            let typed: dynamo_protocols::types::CreateChatCompletionRequest =
                serde_json::from_value(body.clone()).unwrap();
            for req in [&typed as &dyn OAIChatLikeRequest, &RawRequest(body)] {
                assert!(
                    formatter.media_message_order(req).is_none(),
                    "protected/NUL IDs retain existing behavior"
                );
                formatter.render_prompt(req).unwrap();
            }
        }
        for bad_id in [serde_json::Value::Null, json!(17)] {
            let mut body = request("a", [2, 1, 0]);
            body["messages"][2]["tool_call_id"] = bad_id;
            let raw = RawRequest(body);
            assert!(
                formatter.media_message_order(&raw).is_none(),
                "non-string IDs retain existing behavior"
            );
            formatter.render_prompt(&raw).unwrap();
        }
        let mut body = request("a", [2, 1, 0]);
        body["messages"][2]
            .as_object_mut()
            .unwrap()
            .remove("tool_call_id");
        let raw = RawRequest(body);
        assert!(
            formatter.media_message_order(&raw).is_none(),
            "missing IDs retain existing behavior"
        );
        formatter.render_prompt(&raw).unwrap();
        let body = text_only_tool_history(json!("text result"));
        assert!(formatter.media_message_order(&RawRequest(body)).is_none());
        for part in [
            json!({"type": "video_url", "video_url": {"url": "https://example.com/video.mp4"}}),
            json!({"type": "audio_url", "audio_url": {"url": "https://example.com/audio.wav"}}),
            json!({"type": "custom", "data": "opaque"}),
        ] {
            let mut body = request("a", [2, 1, 0]);
            body["messages"][2]["content"]
                .as_array_mut()
                .unwrap()
                .push(part);
            assert!(
                formatter.media_message_order(&RawRequest(body)).is_none(),
                "non-image media retains existing behavior"
            );
        }
        let body = request("a", [2, 1, 0]);
        let typed: dynamo_protocols::types::CreateChatCompletionRequest =
            serde_json::from_value(body.clone()).unwrap();
        let args = HashMap::new();
        let mut override_req = WithTemplateArgs::new(&typed, &args);
        override_req.messages_override = Some(body["messages"].clone());
        assert!(formatter.media_message_order(&override_req).is_none());
    }
    let source = id_order_source(ID_ORDER_LOOPS[3], false);
    for duplicate_text_only in [false, true] {
        let mut body = request("a", [2, 1, 0]);
        let duplicate = if duplicate_text_only {
            tool("a", &[])
        } else {
            tool("a", &["IMG_DUP"])
        };
        body["messages"].as_array_mut().unwrap().push(duplicate);
        assert!(
            glm_formatter(&source)
                .media_message_order(&RawRequest(body))
                .is_none(),
            "map/lookup exact duplicate IDs retain existing behavior"
        );
    }
    let mut body = request("a", [2, 1, 0]);
    body["messages"][0]["content"] = tool("unused", &["IMG_USER"])["content"].clone();
    assert!(
        glm_formatter(&id_order_source(ID_ORDER_LOOPS[0], false))
            .media_message_order(&RawRequest(body))
            .is_none(),
        "tools-only templates with omitted user images remain unsupported"
    );
}

#[test]
fn id_order_typed_hook_borrows_media_and_unprotected_ids_sort() {
    let source = id_order_source(ID_ORDER_LOOPS[0], false);
    let formatter = glm_formatter(&source);
    let request = ObservedTypedRequest::new(request("a", [2, 1, 0]), true);
    assert_eq!(
        formatter.media_message_order(&request),
        Some(vec![0, 1, 4, 3, 2])
    );
    assert_eq!(
        request.messages_reads.get(),
        0,
        "typed metadata must not serialize image payloads"
    );
    assert_eq!(
        request.json_override_reads.get(),
        1,
        "only the override-presence check is needed"
    );
    id_order_assertion(
        glm_formatter_with_options(json!(source), false, true).as_ref(),
        &self::request("a<|user|>", [2, 1, 0]),
        &[0, 1, 4, 3, 2],
        "unprotected IDs reach the template unchanged",
    );

    struct ObservedRaw {
        inner: RawRequest,
        reads: Cell<usize>,
    }
    impl OAIChatLikeRequest for ObservedRaw {
        fn model(&self) -> String {
            self.inner.model()
        }
        fn messages(&self) -> Value {
            self.reads.set(self.reads.get() + 1);
            self.inner.messages()
        }
        fn should_add_generation_prompt(&self) -> bool {
            true
        }
    }
    let raw = ObservedRaw {
        inner: RawRequest(self::request("a<|user|>", [2, 1, 0])),
        reads: Cell::new(0),
    };
    assert!(formatter.media_message_order(&raw).is_none());
    assert_eq!(raw.reads.get(), 1, "unsupported raw request reads once");
}

#[test]
fn id_order_unknown_template_structure_keeps_existing_hook() {
    let source = id_order_source(ID_ORDER_LOOPS[0], false);
    let loop_source = ID_ORDER_LOOPS[0];
    for varied in [
        source.replace(
            loop_source,
            &format!("{{% if true %}}{loop_source}{{% endif %}}"),
        ),
        source.replace(
            loop_source,
            &format!("{{% for unused in [1] %}}{loop_source}{{% endfor %}}"),
        ),
        source.replace("results | sort", "results[:] | sort"),
        source.replace("{{- render(m) -}}", "{{- render(m) ~ render(m) -}}"),
        source.replace("{{- part.text -}}", "{{- part.text -}}{{- part.text -}}"),
        source.replace(
            "{{- '<|image|>' -}}",
            "{{- '<|image|>' -}}{{- '<|image|>' -}}",
        ),
        source.replace(
            "{{- render(m) -}}",
            "{% set saved %}{{ render(m) }}{% endset %}{{ saved }}{{ saved }}",
        ),
        source.replace(
            "{%- for m in results",
            "{%- set alias = results -%}{%- for m in alias",
        ),
        source
            .replace(
                "{%- for m in results",
                "{%- set key = 'tool_call_id' -%}{%- for m in results",
            )
            .replace("attribute='tool_call_id'", "attribute=key"),
        source
            .replace(
                "{%- macro render(m) -%}",
                "{%- macro extra(x) -%}{{ x.content }}{%- endmacro -%}{%- macro render(m) -%}",
            )
            .replace("{{- m.content -}}", "{{- extra(m) -}}"),
    ] {
        let formatter = glm_formatter(&varied);
        let body = request("a", [2, 1, 0]);
        let raw = RawRequest(body);
        let expected = if varied.contains("attribute=key") {
            // The existing ID-read gate handles this dynamic key by call order.
            Some(vec![0, 1, 4, 3, 2])
        } else {
            None
        };
        assert_eq!(
            formatter.media_message_order(&raw),
            expected,
            "unexpected partial recognition: {varied}"
        );
        formatter.render_prompt(&raw).unwrap();
    }
    let included = format!("{source}{{% include 'tail' %}}");
    let templates = json!([
        {"name": "default", "template": included},
        {"name": "tool_use", "template": included},
        {"name": "tail", "template": "literal tail"}
    ]);
    let formatter = glm_formatter_with_options(templates, true, true);
    let req = RawRequest(request("a", [2, 1, 0]));
    assert!(formatter.media_message_order(&req).is_none());
    formatter.render_prompt(&req).unwrap();
    let templates = json!([
        {"name": "default", "template": source},
        {"name": "tool_use", "template": id_order_source(ID_ORDER_LOOPS[1], false)}
    ]);
    let formatter = glm_formatter_with_options(templates, true, true);
    assert!(
        formatter
            .media_message_order(&RawRequest(request("a", [2, 1, 0])))
            .is_none(),
        "differing variants stay on the old path"
    );
}

#[test]
fn glm_unused_id_sort_keeps_stock_call_order() {
    let source = format!(
        "{{%- set unused = messages | selectattr('role', 'equalto', 'tool') | sort(attribute='tool_call_id') -%}}{GLM_TEMPLATE}"
    );
    for protect in [false, true] {
        let formatter = glm_formatter_with_options(json!(source), protect, true);
        let stock = glm_formatter_with_options(json!(GLM_TEMPLATE), protect, true);
        for arrival in PERMUTATIONS {
            let mut body = request("a", arrival);
            body["messages"][1]["tool_calls"]
                .as_array_mut()
                .unwrap()
                .swap(0, 1);
            let typed: dynamo_protocols::types::CreateChatCompletionRequest =
                serde_json::from_value(body.clone()).unwrap();
            let raw = RawRequest(body.clone());
            let messages = body["messages"].as_array().unwrap();
            let order: Vec<_> = [0, 1]
                .into_iter()
                .chain([1, 0, 2].map(|i| 2 + arrival.iter().position(|&j| j == i).unwrap()))
                .collect();
            let expected_hook =
                (!order.iter().copied().eq(0..order.len())).then_some(order.clone());
            let expected_images: Vec<_> = order
                .iter()
                .flat_map(|&i| message_image_labels(&messages[i]))
                .collect();
            for (kind, request) in [
                ("typed", &typed as &dyn OAIChatLikeRequest),
                ("raw", &raw as &dyn OAIChatLikeRequest),
            ] {
                let context = format!("protect={protect}, arrival={arrival:?}, {kind}");
                let prompt = formatter.render_prompt(request).unwrap();
                assert_eq!(
                    prompt.as_str(),
                    stock.render_prompt(request).unwrap().as_str(),
                    "{context}: unused sort changed stock prompt"
                );
                assert_eq!(
                    formatter.media_message_order(request),
                    expected_hook,
                    "{context}: stock GLM must retain call order"
                );
                assert_eq!(
                    prompt_image_labels(prompt.as_str(), "<|image|>"),
                    expected_images,
                    "{context}: stock prompt image ownership"
                );
            }
        }
    }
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
            let expected = ["IMG_A1_", "IMG_A2_", "IMG_B1_", "IMG_C1_"];
            assert_presorted_glm_body_alignment(
                formatter.as_ref(),
                &body,
                &expected,
                &args,
                Some(generation),
            );
        }
    }
}

#[test]
fn glm_presort_preserves_render_context_precedence() {
    let base = "namespace(can_sort=true)";
    // Defined base fields win; an undefined field can fall through to args.
    for (predicate, key, first_value, second_value, _enabled) in [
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
            assert_presorted_glm_body_alignment(
                formatter.as_ref(),
                &body,
                &["IMG_A1_", "IMG_A2_", "IMG_B1_", "IMG_C1_"],
                &args,
                None,
            );
        }
    }
}

#[test]
fn glm_request_template_args_control_tool_result_sorting() {
    let base = "namespace(can_sort=true)";
    let disabled = GLM_TEMPLATE.replace(base, "namespace(can_sort=false)");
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
                let args: HashMap<_, _> = flag
                    .into_iter()
                    .map(|value| ("enable_sort".to_owned(), json!(value)))
                    .collect();
                let mut body = request("a", [2, 1, 0]);
                if !tool_use {
                    body.as_object_mut().unwrap().remove("tools");
                }
                assert_presorted_glm_body_alignment(
                    formatter.as_ref(),
                    &body,
                    &["IMG_A1_", "IMG_A2_", "IMG_B1_", "IMG_C1_"],
                    &args,
                    None,
                );
            }
        }
    }
}

#[test]
fn glm_presort_keeps_tool_description_shielding_in_both_rendering_paths() {
    let source = GLM_TEMPLATE.replace("namespace(can_sort=true)",
        "namespace(can_sort=probe_context|default(false) and tools[0].function.description != '<think>')");
    let args = HashMap::from([("probe_context".to_owned(), json!(true))]);
    for protect in [false, true] {
        let formatter = glm_formatter_with_options(json!(&source), protect, true);
        let mut body = request("a", [2, 1, 0]);
        body["tools"][0]["function"]["description"] = json!("<think>");
        let expected = ["IMG_A1_", "IMG_A2_", "IMG_B1_", "IMG_C1_"];
        assert_presorted_glm_body_alignment(formatter.as_ref(), &body, &expected, &args, None);
        let mut ordered = body.clone();
        ordered["messages"].as_array_mut().unwrap()[2..].reverse();
        let ordered_typed: dynamo_protocols::types::CreateChatCompletionRequest =
            serde_json::from_value(ordered.clone()).unwrap();
        let ordered_raw = RawRequest(ordered);
        let typed: dynamo_protocols::types::CreateChatCompletionRequest =
            serde_json::from_value(body.clone()).unwrap();
        let raw = RawRequest(body);
        for (inner, reference_inner) in [
            (
                &typed as &dyn OAIChatLikeRequest,
                &ordered_typed as &dyn OAIChatLikeRequest,
            ),
            (&raw as &dyn OAIChatLikeRequest, &ordered_raw),
        ] {
            let request = WithTemplateArgs::new(inner, &args);
            let reference = WithTemplateArgs::new(reference_inner, &args);
            let prompt = formatter.render(&request).unwrap();
            assert_eq!(prompt_image_labels(&prompt, "<|image|>"), expected);
            assert_eq!(prompt, formatter.render(&reference).unwrap());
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
fn glm_scoped_and_included_sort_flags_preserve_image_alignment() {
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
    for (_name, key, source, partial) in [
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
            for tool_use in [false, true] {
                let mut body = request("a", [2, 1, 0]);
                if !tool_use {
                    body.as_object_mut().unwrap().remove("tools");
                }
                assert_presorted_glm_body_alignment(
                    formatter.as_ref(),
                    &body,
                    &["IMG_A1_", "IMG_A2_", "IMG_B1_", "IMG_C1_"],
                    &args,
                    None,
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
            // A non-sorting flagged override intentionally gives the same
            // conservative continuation answer as stock GLM.
            let moves_final = !unresolved && arrival != [0, 1, 2];
            assert_eq!(
                order,
                if moves_final {
                    vec![0, 1, 4, 3, 2]
                } else {
                    vec![0, 1, 2, 3, 4]
                }
            );
            assert_eq!(order.last() == Some(&4), !moves_final);
            observed.assert_no_conversion();
        }
    }
}

#[test]
fn glm_conversation_length_override_presorts_five_and_six_message_histories() {
    let source = GLM_TEMPLATE.replace(
        "namespace(can_sort=true)",
        "namespace(can_sort=(messages|length) > 5)",
    );
    let formatter = glm_formatter(&source);
    for leading_system in [false, true] {
        let mut body = request("a", [2, 1, 0]);
        if leading_system {
            body["messages"]
                .as_array_mut()
                .unwrap()
                .insert(0, json!({"role": "system", "content": "s"}));
        }
        assert_eq!(
            body["messages"].as_array().unwrap().len(),
            if leading_system { 6 } else { 5 }
        );
        assert_presorted_glm_body_alignment(
            formatter.as_ref(),
            &body,
            &["IMG_A1_", "IMG_A2_", "IMG_B1_", "IMG_C1_"],
            &HashMap::new(),
            None,
        );
    }
}

#[test]
fn glm_per_group_sort_flags_presort_both_image_runs() {
    for predicate in ["block_start < 5", "block_start >= 5"] {
        let formatter = glm_formatter(&GLM_TEMPLATE.replace(
            "namespace(can_sort=true)",
            &format!("namespace(can_sort={predicate})"),
        ));
        assert_presorted_glm_body_alignment(
            formatter.as_ref(),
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
            None,
        );
    }
}

#[test]
fn glm_image_only_results_presort_with_conversation_length_override() {
    let formatter = glm_formatter(&GLM_TEMPLATE.replace(
        "namespace(can_sort=true)",
        "namespace(can_sort=(messages|length) > 5)",
    ));
    let reference = glm_formatter(GLM_TEMPLATE);
    let mut body = request("a", [2, 1, 0]);
    let messages = body["messages"].as_array_mut().unwrap();
    messages.insert(0, json!({"role": "system", "content": "s"}));
    for message in messages {
        if message["role"] == "tool" {
            message["content"]
                .as_array_mut()
                .unwrap()
                .retain(|part| part["type"] == "image_url");
        }
    }
    let typed: dynamo_protocols::types::CreateChatCompletionRequest =
        serde_json::from_value(body.clone()).unwrap();
    let raw = RawRequest(body);
    for request in [
        &typed as &dyn OAIChatLikeRequest,
        &raw as &dyn OAIChatLikeRequest,
    ] {
        let prompt = formatter.render_prompt(request).unwrap();
        assert_eq!(
            prompt.as_str(),
            reference.render_prompt(request).unwrap().as_str()
        );
        assert_eq!(prompt.as_str().matches("<|image|>").count(), 4);
        assert_eq!(
            formatter.media_message_order(request),
            Some(vec![0, 1, 2, 5, 4, 3])
        );
        assert_eq!(
            formatter.render_prompt(request).unwrap().as_str(),
            prompt.as_str()
        );
    }
}

#[test]
fn glm_template_edits_preserve_images_and_text_only_prompts() {
    let sorted = "{{- render_tool_response(m) -}}";
    let arrival = "{{- render_tool_response(messages[k]) -}}";
    let id_access = "{%- if obj.tool_call_id -%}\n        {{- obj.tool_call_id -}}";
    let arrival_loop = concat!(
        "{%- for k in range(block_start, ns_blk.end + 1) -%}\n",
        "            {{- render_tool_response(messages[k]) -}}\n",
        "        {%- endfor -%}",
    );
    assert_eq!(GLM_TEMPLATE.matches(sorted).count(), 1);
    assert_eq!(GLM_TEMPLATE.matches(arrival_loop).count(), 1);
    assert_eq!(GLM_TEMPLATE.matches(id_access).count(), 1);
    let local = GLM_TEMPLATE
        .replace(
            sorted,
            "{%- set result = m -%}{{- render_tool_response(result) -}}",
        )
        .replace(
            arrival,
            "{%- set result = messages[k] -%}{{- render_tool_response(result) -}}",
        );
    let cases = [
        ("local binding in sorted branch", local.clone()),
        (
            "local binding in arrival branch",
            local.replace("namespace(can_sort=true)", "namespace(can_sort=false)"),
        ),
        (
            "renamed arrival index",
            GLM_TEMPLATE
                .replace("namespace(can_sort=true)", "namespace(can_sort=false)")
                .replace(
                    arrival_loop,
                    concat!(
                        "{%- for j in range(block_start, ns_blk.end + 1) -%}\n",
                        "            {{- render_tool_response(messages[j]) -}}\n",
                        "        {%- endfor -%}",
                    ),
                ),
        ),
        (
            "optional macro parameter",
            GLM_TEMPLATE.replace(
                "{%- macro render_tool_response(m) -%}",
                "{%- macro render_tool_response(m, prefix='') -%}",
            ),
        ),
        (
            "keyword macro argument",
            GLM_TEMPLATE
                .replace(sorted, "{{- render_tool_response(m=m) -}}")
                .replace(arrival, "{{- render_tool_response(m=messages[k]) -}}"),
        ),
        (
            "trim filter",
            GLM_TEMPLATE.replace(sorted, "{{- render_tool_response(m) | trim -}}"),
        ),
        (
            "captured output",
            GLM_TEMPLATE.replace(
                sorted,
                "{%- set captured -%}{{- render_tool_response(m) -}}{%- endset -%}{{- captured -}}",
            ),
        ),
        (
            "ID-sorted arrival loop",
            GLM_TEMPLATE
                .replace("namespace(can_sort=true)", "namespace(can_sort=false)")
                .replace(
                    arrival_loop,
                    "{%- for r in messages[block_start:ns_blk.end + 1] | sort(attribute='tool_call_id') -%}{{- render_tool_response(r) -}}{%- endfor -%}",
                ),
        ),
        (
            "attribute-filter ID access",
            GLM_TEMPLATE.replace(
                id_access,
                "{%- if obj|attr('tool_call_id') -%}\n        {{- obj|attr('tool_call_id') -}}",
            ),
        ),
        (
            "variable-key ID access",
            GLM_TEMPLATE.replace(
                id_access,
                "{%- set key = 'tool_call_id' -%}{%- if obj[key] -%}\n        {{- obj[key] -}}",
            ),
        ),
        (
            "concatenated-key ID access",
            GLM_TEMPLATE.replace(
                id_access,
                "{%- if obj['tool_call' ~ '_id'] -%}\n        {{- obj['tool_call' ~ '_id'] -}}",
            ),
        ),
    ];
    for (name, source) in cases {
        assert_ne!(source, GLM_TEMPLATE, "{name} replacement did not apply");
        let formatter = glm_formatter(&source);
        let reference = glm_formatter(
            &source
                .replace("tool_call_id", "id")
                .replace("'tool_call' ~ '_id'", "'id'"),
        );
        let order = [0, 1, 2];
        let expected: Vec<_> = order
            .into_iter()
            .flat_map(|i| LABELS[i].iter().copied())
            .collect();
        for text_only in [false, true] {
            let mut body = request("a", [2, 1, 0]);
            if text_only {
                for message in body["messages"].as_array_mut().unwrap().iter_mut().skip(2) {
                    message["content"] = json!(format!(
                        "result for {}",
                        message["tool_call_id"].as_str().unwrap()
                    ));
                }
            }
            if text_only {
                assert_text_only_prompt_matches_unpresorted_reference(
                    formatter.as_ref(),
                    reference.as_ref(),
                    &body,
                );
            } else {
                assert_presorted_glm_body_alignment(
                    formatter.as_ref(),
                    &body,
                    &expected,
                    &HashMap::new(),
                    None,
                );
            }
        }
    }
}

#[test]
fn glm_earlier_packed_result_does_not_hide_later_image_order() {
    let mut body = request("a", [2, 1, 0]);
    let mut messages = vec![
        json!({"role": "user", "content": "Look up x."}),
        json!({"role": "assistant", "content": "", "tool_calls": [{
            "id": "x", "type": "function", "function": {"name": "camera_a", "arguments": "{}"}
        }]}),
        json!({"role": "tool", "tool_call_id": "x", "content": [{"id": "x", "output": "packed text"}]}),
    ];
    messages.extend(body["messages"].as_array().unwrap().iter().cloned());
    body["messages"] = json!(messages);
    assert!(
        serde_json::from_value::<dynamo_protocols::types::CreateChatCompletionRequest>(
            body.clone()
        )
        .is_err()
    );
    let formatter = glm_formatter(GLM_TEMPLATE);
    let raw = RawRequest(body.clone());
    let order = formatter.media_message_order(&raw).unwrap();
    assert_eq!(order, [0, 1, 2, 3, 4, 7, 6, 5]);
    let supplied: Vec<_> = order
        .iter()
        .flat_map(|&i| message_image_labels(&body["messages"][i]))
        .map(str::to_owned)
        .collect();
    assert_eq!(supplied, ["IMG_A1_", "IMG_A2_", "IMG_B1_", "IMG_C1_"]);
    let mut reference_body = body;
    reference_body["messages"].as_array_mut().unwrap()[5..].reverse();
    let reference = glm_formatter(
        &GLM_TEMPLATE.replace("namespace(can_sort=true)", "namespace(can_sort=false)"),
    );
    for (prompt, expected) in [
        (
            formatter.render(&raw).unwrap(),
            reference
                .render(&RawRequest(reference_body.clone()))
                .unwrap(),
        ),
        (
            formatter.render_prompt(&raw).unwrap().as_str().to_owned(),
            reference
                .render_prompt(&RawRequest(reference_body))
                .unwrap()
                .as_str()
                .to_owned(),
        ),
    ] {
        assert_eq!(prompt, expected);
        assert_eq!(prompt_image_labels(&prompt, "<|image|>"), supplied);
    }
}
