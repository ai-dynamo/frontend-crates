// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cross-crate contract for MiniMax M2's guided-JSON fallback. The serving
//! preprocessor owns fallback selection and the required/named JSON schemas;
//! this test supplies those wire contracts to XGrammar and the production jail
//! entry points, then inspects the OpenAI tool-call argument deltas.

use std::io::Write;
use std::process::{Command, Stdio};

use dynamo_parsers::tool_calling::ToolDefinition;
use dynamo_parsers::tool_calling::jail::{
    Annotated, apply_tool_calling_jail, apply_tool_calling_jail_with_guided_streaming,
};
use dynamo_parsers_v2::structural_tag::{
    StructuralTagContext, StructuralTagSchemaMode, StructuralTagToolChoice,
};
use dynamo_parsers_v2::{Tool, structural_tag_builder_for_family};
use dynamo_protocols::types::{
    ChatCompletionMessageContent, ChatCompletionToolChoiceOption,
    CreateChatCompletionStreamResponse,
};
use futures::{StreamExt, stream};
use serde_json::{Value, json};

fn response(text: &str, terminal: bool) -> Annotated<CreateChatCompletionStreamResponse> {
    Annotated {
        data: Some(
            serde_json::from_value(json!({
                "id":"fallback-regression", "object":"chat.completion.chunk", "created":0,
                "model":"minimax-m2", "choices":[{
                    "index":0, "delta":{"content":text},
                    "finish_reason":if terminal { Some("stop") } else { None },
                }],
            }))
            .unwrap(),
        ),
        id: None,
        event: None,
        comment: None,
        error: None,
    }
}

fn verify_json_grammar(schema: &Value, payload: &str) {
    let script =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("utils/src/check_structural_tag.py");
    let python = std::env::var_os("CONFORMANCE_GRAMMAR_PYTHON").unwrap_or_else(|| "python3".into());
    let mut child = Command::new(python)
        .arg(script)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start pinned XGrammar verifier");
    let job = json!({
        "structural_tag":{"type":"structural_tag","format":{
            "type":"json_schema","json_schema":schema,
        }},
        "chunks":[payload],
        "rejected":[&payload[..payload.len()-1], "null"],
    });
    child
        .stdin
        .take()
        .unwrap()
        .write_all(&serde_json::to_vec(&job).unwrap())
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "XGrammar: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let receipt: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(receipt["version"], "0.2.8");
    assert!(receipt["checks"].as_u64().unwrap() > payload.len() as u64);
}

struct FallbackRequest<'a> {
    choice: &'a ChatCompletionToolChoiceOption,
    tool: &'a Tool,
    uses_native_tag: bool,
    expected: &'a Value,
}

async fn assert_decoded_arguments(
    payload: &str,
    split: usize,
    request: &FallbackRequest<'_>,
    guided_streaming: bool,
) {
    let choice = request.choice;
    let tool = request.tool;
    let uses_native_tag = request.uses_native_tag;
    let expected = request.expected;
    let input = stream::iter(vec![
        response(&payload[..split], false),
        response(&payload[split..], false),
        response("", true),
    ]);
    let definitions = Some(vec![ToolDefinition {
        name: tool.name.clone(),
        parameters: Some(tool.parameters.clone()),
        strict: Some(true),
    }]);
    let output: Vec<_> = if guided_streaming {
        apply_tool_calling_jail_with_guided_streaming(
            Some("minimax_m2".into()),
            Some(choice.clone()),
            definitions,
            uses_native_tag,
            input,
        )
        .collect()
        .await
    } else {
        apply_tool_calling_jail(
            Some("minimax_m2".into()),
            Some(choice.clone()),
            definitions,
            uses_native_tag,
            input,
        )
        .collect()
        .await
    };
    let mut arguments = String::new();
    let mut names = Vec::new();
    let mut ids = Vec::new();
    let mut visible = String::new();
    let mut finish_reasons = Vec::new();
    for item in output {
        assert!(item.error.is_none(), "jail error: {:?}", item.error);
        let Some(data) = item.data else { continue };
        for choice in data.choices {
            if let Some(ChatCompletionMessageContent::Text(text)) = choice.delta.content {
                visible.push_str(&text);
            }
            assert!(
                choice
                    .delta
                    .reasoning_content
                    .as_deref()
                    .unwrap_or("")
                    .is_empty()
            );
            if let Some(reason) = choice.finish_reason {
                finish_reasons.push(reason);
            }
            for call in choice.delta.tool_calls.unwrap_or_default() {
                assert_eq!(call.index, 0, "unexpected additional tool call");
                if let Some(id) = call.id {
                    ids.push(id);
                }
                if let Some(function) = call.function {
                    if let Some(name) = function.name {
                        names.push(name);
                    }
                    if let Some(fragment) = function.arguments {
                        arguments.push_str(&fragment);
                    }
                }
            }
        }
    }
    assert_eq!(
        names,
        ["weather"],
        "split {split}, streaming {guided_streaming}"
    );
    assert_eq!(ids.len(), 1, "call must be emitted exactly once");
    assert!(
        visible.is_empty(),
        "guided JSON leaked as text: {visible:?}"
    );
    assert_eq!(
        finish_reasons.len(),
        1,
        "missing or duplicate terminal response"
    );
    let decoded: Value = serde_json::from_str(&arguments).expect("valid tool arguments");
    assert_eq!(
        &decoded, expected,
        "split {split}, streaming {guided_streaming}"
    );
}

#[tokio::test]
async fn guided_json_fallback_preserves_xml_marker_and_entity_strings() {
    let builder = structural_tag_builder_for_family("minimax_m2").unwrap();
    for literal in ["</invoke>", "&amp;"] {
        for string_schema in [
            json!({"type":"string"}),
            json!({"type":"string","const":literal}),
        ] {
            let tool = Tool {
                name: "weather".into(),
                description: None,
                strict: Some(true),
                parameters: json!({"type":"object","properties":{"days":string_schema},
                    "required":["days"],"additionalProperties":false}),
            };
            let expected = json!({"days":literal});
            for named in [false, true] {
                let tools = [tool.clone()];
                let native = builder.build(&StructuralTagContext {
                    tools: &tools,
                    tool_choice: if named {
                        StructuralTagToolChoice::Named("weather")
                    } else {
                        StructuralTagToolChoice::Required
                    },
                    parallel_tool_calls: Some(false),
                    schema_mode: StructuralTagSchemaMode::Strict,
                    structured_output_schema: None,
                    starts_in_reasoning: false,
                });
                assert!(
                    native
                        .as_ref()
                        .unwrap_err()
                        .to_string()
                        .contains("requires guided JSON")
                );
                let uses_native_tag = native.as_ref().is_ok_and(|tag| tag.is_some());
                let choice: ChatCompletionToolChoiceOption = serde_json::from_value(if named {
                    json!({"type":"function","function":{"name":"weather"}})
                } else {
                    json!("required")
                })
                .unwrap();
                // These are the serving adapter's existing forced-choice JSON
                // wire shapes. Preserve the original parameter schema verbatim.
                let (schema, payload) = if named {
                    (tool.parameters.clone(), expected.clone())
                } else {
                    (
                        json!({"type":"array","minItems":1,"maxItems":1,"items":{
                            "type":"object","properties":{
                                "name":{"type":"string","enum":["weather"]},
                                "parameters":tool.parameters,
                            },"required":["name","parameters"],
                        }}),
                        json!([{"name":"weather","parameters":expected}]),
                    )
                };
                let payload = serde_json::to_string(&payload).unwrap();
                verify_json_grammar(&schema, &payload);
                for guided_streaming in [false, true] {
                    for split in 0..=payload.len() {
                        assert_decoded_arguments(
                            &payload,
                            split,
                            &FallbackRequest {
                                choice: &choice,
                                tool: &tool,
                                uses_native_tag,
                                expected: &expected,
                            },
                            guided_streaming,
                        )
                        .await;
                    }
                }
            }
        }
    }
}
