// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_parsers_v2::{
    InvalidGuidedPayloadPolicy, Tool, UnifiedParserEvent, UnifiedParserExt, UnifiedParserInit,
    UnifiedParserStartingState, UnifiedToolOutputMode, create_unified_parser_for_family,
};
struct Case {
    named: bool,
    payload: &'static str,
    arguments: &'static str,
}

fn chunks(payload: &str) -> Vec<&str> {
    payload
        .char_indices()
        .map(|(at, ch)| &payload[at..at + ch.len_utf8()])
        .collect()
}

fn v2(case: &Case) -> (usize, Vec<String>, String, String) {
    let tools = [Tool {
        name: "search".to_string(),
        description: None,
        parameters: serde_json::json!({"type":"object"}),
        strict: None,
    }];
    let mut parser = create_unified_parser_for_family("qwen3", &tools).unwrap();
    parser
        .initialize_request(UnifiedParserInit {
            prompt_token_ids: Vec::new(),
            starting_state: UnifiedParserStartingState::None,
            tool_output_mode: UnifiedToolOutputMode::GuidedJson {
                named_tool: case.named.then(|| "search".to_string()),
            },
            invalid_guided_payload: InvalidGuidedPayloadPolicy::StreamBestEffort,
        })
        .unwrap();

    let mut events = Vec::new();
    for chunk in chunks(case.payload) {
        events.extend(parser.push(chunk).unwrap());
    }
    events.extend(parser.finish().unwrap().events);

    let mut carrying = 0;
    let mut names = Vec::new();
    let mut arguments = String::new();
    let mut content = String::new();
    for event in events {
        match event {
            UnifiedParserEvent::MessageStart(_) | UnifiedParserEvent::MessageEnd => {
                unreachable!("message phases are opt-in")
            }
            UnifiedParserEvent::ToolCall(call) => {
                carrying += 1;
                if let Some(name) = call.name {
                    names.push(name);
                }
                arguments.push_str(&call.arguments);
            }
            UnifiedParserEvent::Text(text) => content.push_str(&text),
            UnifiedParserEvent::Reasoning(_) => {}
            UnifiedParserEvent::ToolCallAbandoned { .. } => {}
        }
    }
    (carrying, names, arguments, content)
}

#[test]
fn unified_guided_streaming_contract() {
    let cases = [
        Case {
            named: false,
            payload: r#"[{"name":"search","parameters":{"query":"Rust","limit":10}}]"#,
            arguments: r#"{"query":"Rust","limit":10}"#,
        },
        Case {
            named: true,
            payload: "  {\"query\":\"Rust\",\"limit\":10}",
            arguments: r#"{"query":"Rust","limit":10}"#,
        },
    ];

    for case in cases {
        let output = v2(&case);

        assert_eq!(output.1, vec!["search".to_string()], "Unified v2");
        assert_eq!(output.2, case.arguments, "Unified v2");
        assert!(
            output.3.is_empty(),
            "Unified v2 leaked JSON as text: {output:?}"
        );
        assert!(
            output.0 > 2,
            "Unified v2 buffered instead of streaming: {output:?}"
        );
    }
}

/// A truncated guided payload used to leak its call envelope into the assistant
/// message: the array shape delivered `},{"name":` as text and the single-call shape
/// delivered a bare `}`. The cursor releases argument bytes only up to the argument
/// object's own closing brace, so everything after it is envelope. Once streaming has
/// committed, that tail must never become assistant text.
#[test]
fn a_truncated_guided_payload_never_leaks_its_envelope_as_text() {
    let cases = [
        // Cut mid-envelope, just after a complete first call.
        Case {
            named: false,
            payload: r#"[{"name":"search","parameters":{"query":"Rust"}},{"name":"#,
            arguments: r#"{"query":"Rust"}"#,
        },
        // Cut before the array's own `]`.
        Case {
            named: false,
            payload: r#"[{"name":"search","parameters":{"query":"Rust"}}"#,
            arguments: r#"{"query":"Rust"}"#,
        },
    ];

    for case in cases {
        let output = v2(&case);

        assert_eq!(
            output.1,
            vec!["search".to_string()],
            "Unified v2 {:?}",
            case.payload
        );
        assert_eq!(output.2, case.arguments, "Unified v2 {:?}", case.payload);
        assert!(
            output.3.is_empty(),
            "Unified v2 truncated payload {:?} leaked envelope bytes as text: {output:?}",
            case.payload
        );
        assert!(
            output.0 > 2,
            "Unified v2 truncated payload {:?} buffered instead of streaming",
            case.payload
        );
    }
}

mod minimax_guided_json_fallback {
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

    fn verify_json_grammar(schema: &Value, payload: &str, wrong_type: Option<&str>) {
        let script = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("utils/src/check_structural_tag.py");
        let python =
            std::env::var_os("CONFORMANCE_GRAMMAR_PYTHON").unwrap_or_else(|| "python3".into());
        let mut child = Command::new(python)
            .arg(script)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("start pinned XGrammar verifier");
        let mut rejected = vec![&payload[..payload.len() - 1], "null"];
        rejected.extend(wrong_type);
        let job = json!({
            "structural_tag":{"type":"structural_tag","format":{
                "type":"json_schema","json_schema":schema,
            }},
            "chunks":[payload],
            "rejected":rejected,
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

    async fn assert_guided_json_fallback(
        parameter_schema: &Value,
        expected_day: Value,
        rejected_day: Option<Value>,
    ) {
        let builder = structural_tag_builder_for_family("minimax_m2").unwrap();
        let tools = [Tool {
            name: "weather".into(),
            description: None,
            strict: Some(true),
            parameters: json!({"type":"object","properties":{"days":parameter_schema},
                "required":["days"],"additionalProperties":false}),
        }];
        let tool = &tools[0];
        let expected = json!({"days":expected_day});
        for named in [false, true] {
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
            let error = native
                .as_ref()
                .expect_err("unsafe schema must decline native XML");
            assert!(
                error.to_string().contains("requires guided JSON"),
                "{error}"
            );
            let uses_native_tag = native.as_ref().is_ok_and(|tag| tag.is_some());
            let choice: ChatCompletionToolChoiceOption = serde_json::from_value(if named {
                json!({"type":"function","function":{"name":"weather"}})
            } else {
                json!("required")
            })
            .unwrap();
            // These are the serving adapter's forced-choice JSON wire shapes.
            let schema = if named {
                tool.parameters.clone()
            } else {
                json!({"type":"array","minItems":1,"maxItems":1,"items":{
                    "type":"object","properties":{
                        "name":{"type":"string","enum":["weather"]},
                        "parameters":tool.parameters,
                    },"required":["name","parameters"],
                }})
            };
            let encode = |arguments: &Value| {
                if named {
                    serde_json::to_string(arguments)
                } else {
                    serde_json::to_string(&json!([{"name":"weather","parameters":arguments}]))
                }
                .unwrap()
            };
            let payload = encode(&expected);
            let wrong_type = rejected_day
                .as_ref()
                .map(|value| encode(&json!({"days":value})));
            verify_json_grammar(&schema, &payload, wrong_type.as_deref());
            let request = FallbackRequest {
                choice: &choice,
                tool,
                uses_native_tag,
                expected: &expected,
            };
            for guided_streaming in [false, true] {
                for split in 0..=payload.len() {
                    assert_decoded_arguments(&payload, split, &request, guided_streaming).await;
                }
            }
        }
    }

    #[tokio::test]
    async fn guided_json_fallback_preserves_xml_marker_and_entity_strings() {
        for literal in ["</invoke>", "&amp;"] {
            for string_schema in [
                json!({"type":"string"}),
                json!({"type":"string","const":literal}),
            ] {
                assert_guided_json_fallback(&string_schema, json!(literal), None).await;
            }
        }
    }

    #[tokio::test]
    async fn guided_json_fallback_preserves_mixed_parameter_types() {
        for schema in [
            json!({"enum":["2", 3]}),
            json!({"anyOf":[{"const":"2"},{"type":"integer","minimum":3}]}),
        ] {
            assert_guided_json_fallback(&schema, json!("2"), Some(json!(2))).await;
            assert_guided_json_fallback(&schema, json!(3), Some(json!("3"))).await;
        }
    }
}
