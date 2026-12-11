// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_parsers_v2::structural_tag::{
    StructuralTagContext, StructuralTagSchemaMode, StructuralTagToolChoice,
};
use dynamo_parsers_v2::{
    InvalidGuidedPayloadPolicy, Tool, UnifiedEvent, UnifiedParser, UnifiedParserEvent,
    UnifiedParserExt, UnifiedParserInit, UnifiedParserStartingState, UnifiedToolOutputMode,
    assemble, create_unified_parser_for_family, structural_tag_builder_for_family,
};
use serde_json::{Value, json};

fn tools(schema: Value) -> Vec<Tool> {
    vec![Tool {
        name: "record".into(),
        description: None,
        parameters: schema,
        strict: None,
    }]
}

fn parser(schema: Value) -> Box<dyn UnifiedParser> {
    create_unified_parser_for_family("minimax_m3", &tools(schema)).unwrap()
}

fn call(body: &str) -> String {
    format!(
        "]<]minimax[>[<tool_call>]<]minimax[>[<invoke name=\"record\">{body}]<]minimax[>[</invoke>]<]minimax[>[</tool_call>"
    )
}

fn expected(arguments: Value) -> UnifiedEvent {
    UnifiedEvent::ToolCall {
        name: "record".into(),
        arguments,
    }
}

fn assert_splits(input: &str, schema: Value, init: UnifiedParserInit, want: &[UnifiedEvent]) {
    for split in input.char_indices().map(|(at, _)| at).chain([input.len()]) {
        let mut p = parser(schema.clone());
        p.initialize_request(init.clone()).unwrap();
        let mut output = p.push(&input[..split]).unwrap();
        output.extend(p.push(&input[split..]).unwrap());
        output.extend(p.finish().unwrap().events);
        assert_eq!(assemble(&output), want, "split={split}, input={input:?}");
    }
    let mut p = parser(schema);
    p.initialize_request(init).unwrap();
    let mut output = Vec::new();
    for ch in input.chars() {
        output.extend(p.push(ch.encode_utf8(&mut [0; 4])).unwrap());
    }
    output.extend(p.finish().unwrap().events);
    assert_eq!(assemble(&output), want, "one character per chunk");
}

#[test]
fn guided_response_prefill_strips_native_body_before_json_payload() {
    let schema = json!({"type":"object","properties":{"text":{"type":"string"}}});
    let payload = r#"[{"name":"record","arguments":{"text":"guided"}}]"#;
    for native in [
        call("]<]minimax[>[<text>native]<]minimax[>[</text>"),
        call("]<]minimax[>[<text>[1,2]]<]minimax[>[</text>"),
        call("]<]minimax[>[<text>{\"a\":1}]<]minimax[>[</text>"),
    ] {
        assert_splits(
            &format!("{native}{payload}"),
            schema.clone(),
            UnifiedParserInit {
                starting_state: UnifiedParserStartingState::Response,
                tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
                ..Default::default()
            },
            &[expected(json!({"text":"guided"}))],
        );
    }
}

#[test]
fn guided_native_fallback_streams_parallel_calls_and_resets() {
    let schema = json!({"type":"object","properties":{"text":{"type":"string"}}});
    let init = UnifiedParserInit {
        starting_state: UnifiedParserStartingState::Reasoning,
        tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
        ..Default::default()
    };
    let first = call("]<]minimax[>[<text>one]<]minimax[>[</text>");
    let second = call("]<]minimax[>[<text>two]<]minimax[>[</text>");
    // Two invocations within one outer block, as emitted by M3 parallel calls.
    let input = format!(
        "Look</mm:think>{}\n{}",
        first.trim_end_matches("]<]minimax[>[</tool_call>"),
        second.trim_start_matches("]<]minimax[>[<tool_call>")
    );
    assert_splits(
        &input,
        schema.clone(),
        init.clone(),
        &[
            UnifiedEvent::Reasoning {
                text: "Look".into(),
            },
            expected(json!({"text":"one"})),
            expected(json!({"text":"two"})),
        ],
    );
    let mut p = parser(schema);
    p.initialize_request(init).unwrap();
    let value_end = input.find("one").unwrap() + 3;
    let mut output = p.push(&input[..value_end]).unwrap();
    assert!(
        !output
            .iter()
            .any(|event| matches!(event, UnifiedParserEvent::ToolCall(_)))
    );
    let cut = value_end + "]<]minimax[>[</text>".len();
    output.extend(p.push(&input[value_end..cut]).unwrap());
    assert!(output.iter().any(
        |e| matches!(e, UnifiedParserEvent::ToolCall(c) if c.name.as_deref() == Some("record"))
    ));
    assert!(output.iter().any(|e| matches!(e, UnifiedParserEvent::ToolCall(c) if c.arguments.contains("one") && !c.complete)));
    output.extend(p.push(&input[cut..]).unwrap());
    output.extend(p.finish().unwrap().events);
    let indices: Vec<_> = output
        .iter()
        .filter_map(|e| match e {
            UnifiedParserEvent::ToolCall(c) if c.complete => Some(c.tool_index),
            _ => None,
        })
        .collect();
    assert_eq!(indices, [0, 1]);
    p.reset();
    let mut output = p
        .push("Again</mm:think>{\"name\":\"record\",\"arguments\":{\"text\":\"json\"}}")
        .unwrap();
    output.extend(p.finish().unwrap().events);
    assert_eq!(
        assemble(&output),
        [
            UnifiedEvent::Reasoning {
                text: "Again".into()
            },
            expected(json!({"text":"json"}))
        ]
    );
}

#[test]
fn guided_native_fallback_enforces_named_tool_and_clears_rejection_on_reset() {
    let schema = json!({"type":"object","properties":{"text":{"type":"string"}}});
    let mut catalog = tools(schema);
    let mut other = catalog[0].clone();
    other.name = "other".into();
    catalog.push(other);
    let mut p = create_unified_parser_for_family("minimax_m3", &catalog).unwrap();
    p.initialize_request(UnifiedParserInit {
        tool_output_mode: UnifiedToolOutputMode::GuidedJson {
            named_tool: Some("record".into()),
        },
        ..Default::default()
    })
    .unwrap();
    let input = call("]<]minimax[>[<text>secret]<]minimax[>[</text>")
        .replace("name=\"record\"", "name=\"other\"");
    let mut output = Vec::new();
    for ch in input.chars() {
        output.extend(p.push(ch.encode_utf8(&mut [0; 4])).unwrap());
    }
    output.extend(p.finish().unwrap().events);
    assert!(
        output.is_empty(),
        "wrong tool must not emit a name or argument fragments: {output:?}"
    );
    p.reset();
    let mut output = p
        .push(&call("]<]minimax[>[<text>ok]<]minimax[>[</text>"))
        .unwrap();
    output.extend(p.finish().unwrap().events);
    assert_eq!(assemble(&output), [expected(json!({"text":"ok"}))]);
}

#[test]
fn guided_json_native_header_in_arguments_is_literal() {
    let schema = json!({"type":"object","properties":{"text":{"type":"string"}}});
    let text = call("]<]minimax[>[<text>literal]<]minimax[>[</text>");
    let arguments = serde_json::to_string(&json!({"text":text})).unwrap();
    for payload in [
        format!("{{\"name\":\"record\",\"arguments\":{arguments}}}"),
        format!("{{\"arguments\":{arguments},\"name\":\"record\"}}"),
    ] {
        assert_splits(
            &payload,
            schema.clone(),
            UnifiedParserInit {
                tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
                ..Default::default()
            },
            &[expected(json!({"text":text}))],
        );
    }
}

#[test]
fn guided_named_native_fallback_accepts_only_one_matching_call() {
    let schema = json!({"type":"object","properties":{"text":{"type":"string"}}});
    let wrong = call("]<]minimax[>[<text>wrong]<]minimax[>[</text>")
        .replace("name=\"record\"", "name=\"other\"");
    let input = format!(
        "{wrong}{}{}",
        call("]<]minimax[>[<text>ok]<]minimax[>[</text>"),
        call("]<]minimax[>[<text>extra]<]minimax[>[</text>")
    );
    let init = UnifiedParserInit {
        tool_output_mode: UnifiedToolOutputMode::GuidedJson {
            named_tool: Some("record".into()),
        },
        ..Default::default()
    };
    assert_splits(
        &input,
        schema.clone(),
        init.clone(),
        &[expected(json!({"text":"ok"}))],
    );
    let mut p = parser(schema);
    p.initialize_request(init).unwrap();
    let mut output = p.push(&input).unwrap();
    output.extend(p.finish().unwrap().events);
    assert!(
        output.iter().all(
            |event| !matches!(event, UnifiedParserEvent::ToolCall(call) if call.tool_index != 0)
        )
    );
}

#[test]
fn guided_native_recovery_does_not_reuse_a_rejected_header() {
    let schema = json!({"type":"object","properties":{"text":{"type":"string"}}});
    let input = format!(
        "]<]minimax[>[<invoke name=\"<mm:think>Check.</mm:think>{}",
        call("]<]minimax[>[<text>ok]<]minimax[>[</text>")
    );
    assert_splits(
        &input,
        schema,
        UnifiedParserInit {
            tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
            invalid_guided_payload: InvalidGuidedPayloadPolicy::RecoverAsText,
            ..Default::default()
        },
        &[
            UnifiedEvent::Reasoning {
                text: "Check.".into(),
            },
            expected(json!({"text":"ok"})),
        ],
    );
}

#[test]
fn ordered_channels_and_missing_reasoning_close() {
    let schema = json!({"type":"object","properties":{"text":{"type":"string"}}});
    let tool = call("]<]minimax[>[<text>Montréal 🐈]<]minimax[>[</text>");
    for reason in ["<mm:think>Look</mm:think>", "<mm:think>Look"] {
        assert_splits(
            &format!("{reason}{tool}Done."),
            schema.clone(),
            UnifiedParserInit::default(),
            &[
                UnifiedEvent::Reasoning {
                    text: "Look".into(),
                },
                expected(json!({"text":"Montréal 🐈"})),
                if reason.ends_with("</mm:think>") {
                    UnifiedEvent::Text {
                        text: "Done.".into(),
                    }
                } else {
                    // A tool suspends an open reasoning channel. Only the
                    // reasoning closer changes subsequent prose to text.
                    UnifiedEvent::Reasoning {
                        text: "Done.".into(),
                    }
                },
            ],
        );
    }
}

#[test]
fn prefills_and_parallel_indices() {
    let schema = json!({"type":"object","properties":{"count":{"type":"integer"}}});
    let tool = call("]<]minimax[>[<count>2]<]minimax[>[</count>");
    assert_splits(
        &format!("Look</mm:think>{tool}{tool}"),
        schema.clone(),
        UnifiedParserInit {
            starting_state: UnifiedParserStartingState::Reasoning,
            ..Default::default()
        },
        &[
            UnifiedEvent::Reasoning {
                text: "Look".into(),
            },
            expected(json!({"count":2})),
            expected(json!({"count":2})),
        ],
    );
    let mut p = parser(schema);
    let mut output = p.push(&format!("{tool}{tool}")).unwrap();
    output.extend(p.finish().unwrap().events);
    let completed: Vec<_> = output
        .iter()
        .filter_map(|event| match event {
            UnifiedParserEvent::ToolCall(call) if call.complete => Some(call.tool_index),
            _ => None,
        })
        .collect();
    assert_eq!(completed, [0, 1]);
}

#[test]
fn nested_same_name_and_schema_unions() {
    let schema = json!({"oneOf":[{"type":"object","properties":{
        "payload":{"type":"object","properties":{
            "payload":{"type":"object","properties":{"count":{"type":"integer"}}},
            "enabled":{"type":"boolean"}
        }}
    }}]});
    let body = concat!(
        "]<]minimax[>[<payload>]<]minimax[>[<payload>]<]minimax[>[<count>2",
        "]<]minimax[>[</count>]<]minimax[>[</payload>]<]minimax[>[<enabled>true",
        "]<]minimax[>[</enabled>]<]minimax[>[</payload>"
    );
    assert_splits(
        &call(body),
        schema,
        UnifiedParserInit::default(),
        &[expected(
            json!({"payload":{"payload":{"count":2},"enabled":true}}),
        )],
    );
}

#[test]
fn root_composed_parameters_preserve_types_at_every_split() {
    for keyword in ["allOf", "anyOf", "oneOf"] {
        let schema = json!({keyword:[{"type":"object","properties":{
            "count":{"type":"integer"},"text":{"type":"string"}
        }}]});
        assert_splits(
            &call(concat!(
                "]<]minimax[>[<count>2]<]minimax[>[</count>",
                "]<]minimax[>[<text>002]<]minimax[>[</text>"
            )),
            schema,
            UnifiedParserInit::default(),
            &[expected(json!({"count":2,"text":"002"}))],
        );
    }
}

#[test]
fn string_entities_whitespace_and_channel_markers_are_literal() {
    let text = "  &amp; &#39; %20 <mm:think>literal</mm:think> \"雪\"\n ";
    let schema = json!({"type":"object","properties":{"text":{"type":"string"}}});
    assert_splits(
        &call(&format!("]<]minimax[>[<text>{text}]<]minimax[>[</text>")),
        schema,
        UnifiedParserInit::default(),
        &[expected(json!({"text":text}))],
    );
}

#[test]
fn native_control_markers_inside_strings_do_not_dispatch() {
    let text = "before ]<]minimax[>[</invoke> ]<]minimax[>[</tool_call> ]<]minimax[>[<invoke name=\"other\"> after";
    let schema = json!({"type":"object","properties":{
        "text":{"type":"string"}, "after":{"type":"string"}
    }});
    assert_splits(
        &call(&format!(
            "]<]minimax[>[<text>{text}]<]minimax[>[</text>]<]minimax[>[<after>ok]<]minimax[>[</after>"
        )),
        schema,
        UnifiedParserInit::default(),
        &[expected(json!({"text":text,"after":"ok"}))],
    );
}

#[test]
fn consecutive_string_arguments_release_after_each_closer() {
    let schema = json!({"type":"object","properties":{
        "first":{"type":"string"}, "second":{"type":"string"}
    }});
    let mut p = parser(schema);
    let mut output = p
        .push(
            "]<]minimax[>[<tool_call>]<]minimax[>[<invoke name=\"record\">]<]minimax[>[<first>one",
        )
        .unwrap();
    assert!(output.is_empty());
    let next = p
        .push("]<]minimax[>[</first>]<]minimax[>[<second>two")
        .unwrap();
    assert!(next.iter().any(|event| matches!(event, UnifiedParserEvent::ToolCall(call) if call.arguments.contains("one") && !call.arguments.contains("two") && !call.complete)));
    output.extend(next);
    output.extend(
        p.push("]<]minimax[>[</second>]<]minimax[>[</invoke>]<]minimax[>[</tool_call>")
            .unwrap(),
    );
    output.extend(p.finish().unwrap().events);
    assert_eq!(
        assemble(&output),
        [expected(json!({"first":"one","second":"two"}))]
    );
}

#[test]
fn arrays_references_and_nullable_values() {
    let schema = json!({"type":"object","$defs":{"Count":{"type":"integer"}},"properties":{
        "items":{"type":"array","items":{"$ref":"#/$defs/Count"}},
        "value":{"anyOf":[{"type":"string"},{"type":"null"}]},
        "text":{"type":"string"}
    }});
    let body = concat!(
        "]<]minimax[>[<items>]<]minimax[>[<item>1]<]minimax[>[</item>]<]minimax[>[<item>2]<]minimax[>[</item>]<]minimax[>[</items>",
        "]<]minimax[>[<value>null]<]minimax[>[</value>]<]minimax[>[<text>null]<]minimax[>[</text>"
    );
    assert_splits(
        &call(body),
        schema,
        UnifiedParserInit::default(),
        &[expected(json!({"items":[1,2],"value":null,"text":"null"}))],
    );
}

#[test]
fn native_arguments_make_progress_before_invoke_close() {
    let schema = json!({"type":"object","properties":{"text":{"type":"string"}}});
    let mut p = parser(schema);
    let mut output = p
        .push(
            "]<]minimax[>[<tool_call>]<]minimax[>[<invoke name=\"record\">]<]minimax[>[<text>Hello",
        )
        .unwrap();
    assert!(output.is_empty());
    assert!(p.push(" world").unwrap().is_empty());
    let next = p.push("]<]minimax[>[</text>").unwrap();
    assert!(next.iter().any(|event| matches!(event, UnifiedParserEvent::ToolCall(call) if call.arguments.contains("Hello world") && !call.complete)));
    output.extend(next);
    output.extend(
        p.push("]<]minimax[>[</invoke>]<]minimax[>[</tool_call>")
            .unwrap(),
    );
    output.extend(p.finish().unwrap().events);
    assert_eq!(assemble(&output), [expected(json!({"text":"Hello world"}))]);
}

#[test]
fn guided_named_and_required_after_reasoning() {
    let schema = json!({"type":"object","properties":{"text":{"type":"string"}}});
    for (named_tool, body) in [
        (Some("record".to_string()), r#"{"text":"雪"}"#),
        (None, r#"[{"name":"record","arguments":{"text":"雪"}}]"#),
    ] {
        let init = UnifiedParserInit {
            tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool },
            invalid_guided_payload: InvalidGuidedPayloadPolicy::StreamBestEffort,
            ..Default::default()
        };
        assert_splits(
            &format!("<mm:think>Look</mm:think>{body}"),
            schema.clone(),
            init,
            &[
                UnifiedEvent::Reasoning {
                    text: "Look".into(),
                },
                expected(json!({"text":"雪"})),
            ],
        );
    }
}

#[test]
fn guided_fallback_recovers_live_native_call_after_reasoning() {
    let schema = json!({"type":"object","properties":{"text":{"type":"string"}},"additionalProperties":true});
    let native = call("]<]minimax[>[<text>937 * 18 + 42]<]minimax[>[</text>");
    for named_tool in [None, Some("record".to_string())] {
        for policy in [
            InvalidGuidedPayloadPolicy::Reject,
            InvalidGuidedPayloadPolicy::RecoverAsText,
            InvalidGuidedPayloadPolicy::StreamBestEffort,
        ] {
            // A prompt that already opened visible content follows the shared
            // suppression contract instead; the conformance corpus pins that state.
            for (state, prefix) in [
                (
                    UnifiedParserStartingState::Reasoning,
                    "Use the calculator.</mm:think>",
                ),
                (
                    UnifiedParserStartingState::None,
                    "<mm:think>Use the calculator.</mm:think>",
                ),
            ] {
                let want = vec![
                    UnifiedEvent::Reasoning {
                        text: "Use the calculator.".into(),
                    },
                    expected(json!({"text":"937 * 18 + 42"})),
                ];
                assert_splits(
                    &format!("{prefix}{native}"),
                    schema.clone(),
                    UnifiedParserInit {
                        starting_state: state,
                        tool_output_mode: UnifiedToolOutputMode::GuidedJson {
                            named_tool: named_tool.clone(),
                        },
                        invalid_guided_payload: policy,
                        ..Default::default()
                    },
                    &want,
                );
            }
        }
    }
}

#[test]
fn closed_typed_argument_precedes_buffered_string_progress() {
    let mut p = parser(json!({"type":"object","properties":{
        "count":{"type":"integer"}, "text":{"type":"string"}
    }}));
    let mut output = p.push("]<]minimax[>[<tool_call>]<]minimax[>[<invoke name=\"record\">]<]minimax[>[<count>2]<]minimax[>[</count>").unwrap();
    assert!(output.iter().any(|event| matches!(event, UnifiedParserEvent::ToolCall(call) if call.arguments.contains("2") && !call.complete)));
    assert!(p.push("]<]minimax[>[<text>Hello").unwrap().is_empty());
    let next = p.push("]<]minimax[>[</text>").unwrap();
    assert!(next.iter().any(|event| matches!(event, UnifiedParserEvent::ToolCall(call) if call.arguments.contains("Hello") && !call.complete)));
    output.extend(next);
    output.extend(
        p.push("]<]minimax[>[</invoke>]<]minimax[>[</tool_call>")
            .unwrap(),
    );
    output.extend(p.finish().unwrap().events);
    assert_eq!(
        assemble(&output),
        [expected(json!({"count":2,"text":"Hello"}))]
    );
}

#[test]
fn truncated_markup_is_hidden_and_reset_clears_partial_call() {
    let schema = json!({"type":"object","properties":{"text":{"type":"string"}}});
    // An unrecognized marker prefix is ordinary text at EOF; a recognized
    // tool opener owns (and suppresses) an unfinished call.
    assert_splits(
        "Before ]<]mini",
        schema.clone(),
        UnifiedParserInit::default(),
        &[UnifiedEvent::Text {
            text: "Before ]<]mini".into(),
        }],
    );
    for tail in [
        "]<]minimax[>[<tool_call>",
        "]<]minimax[>[<invoke name=\"record\">]<]minimax[>[<text>unfinished",
    ] {
        assert_splits(
            &format!("Before {tail}"),
            schema.clone(),
            UnifiedParserInit::default(),
            &[UnifiedEvent::Text {
                text: "Before ".into(),
            }],
        );
    }
    let mut p = parser(schema);
    p.push("]<]minimax[>[<tool_call>]<]minimax[>[<invoke name=\"record\">]<]minimax[>[<text>old")
        .unwrap();
    p.reset();
    let mut output = p
        .push(&call("]<]minimax[>[<text>new]<]minimax[>[</text>"))
        .unwrap();
    output.extend(p.finish().unwrap().events);
    assert_eq!(assemble(&output), [expected(json!({"text":"new"}))]);
}

#[test]
fn guided_native_headers_and_bodies_preserve_channel_ownership() {
    let schema = json!({"type":"object","properties":{"text":{"type":"string"}}});
    let payload = r#"[{"name":"record","arguments":{"text":"a > b"}}]"#;
    let init = UnifiedParserInit {
        tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
        invalid_guided_payload: InvalidGuidedPayloadPolicy::StreamBestEffort,
        ..Default::default()
    };
    for prefix in [
        "]<]minimax[>[<invoke name=\"",
        "]<]minimax[>[<invoke name=\"record\"",
    ] {
        assert_splits(
            &format!("{prefix}{payload}"),
            schema.clone(),
            init.clone(),
            &[expected(json!({"text":"a > b"}))],
        );
    }
    assert_splits(
        &format!("]<]minimax[>[<invoke name=\"<mm:think>secret</mm:think>{payload}"),
        schema.clone(),
        init.clone(),
        &[
            UnifiedEvent::Reasoning {
                text: "secret".into(),
            },
            expected(json!({"text":"a > b"})),
        ],
    );
    assert_splits(
        &format!("<mm:think>I'll call ]<]minimax[>[<invoke name=\"record</mm:think>{payload}"),
        schema.clone(),
        init.clone(),
        &[
            UnifiedEvent::Reasoning {
                text: "I'll call record".into(),
            },
            expected(json!({"text":"a > b"})),
        ],
    );
    let native = call("]<]minimax[>[<text><mm:think>quoted</mm:think>]<]minimax[>[</text>");
    assert_splits(
        &native,
        schema.clone(),
        init.clone(),
        &[expected(json!({"text":"<mm:think>quoted</mm:think>"}))],
    );
    assert_splits(
        &format!("<mm:think>before {native} after</mm:think>{payload}"),
        schema,
        init,
        &[
            UnifiedEvent::Reasoning {
                text: "before  after".into(),
            },
            expected(json!({"text":"a > b"})),
        ],
    );
}

#[test]
fn referenced_scalar_constraints_preserve_types_at_every_split() {
    let definitions = json!({
        "Count":{"type":"integer"},
        "Alias":{"$ref":"#/$defs/Count","maximum":10},
        "Number":{"type":"number"},
        "Boolean":{"type":"boolean"},
        "Nullable":{"type":["integer","null"]},
        "Text":{"type":"string","enum":["auto"]},
        "String":{"type":"string"},
        "Cycle":{"$ref":"#/$defs/Cycle","minimum":1}
    });
    for (value_schema, raw, want) in [
        (json!({"$ref":"#/$defs/Count"}), "2", json!(2)),
        (json!({"$ref":"#/$defs/Count","minimum":1}), "2", json!(2)),
        (json!({"$ref":"#/$defs/Alias","minimum":1}), "2", json!(2)),
        (
            json!({"$ref":"#/$defs/Number","minimum":1}),
            "2.5",
            json!(2.5),
        ),
        (
            json!({"$ref":"#/$defs/Boolean","enum":[true]}),
            "true",
            json!(true),
        ),
        (
            json!({"$ref":"#/$defs/Nullable","minimum":1}),
            "null",
            Value::Null,
        ),
        (
            json!({"$ref":"#/$defs/Nullable","type":"integer"}),
            "null",
            json!("null"),
        ),
        (
            json!({"$ref":"#/$defs/Count","type":"string"}),
            "2",
            json!("2"),
        ),
        (
            json!({"$ref":"#/$defs/String","minLength":1}),
            "002",
            json!("002"),
        ),
        (
            json!({"$ref":"#/$defs/String","minLength":1}),
            "]<]minimax[>[</invoke>",
            json!("]<]minimax[>[</invoke>"),
        ),
        (
            json!({"$ref":"#/$defs/missing","minimum":1}),
            "2",
            json!("2"),
        ),
        (json!({"$ref":"#/$defs/Cycle","minimum":1}), "2", json!("2")),
        (
            json!({"anyOf":[{"$ref":"#/$defs/Text","minLength":1},{"type":"integer"}]}),
            "42",
            json!(42),
        ),
        (
            json!({"anyOf":[{"$ref":"#/$defs/Text","minLength":1},{"type":"integer"}]}),
            "auto",
            json!("auto"),
        ),
    ] {
        let schema =
            json!({"type":"object","$defs":definitions,"properties":{"value":value_schema}});
        assert_splits(
            &call(&format!("]<]minimax[>[<value>{raw}]<]minimax[>[</value>")),
            schema,
            UnifiedParserInit::default(),
            &[expected(json!({"value":want}))],
        );
    }
}

#[test]
fn guided_object_array_unions_preserve_empty_container_identity() {
    for keyword in ["anyOf", "oneOf"] {
        let schema = json!({"type":"object","properties":{"value":{keyword:[
            {"type":"object","properties":{"n":{"type":"integer"}},"required":["n"],"additionalProperties":false},
            {"type":"array","items":{"type":"integer"}}
        ]}},"required":["value"],"additionalProperties":false});
        for value in [json!([]), json!([1]), json!({"n":1})] {
            for named in [false, true] {
                let arguments = json!({"value":value});
                let input = if named {
                    arguments.to_string()
                } else {
                    json!([{"name":"record","arguments":arguments}]).to_string()
                };
                assert_splits(
                    &input,
                    schema.clone(),
                    UnifiedParserInit {
                        tool_output_mode: UnifiedToolOutputMode::GuidedJson {
                            named_tool: named.then(|| "record".to_string()),
                        },
                        ..Default::default()
                    },
                    &[expected(arguments)],
                );
            }
        }
    }
}

#[test]
fn scalar_types_intersect_sibling_and_allof_constraints() {
    for value_schema in [
        json!({"type":"integer","anyOf":[{"type":"integer"},{"type":"string"}]}),
        json!({"type":"integer","oneOf":[{"type":"integer"},{"type":"string"}]}),
        json!({"allOf":[{"type":["string","integer"]},{"type":"number"}]}),
    ] {
        let schema = json!({"type":"object","properties":{"count":value_schema}});
        assert_splits(
            &call("]<]minimax[>[<count>42]<]minimax[>[</count>"),
            schema,
            UnifiedParserInit::default(),
            &[expected(json!({"count":42}))],
        );
    }
    for (broad, narrow, raw, value) in [
        (
            json!({"type":["string","null"]}),
            json!({"type":"string"}),
            "null",
            json!("null"),
        ),
        (
            json!({"type":["string","integer"]}),
            json!({"type":"integer"}),
            "42",
            json!(42),
        ),
    ] {
        for (first, second) in [(&broad, &narrow), (&narrow, &broad)] {
            for schema in [
                json!({"type":"object","allOf":[
                    {"properties":{"value":first}}, {"properties":{"value":second}}]}),
                json!({"type":"object","properties":{"value":first},
                    "allOf":[{"properties":{"value":second}}]}),
            ] {
                assert_splits(
                    &call(&format!("]<]minimax[>[<value>{raw}]<]minimax[>[</value>")),
                    schema,
                    UnifiedParserInit::default(),
                    &[expected(json!({"value":value}))],
                );
            }
        }
    }
}

#[test]
fn parameter_names_with_invoke_prefix_are_not_headers() {
    for key in ["invoke", "invoked"] {
        let schema = json!({"type":"object","properties":{key:{"type":"string"}}});
        let value = if key == "invoke" {
            "]<]minimax[>[</tool_call>literal"
        } else {
            "]<]minimax[>[</invoke>literal"
        };
        assert_splits(
            &call(&format!("]<]minimax[>[<{key}>{value}]<]minimax[>[</{key}>")),
            schema,
            UnifiedParserInit::default(),
            &[expected(json!({key:value}))],
        );
    }
}

#[test]
fn literal_union_alternatives_do_not_hide_typed_parameters() {
    for (kind, raw, value) in [
        ("integer", "42", json!(42)),
        ("number", "3.5", json!(3.5)),
        ("boolean", "true", json!(true)),
        ("object", "{\"x\":1}", json!({"x":1})),
        ("array", "[1,2]", json!([1, 2])),
    ] {
        for union in ["anyOf", "oneOf"] {
            for literal in ["auto", raw] {
                let schema = json!({"type":"object","properties":{"value":{union:[{"const":literal},{"type":kind}]}}});
                assert_splits(
                    &call(&format!("]<]minimax[>[<value>{raw}]<]minimax[>[</value>")),
                    schema,
                    UnifiedParserInit::default(),
                    &[expected(json!({"value":value}))],
                );
            }
        }
    }
}

#[test]
fn native_eligible_nested_children_keep_json_types() {
    // The boundary of the builder's child-type rule: every nested shape it keeps
    // native must come back from the parser with its JSON types intact. The
    // shapes it declines are pinned in minimax_m3_structural_tag.rs.
    let builder = structural_tag_builder_for_family("minimax_m3").unwrap();
    for (value, body, want) in [
        (
            json!({"$ref":"#/$defs/Count","minimum":1}),
            "]<]minimax[>[<value>2]<]minimax[>[</value>",
            json!({"value":2}),
        ),
        (
            json!({"$ref":"#/$defs/Alias","minimum":1}),
            "]<]minimax[>[<value>2]<]minimax[>[</value>",
            json!({"value":2}),
        ),
        (
            json!({"type":"object","properties":{},"additionalProperties":false}),
            "]<]minimax[>[<value>]<]minimax[>[</value>",
            json!({"value":{}}),
        ),
        (
            json!({"type":"array","items":{"type":"integer"}}),
            "]<]minimax[>[<value>]<]minimax[>[</value>",
            json!({"value":[]}),
        ),
        (
            json!({"anyOf":[{"type":"object","properties":{"n":{"type":"integer"}}},{"type":"null"}]}),
            "]<]minimax[>[<value>]<]minimax[>[<n>1]<]minimax[>[</n>]<]minimax[>[</value>",
            json!({"value":{"n":1}}),
        ),
        (
            json!({"type":"object","properties":{"n":{"type":"integer"},"ok":{"type":"boolean"}}}),
            "]<]minimax[>[<value>]<]minimax[>[<n>1]<]minimax[>[</n>]<]minimax[>[<ok>true]<]minimax[>[</ok>]<]minimax[>[</value>",
            json!({"value":{"n":1,"ok":true}}),
        ),
        (
            json!({"type":"array","items":{"type":"integer"}}),
            "]<]minimax[>[<value>]<]minimax[>[<item>1]<]minimax[>[</item>]<]minimax[>[<item>2]<]minimax[>[</item>]<]minimax[>[</value>",
            json!({"value":[1,2]}),
        ),
        (
            json!({"const":5}),
            "]<]minimax[>[<value>5]<]minimax[>[</value>",
            json!({"value":5}),
        ),
        (
            json!({"enum":[1,2]}),
            "]<]minimax[>[<value>2]<]minimax[>[</value>",
            json!({"value":2}),
        ),
    ] {
        let schema = json!({"type":"object","properties":{"value":value},"required":["value"],"additionalProperties":false,
            "$defs":{"Count":{"type":"integer"},"Alias":{"$ref":"#/$defs/Count","maximum":10}}});
        let mut native = tools(schema.clone());
        native[0].strict = Some(true);
        let tag = builder.build(&StructuralTagContext {
            tool_choice: StructuralTagToolChoice::Required,
            tools: &native,
            parallel_tool_calls: None,
            schema_mode: StructuralTagSchemaMode::Auto,
            structured_output_schema: None,
            starts_in_reasoning: false,
        });
        assert!(tag.is_ok(), "{schema} must stay native: {tag:?}");
        assert_splits(
            &call(body),
            schema,
            UnifiedParserInit::default(),
            &[expected(want)],
        );
    }
}

#[test]
fn repeated_array_parameters_preserve_legacy_values_at_every_split() {
    let schema = json!({"type":"object","properties":{"values":{"type":"array","items":{"type":"integer"}}}});
    assert_splits(
        &call(
            "]<]minimax[>[<values>1]<]minimax[>[</values>]<]minimax[>[<values>2]<]minimax[>[</values>",
        ),
        schema,
        UnifiedParserInit::default(),
        &[expected(json!({"values":[1,2]}))],
    );
}

#[test]
fn repeated_scalar_parameters_reconcile_to_the_batch_result_at_every_split() {
    // A repeat of a scalar or string parameter aggregates into an array in batch.
    // Once the first value has streamed it cannot be retracted, so the close appends
    // the changed member again and every last-wins JSON reader gets the batch result.
    let repeat =
        "]<]minimax[>[<value>1]<]minimax[>[</value>]<]minimax[>[<value>2]<]minimax[>[</value>";
    for (value, want) in [
        (json!({"type":"integer"}), json!({"value":[1,2]})),
        (json!({"type":"string"}), json!({"value":["1","2"]})),
    ] {
        assert_splits(
            &call(repeat),
            json!({"type":"object","properties":{"value":value}}),
            UnifiedParserInit::default(),
            &[expected(want)],
        );
    }
    // A sibling streamed between the repeats is already out and is not appended again.
    let sibling = "]<]minimax[>[<value>1]<]minimax[>[</value>]<]minimax[>[<text>hi]<]minimax[>[</text>]<]minimax[>[<value>2]<]minimax[>[</value>";
    let schema =
        json!({"type":"object","properties":{"value":{"type":"integer"},"text":{"type":"string"}}});
    assert_splits(
        &call(sibling),
        schema.clone(),
        UnifiedParserInit::default(),
        &[expected(json!({"value":[1,2],"text":"hi"}))],
    );
    // The wire text itself. Split after the first closed value, the rest of the invoke
    // arrives whole and is not streamed, so both remaining members are appended in
    // converter order; split after the sibling, it is already out and only the changed
    // member follows.
    let input = call(sibling);
    let first_close = input.find("]<]minimax[>[</value>").unwrap() + "]<]minimax[>[</value>".len();
    let after_text = input.find("]<]minimax[>[</text>").unwrap() + "]<]minimax[>[</text>".len();
    for (at, wire) in [
        (first_close, "{\"value\":1,\"value\":[1,2],\"text\":\"hi\"}"),
        (after_text, "{\"value\":1,\"text\":\"hi\",\"value\":[1,2]}"),
    ] {
        let mut p = parser(schema.clone());
        let mut output = p.push(&input[..at]).unwrap();
        output.extend(p.push(&input[at..]).unwrap());
        output.extend(p.finish().unwrap().events);
        let text: String = output
            .iter()
            .filter_map(|e| match e {
                UnifiedParserEvent::ToolCall(c) => Some(c.arguments.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(text, wire, "split={at}");
        assert_eq!(
            assemble(&output),
            [expected(json!({"value":[1,2],"text":"hi"}))]
        );
    }
}

#[test]
fn incomplete_namespace_like_text_does_not_delay_a_closed_string_call() {
    let schema = json!({"type":"object","properties":{"text":{"type":"string"}}});
    for value in ["]<]minimax[>[<unfinished", "]<]minimax[>[<text>literal"] {
        let input = call(&format!("]<]minimax[>[<text>{value}]<]minimax[>[</text>"));
        let mut p = parser(schema.clone());
        let output = p.push(&input).unwrap();
        assert_eq!(
            assemble(&output),
            [expected(json!({"text":value}))],
            "closed call waited for EOF: {value:?}"
        );
        assert_splits(
            &input,
            schema.clone(),
            UnifiedParserInit::default(),
            &[expected(json!({"text":value}))],
        );
    }
}

#[test]
fn nested_string_markers_are_literal_and_do_not_delay_completion() {
    for text in [
        "]<]minimax[>[</payload>",
        "]<]minimax[>[<payload>",
        "]<]minimax[>[<unfinished",
        "]<]minimax[>[</invoke>",
    ] {
        let schema = json!({"type":"object","properties":{"payload":{"type":"object","properties":{"text":{"type":"string"}}}}});
        let wire = call(&format!(
            "]<]minimax[>[<payload>]<]minimax[>[<text>{text}]<]minimax[>[</text>]<]minimax[>[</payload>"
        ));
        let mut p = parser(schema.clone());
        let output = p.push(&wire).unwrap();
        assert_eq!(
            assemble(&output),
            [expected(json!({"payload":{"text":text}}))],
            "whole completed call: {text}"
        );
        assert_splits(
            &wire,
            schema,
            UnifiedParserInit::default(),
            &[expected(json!({"payload":{"text":text}}))],
        );
    }
}

#[test]
fn fixed_parameter_names_preserve_spaces_and_unicode() {
    let arguments =
        json!({"a b":"space", "é:name":"Unicode", " name ":"padded", "text<part":"angle"});
    let properties: serde_json::Map<String, Value> = arguments
        .as_object()
        .unwrap()
        .keys()
        .map(|key| (key.clone(), json!({"type":"string"})))
        .collect();
    let body = arguments
        .as_object()
        .unwrap()
        .iter()
        .map(|(key, value)| {
            format!(
                "]<]minimax[>[<{key}>{}]<]minimax[>[</{key}>",
                value.as_str().unwrap()
            )
        })
        .collect::<String>();
    assert_splits(
        &call(&body),
        json!({"type":"object","properties":properties}),
        UnifiedParserInit::default(),
        &[expected(arguments)],
    );
}

#[test]
fn scoped_nullable_schemas_parse_null_at_every_split() {
    let input = call("]<]minimax[>[<v>null]<]minimax[>[</v>");
    for kind in ["integer", "null", "boolean", "array", "string"] {
        let ty = if kind == "null" {
            json!("null")
        } else {
            json!([kind, "null"])
        };
        assert_splits(
            &input,
            json!({"type":"object","properties":{"v":{"$id":"https://example.com/v","type":ty}}}),
            UnifiedParserInit::default(),
            &[expected(json!({"v":null}))],
        );
    }
}

#[test]
fn declared_type_wins_over_contradicting_literals_at_every_split() {
    let input = call(
        "]<]minimax[>[<metrics>]<]minimax[>[<item>temperature]<]minimax[>[</item>\
         ]<]minimax[>[<item>humidity]<]minimax[>[</item>]<]minimax[>[</metrics>\
         ]<]minimax[>[<count>5]<]minimax[>[</count>",
    );
    assert_splits(
        &input,
        json!({"type":"object","properties":{
            "metrics":{
                "type":"array","items":{"type":"string"},"enum":["temperature","humidity","co2"]
            },
            "count":{"type":"integer","enum":["auto"]}
        }}),
        UnifiedParserInit::default(),
        &[expected(
            json!({"metrics":["temperature","humidity"],"count":5}),
        )],
    );
}

#[test]
fn literal_constraints_preserve_types_and_numeric_precision() {
    // 2^53 + 1 catches integer rounding through an intermediate f64.
    for value in [json!(false), json!(-0.125), json!(9007199254740993u64)] {
        let raw = value.to_string();
        let input = call(&format!(
            "]<]minimax[>[<value>{raw}]<]minimax[>[</value>]<]minimax[>[<text>{raw}]<]minimax[>[</text>"
        ));
        for constraint in [json!({"const":value}), json!({"enum":[value]})] {
            assert_splits(
                &input,
                json!({"type":"object","properties":{
                    "value":constraint,"text":{"type":"string"}
                }}),
                UnifiedParserInit::default(),
                &[expected(json!({"value":value,"text":raw}))],
            );
        }
    }
}

#[test]
fn equivalent_non_string_schemas_preserve_each_json_type() {
    let types = ["number", "boolean", "null", "object", "array"];
    let branches: Vec<Value> = types.iter().map(|kind| json!({"type":kind})).collect();
    for schema in [
        json!({"anyOf":branches}),
        json!({"oneOf":branches}),
        json!({"type":types}),
        json!({"not":{"type":"string"}}),
    ] {
        for value in [
            json!(-1),
            json!(false),
            Value::Null,
            json!({"enabled":true}),
            json!([null, false]),
        ] {
            assert_splits(
                &call(&format!("]<]minimax[>[<value>{value}]<]minimax[>[</value>")),
                json!({"type":"object","properties":{"value":schema}}),
                UnifiedParserInit::default(),
                &[expected(json!({"value":value}))],
            );
        }
    }
}

#[test]
fn root_reference_with_definition_containers_resolves_parameters() {
    for defs in ["$defs", "definitions"] {
        let mut schema = json!({"$ref":format!("#/{defs}/Parameters")});
        schema[defs] = json!({"Parameters":{
            "type":"object","properties":{
                "enabled":{"type":"boolean"},"text":{"type":"string"}
            }
        }});
        assert_splits(
            &call(concat!(
                "]<]minimax[>[<enabled>false]<]minimax[>[</enabled>",
                "]<]minimax[>[<text>002]<]minimax[>[</text>"
            )),
            schema,
            UnifiedParserInit::default(),
            &[expected(json!({"enabled":false,"text":"002"}))],
        );
    }
}

#[test]
fn required_nullable_omitted_argument_is_null() {
    // Only a key that is both required and provably nullable gets `null`.
    let note = |schema: Value, required: Value| json!({"type":"object","properties":{"city":{"type":"string"},"note":schema},"required":required});
    let city = call("]<]minimax[>[<city>Paris]<]minimax[>[</city>");
    let init = UnifiedParserInit::default;
    for schema in [
        json!({"anyOf":[{"type":"string"},{"type":"null"}]}),
        json!({"type":["integer","null"]}),
    ] {
        let s = note(schema, json!(["city", "note"]));
        assert_splits(
            &city,
            s,
            init(),
            &[expected(json!({"city":"Paris","note":null}))],
        );
    }
    let s = note(json!({"type":"integer"}), json!(["city", "note"]));
    assert_splits(&city, s, init(), &[expected(json!({"city":"Paris"}))]);
    let s = note(json!({"type":["string","null"]}), json!(["city"]));
    assert_splits(&city, s, init(), &[expected(json!({"city":"Paris"}))]);
    let s = note(json!({"type":["string","null"]}), json!(["note"]));
    assert_splits(&call(""), s, init(), &[expected(json!({"note":null}))]);
}

#[test]
fn completed_parameters_survive_a_later_unclosed_string() {
    let schema =
        json!({"type":"object","properties":{"first":{"type":"string"},"text":{"type":"string"}}});
    for suffix in ["", "]<]minimax[>[</invoke>]<]minimax[>[</tool_call>"] {
        let input = format!(
            "]<]minimax[>[<tool_call>]<]minimax[>[<invoke name=\"record\">]<]minimax[>[<first>kept]<]minimax[>[</first>]<]minimax[>[<text>unfinished{suffix}"
        );
        let want = if suffix.is_empty() {
            Vec::new()
        } else {
            vec![expected(json!({"first":"kept"}))]
        };
        assert_splits(&input, schema.clone(), UnifiedParserInit::default(), &want);
    }
}

#[test]
fn nested_child_references_resolve_in_their_enclosing_id_resource() {
    let schema = json!({
        "type": "object",
        "$defs": {"T": {"type": "integer"}},
        "properties": {"payload": {
            "$id": "https://example.test/payload",
            "$defs": {"T": {"type": "boolean"}},
            "type": "object",
            "properties": {"value": {"anyOf": [{"$ref": "#/$defs/T"}, {"type": "string"}]}}
        }}
    });
    let n = "]<]minimax[>[";
    let input = call(&format!("{n}<payload>{n}<value>42{n}</value>{n}</payload>"));
    let mut p = parser(schema);
    let mut output = p.push(&input).unwrap();
    output.extend(p.finish().unwrap().events);
    // `#/$defs/T` belongs to the payload resource, so the root's integer
    // definition must not type the text.
    assert_eq!(
        assemble(&output),
        [expected(json!({"payload": {"value": "42"}}))]
    );
}

#[test]
fn intersected_child_declarations_keep_their_enclosing_id_resource() {
    let schema = json!({
        "type": "object",
        "$defs": {"T": {"type": "integer"}},
        "properties": {"payload": {
            "$id": "https://example.test/payload",
            "$defs": {"T": {"type": "boolean"}},
            "type": "object",
            "allOf": [
                {"properties": {"value": {"anyOf": [{"$ref": "#/$defs/T"}, {"type": "string"}]}}},
                {"properties": {"value": {"type": ["string", "integer"]}}}
            ]
        }}
    });
    let n = "]<]minimax[>[";
    let input = call(&format!("{n}<payload>{n}<value>42{n}</value>{n}</payload>"));
    let mut p = parser(schema);
    let mut output = p.push(&input).unwrap();
    output.extend(p.finish().unwrap().events);
    assert_eq!(
        assemble(&output),
        [expected(json!({"payload": {"value": "42"}}))]
    );
}

#[test]
fn string_typed_nested_items_do_not_leak_namespace_markers() {
    let body = "]<]minimax[>[<keys>]<]minimax[>[<item>user:online:today]<]minimax[>[</item>]<]minimax[>[<item>user:online:yesterday]<]minimax[>[</item>]<]minimax[>[</keys>";
    assert_splits(
        &call(body),
        json!({"type":"object","properties":{"keys":{"type":"string"}}}),
        UnifiedParserInit::default(),
        &[expected(
            json!({"keys":r#"["user:online:today","user:online:yesterday"]"#}),
        )],
    );
}

#[test]
fn string_typed_nested_items_stream_converted_when_the_parameter_closes() {
    let mut p = parser(json!({"type":"object","properties":{"keys":{"type":"string"}}}));
    let open = p
        .push("]<]minimax[>[<tool_call>]<]minimax[>[<invoke name=\"record\">]<]minimax[>[<keys>]<]minimax[>[<item>a]<]minimax[>[</item>")
        .unwrap();
    assert!(
        !open.iter().any(|event| matches!(event, UnifiedParserEvent::ToolCall(call) if call.arguments.contains("keys"))),
        "{open:?}"
    );
    let closed = p.push("]<]minimax[>[</keys>").unwrap();
    assert!(
        closed.iter().any(|event| matches!(event, UnifiedParserEvent::ToolCall(call)
            if call.arguments.contains(r#""keys":"[\"a\"]""#) && !call.arguments.contains("minimax") && !call.complete)),
        "{closed:?}"
    );
}
