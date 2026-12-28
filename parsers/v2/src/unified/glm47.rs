// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unified GLM-4.7/5.x parser wiring.

use crate::tool_calling::glm47::{
    ARG_KEY_END, ARG_KEY_START, ARG_VALUE_END, ARG_VALUE_START, BLOCK_END, BLOCK_START,
    glm47_scanner_for_input,
};
use crate::tool_calling::scan::ReasoningSpec;
use crate::tool_calling::traits::Tool;
use crate::unified::{GuidedRouted, ScannerUnified, UnifiedParser};

const REASONING_START: &str = "<think>";
const REASONING_END: &str = "</think>";

/// Dedicated control IDs for the GLM-4.7 and GLM-5.x tokenizers.
pub const CONTROLS: &[(u32, &str)] = &[
    (154841, REASONING_START),
    (154842, REASONING_END),
    (154843, BLOCK_START),
    (154844, BLOCK_END),
    (154847, ARG_KEY_START),
    (154848, ARG_KEY_END),
    (154849, ARG_VALUE_START),
    (154850, ARG_VALUE_END),
];

/// Only whole controls in [`CONTROLS`] introduce markers. Text is literal.
pub fn with_decoded_pieces(tools: &[Tool]) -> Box<dyn UnifiedParser> {
    build(tools, CONTROLS)
}

pub(crate) fn glm47_unified(tools: &[Tool]) -> Box<dyn UnifiedParser> {
    build(tools, &[])
}

fn build(tools: &[Tool], controls: &'static [(u32, &'static str)]) -> Box<dyn UnifiedParser> {
    let scanner = glm47_scanner_for_input(tools, !controls.is_empty());
    let mut parser =
        GuidedRouted::new(ScannerUnified::new(scanner.with_reasoning(ReasoningSpec {
            start: REASONING_START,
            end: REASONING_END,
            forced_start: false,
            preserve_special_tokens: false,
            ..Default::default()
        })));
    parser.controls = controls;
    Box::new(parser)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unified::{
        DecodedPiece, InvalidGuidedPayloadPolicy, UnifiedEvent, UnifiedParserExt,
        UnifiedParserInit, UnifiedParserOutput, UnifiedParserStartingState, UnifiedToolOutputMode,
        assemble, create_unified_parser_for_family,
    };

    #[test]
    fn rejecting_finish_recovers_only_uncommitted_bytes() {
        use crate::unified::{
            MalformedToolCall, MalformedToolCallPolicy, ToolCallPolicy, UnifiedParserOutput,
        };
        let input = "<tool_call>run<arg_key>cmd</arg_key><arg_value>literal </tool_call> text <tool_call>get_time";
        for width in [1, 3, 7, input.len()] {
            for eos in [false, true] {
                let mut parser = glm47_unified(&tools());
                parser
                    .set_tool_call_policy(ToolCallPolicy {
                        malformed: MalformedToolCallPolicy::Reject,
                        ..Default::default()
                    })
                    .unwrap();
                let mut out = UnifiedParserOutput::default();
                for chunk in input.as_bytes().chunks(width) {
                    parser
                        .parse_into(std::str::from_utf8(chunk).unwrap(), &mut out)
                        .unwrap();
                }
                let before = out.events.clone();
                let error = if eos {
                    parser.finish_at_eos()
                } else {
                    parser.finish()
                }
                .unwrap_err();
                assert!(error.is::<MalformedToolCall>());
                assert_eq!(out.events, before);
                assert_eq!(parser.reset(), "<tool_call>get_time");
            }
        }
    }

    #[test]
    fn native_completion_reports_a_call_discarded_at_eof() {
        use crate::unified::{NativeToolCompletion, UnifiedParserOutput};
        let mut parser = glm47_unified(&tools());
        let mut out = UnifiedParserOutput::default();
        parser.parse_into("<tool_call>get_time</tool_call><tool_call>run<arg_key>cmd</arg_key><arg_value>work", &mut out).unwrap();
        assert_eq!(parser.native_tool_completion(), None);
        assert!(parser.has_pending_native_tool_call());
        parser.finish().unwrap();
        assert_eq!(
            parser.native_tool_completion(),
            Some(NativeToolCompletion::IncompleteCall)
        );

        parser.reset();
        parser
            .parse_into("<tool_call>get_time</tool_call>", &mut out)
            .unwrap();
        assert!(!parser.has_pending_native_tool_call());
        parser.finish().unwrap();
        assert_eq!(
            parser.native_tool_completion(),
            Some(NativeToolCompletion::NoIncompleteCall)
        );

        parser.reset();
        parser
            .parse_into(
                "<tool_call>run<arg_key>cmd</arg_key><arg_value>literal </tool_call> text",
                &mut out,
            )
            .unwrap();
        assert!(parser.has_pending_native_tool_call());
    }

    #[test]
    fn rejected_unclosed_call_retains_committed_output_and_reset_bytes() {
        use crate::unified::{MalformedToolCall, MalformedToolCallPolicy, ToolCallPolicy};
        let tail = "<tool_call>run<arg_key>cmd</arg_key><arg_value>echo partial";
        let input = format!("<tool_call>get_time</tool_call>{tail}");
        for width in [1, 3, 7, input.len()] {
            for eos in [false, true] {
                let mut parser = glm47_unified(&tools());
                parser
                    .set_tool_call_policy(ToolCallPolicy {
                        malformed: MalformedToolCallPolicy::Reject,
                        ..Default::default()
                    })
                    .unwrap();
                let mut events = Vec::new();
                for chunk in input.as_bytes().chunks(width) {
                    events.extend(parser.push(std::str::from_utf8(chunk).unwrap()).unwrap());
                }
                let error = if eos {
                    parser.finish_at_eos()
                } else {
                    parser.finish()
                }
                .unwrap_err();
                assert!(error.downcast_ref::<MalformedToolCall>().is_some());
                assert_eq!(
                    assemble(&events),
                    vec![UnifiedEvent::ToolCall {
                        name: "get_time".into(),
                        arguments: serde_json::json!({}),
                    }]
                );
                assert_eq!(parser.reset(), tail);
                parser.push("<tool_call>get_time</tool_call>").unwrap();
                parser.finish_at_eos().unwrap();
            }
        }
    }

    #[test]
    fn reject_incomplete_terminal_delta_preserves_bytes_across_chunks() {
        use crate::unified::{MalformedToolCall, MalformedToolCallPolicy, ToolCallPolicy};
        let prefix = "<tool_call>run<arg_key>cmd</arg_key><arg_value>echo</arg_value>";
        let input = format!("{prefix}<arg_key>broken</tool_call>");
        for at in [0, prefix.len()] {
            let mut parser = glm47_unified(&tools());
            parser
                .set_tool_call_policy(ToolCallPolicy {
                    malformed: MalformedToolCallPolicy::Reject,
                    ..Default::default()
                })
                .unwrap();
            let events = parser.push(&input[..at]).unwrap();
            let error = parser.push(&input[at..]).unwrap_err();
            assert_eq!(
                error.downcast_ref::<MalformedToolCall>().unwrap().reason,
                "malformed tool-call body"
            );
            assert!(assemble(&events).is_empty());
            assert_eq!(parser.reset(), input);
        }
    }

    fn tools() -> Vec<Tool> {
        vec![
            Tool {
                name: "get_weather".into(),
                description: None,
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": { "city": { "type": "string" } }
                }),
                strict: None,
            },
            Tool {
                name: "get_time".into(),
                description: None,
                parameters: serde_json::json!({"type": "object", "properties": {}}),
                strict: None,
            },
            Tool {
                name: "run".into(),
                description: None,
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": { "cmd": { "type": "string" } }
                }),
                strict: None,
            },
            Tool {
                name: "compare".into(),
                description: None,
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "cond": {"anyOf": [
                            {"type": "string"},
                            {"type": "object", "enum": [{"op": "<"}, {"op": ">"}]}
                        ]},
                        "map": {"type": "object"},
                        "<": {"type": "integer"},
                        "\u{e001}": {"type": "string"}
                    }
                }),
                strict: None,
            },
        ]
    }

    fn parse(tools: &[Tool], input: &str, split: Option<usize>) -> Vec<UnifiedEvent> {
        let mut parser = create_unified_parser_for_family("glm47", tools).expect("registry");
        let mut deltas = Vec::new();
        match split {
            Some(at) => {
                deltas.extend(parser.push(&input[..at]).expect("prefix"));
                deltas.extend(parser.push(&input[at..]).expect("suffix"));
            }
            None => deltas.extend(parser.push(input).expect("whole input")),
        }
        deltas.extend(parser.finish().expect("finish").events);
        assemble(&deltas)
    }

    #[test]
    fn local_reference_arguments_match_legacy_across_splits() {
        let original = serde_json::json!({
            "$defs": {"Schema": {
                "properties": {"input": {"type": "string"}, "notes": {"type": "string"}},
                "required": ["input", "notes"], "type": "object", "additionalProperties": false
            }},
            "properties": {"data": {"$ref": "#/$defs/Schema"}},
            "required": ["data"], "type": "object", "additionalProperties": false
        });
        let derived = serde_json::json!({
            "type": "object",
            "$defs": {"Text": {"type": "string"}, "Scalar": {"type": ["string", "integer"]}},
            "properties": {"data": {"$ref": "#/$defs/Text"}, "count": {"$ref": "#/$defs/Scalar", "type": "integer"}}
        });
        let integrated = serde_json::json!({
            "type": "object",
            "$defs": {
                "Text": {"type": "string"},
                "Scalar": {"type": ["string", "integer"]},
                "Numbers": {"type": ["integer", "number"]},
                "Nullable": {"type": ["string", "null"]}
            },
            "properties": {
                "data": {"$ref": "#/$defs/Text"},
                "count": {"$ref": "#/$defs/Scalar", "allOf": [{"type": "integer"}]},
                "fraction": {"$ref": "#/$defs/Numbers"},
                "optional": {"$ref": "#/$defs/Nullable"},
                "literal_null": {"$ref": "#/$defs/Text"}
            }
        });
        for (name, schema, body, expected) in [
            (
                "authenticate_first_name",
                original,
                "<arg_key>data</arg_key><arg_value>{\"input\":\"Alex\",\"notes\":\"first name supplied\"}</arg_value>",
                serde_json::json!({"data":{"input":"Alex","notes":"first name supplied"}}),
            ),
            (
                "capture_payload",
                derived,
                "<arg_key>data</arg_key><arg_value>{\"x\":1}</arg_value><arg_key>count</arg_key><arg_value>42</arg_value>",
                serde_json::json!({"data":"{\"x\":1}","count":42}),
            ),
            (
                "capture_payload",
                integrated,
                "<arg_key>data</arg_key><arg_value>{\"x\":\"café\"}</arg_value><arg_key>count</arg_key><arg_value>42</arg_value><arg_key>fraction</arg_key><arg_value>3.5</arg_value><arg_key>optional</arg_key><arg_value>null</arg_value><arg_key>literal_null</arg_key><arg_value>null</arg_value>",
                serde_json::json!({"data":"{\"x\":\"café\"}","count":42,"fraction":3.5,"optional":null,"literal_null":"null"}),
            ),
        ] {
            let tools = vec![Tool {
                name: name.into(),
                description: None,
                parameters: schema,
                strict: Some(true),
            }];
            let input = format!("<tool_call>{name}{body}</tool_call>");
            let expected_events = vec![UnifiedEvent::ToolCall {
                name: name.into(),
                arguments: expected,
            }];
            for split in input.char_indices().map(|(at, _)| at).chain([input.len()]) {
                assert_eq!(parse(&tools, &input, Some(split)), expected_events);
            }
        }
    }

    fn parse_guided(input: &str, split: Option<usize>) -> Vec<UnifiedEvent> {
        let mut parser = create_unified_parser_for_family("glm47", &tools()).expect("registry");
        parser
            .initialize_request(UnifiedParserInit {
                tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
                invalid_guided_payload: InvalidGuidedPayloadPolicy::RecoverAsText,
                ..UnifiedParserInit::default()
            })
            .expect("initialize guided parser");
        let mut deltas = Vec::new();
        match split {
            Some(at) => {
                deltas.extend(parser.push(&input[..at]).expect("prefix"));
                deltas.extend(parser.push(&input[at..]).expect("suffix"));
            }
            None => deltas.extend(parser.push(input).expect("whole input")),
        }
        deltas.extend(parser.finish().expect("finish").events);
        assemble(&deltas)
    }

    fn call() -> UnifiedEvent {
        UnifiedEvent::ToolCall {
            name: "get_weather".into(),
            arguments: serde_json::json!({"city": "Paris"}),
        }
    }

    #[test]
    fn native_whole_input_preserves_reasoning_call_reasoning_order() {
        let input = "<think>look</think><tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call><think>answer</think>Done";
        assert_eq!(
            parse(&tools(), input, None),
            vec![
                UnifiedEvent::Reasoning {
                    text: "look".into()
                },
                call(),
                UnifiedEvent::Reasoning {
                    text: "answer".into()
                },
                UnifiedEvent::Text {
                    text: "Done".into()
                },
            ]
        );
    }

    #[test]
    fn guided_native_markup_only_emits_nothing_at_every_valid_split() {
        let input =
            "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>";
        assert!(parse_guided(input, None).is_empty());
        for split in input.char_indices().map(|(at, _)| at).chain([input.len()]) {
            assert!(
                parse_guided(input, Some(split)).is_empty(),
                "split at {split}"
            );
        }
    }

    #[test]
    fn guided_native_envelope_after_visible_prose_is_split_invariant() {
        let input = "hello <tool_call>run<arg_key>cmd</arg_key><arg_value>{\"name\":\"get_time\",\"arguments\":{}}</arg_value></tool_call>";
        let want = vec![UnifiedEvent::Text {
            text: "hello ".into(),
        }];
        assert_eq!(parse_guided(input, None), want);
        for split in input.char_indices().map(|(at, _)| at).chain([input.len()]) {
            assert_eq!(parse_guided(input, Some(split)), want, "split at {split}");
        }
    }

    #[test]
    fn tool_call_inside_reasoning_splits_the_reasoning_channel() {
        let input = "<think>before <tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call> after</think>done";
        assert_eq!(
            parse(&tools(), input, None),
            vec![
                UnifiedEvent::Reasoning {
                    text: "before ".into()
                },
                call(),
                UnifiedEvent::Reasoning {
                    text: " after".into()
                },
                UnifiedEvent::Text {
                    text: "done".into()
                },
            ]
        );
    }

    fn in_reasoning() -> UnifiedParserInit {
        UnifiedParserInit {
            starting_state: UnifiedParserStartingState::Reasoning,
            ..Default::default()
        }
    }

    fn parse_pieces(init: UnifiedParserInit, chunks: &[&[DecodedPiece<'_>]]) -> Vec<UnifiedEvent> {
        let mut parser = with_decoded_pieces(&tools());
        parser.initialize_request(init).expect("initialize");
        let mut out = UnifiedParserOutput::default();
        for chunk in chunks {
            parser
                .parse_decoded_pieces_into(chunk, &mut out)
                .expect("pieces");
        }
        out.append(&mut parser.finish().expect("finish"));
        out.assembled()
    }

    fn control(marker: &str) -> DecodedPiece<'static> {
        DecodedPiece::Control(CONTROLS.iter().find(|(_, m)| *m == marker).unwrap().0)
    }

    #[test]
    fn decoded_closer_keeps_literal_closer_in_prefilled_reasoning() {
        use DecodedPiece::Text;
        let mut text_only = create_unified_parser_for_family("glm47", &[]).expect("registry");
        text_only
            .initialize_request(in_reasoning())
            .expect("initialize");
        let mut out = UnifiedParserOutput::default();
        for chunk in ["quote </think> literally", "</think>answer"] {
            text_only.parse_into(chunk, &mut out).expect("text");
        }
        out.append(&mut text_only.finish().expect("finish"));
        assert_eq!(
            out.assembled(),
            [
                UnifiedEvent::Reasoning {
                    text: "quote ".into()
                },
                UnifiedEvent::Text {
                    text: " literallyanswer".into()
                },
            ]
        );

        for (thought, answer) in [
            ("quote </think> literally", "answer"),
            ("引用 </think> 字面 ✓", "答案"),
        ] {
            let want = [
                UnifiedEvent::Reasoning {
                    text: thought.into(),
                },
                UnifiedEvent::Text {
                    text: answer.into(),
                },
            ];
            for at in thought
                .char_indices()
                .map(|(at, _)| at)
                .chain([thought.len()])
            {
                let (head, tail) = thought.split_at(at);
                assert_eq!(
                    parse_pieces(
                        in_reasoning(),
                        &[
                            &[Text(head)],
                            &[Text(tail), control(REASONING_END), Text(answer)]
                        ]
                    ),
                    want,
                    "split at {at}"
                );
            }
        }
    }

    #[test]
    fn decoded_thought_truncated_at_eof_stays_reasoning() {
        assert_eq!(
            parse_pieces(in_reasoning(), &[&[DecodedPiece::Text("quote </thi")]]),
            [UnifiedEvent::Reasoning {
                text: "quote </thi".into()
            }]
        );
    }

    #[test]
    fn decoded_literal_lt_before_a_control_stays_text() {
        use DecodedPiece::Text;
        let want = [UnifiedEvent::Text {
            text: "<leaf".into(),
        }];
        assert_eq!(
            parse_pieces(
                UnifiedParserInit::default(),
                &[&[Text("<"), control(BLOCK_END), Text("leaf")]]
            ),
            want
        );
        assert_eq!(
            parse_pieces(
                UnifiedParserInit::default(),
                &[&[Text("<")], &[control(BLOCK_END), Text("leaf")]]
            ),
            want
        );
    }

    #[test]
    fn decoded_closer_ends_a_thought_with_an_open_quote() {
        use DecodedPiece::Text;
        let thought = UnifiedEvent::Reasoning {
            text: "say \"hi".into(),
        };
        assert_eq!(
            parse_pieces(
                in_reasoning(),
                &[
                    &[Text("say \"hi")],
                    &[control(REASONING_END), Text("the \"answer\"")]
                ]
            ),
            [
                thought.clone(),
                UnifiedEvent::Text {
                    text: "the \"answer\"".into()
                },
            ]
        );
        assert_eq!(
            parse_pieces(
                UnifiedParserInit {
                    tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
                    invalid_guided_payload: InvalidGuidedPayloadPolicy::RecoverAsText,
                    ..in_reasoning()
                },
                &[
                    &[Text("say \"hi")],
                    &[
                        control(REASONING_END),
                        Text(r#"{"name":"get_time","arguments":{}}"#)
                    ]
                ]
            ),
            [
                thought,
                UnifiedEvent::ToolCall {
                    name: "get_time".into(),
                    arguments: serde_json::json!({}),
                },
            ]
        );
    }

    #[test]
    fn decoded_tool_call_after_the_closer() {
        use DecodedPiece::Text;
        assert_eq!(
            parse_pieces(
                in_reasoning(),
                &[
                    &[Text("quote </think> literally"), control(REASONING_END)],
                    &[
                        control(BLOCK_START),
                        Text("get_weather"),
                        control(ARG_KEY_START)
                    ],
                    &[
                        Text("city"),
                        control(ARG_KEY_END),
                        control(ARG_VALUE_START),
                        Text("Paris <")
                    ],
                    &[
                        Text("/arg_value>"),
                        control(ARG_VALUE_END),
                        control(BLOCK_END)
                    ],
                ]
            ),
            [
                UnifiedEvent::Reasoning {
                    text: "quote </think> literally".into()
                },
                UnifiedEvent::ToolCall {
                    name: "get_weather".into(),
                    arguments: serde_json::json!({"city": "Paris </arg_value>"}),
                },
            ]
        );
    }

    #[test]
    fn decoded_literal_lt_keeps_argument_types() {
        use DecodedPiece::Text;
        for (key, value, want) in [
            ("cond", r#"{"op":"<"}"#, serde_json::json!({"op": "<"})),
            ("<", "12", serde_json::json!(12)),
            (
                "map",
                r#"{"<":"a","\ue001":"b"}"#,
                serde_json::json!({"<": "a", "\u{e001}": "b"}),
            ),
        ] {
            for at in value.char_indices().map(|(at, _)| at).chain([value.len()]) {
                let (head, tail) = value.split_at(at);
                assert_eq!(
                    parse_pieces(
                        in_reasoning(),
                        &[
                            &[
                                control(REASONING_END),
                                control(BLOCK_START),
                                Text("compare"),
                                control(ARG_KEY_START),
                                Text(key),
                                control(ARG_KEY_END),
                                control(ARG_VALUE_START),
                                Text(head)
                            ],
                            &[Text(tail), control(ARG_VALUE_END)],
                            &[control(BLOCK_END)],
                        ]
                    ),
                    [UnifiedEvent::ToolCall {
                        name: "compare".into(),
                        arguments: serde_json::json!({ key: want }),
                    }],
                    "{key} split at {at}"
                );
            }
        }
    }

    #[test]
    fn decoded_literal_lt_in_a_tool_name_stays_literal() {
        assert_eq!(
            parse_pieces(
                UnifiedParserInit::default(),
                &[&[
                    control(BLOCK_START),
                    DecodedPiece::Text("a<b"),
                    control(BLOCK_END)
                ]]
            ),
            [UnifiedEvent::ToolCall {
                name: "a<b".into(),
                arguments: serde_json::json!({}),
            }]
        );
    }

    #[test]
    fn decoded_guided_name_keeps_its_literal_text() {
        use crate::unified::InvalidGuidedPayloadPolicy::{RecoverAsText, Reject, StreamBestEffort};
        for (spelled, name) in [
            (r"a\ue001b", "a\u{e001}b"),
            ("a\u{e001}b", "a\u{e001}b"),
            ("a\u{e000}b", "a\u{e000}b"),
            ("a<b", "a<b"),
        ] {
            let payload = format!(r#"{{"name":"{spelled}","arguments":{{"x":12}}}}"#);
            for policy in [Reject, RecoverAsText, StreamBestEffort] {
                assert_eq!(
                    parse_pieces(
                        UnifiedParserInit {
                            tool_output_mode: UnifiedToolOutputMode::GuidedJson {
                                named_tool: None
                            },
                            invalid_guided_payload: policy,
                            ..UnifiedParserInit::default()
                        },
                        &[&[DecodedPiece::Text(&payload)]]
                    ),
                    [UnifiedEvent::ToolCall {
                        name: name.into(),
                        arguments: serde_json::json!({"x": 12}),
                    }],
                    "{spelled:?} {policy:?}"
                );
            }
        }
    }

    #[test]
    fn decoded_literal_lt_in_a_tool_name_finds_its_schema() {
        use DecodedPiece::Text;
        let tools = [Tool {
            name: "a<b".into(),
            description: None,
            parameters: serde_json::json!({
                "type": "object",
                "properties": {"n": {"type": "integer"}}
            }),
            strict: None,
        }];
        let mut parser = with_decoded_pieces(&tools);
        let mut out = UnifiedParserOutput::default();
        parser
            .parse_decoded_pieces_into(
                &[
                    control(BLOCK_START),
                    Text("a<b"),
                    control(ARG_KEY_START),
                    Text("n"),
                    control(ARG_KEY_END),
                    control(ARG_VALUE_START),
                    Text("12"),
                    control(ARG_VALUE_END),
                    control(BLOCK_END),
                ],
                &mut out,
            )
            .expect("pieces");
        out.append(&mut parser.finish().expect("finish"));
        assert_eq!(
            out.assembled(),
            [UnifiedEvent::ToolCall {
                name: "a<b".into(),
                arguments: serde_json::json!({"n": 12}),
            }]
        );
    }

    #[test]
    fn decoded_control_inside_a_streamed_value_keeps_the_call() {
        use DecodedPiece::Text;
        assert_eq!(
            parse_pieces(
                UnifiedParserInit::default(),
                &[
                    &[
                        control(BLOCK_START),
                        Text("get_weather"),
                        control(ARG_KEY_START),
                        Text("city"),
                        control(ARG_KEY_END),
                        control(ARG_VALUE_START),
                        Text("Par")
                    ],
                    &[control(ARG_KEY_START), Text("is")],
                    &[control(ARG_VALUE_END), control(BLOCK_END)],
                ]
            ),
            [UnifiedEvent::ToolCall {
                name: "get_weather".into(),
                arguments: serde_json::json!({"city": "Par<arg_key>is"}),
            }]
        );
    }

    #[test]
    fn registry_constructs_glm47_with_reasoning_start_state() {
        let mut parser = create_unified_parser_for_family("glm47", &tools()).expect("registry");
        parser
            .initialize_request(crate::unified::UnifiedParserInit {
                starting_state: UnifiedParserStartingState::None,
                ..Default::default()
            })
            .expect("initialize");
        assert!(parser.preserve_special_tokens());
    }
}
