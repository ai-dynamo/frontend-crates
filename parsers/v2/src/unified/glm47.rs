// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unified GLM-4.7/5.x parser wiring.

use crate::tool_calling::glm47::glm47_scanner;
use crate::tool_calling::scan::ReasoningSpec;
use crate::tool_calling::traits::Tool;
use crate::unified::{GuidedRouted, ScannerUnified, UnifiedParser};

const REASONING_START: &str = "<think>";
const REASONING_END: &str = "</think>";

pub(crate) fn glm47_unified(tools: &[Tool]) -> Box<dyn UnifiedParser> {
    Box::new(GuidedRouted::new(ScannerUnified::new(
        glm47_scanner(tools).with_reasoning(ReasoningSpec {
            start: REASONING_START,
            end: REASONING_END,
            forced_start: false,
            preserve_special_tokens: false,
            ..Default::default()
        }),
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unified::{
        InvalidGuidedPayloadPolicy, UnifiedEvent, UnifiedParserExt, UnifiedParserInit,
        UnifiedParserStartingState, UnifiedToolOutputMode, assemble,
        create_unified_parser_for_family,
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
