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
        match split {
            Some(at) => parse_chunks(tools, [&input[..at], &input[at..]]),
            None => parse_chunks(tools, [input]),
        }
    }

    fn parse_chunks<'a>(
        tools: &[Tool],
        chunks: impl IntoIterator<Item = &'a str>,
    ) -> Vec<UnifiedEvent> {
        let mut parser = create_unified_parser_for_family("glm47", tools).expect("registry");
        let mut deltas = Vec::new();
        for chunk in chunks {
            deltas.extend(parser.push(chunk).expect("chunk"));
        }
        deltas.extend(parser.finish().expect("finish").events);
        assemble(&deltas)
    }

    fn character_chunks(input: &str) -> impl Iterator<Item = &str> {
        input
            .char_indices()
            .map(|(at, ch)| &input[at..at + ch.len_utf8()])
    }

    fn assert_native_chunkings(tools: &[Tool], input: &str, want: &[UnifiedEvent]) {
        assert_eq!(parse(tools, input, None), want, "whole input: {input}");
        assert_eq!(
            parse_chunks(tools, character_chunks(input)),
            want,
            "one character per chunk: {input}"
        );
        for at in input.char_indices().map(|(at, _)| at).chain([input.len()]) {
            assert_eq!(
                parse(tools, input, Some(at)),
                want,
                "split at {at}: {input}"
            );
        }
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
    fn unicode_tool_call_inside_reasoning_streams_arguments() {
        use crate::UnifiedParserEvent;
        let name = "外部.lookup-v2";
        let tools = [Tool {
            name: name.into(),
            description: None,
            parameters: serde_json::json!({
                "type": "object",
                "properties": {"content": {"type": "string"}}
            }),
            strict: None,
        }];
        let before_value =
            "<think>before <tool_call>外部.lookup-v2<arg_key>content</arg_key><arg_value>";
        let after_value = "</arg_value></tool_call> after</think>done";
        let want = [
            UnifiedEvent::Reasoning {
                text: "before ".into(),
            },
            UnifiedEvent::ToolCall {
                name: name.into(),
                arguments: serde_json::json!({"content": "x"}),
            },
            UnifiedEvent::Reasoning {
                text: " after".into(),
            },
            UnifiedEvent::Text {
                text: "done".into(),
            },
        ];
        assert_native_chunkings(&tools, &format!("{before_value}x{after_value}"), &want);

        let mut parser = glm47_unified(&tools);
        let mut events = parser.push(before_value).unwrap();
        let increment = parser.push("x").unwrap();
        assert!(matches!(
            increment.as_slice(),
            [UnifiedParserEvent::ToolCall(delta)]
                if delta.tool_index == 0 && !delta.complete && delta.arguments == "x"
        ));
        events.extend(increment);
        events.extend(parser.push(after_value).unwrap());
        events.extend(parser.finish().unwrap().events);
        assert_eq!(assemble(&events), want);
    }

    #[test]
    fn quoted_reasoning_openers_preserve_thought_answer_and_real_call() {
        let tools = tools();
        let run = "<tool_call>run<arg_key>cmd</arg_key><arg_value>ls</arg_value></tool_call>";
        let run_ls = UnifiedEvent::ToolCall {
            name: "run".into(),
            arguments: serde_json::json!({"cmd": "ls"}),
        };
        if !crate::quote_aware_parsing() {
            assert_native_chunkings(
                &tools,
                &format!("<think>Run ls, then write the literal text \"<tool_call>run and stop.\n\n1. Call run.\n2. Write \"<tool_call>run\".</think>{run}"),
                &[
                    UnifiedEvent::Reasoning {
                        text: "Run ls, then write the literal text \"run and stop.\n\n1. Call run.\n2. Write \"run\".".into(),
                    },
                    run_ls.clone(),
                ],
            );
        }
        assert_native_chunkings(
            &tools,
            "<think>The tag <tool_call> would start a call, so I only answer.</think>done",
            &[
                UnifiedEvent::Reasoning {
                    text: "The tag  would start a call, so I only answer.".into(),
                },
                UnifiedEvent::Text {
                    text: "done".into(),
                },
            ],
        );
        assert_native_chunkings(
            &tools,
            &format!(
                "<think>The format is <tool_call>{{function-name}}<arg_key>{{arg-key-1}}</arg_key><arg_value>{{arg-value-1}}</arg_value>...</tool_call> so I use it.</think>{run}"
            ),
            &[
                UnifiedEvent::Reasoning {
                    text: "The format is {function-name}{arg-key-1}{arg-value-1}... so I use it."
                        .into(),
                },
                run_ls,
            ],
        );
    }

    #[test]
    fn rejected_opener_preserves_quote_aware_markers_while_suppressing_bare_calls() {
        let tools = tools();
        for (input, structural, quote_aware) in [
            (
                r#"<think>mention <tool_call>{fn}</tool_call> then "</think>" is literal.</think>done"#,
                ("mention {fn} then \"", "\" is literal.done"),
                ("mention {fn} then \"</think>\" is literal.", "done"),
            ),
            (
                r#"<think>mention <tool_call>{fn}</tool_call> then "<tool_call>" and "</arg_value>" </arg_value>run<arg_key>cmd</arg_key><arg_value>bogus</arg_value></tool_call></think>done"#,
                (r#"mention {fn} then "" and "" runcmdbogus"#, "done"),
                (
                    r#"mention {fn} then "<tool_call>" and "</arg_value>" runcmdbogus"#,
                    "done",
                ),
            ),
        ] {
            let (reasoning, answer) = if crate::quote_aware_parsing() {
                quote_aware
            } else {
                structural
            };
            assert_native_chunkings(
                &tools,
                input,
                &[
                    UnifiedEvent::Reasoning {
                        text: reasoning.into(),
                    },
                    UnifiedEvent::Text {
                        text: answer.into(),
                    },
                ],
            );
        }
        assert_native_chunkings(
            &tools,
            r#"<think>mention <tool_call>{fn}</tool_call> then "</arg_value>run<arg_key>cmd</arg_key><arg_value>bogus</arg_value></tool_call>"#,
            &[UnifiedEvent::Reasoning {
                text: "mention {fn} then \"runcmdbogus".into(),
            }],
        );
        assert_native_chunkings(
            &tools,
            r#"<think>mention <tool_call>{fn}</tool_call> then "<tool_call>run<arg_key>cmd</arg_key><arg_value>say "hello"</arg_value></tool_call></think>done"#,
            &[
                UnifiedEvent::Reasoning {
                    text: "mention {fn} then \"".into(),
                },
                UnifiedEvent::ToolCall {
                    name: "run".into(),
                    arguments: serde_json::json!({"cmd": "say \"hello\""}),
                },
                UnifiedEvent::Text {
                    text: "done".into(),
                },
            ],
        );
    }

    #[test]
    fn quotation_disables_bare_calls_until_the_same_thought_closes() {
        let input = "<think>mention <tool_call>{fn} then <tool_call>run<arg_key>cmd</arg_key><arg_value>ls</arg_value></tool_call> run<arg_key>cmd</arg_key><arg_value>bogus</arg_value></tool_call></think><think>get_time</tool_call></think>done";
        assert_native_chunkings(
            &tools(),
            input,
            &[
                UnifiedEvent::Reasoning {
                    text: "mention {fn} then ".into(),
                },
                UnifiedEvent::ToolCall {
                    name: "run".into(),
                    arguments: serde_json::json!({"cmd": "ls"}),
                },
                UnifiedEvent::Reasoning {
                    text: " runcmdbogus".into(),
                },
                UnifiedEvent::ToolCall {
                    name: "get_time".into(),
                    arguments: serde_json::json!({}),
                },
                UnifiedEvent::Text {
                    text: "done".into(),
                },
            ],
        );
    }

    #[test]
    fn incomplete_reasoning_header_stays_reasoning_at_eof() {
        let tools = tools();
        for (input, text) in [
            ("<think><tool_call>run", "run"),
            (
                "<think><tool_call>外部.lookup-v2<arg_",
                "外部.lookup-v2<arg_",
            ),
        ] {
            assert_native_chunkings(
                &tools,
                input,
                &[UnifiedEvent::Reasoning { text: text.into() }],
            );
        }
    }

    #[test]
    fn reasoning_header_requires_a_name_and_enforces_the_byte_limit() {
        let tools = tools();
        let ascii_at_limit = format!("{}\trun_2.-\r\n", " ".repeat(246));
        let unicode_at_limit = format!("{}界", "a".repeat(253));
        for (header, name) in [
            (ascii_at_limit.as_str(), "run_2.-"),
            ("runé", "runé"),
            ("\u{a0}run", "run"),
            ("ns::run", "ns::run"),
            (unicode_at_limit.as_str(), unicode_at_limit.as_str()),
        ] {
            assert_native_chunkings(
                &tools,
                &format!("<think><tool_call>{header}</tool_call></think>done"),
                &[
                    UnifiedEvent::ToolCall {
                        name: name.into(),
                        arguments: serde_json::json!({}),
                    },
                    UnifiedEvent::Text {
                        text: "done".into(),
                    },
                ],
            );
        }
        for header in [
            "".into(),
            " \t".into(),
            format!("{}run", " ".repeat(257)),
            "x".repeat(257),
            format!("run{}", " ".repeat(254)),
            "run later".into(),
            "run\u{a0}later".into(),
            format!("{}界", "a".repeat(254)),
            format!("{}\u{e001}", "a".repeat(254)),
        ] {
            let input = format!("<think><tool_call>{header}</tool_call></think>done");
            let mut want = Vec::new();
            if !header.is_empty() {
                want.push(UnifiedEvent::Reasoning { text: header });
            }
            want.push(UnifiedEvent::Text {
                text: "done".into(),
            });
            assert_native_chunkings(&tools, &input, &want);
        }
        assert_native_chunkings(
            &tools,
            "<think><tool_call><arg_key>cmd</arg_key><arg_value>ls</arg_value></tool_call></think>done",
            &[
                UnifiedEvent::Reasoning {
                    text: "cmdls".into(),
                },
                UnifiedEvent::Text {
                    text: "done".into(),
                },
            ],
        );
    }

    #[test]
    fn reset_releases_pending_header_and_clears_quotation() {
        for (input, reasoning, held) in [
            (
                "<think>before <tool_call>run<arg_",
                "before ",
                "<tool_call>run<arg_",
            ),
            (
                "<think>before <tool_call>{fn} identifier",
                "before {fn} identifier",
                "",
            ),
        ] {
            let mut parser = glm47_unified(&tools());
            assert_eq!(
                assemble(&parser.push(input).unwrap()),
                [UnifiedEvent::Reasoning {
                    text: reasoning.into()
                }],
            );
            assert_eq!(parser.reset(), held);
            let mut events = parser
                .push("<think>get_time</tool_call></think>done")
                .unwrap();
            events.extend(parser.finish().unwrap().events);
            assert_eq!(
                assemble(&events),
                [
                    UnifiedEvent::ToolCall {
                        name: "get_time".into(),
                        arguments: serde_json::json!({}),
                    },
                    UnifiedEvent::Text {
                        text: "done".into()
                    },
                ],
            );
        }
    }

    #[test]
    fn quoted_reasoning_scan_work_scales_linearly() {
        use crate::tool_calling::kimi_progress::{reset_work, shifted_bytes, work};
        let quote_aware = crate::quote_aware_parsing();
        for (specimen, expected) in [
            (
                "mention <tool_call>{fn}<arg_value>value</arg_value>; ",
                "mention {fn}value; ",
            ),
            (
                r#"mention <tool_call>{fn} "<tool_call>" and "</arg_value>" </arg_value>; "#,
                if quote_aware {
                    r#"mention {fn} "<tool_call>" and "</arg_value>" ; "#
                } else {
                    r#"mention {fn} "" and "" ; "#
                },
            ),
        ] {
            for fragmented in [false, true] {
                let measure = |n: usize| {
                    let thought = specimen.repeat(n);
                    let input = format!("<think>{thought}</think>done");
                    reset_work();
                    let actual = if fragmented {
                        parse_chunks(&[], character_chunks(&input))
                    } else {
                        parse(&[], &input, None)
                    };
                    assert!(
                        matches!(&actual[..], [UnifiedEvent::Reasoning { text }, UnifiedEvent::Text { text: answer }]
                        if text == &expected.repeat(n) && answer == "done")
                    );
                    let shifted = shifted_bytes();
                    assert!(
                        shifted <= 4 * input.len(),
                        "fragmented={fragmented}, {specimen:?}: shifted {shifted} bytes for {} input bytes",
                        input.len()
                    );
                    work()[0] + shifted
                };
                let small = measure(128);
                let large = measure(512);
                assert!(
                    small > 0 && large <= 5 * small,
                    "fragmented={fragmented}, {specimen:?}: {small} -> {large}"
                );
            }
        }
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
    fn decoded_reasoning_distinguishes_tool_opener_text_from_control() {
        use DecodedPiece::{Control, Text};
        for (opener, thought) in [
            (Text("<tool_call>"), "quote <tool_call> literally"),
            (Control(154843), "quote  literally"),
        ] {
            assert_eq!(
                parse_pieces(
                    in_reasoning(),
                    &[
                        &[Text("quote "), opener],
                        &[Text(" literally"), control(REASONING_END), Text("answer")],
                    ],
                ),
                [
                    UnifiedEvent::Reasoning {
                        text: thought.into()
                    },
                    UnifiedEvent::Text {
                        text: "answer".into()
                    },
                ],
            );
        }
        assert_eq!(
            parse_pieces(
                UnifiedParserInit::default(),
                &[
                    &[
                        control(REASONING_START),
                        Text("before "),
                        control(BLOCK_START)
                    ],
                    &[Text("a<b"), control(BLOCK_END)],
                    &[Text(" after"), control(REASONING_END), Text("done")],
                ],
            ),
            [
                UnifiedEvent::Reasoning {
                    text: "before ".into(),
                },
                UnifiedEvent::ToolCall {
                    name: "a<b".into(),
                    arguments: serde_json::json!({}),
                },
                UnifiedEvent::Reasoning {
                    text: " after".into(),
                },
                UnifiedEvent::Text {
                    text: "done".into(),
                },
            ],
        );
    }

    #[test]
    fn decoded_reasoning_headers_are_limited_by_original_bytes() {
        use DecodedPiece::Text;
        for (ascii_len, suffix) in [
            (253, "<b"),
            (254, "<b"),
            (255, "<b"),
            (253, "\u{e000}"),
            (254, "\u{e000}"),
            (253, "\u{e001}"),
            (254, "\u{e001}"),
        ] {
            let prefix = "a".repeat(ascii_len);
            let name = format!("{prefix}{suffix}");
            let want = if name.len() <= 256 {
                UnifiedEvent::ToolCall {
                    name,
                    arguments: serde_json::json!({}),
                }
            } else {
                UnifiedEvent::Reasoning { text: name }
            };
            assert_eq!(
                parse_pieces(
                    in_reasoning(),
                    &[
                        &[control(BLOCK_START), Text(&prefix)],
                        &[Text(suffix), control(BLOCK_END), control(REASONING_END)],
                        &[Text("done")],
                    ],
                ),
                [
                    want,
                    UnifiedEvent::Text {
                        text: "done".into()
                    }
                ],
                "header with {ascii_len} ASCII bytes before {suffix:?}"
            );
        }

        let name = format!("{}<b", "a".repeat(254));
        assert_eq!(
            parse_pieces(
                in_reasoning(),
                &[
                    &[control(BLOCK_START), Text("get_time"), control(BLOCK_END)],
                    &[control(BLOCK_START), Text(&name), control(ARG_KEY_START)],
                    &[
                        Text("cmd"),
                        control(ARG_KEY_END),
                        control(ARG_VALUE_START),
                        Text("ls"),
                        control(ARG_VALUE_END),
                        control(BLOCK_END),
                        control(REASONING_END),
                    ],
                ],
            ),
            [
                UnifiedEvent::ToolCall {
                    name: "get_time".into(),
                    arguments: serde_json::json!({}),
                },
                UnifiedEvent::ToolCall {
                    name,
                    arguments: serde_json::json!({"cmd": "ls"}),
                },
            ],
        );
    }

    #[test]
    fn decoded_literal_delimiters_do_not_open_calls_in_reasoning() {
        use DecodedPiece::Text;
        for delimiter in [BLOCK_END, ARG_KEY_START] {
            assert_eq!(
                parse_pieces(
                    UnifiedParserInit::default(),
                    &[
                        &[control(REASONING_START), control(BLOCK_START), Text("run")],
                        &[Text(delimiter), control(REASONING_END), Text("done")],
                    ],
                ),
                [
                    UnifiedEvent::Reasoning {
                        text: format!("run{delimiter}"),
                    },
                    UnifiedEvent::Text {
                        text: "done".into(),
                    },
                ],
            );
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
        let call = [
            control(BLOCK_START),
            Text("a<b"),
            control(ARG_KEY_START),
            Text("n"),
            control(ARG_KEY_END),
            control(ARG_VALUE_START),
            Text("12"),
            control(ARG_VALUE_END),
            control(BLOCK_END),
        ];
        let want_call = UnifiedEvent::ToolCall {
            name: "a<b".into(),
            arguments: serde_json::json!({"n": 12}),
        };
        for (chunks, want) in [
            (vec![&call[..]], vec![want_call.clone()]),
            (
                vec![
                    &[control(REASONING_START), Text("before ")],
                    &call[..],
                    &[Text(" after"), control(REASONING_END), Text("done")],
                ],
                vec![
                    UnifiedEvent::Reasoning {
                        text: "before ".into(),
                    },
                    want_call,
                    UnifiedEvent::Reasoning {
                        text: " after".into(),
                    },
                    UnifiedEvent::Text {
                        text: "done".into(),
                    },
                ],
            ),
        ] {
            let mut parser = with_decoded_pieces(&tools);
            let mut out = UnifiedParserOutput::default();
            for chunk in chunks {
                parser
                    .parse_decoded_pieces_into(chunk, &mut out)
                    .expect("pieces");
            }
            out.append(&mut parser.finish().expect("finish"));
            assert_eq!(out.assembled(), want);
        }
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
