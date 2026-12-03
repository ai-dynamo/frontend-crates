// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_parsers_v2::{
    UnifiedEvent, UnifiedParserExt, UnifiedParserInit, UnifiedParserStartingState, assemble,
    create_unified_parser_for_family,
};

fn check_stream(input: &str, state: UnifiedParserStartingState, expected: &[UnifiedEvent]) {
    let boundaries: Vec<_> = input
        .char_indices()
        .map(|(at, _)| at)
        .chain([input.len()])
        .collect();
    let schedules = boundaries
        .iter()
        .map(|&at| vec![&input[..at], &input[at..]])
        .chain(std::iter::once(
            boundaries.windows(2).map(|w| &input[w[0]..w[1]]).collect(),
        ));
    for chunks in schedules {
        let mut parser = create_unified_parser_for_family("deepseek_v41", &[]).unwrap();
        parser
            .initialize_request(UnifiedParserInit {
                starting_state: state,
                ..Default::default()
            })
            .unwrap();
        let mut events = Vec::new();
        for chunk in &chunks {
            events.extend(parser.push(chunk).unwrap());
        }
        events.extend(parser.finish().unwrap().events);
        assert_eq!(assemble(&events), expected, "chunks={chunks:?}");
    }
}

#[test]
fn orphan_markup_does_not_leak_after_reasoning_or_with_thinking_off() {
    for marker in [
        "</｜DSML｜ invoke>",
        "</｜DSML｜ parameter>",
        "</｜DSML｜ calls>",
        "<｜begin▁of▁sentence｜>",
    ] {
        let visible = "111Got it";
        check_stream(
            &format!("111{marker}Got it"),
            UnifiedParserStartingState::None,
            &[UnifiedEvent::Text {
                text: visible.into(),
            }],
        );
        check_stream(
            &format!("checking</think>111{marker}Got it"),
            UnifiedParserStartingState::Reasoning,
            &[
                UnifiedEvent::Reasoning {
                    text: "checking".into(),
                },
                UnifiedEvent::Text {
                    text: visible.into(),
                },
            ],
        );
        check_stream(
            &format!("checking{marker} more</think>Got it"),
            UnifiedParserStartingState::Reasoning,
            &[
                UnifiedEvent::Reasoning {
                    text: "checking more".into(),
                },
                UnifiedEvent::Text {
                    text: "Got it".into(),
                },
            ],
        );
    }
}

#[test]
fn partial_orphan_closer_is_not_emitted_at_the_stream_pause() {
    let mut parser = create_unified_parser_for_family("deepseek_v41", &[]).unwrap();
    parser
        .initialize_request(UnifiedParserInit {
            starting_state: UnifiedParserStartingState::Reasoning,
            ..Default::default()
        })
        .unwrap();
    let mut events = parser.push("checking</think>111</｜DSML｜ inv").unwrap();
    assert_eq!(
        assemble(&events),
        vec![
            UnifiedEvent::Reasoning {
                text: "checking".into()
            },
            UnifiedEvent::Text { text: "111".into() },
        ]
    );
    events.extend(parser.push("oke>Got it").unwrap());
    events.extend(parser.finish().unwrap().events);
    assert_eq!(
        assemble(&events),
        vec![
            UnifiedEvent::Reasoning {
                text: "checking".into()
            },
            UnifiedEvent::Text {
                text: "111Got it".into()
            },
        ]
    );
}

#[test]
fn marker_literals_in_valid_tool_arguments_are_preserved() {
    let value = "</｜DSML｜ invoke></｜DSML｜ parameter><｜begin▁of▁sentence｜>";
    let input = format!(
        "<｜DSML｜ calls><｜DSML｜ invoke name=\"echo\">{{\"text\":{}}}</｜DSML｜ invoke></｜DSML｜ calls>",
        serde_json::to_string(value).unwrap()
    );
    check_stream(
        &input,
        UnifiedParserStartingState::None,
        &[UnifiedEvent::ToolCall {
            name: "echo".into(),
            arguments: serde_json::json!({"text": value}),
        }],
    );
}
