// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_parsers_v2::{
    Tool, UnifiedEvent, UnifiedParserInit, UnifiedParserOutput, UnifiedParserStartingState,
    create_unified_parser_for_family,
};
use serde_json::json;

fn tools() -> Vec<Tool> {
    vec![Tool {
        name: "get_weather".into(),
        description: None,
        parameters: json!({"type": "object", "properties": {
            "city": {"type": "string"},
            "days": {"type": "integer"},
            "ratio": {"type": "number"},
            "metric": {"type": "boolean"},
            "tags": {"type": "array"},
            "opts": {"type": "object"},
            "note": {"type": ["string", "null"]}
        }}),
        strict: None,
    }]
}

fn call(name: &str, arguments: serde_json::Value) -> UnifiedEvent {
    UnifiedEvent::ToolCall {
        name: name.into(),
        arguments,
    }
}

fn reasoning(text: &str) -> UnifiedEvent {
    UnifiedEvent::Reasoning { text: text.into() }
}

fn text(text: &str) -> UnifiedEvent {
    UnifiedEvent::Text { text: text.into() }
}

fn parse(chunks: &[&str], starting_state: UnifiedParserStartingState) -> UnifiedParserOutput {
    let mut parser = create_unified_parser_for_family("solar_open2", &tools()).unwrap();
    parser
        .initialize_request(UnifiedParserInit {
            starting_state,
            ..Default::default()
        })
        .unwrap();
    let mut output = UnifiedParserOutput::default();
    for chunk in chunks {
        parser.parse_into(chunk, &mut output).unwrap();
    }
    output.append(&mut parser.finish().unwrap());
    output
}

/// The assembled result is the same for one chunk, every two-way split, and one
/// character per chunk.
fn every_split(input: &str, state: UnifiedParserStartingState, expected: &[UnifiedEvent]) {
    for at in (0..=input.len()).filter(|&at| input.is_char_boundary(at)) {
        assert_eq!(
            parse(&[&input[..at], &input[at..]], state).assembled(),
            expected,
            "split {at}: {input:?}"
        );
    }
    let chunks: Vec<_> = input
        .char_indices()
        .map(|(at, ch)| &input[at..at + ch.len_utf8()])
        .collect();
    assert_eq!(
        parse(&chunks, state).assembled(),
        expected,
        "character cadence: {input:?}"
    );
}

const SEOUL: &str = "<|tool_call:start|>get_weather\n<|tool_arg:start|>city<|tool_arg:value|>Seoul<|tool_arg:end|>\n<|tool_arg:start|>days<|tool_arg:value|>3<|tool_arg:end|>\n<|tool_call:end|>";

#[test]
fn reasoning_then_content_from_prefilled_prompt() {
    every_split(
        "Two plus two.<|think:end|>4",
        UnifiedParserStartingState::Reasoning,
        &[reasoning("Two plus two."), text("4")],
    );
}

#[test]
fn reasoning_then_tool_call() {
    every_split(
        &format!("Look it up.<|think:end|>{SEOUL}\n"),
        UnifiedParserStartingState::Reasoning,
        &[
            reasoning("Look it up."),
            call("get_weather", json!({"city": "Seoul", "days": 3})),
        ],
    );
}

#[test]
fn parallel_calls_keep_source_order() {
    let busan = "<|tool_call:start|>get_weather\n<|tool_arg:start|>city<|tool_arg:value|>Busan<|tool_arg:end|>\n<|tool_call:end|>";
    every_split(
        &format!("Two lookups.<|think:end|>{SEOUL}\n{busan}\n"),
        UnifiedParserStartingState::Reasoning,
        &[
            reasoning("Two lookups."),
            call("get_weather", json!({"city": "Seoul", "days": 3})),
            call("get_weather", json!({"city": "Busan"})),
        ],
    );
}

#[test]
fn values_are_typed_by_schema() {
    let input = "<|tool_call:start|>get_weather\n\
<|tool_arg:start|>city<|tool_arg:value|>42<|tool_arg:end|>\n\
<|tool_arg:start|>days<|tool_arg:value|>7<|tool_arg:end|>\n\
<|tool_arg:start|>ratio<|tool_arg:value|>2.0<|tool_arg:end|>\n\
<|tool_arg:start|>metric<|tool_arg:value|>true<|tool_arg:end|>\n\
<|tool_arg:start|>tags<|tool_arg:value|>[\"rain\", \"wind\"]<|tool_arg:end|>\n\
<|tool_arg:start|>opts<|tool_arg:value|>{\"unit\": \"°C\"}<|tool_arg:end|>\n\
<|tool_arg:start|>note<|tool_arg:value|>null<|tool_arg:end|>\n\
<|tool_call:end|>";
    every_split(
        input,
        UnifiedParserStartingState::None,
        &[call(
            "get_weather",
            json!({"city": "42", "days": 7, "ratio": 2, "metric": true,
                   "tags": ["rain", "wind"], "opts": {"unit": "°C"}, "note": null}),
        )],
    );
}

#[test]
fn value_text_with_newlines_and_markers_is_data() {
    let input = "<|tool_call:start|>get_weather\n<|tool_arg:start|>city<|tool_arg:value|>line 1\nline <2> <|tool_call:end|> x<|tool_arg:end|>\n<|tool_call:end|>";
    every_split(
        input,
        UnifiedParserStartingState::None,
        &[call(
            "get_weather",
            json!({"city": "line 1\nline <2> <|tool_call:end|> x"}),
        )],
    );
}

#[test]
fn content_before_a_call_and_no_argument_call() {
    every_split(
        "Checking.<|tool_call:start|>ping\n<|tool_call:end|>",
        UnifiedParserStartingState::None,
        &[text("Checking."), call("ping", json!({}))],
    );
}

#[test]
fn missing_reasoning_end_stays_reasoning() {
    every_split(
        "still thinking",
        UnifiedParserStartingState::Reasoning,
        &[reasoning("still thinking")],
    );
}

#[test]
fn closed_prompt_reasoning_is_plain_content() {
    every_split(
        "Hello there.",
        UnifiedParserStartingState::None,
        &[text("Hello there.")],
    );
}

#[test]
fn unclosed_call_is_dropped() {
    every_split(
        "Answer.<|tool_call:start|>get_weather\n<|tool_arg:start|>city<|tool_arg:value|>Seo",
        UnifiedParserStartingState::None,
        &[text("Answer.")],
    );
}

#[test]
fn many_arguments_in_one_chunk_parse_together() {
    let mut input = String::from("<|tool_call:start|>get_weather\n");
    let mut expected = serde_json::Map::new();
    for index in 0..2_000 {
        input.push_str(&format!(
            "<|tool_arg:start|>k{index}<|tool_arg:value|>v<|tool_arg:end|>\n"
        ));
        expected.insert(format!("k{index}"), json!("v"));
    }
    input.push_str("<|tool_call:end|>");
    assert_eq!(
        parse(&[&input], UnifiedParserStartingState::None).assembled(),
        vec![call("get_weather", serde_json::Value::Object(expected))]
    );
}

#[test]
fn escaped_call_without_name_newline_is_dropped() {
    every_split(
        r#""<|tool_call:start|>lookup\n<|tool_arg:start|>q<|tool_arg:value|>x<|tool_arg:end|>\n<|tool_call:end|>" trailing"#,
        UnifiedParserStartingState::None,
        &[text(r#""" trailing"#)],
    );
}

#[test]
fn malformed_call_does_not_hide_the_next_one() {
    every_split(
        &format!("<|tool_call:start|>get_weather\ngarbage<|tool_call:end|>\n{SEOUL}"),
        UnifiedParserStartingState::None,
        &[call("get_weather", json!({"city": "Seoul", "days": 3}))],
    );
}
