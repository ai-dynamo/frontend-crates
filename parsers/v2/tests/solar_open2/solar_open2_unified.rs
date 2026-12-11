// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_parsers_v2::{
    InvalidGuidedPayloadPolicy, Tool, UnifiedEvent, UnifiedParserInit, UnifiedParserOutput,
    UnifiedParserStartingState, UnifiedToolOutputMode, create_unified_parser_for_family,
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
    parse_init(
        chunks,
        UnifiedParserInit {
            starting_state,
            ..Default::default()
        },
    )
}

fn parse_init(chunks: &[&str], init: UnifiedParserInit) -> UnifiedParserOutput {
    let mut parser = create_unified_parser_for_family("solar_open2", &tools()).unwrap();
    parser.initialize_request(init).unwrap();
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
    every_split_init(
        input,
        &UnifiedParserInit {
            starting_state: state,
            ..Default::default()
        },
        expected,
    );
}

fn every_split_init(input: &str, init: &UnifiedParserInit, expected: &[UnifiedEvent]) {
    for at in (0..=input.len()).filter(|&at| input.is_char_boundary(at)) {
        assert_eq!(
            parse_init(&[&input[..at], &input[at..]], init.clone()).assembled(),
            expected,
            "split {at}: {input:?}"
        );
    }
    let chunks: Vec<_> = input
        .char_indices()
        .map(|(at, ch)| &input[at..at + ch.len_utf8()])
        .collect();
    assert_eq!(
        parse_init(&chunks, init.clone()).assembled(),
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

/// A native call inside reasoning under guided JSON is owned through its closer,
/// so a literal `<|think:end|>` in an argument value is data, not the boundary.
#[test]
fn guided_native_call_in_reasoning_owns_its_argument_markers() {
    for header in ["ping", "ping ", " ping\t"] {
        let input = format!(
            "think <|tool_call:start|>{header}\n<|tool_arg:start|>city<|tool_arg:value|><|think:end|>{{\"city\":\"Seoul\"}}\n<|tool_arg:end|>\n<|tool_call:end|> STILL_REASONING<|think:end|>{{\"city\":\"Paris\"}}"
        );
        guided_reasoning_case(&input);
    }
    // Any control marker in the value is data, a call closer included.
    guided_reasoning_case(
        "think <|tool_call:start|>ping\n<|tool_arg:start|>city<|tool_arg:value|><|tool_call:end|>{\"city\":\"Seoul\"}<|think:end|>{\"city\":\"Rome\"}\n<|tool_arg:end|>\n<|tool_call:end|> STILL_REASONING<|think:end|>{\"city\":\"Paris\"}",
    );
}

/// A native call still open at EOF inside a thought is truncated and dropped;
/// the JSON after a literal `<|think:end|>` in its value is not a payload.
#[test]
fn guided_native_call_in_reasoning_truncated_at_eof_is_dropped() {
    for policy in [
        InvalidGuidedPayloadPolicy::StreamBestEffort,
        InvalidGuidedPayloadPolicy::RecoverAsText,
    ] {
        every_split_init(
            "think <|tool_call:start|>ping\n<|tool_arg:start|>city<|tool_arg:value|><|think:end|>{\"city\":\"Seoul\"}",
            &UnifiedParserInit {
                starting_state: UnifiedParserStartingState::Reasoning,
                tool_output_mode: UnifiedToolOutputMode::GuidedJson {
                    named_tool: Some("ping".into()),
                },
                invalid_guided_payload: policy,
                ..Default::default()
            },
            &[reasoning("think ")],
        );
    }
}

/// A call header inside a thought owns only argument triples. Prose or a
/// `<|think:end|>` between arguments is not argument data, so the thought ends
/// there and the guided payload after it still dispatches.
#[test]
fn guided_header_in_reasoning_without_arguments_does_not_own_the_stream() {
    for (input, thought) in [
        (
            "Plan: <|tool_call:start|>get_weather\nNeed the city first.<|think:end|>{\"city\":\"Seoul\"}",
            "Plan: get_weather\nNeed the city first.",
        ),
        (
            "Plan: <|tool_call:start|>get_weather\n<|tool_arg:start|>city<|tool_arg:value|>Seoul<|tool_arg:end|>\n<|think:end|>{\"city\":\"Seoul\"}",
            "Plan: get_weather\n<|tool_arg:start|>city<|tool_arg:value|>Seoul<|tool_arg:end|>\n",
        ),
    ] {
        for policy in [
            InvalidGuidedPayloadPolicy::StreamBestEffort,
            InvalidGuidedPayloadPolicy::RecoverAsText,
        ] {
            every_split_init(
                input,
                &UnifiedParserInit {
                    starting_state: UnifiedParserStartingState::Reasoning,
                    tool_output_mode: UnifiedToolOutputMode::GuidedJson {
                        named_tool: Some("get_weather".into()),
                    },
                    invalid_guided_payload: policy,
                    ..Default::default()
                },
                &[
                    reasoning(thought),
                    call("get_weather", json!({"city": "Seoul"})),
                ],
            );
        }
    }
}

fn guided_reasoning_case(input: &str) {
    for policy in [
        InvalidGuidedPayloadPolicy::StreamBestEffort,
        InvalidGuidedPayloadPolicy::RecoverAsText,
    ] {
        every_split_init(
            input,
            &UnifiedParserInit {
                starting_state: UnifiedParserStartingState::Reasoning,
                tool_output_mode: UnifiedToolOutputMode::GuidedJson {
                    named_tool: Some("ping".into()),
                },
                invalid_guided_payload: policy,
                ..Default::default()
            },
            &[
                reasoning("think  STILL_REASONING"),
                call("ping", json!({"city": "Paris"})),
            ],
        );
    }
}

/// An argument without `<|tool_arg:value|>` must not borrow the next argument's
/// separator; the call is malformed and dropped.
#[test]
fn argument_without_separator_drops_the_call() {
    every_split(
        "<|tool_call:start|>ping\n<|tool_arg:start|>country<|tool_arg:end|>\n<|tool_arg:start|>city<|tool_arg:value|>Seoul<|tool_arg:end|>\n<|tool_call:end|>",
        UnifiedParserStartingState::None,
        &[],
    );
}

/// Another marker inside a key ends that key, so a later separator does not
/// open a value that swallows the call's closer and the next call.
#[test]
fn marker_inside_a_key_does_not_hide_the_next_call() {
    every_split(
        &format!(
            "<|tool_call:start|>ping\n<|tool_arg:start|>country<|think:end|><|tool_arg:value|>bad<|tool_call:end|>\n{SEOUL}"
        ),
        UnifiedParserStartingState::None,
        &[call("get_weather", json!({"city": "Seoul", "days": 3}))],
    );
}

#[test]
fn many_adjacent_parameterless_calls_in_one_chunk() {
    let input = "<|tool_call:start|>ping\n<|tool_call:end|>".repeat(1_024);
    let output = parse(&[&input], UnifiedParserStartingState::None).assembled();
    assert_eq!(output, vec![call("ping", json!({})); 1_024]);
}

/// Whitespace between and after completed calls is template framing even when
/// the turn has prose; whitespace before later prose stays with that prose.
#[test]
fn whitespace_around_calls_after_prose_is_framing() {
    let paris = "<|tool_call:start|>get_weather\n<|tool_arg:start|>city<|tool_arg:value|>Paris<|tool_arg:end|>\n<|tool_call:end|>";
    every_split(
        &format!("Checking both.{SEOUL}\n{paris}\n"),
        UnifiedParserStartingState::None,
        &[
            text("Checking both."),
            call("get_weather", json!({"city": "Seoul", "days": 3})),
            call("get_weather", json!({"city": "Paris"})),
        ],
    );
    every_split(
        &format!("{paris}\nDone."),
        UnifiedParserStartingState::None,
        &[
            call("get_weather", json!({"city": "Paris"})),
            text("\nDone."),
        ],
    );
}

/// The supplier parser also reads `yes` and `1` as `true`; other spellings keep the
/// shared converter's typing.
#[test]
fn boolean_yes_and_one_are_true() {
    for (raw, expected) in [
        ("yes", true),
        ("YES", true),
        ("1", true),
        ("true", true),
        ("0", false),
        ("no", false),
        ("false", false),
    ] {
        let input = format!(
            "<|tool_call:start|>get_weather\n<|tool_arg:start|>metric<|tool_arg:value|>{raw}<|tool_arg:end|>\n<|tool_call:end|>"
        );
        assert_eq!(
            parse(&[&input], UnifiedParserStartingState::None).assembled(),
            vec![call("get_weather", json!({"metric": expected}))],
            "{raw}"
        );
    }
}
