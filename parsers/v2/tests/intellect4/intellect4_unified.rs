// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! INTELLECT-4 parsing. Most cases are ported from vLLM's
//! `tests/parser/engine/test_intellect4.py`, the reference parser's tests: a tag is
//! one control token there, and a tag spelled as text is text. `parse_pieces` feeds
//! the same pieces as decoded pieces; `parse_text` feeds their text, where a tag
//! matches as text.

use dynamo_parsers_v2::unified::intellect4::{CONTROLS, with_decoded_pieces};
use dynamo_parsers_v2::{
    DecodedPiece, Tool, UnifiedEvent, UnifiedParser, UnifiedParserInit, UnifiedParserOutput,
    UnifiedParserStartingState, create_unified_parser_for_family,
};
use serde_json::{Value, json};

const RETURN: &str = "<｜return｜>";

fn weather() -> Vec<Tool> {
    vec![tool(
        "get_weather",
        json!({"type": "object", "properties": {
            "city": {"type": "string"},
            "days": {"type": "integer"},
            "units": {"type": ["string", "null"]}
        }}),
    )]
}

fn tool(name: &str, parameters: Value) -> Tool {
    Tool {
        name: name.into(),
        description: None,
        parameters,
        strict: None,
    }
}

fn reasoning(text: &str) -> UnifiedEvent {
    UnifiedEvent::Reasoning { text: text.into() }
}

fn text(text: &str) -> UnifiedEvent {
    UnifiedEvent::Text { text: text.into() }
}

fn call(name: &str, arguments: Value) -> UnifiedEvent {
    UnifiedEvent::ToolCall {
        name: name.into(),
        arguments,
    }
}

fn user_message(content: &str) -> Vec<String> {
    [
        "<｜user｜>",
        "<｜content｜>",
        content,
        "</｜content｜>",
        "</｜user｜>",
    ]
    .map(String::from)
    .to_vec()
}

fn tool_call(name: &str, arguments: &[(&str, &str)]) -> Vec<String> {
    separated_call(name, "", arguments)
}

/// A call with `separator` before, between and after its arguments.
fn separated_call(name: &str, separator: &str, arguments: &[(&str, &str)]) -> Vec<String> {
    let mut pieces: Vec<String> = [
        "<｜tool｜>",
        "<｜name｜>",
        name,
        "</｜name｜>",
        "<｜content｜>",
    ]
    .map(String::from)
    .to_vec();
    for (key, value) in arguments {
        if !separator.is_empty() {
            pieces.push(separator.into());
        }
        pieces.extend(
            [
                "<｜arg｜>",
                "<｜name｜>",
                key,
                "</｜name｜>",
                "<｜content｜>",
                value,
                "</｜content｜>",
                "</｜arg｜>",
            ]
            .map(String::from),
        );
    }
    if !separator.is_empty() {
        pieces.push(separator.into());
    }
    pieces.extend(["</｜content｜>", "</｜tool｜>"].map(String::from));
    pieces
}

fn pieces(parts: &[&[String]]) -> Vec<String> {
    parts.iter().flat_map(|part| part.iter().cloned()).collect()
}

fn s(text: &str) -> Vec<String> {
    vec![text.to_string()]
}

/// A piece that is a tag is its control token; any other piece is text.
fn decoded(piece: &str) -> DecodedPiece<'_> {
    CONTROLS
        .iter()
        .find(|(_, tag)| *tag == piece)
        .map_or(DecodedPiece::Text(piece), |(id, _)| {
            DecodedPiece::Control(*id)
        })
}

fn init(parser: &mut dyn UnifiedParser, state: UnifiedParserStartingState) {
    parser
        .initialize_request(UnifiedParserInit {
            starting_state: state,
            ..Default::default()
        })
        .unwrap();
}

/// Decoded pieces, `per_chunk` pieces per call.
fn parse_pieces_chunked(
    tools: &[Tool],
    pieces: &[String],
    per_chunk: usize,
    state: UnifiedParserStartingState,
) -> UnifiedParserOutput {
    let mut parser = with_decoded_pieces(tools);
    init(parser.as_mut(), state);
    let mut output = UnifiedParserOutput::default();
    for chunk in pieces.chunks(per_chunk.max(1)) {
        let chunk: Vec<_> = chunk.iter().map(|piece| decoded(piece)).collect();
        parser
            .parse_decoded_pieces_into(&chunk, &mut output)
            .unwrap();
    }
    output.append(&mut parser.finish().unwrap());
    output
}

fn parse_pieces(tools: &[Tool], pieces: &[String]) -> Vec<UnifiedEvent> {
    parse_pieces_chunked(tools, pieces, usize::MAX, UnifiedParserStartingState::None).assembled()
}

fn parse_text_chunks(tools: &[Tool], chunks: &[&str]) -> UnifiedParserOutput {
    let mut parser = create_unified_parser_for_family("intellect4", tools).unwrap();
    let mut output = UnifiedParserOutput::default();
    for chunk in chunks {
        parser.parse_into(chunk, &mut output).unwrap();
    }
    output.append(&mut parser.finish().unwrap());
    output
}

/// The result is the same for all pieces at once, one piece per call, a few per call,
/// and every piece split at every character, both as decoded pieces and, when the
/// text holds no spelled-out tag, as text at every two-way split.
fn every_split(tools: &[Tool], pieces: &[String], expected: &[UnifiedEvent]) {
    let state = UnifiedParserStartingState::None;
    for per_chunk in [usize::MAX, 1, 2, 3, 5, 8] {
        assert_eq!(
            parse_pieces_chunked(tools, pieces, per_chunk, state).assembled(),
            expected,
            "{per_chunk} pieces per chunk"
        );
    }
    let characters: Vec<String> = pieces
        .iter()
        .flat_map(|piece| {
            if CONTROLS.iter().any(|(_, tag)| tag == piece) {
                vec![piece.clone()]
            } else {
                piece.chars().map(String::from).collect()
            }
        })
        .collect();
    assert_eq!(
        parse_pieces_chunked(tools, &characters, 1, state).assembled(),
        expected,
        "one character per chunk"
    );
    let spelled_tag = pieces.iter().any(|piece| {
        !CONTROLS.iter().any(|(_, tag)| tag == piece)
            && CONTROLS.iter().any(|(_, tag)| piece.contains(tag))
    });
    if spelled_tag {
        return;
    }
    let joined: String = pieces.concat();
    for at in (0..=joined.len()).filter(|&at| joined.is_char_boundary(at)) {
        assert_eq!(
            parse_text_chunks(tools, &[&joined[..at], &joined[at..]]).assembled(),
            expected,
            "text split at {at}: {joined:?}"
        );
    }
}

fn completion() -> Vec<String> {
    pieces(&[
        &s("I should check."),
        &user_message("On it."),
        &tool_call(
            "get_weather",
            &[
                ("city", "Paris"),
                ("days", "2"),
                ("units", "null"),
                ("extra", "7"),
            ],
        ),
        &s(RETURN),
    ])
}

// ---- vLLM TestParse ----

#[test]
fn reasoning_content_and_typed_arguments() {
    every_split(
        &weather(),
        &completion(),
        &[
            reasoning("I should check."),
            text("On it."),
            call(
                "get_weather",
                json!({"city": "Paris", "days": 2, "units": null, "extra": 7}),
            ),
        ],
    );
    // Python's `json.dumps`, in argument order.
    let output = parse_pieces_chunked(
        &weather(),
        &completion(),
        1,
        UnifiedParserStartingState::None,
    );
    assert_eq!(
        output.tool_arguments_raw()[&0],
        r#"{"city": "Paris", "days": 2, "units": null, "extra": 7}"#
    );
}

#[test]
fn untagged_text_alone_is_reasoning() {
    every_split(
        &weather(),
        &s("just thinking"),
        &[reasoning("just thinking")],
    );
}

#[test]
fn message_name_is_not_content() {
    let named = ["<｜user｜>", "<｜name｜>", "bot", "</｜name｜>"]
        .map(String::from)
        .to_vec();
    let rest = ["<｜content｜>", "hi", "</｜content｜>", "</｜user｜>"]
        .map(String::from)
        .to_vec();
    every_split(
        &weather(),
        &pieces(&[&s("r"), &named, &rest]),
        &[reasoning("r"), text("hi")],
    );
}

#[test]
fn blocks_in_any_order_keep_their_place() {
    every_split(
        &weather(),
        &pieces(&[
            &s("a"),
            &user_message("b"),
            &s("c"),
            &tool_call("get_weather", &[]),
            &user_message("d"),
            &s("e"),
        ]),
        &[
            reasoning("a"),
            text("b"),
            reasoning("c"),
            call("get_weather", json!({})),
            text("d"),
            reasoning("e"),
        ],
    );
}

#[test]
fn whitespace_is_kept() {
    every_split(
        &weather(),
        &pieces(&[
            &s("think \n"),
            &user_message(" spaced \n"),
            &tool_call("get_weather", &[("city", " x ")]),
        ]),
        &[
            reasoning("think \n"),
            text(" spaced \n"),
            call("get_weather", json!({"city": " x "})),
        ],
    );
}

#[test]
fn unclosed_message_keeps_its_text() {
    every_split(
        &weather(),
        &["<｜user｜>", "<｜content｜>", "cut off"].map(String::from),
        &[text("cut off")],
    );
}

#[test]
fn call_without_a_name_is_dropped() {
    every_split(
        &weather(),
        &[
            "<｜tool｜>",
            "<｜content｜>",
            "</｜content｜>",
            "</｜tool｜>",
        ]
        .map(String::from),
        &[],
    );
}

// ---- vLLM TestArguments ----

#[test]
fn whitespace_around_arguments_is_skipped() {
    for separator in ["\n", " \n\t"] {
        every_split(
            &weather(),
            &separated_call("get_weather", separator, &[("city", "P"), ("days", "2")]),
            &[call("get_weather", json!({"city": "P", "days": 2}))],
        );
    }
}

#[test]
fn a_cut_off_call_is_dropped_and_a_closed_one_kept() {
    let owned: Vec<(String, String)> = (0..1000)
        .map(|i| (format!("k{i}"), format!("v{i}")))
        .collect();
    let mut arguments: Vec<(&str, &str)> = owned
        .iter()
        .map(|(key, value)| (key.as_str(), value.as_str()))
        .collect();
    arguments.push(("last", "v"));
    let full = separated_call("get_weather", "\n", &arguments);
    // Cut inside the value of `last`, as `max_tokens` would.
    let at = full.iter().position(|piece| piece == "last").unwrap();
    let mut cut = full[..at + 3].to_vec();
    cut.push("trunc".into());
    assert_eq!(parse_pieces(&weather(), &cut), []);
    // The same call with its arguments closed and only `</｜tool｜>` missing.
    let mut expected: serde_json::Map<String, Value> = owned
        .iter()
        .map(|(key, value)| (key.clone(), json!(value)))
        .collect();
    expected.insert("last".into(), json!("v"));
    assert_eq!(
        parse_pieces(&weather(), &full[..full.len() - 1]),
        [call("get_weather", Value::Object(expected))]
    );
}

#[test]
fn the_closing_sequence_spelled_out_before_an_argument_ends_a_value() {
    // The body is read as text, so a value's closing sequence followed by the next
    // argument ends the value either way.
    let value = "x</｜content｜></｜arg｜><｜arg｜><｜name｜>days</｜name｜><｜content｜>9";
    every_split(
        &weather(),
        &tool_call("get_weather", &[("city", value)]),
        &[call("get_weather", json!({"city": "x", "days": 9}))],
    );
}

#[test]
fn a_ref_argument_is_typed_by_its_definition() {
    let tools = [tool(
        "go",
        json!({
            "type": "object",
            "$defs": {
                "Loc": {"type": "object", "properties": {"lat": {"type": "number"}}},
                "Ref": {"$ref": "#/$defs/Loc"}
            },
            "properties": {"to": {"$ref": "#/$defs/Ref"}, "loop": {"$ref": "#/$defs/Loop"}}
        }),
    )];
    // An unresolved reference keeps the untyped reading: the JSON value.
    every_split(
        &tools,
        &tool_call("go", &[("to", r#"{"lat": 1.5}"#), ("loop", "2")]),
        &[call("go", json!({"to": {"lat": 1.5}, "loop": 2}))],
    );
}

#[test]
fn an_optional_ref_argument_is_typed_by_its_definition() {
    let optional_level = json!({"anyOf": [{"$ref": "#/$defs/Level"}, {"type": "null"}]});
    let tools = [tool(
        "find",
        json!({
            "type": "object",
            "$defs": {
                "Filter": {"type": "object", "properties": {"limit": {"type": "integer"}}},
                "Level": {"enum": [1, 2]}
            },
            "properties": {
                "where": {"anyOf": [{"$ref": "#/$defs/Filter"}, {"type": "null"}]},
                "level": optional_level,
                "since": optional_level
            }
        }),
    )];
    every_split(
        &tools,
        &tool_call(
            "find",
            &[
                ("where", r#"{"field": "a", "limit": 3}"#),
                ("level", "2"),
                ("since", "null"),
            ],
        ),
        &[call(
            "find",
            json!({"where": {"field": "a", "limit": 3}, "level": 2, "since": null}),
        )],
    );
}

#[test]
fn a_value_is_only_an_admitted_type() {
    let cases = [
        // A string is kept unless the text is another admitted type.
        (
            json!({"anyOf": [{"type": "string"}, {"type": "array"}]}),
            "2024",
            json!("2024"),
        ),
        (
            json!({"anyOf": [{"type": "string"}, {"type": "array"}]}),
            r#"["a"]"#,
            json!(["a"]),
        ),
        // NaN is not JSON, so it stays text.
        (json!({"type": "number"}), "NaN", json!("NaN")),
        (json!({}), r#"{"a": 1}"#, json!({"a": 1})),
        (json!({}), "hello", json!("hello")),
        // A quoted string under a string-or-null schema stays the raw text.
        (
            json!({"type": ["string", "null"]}),
            r#""q""#,
            json!(r#""q""#),
        ),
        (json!({"type": "string"}), "null", json!("null")),
        (json!({"type": "integer"}), "2.5", json!(2.5)),
        (json!({"type": ["string", "integer"]}), "2.5", json!("2.5")),
        (json!({"type": ["string", "number"]}), "2", json!(2)),
    ];
    for (schema, raw, expected) in cases {
        let tools = [tool(
            "go",
            json!({"type": "object", "properties": {"to": schema}}),
        )];
        assert_eq!(
            parse_pieces(&tools, &tool_call("go", &[("to", raw)])),
            [call("go", json!({ "to": expected }))],
            "{schema} {raw}"
        );
    }
}

#[test]
fn additional_properties_type_undeclared_arguments() {
    let tools = [tool(
        "go",
        json!({"type": "object", "properties": {}, "additionalProperties": {"type": "string"}}),
    )];
    assert_eq!(
        parse_pieces(&tools, &tool_call("go", &[("n", "2")])),
        [call("go", json!({"n": "2"}))]
    );
    // An unknown tool types each value as the JSON it spells.
    assert_eq!(
        parse_pieces(&tools, &tool_call("other", &[("n", "2"), ("s", "x")])),
        [call("other", json!({"n": 2, "s": "x"}))]
    );
}

#[test]
fn a_repeated_key_keeps_its_first_place_and_last_value() {
    let output = parse_pieces_chunked(
        &weather(),
        &tool_call(
            "get_weather",
            &[("city", "a"), ("days", "1"), ("city", "b")],
        ),
        1,
        UnifiedParserStartingState::None,
    );
    assert_eq!(
        output.tool_arguments_raw()[&0],
        r#"{"city": "b", "days": 1}"#
    );
}

#[test]
fn the_stop_token_is_never_text() {
    let weather_call = tool_call("get_weather", &[("city", "P")]);
    let two = tool_call("get_weather", &[("city", "P"), ("days", "2")]);
    let cases: Vec<(Vec<String>, Vec<UnifiedEvent>)> = vec![
        // The stop token ends a message, or a call, as a cut would.
        (
            pieces(&[
                &s("r"),
                &["<｜user｜>", "<｜content｜>", "hi"].map(String::from),
                &s(RETURN),
            ]),
            vec![reasoning("r"), text("hi")],
        ),
        (
            pieces(&[&s("r"), &s("<｜user｜>"), &s(RETURN)]),
            vec![reasoning("r")],
        ),
        // A call whose arguments closed survives a missing `</｜tool｜>`; one cut
        // off before that is dropped (P2), where the reference emits what it read.
        (
            pieces(&[&weather_call[..weather_call.len() - 1], &s(RETURN)]),
            vec![call("get_weather", json!({"city": "P"}))],
        ),
        (
            pieces(&[&weather_call[..weather_call.len() - 2], &s(RETURN)]),
            vec![],
        ),
        (pieces(&[&two[..two.len() - 5], &s(RETURN)]), vec![]),
        (
            ["<｜tool｜>", "<｜name｜>", "get_weather", RETURN]
                .map(String::from)
                .to_vec(),
            vec![],
        ),
    ];
    for (input, expected) in cases {
        every_split(&weather(), &input, &expected);
    }
}

// ---- vLLM TestStream ----

#[test]
fn a_message_after_a_call_keeps_its_place() {
    let input = pieces(&[
        &s("a"),
        &tool_call("get_weather", &[("city", "x")]),
        &user_message("Hello world"),
        &s("b"),
        &tool_call("get_weather", &[]),
        &user_message("\nDone."),
        &s(RETURN),
    ]);
    every_split(
        &weather(),
        &input,
        &[
            reasoning("a"),
            call("get_weather", json!({"city": "x"})),
            text("Hello world"),
            reasoning("b"),
            call("get_weather", json!({})),
            text("\nDone."),
        ],
    );
}

#[test]
fn parallel_calls_keep_their_index() {
    let input = pieces(&[
        &tool_call("get_weather", &[("city", "a")]),
        &tool_call("get_weather", &[("city", "b")]),
    ]);
    let output = parse_pieces_chunked(&weather(), &input, 1, UnifiedParserStartingState::None);
    let raw = output.tool_arguments_raw();
    assert_eq!(raw.keys().copied().collect::<Vec<_>>(), [0, 1]);
    assert_eq!(raw[&0], r#"{"city": "a"}"#);
    assert_eq!(raw[&1], r#"{"city": "b"}"#);
}

#[test]
fn streamed_text_is_not_held_back() {
    let mut parser = with_decoded_pieces(&weather());
    let mut output = UnifiedParserOutput::default();
    parser
        .parse_decoded_pieces_into(&[DecodedPiece::Text("t")], &mut output)
        .unwrap();
    assert_eq!(output.assembled(), [reasoning("t")]);
    // The stop token alone emits nothing.
    let mut output = UnifiedParserOutput::default();
    parser
        .parse_decoded_pieces_into(&[decoded(RETURN)], &mut output)
        .unwrap();
    output.append(&mut parser.finish().unwrap());
    assert!(output.is_empty());
}

#[test]
fn a_call_is_emitted_when_it_closes() {
    let mut parser = with_decoded_pieces(&weather());
    let mut output = UnifiedParserOutput::default();
    let call_pieces = tool_call("get_weather", &[("city", "x")]);
    let pieces: Vec<_> = call_pieces.iter().map(|piece| decoded(piece)).collect();
    parser
        .parse_decoded_pieces_into(&pieces, &mut output)
        .unwrap();
    assert_eq!(
        output.assembled(),
        [call("get_weather", json!({"city": "x"}))]
    );
    assert!(!parser.has_pending_native_tool_call());
}

// ---- vLLM TestLiteralTags ----

#[test]
fn a_spelled_out_call_is_reasoning() {
    let spelled = tool_call("get_weather", &[("city", "Paris")]).concat();
    every_split(
        &weather(),
        &[String::from("say "), spelled.clone()],
        &[reasoning(&format!("say {spelled}"))],
    );
}

#[test]
fn spelled_out_closers_stay_in_content() {
    let content = "a </｜content｜></｜user｜><｜tool｜> b";
    every_split(&weather(), &user_message(content), &[text(content)]);
}

#[test]
fn a_spelled_out_closer_stays_in_an_argument() {
    let value = "a</｜content｜></｜arg｜> b";
    every_split(
        &weather(),
        &tool_call("get_weather", &[("city", value)]),
        &[call("get_weather", json!({ "city": value }))],
    );
}

#[test]
fn a_spelled_out_return_is_text() {
    every_split(
        &weather(),
        &pieces(&[
            &s(&format!("see {RETURN}")),
            &tool_call("get_weather", &[("city", "P")]),
            &s(RETURN),
        ]),
        &[
            reasoning(&format!("see {RETURN}")),
            call("get_weather", json!({"city": "P"})),
        ],
    );
    let value = format!("a{RETURN}");
    every_split(
        &weather(),
        &pieces(&[&tool_call("get_weather", &[("city", &value)]), &s(RETURN)]),
        &[call("get_weather", json!({ "city": value }))],
    );
    every_split(
        &weather(),
        &pieces(&[&s(&format!("done {RETURN}")), &s(RETURN)]),
        &[reasoning(&format!("done {RETURN}"))],
    );
}

// ---- Beyond the reference tests ----

#[test]
fn spelled_out_tags_in_a_tool_name_stay_in_the_name() {
    every_split(
        &weather(),
        &tool_call("a<｜user｜>b", &[("k", "v")]),
        &[call("a<｜user｜>b", json!({"k": "v"}))],
    );
}

#[test]
fn a_header_without_content_shows_at_the_end() {
    every_split(
        &weather(),
        &["r", "<｜user｜>", "cut"].map(String::from),
        &[reasoning("r"), text("cut")],
    );
    // A tag in the header drops what it held.
    every_split(
        &weather(),
        &["<｜user｜>", "x", "<｜name｜>", "bot"].map(String::from),
        &[text("bot")],
    );
}

#[test]
fn a_call_cut_off_in_its_name_is_dropped() {
    every_split(
        &weather(),
        &["<｜tool｜>", "<｜name｜>", "get_w"].map(String::from),
        &[],
    );
    every_split(&weather(), &s("<｜tool｜>"), &[]);
    // Reasoning before the cut call is kept.
    every_split(
        &weather(),
        &[
            "r",
            "<｜tool｜>",
            "<｜name｜>",
            "get_weather",
            "</｜name｜>",
            "<｜content｜>",
        ]
        .map(String::from),
        &[reasoning("r")],
    );
}

#[test]
fn the_name_is_trimmed() {
    every_split(
        &weather(),
        &tool_call(" get_weather\n", &[("days", "3")]),
        &[call("get_weather", json!({"days": 3}))],
    );
}

#[test]
fn tags_the_state_does_not_read_are_text_there() {
    every_split(
        &weather(),
        &pieces(&[
            &s("</｜tool｜>"),
            &s("<｜content｜>"),
            &[
                "<｜user｜>",
                "<｜content｜>",
                "<｜tool｜>",
                "</｜content｜>",
                "</｜user｜>",
            ]
            .map(String::from),
        ]),
        &[reasoning("</｜tool｜><｜content｜>"), text("<｜tool｜>")],
    );
}

#[test]
fn utf8_and_fullwidth_bars_split_anywhere() {
    every_split(
        &weather(),
        &pieces(&[
            &s("思考｜<｜ é"),
            &user_message("答え ｜🙂"),
            &tool_call("get_weather", &[("city", "東京｜")]),
        ]),
        &[
            reasoning("思考｜<｜ é"),
            text("答え ｜🙂"),
            call("get_weather", json!({"city": "東京｜"})),
        ],
    );
}

#[test]
fn shield_characters_round_trip() {
    let odd = "\u{e000}l<\u{e000}e";
    every_split(
        &weather(),
        &pieces(&[
            &s(odd),
            &user_message(odd),
            &tool_call(odd, &[("city", odd)]),
        ]),
        &[reasoning(odd), text(odd), call(odd, json!({ "city": odd }))],
    );
}

#[test]
fn a_prompt_that_opened_a_message_starts_in_content() {
    let input = pieces(&[
        &s("hi"),
        &["</｜content｜>", "</｜user｜>", "more"].map(String::from),
    ]);
    let output = parse_pieces_chunked(&weather(), &input, 1, UnifiedParserStartingState::Response);
    assert_eq!(output.assembled(), [text("hi"), reasoning("more")]);
    let output = parse_pieces_chunked(
        &weather(),
        &s("thinking"),
        1,
        UnifiedParserStartingState::Reasoning,
    );
    assert_eq!(output.assembled(), [reasoning("thinking")]);
}

#[test]
fn text_input_matches_tags_as_text() {
    let joined = completion().concat();
    let output = parse_text_chunks(&weather(), &[&joined]);
    assert_eq!(
        output.assembled(),
        [
            reasoning("I should check."),
            text("On it."),
            call(
                "get_weather",
                json!({"city": "Paris", "days": 2, "units": null, "extra": 7}),
            ),
        ]
    );
    let parser = create_unified_parser_for_family("intellect4", &weather()).unwrap();
    let capabilities = parser.input_capabilities();
    assert!(capabilities.text);
    assert!(!capabilities.token_ids);
}

#[test]
fn an_unknown_control_is_an_error() {
    let mut parser = with_decoded_pieces(&weather());
    let mut output = UnifiedParserOutput::default();
    assert!(
        parser
            .parse_decoded_pieces_into(&[DecodedPiece::Control(1)], &mut output)
            .is_err()
    );
}

#[test]
fn reset_returns_the_open_input_and_the_parser_is_reused() {
    for decoded_input in [false, true] {
        let mut parser = if decoded_input {
            with_decoded_pieces(&weather())
        } else {
            create_unified_parser_for_family("intellect4", &weather()).unwrap()
        };
        let mut output = UnifiedParserOutput::default();
        let open = tool_call("get_weather", &[("city", "a<b")]);
        let open = &open[..open.len() - 2];
        if decoded_input {
            let pieces: Vec<_> = open.iter().map(|piece| decoded(piece)).collect();
            parser
                .parse_decoded_pieces_into(&pieces, &mut output)
                .unwrap();
        } else {
            parser.parse_into(&open.concat(), &mut output).unwrap();
        }
        assert!(output.is_empty());
        assert!(parser.has_pending_native_tool_call());
        assert_eq!(parser.reset(), open.concat());
        assert!(!parser.has_pending_native_tool_call());
        let mut output = UnifiedParserOutput::default();
        let again = tool_call("get_weather", &[("city", "b")]);
        if decoded_input {
            let pieces: Vec<_> = again.iter().map(|piece| decoded(piece)).collect();
            parser
                .parse_decoded_pieces_into(&pieces, &mut output)
                .unwrap();
        } else {
            parser.parse_into(&again.concat(), &mut output).unwrap();
        }
        output.append(&mut parser.finish().unwrap());
        let raw = output.tool_arguments_raw();
        assert_eq!(raw.keys().copied().collect::<Vec<_>>(), [0]);
        assert_eq!(raw[&0], r#"{"city": "b"}"#);
    }
}

#[test]
fn guided_tool_output_is_refused() {
    let mut parser = create_unified_parser_for_family("intellect4", &weather()).unwrap();
    assert!(
        parser
            .initialize_request(UnifiedParserInit {
                tool_output_mode: dynamo_parsers_v2::UnifiedToolOutputMode::GuidedJson {
                    named_tool: None
                },
                ..Default::default()
            })
            .is_err()
    );
}
