// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Gemma 4 native-mode recovery through both public parser adapters.

use dynamo_parsers_v2::tool_calling::create_tool_parser_for_family;
use dynamo_parsers_v2::{
    InvalidGuidedPayloadPolicy, Tool, ToolParseResult, ToolParser, UnifiedEvent, UnifiedParser,
    UnifiedParserExt, UnifiedParserInit, UnifiedParserStartingState, UnifiedToolOutputMode,
    assemble,
};

#[cfg(feature = "test-utils")]
use dynamo_parsers_v2::tool_calling::gemma4::{
    boundary_examined_bytes, incomplete_header_examined_bytes, reset_boundary_examined_bytes,
};

fn weather_tools() -> Vec<Tool> {
    vec![Tool {
        name: "get_weather".into(),
        description: None,
        parameters: serde_json::json!({
            "type": "object",
            "properties": { "city": { "type": "string" } }
        }),
        strict: None,
    }]
}

fn weather_echo_tools() -> Vec<Tool> {
    vec![Tool {
        name: "echo".into(),
        description: None,
        parameters: serde_json::json!({
            "type": "object",
            "properties": { "value": { "type": "string" } },
            "required": ["value"]
        }),
        strict: None,
    }]
}

fn chunkings(input: &str) -> Vec<Vec<&str>> {
    let mut chunks = vec![vec![input]];
    chunks.extend(
        (0..=input.len())
            .filter(|&at| input.is_char_boundary(at))
            .map(|at| vec![&input[..at], &input[at..]]),
    );
    chunks.push(
        input
            .char_indices()
            .map(|(at, ch)| &input[at..at + ch.len_utf8()])
            .collect(),
    );
    chunks
}

fn drive_tool(parser: &mut dyn ToolParser, chunks: &[&str]) -> ToolParseResult {
    let mut output = ToolParseResult::default();
    for chunk in chunks {
        output.append(parser.push(chunk).expect("tool push"));
    }
    output.append(parser.finish().expect("tool finish"));
    output.coalesce_calls()
}

fn drive_unified(parser: &mut dyn UnifiedParser, chunks: &[&str]) -> Vec<UnifiedEvent> {
    let mut events = Vec::new();
    for chunk in chunks {
        events.extend(parser.push(chunk).expect("unified push"));
    }
    events.extend(parser.finish().expect("unified finish").events);
    assemble(&events)
}

fn assert_adapters(
    family: &str,
    tools: &[Tool],
    chunks: &[&str],
    expected_text: &str,
    expected_calls: &[(&str, serde_json::Value)],
) {
    if family == "deepseek_v41" {
        assert!(create_tool_parser_for_family(family, tools).is_err());
    } else {
        let mut tool = create_tool_parser_for_family(family, tools).expect("tool parser");
        let output = drive_tool(tool.as_mut(), chunks);
        assert_eq!(
            output.normal_text, expected_text,
            "family={family}, chunks={chunks:?}"
        );
        let calls: Vec<_> = output
            .calls
            .iter()
            .enumerate()
            .map(|(index, call)| {
                assert_eq!(call.tool_index, index);
                assert!(call.complete);
                (
                    call.name.as_deref().expect("tool name"),
                    serde_json::from_str::<serde_json::Value>(&call.arguments).expect("arguments"),
                )
            })
            .collect();
        assert_eq!(calls, expected_calls, "family={family}, chunks={chunks:?}");
    }

    let mut unified =
        dynamo_parsers_v2::create_unified_parser_for_family(family, tools).expect("unified parser");
    unified
        .initialize_request(UnifiedParserInit::default())
        .expect("native request");
    let events = drive_unified(unified.as_mut(), chunks);
    let mut expected = Vec::new();
    if !expected_text.is_empty() {
        expected.push(UnifiedEvent::Text {
            text: expected_text.into(),
        });
    }
    expected.extend(
        expected_calls
            .iter()
            .map(|(name, arguments)| UnifiedEvent::ToolCall {
                name: (*name).into(),
                arguments: arguments.clone(),
            }),
    );
    assert_eq!(events, expected, "family={family}, chunks={chunks:?}");
}

#[test]
fn drained_identifier_cannot_turn_prose_into_a_bare_call() {
    // Preserve authored conformance inputs; this probes the raw predecessor
    // lost by scanner drains, including character-by-character delivery.
    for preceding in ["a", "0", "_", "-", "."] {
        for name in ["a", "abcdefghijklmnop", "foo.bar", "foo-bar", "foo_bar"] {
            for value in ["é", "literal call:abc"] {
                let prose = format!("{preceding}call:{name}{{value:<|\"|>{value}<|\"|>}}");
                let input = format!("{prose}<tool_call|>");
                for chunks in chunkings(&input) {
                    assert_adapters("gemma4", &weather_echo_tools(), &chunks, &prose, &[]);
                }
            }
        }
    }
    for preceding in ["", " ", "!", "é"] {
        let input = format!("{preceding}call:a{{value:<|\"|>é<|\"|>}}<tool_call|>");
        for chunks in chunkings(&input) {
            assert_adapters(
                "gemma4",
                &weather_echo_tools(),
                &chunks,
                preceding,
                &[("a", serde_json::json!({"value": "é"}))],
            );
        }
    }
}

#[test]
fn unicode_argument_keys_preserve_the_entire_object_at_every_split() {
    for key in [
        "remarks",
        "備考",
        "café",
        "cafe\u{301}",
        "𐐀",
        "🔑",
        "field_日本語.v2-1",
        "$ref",
        "@type",
        "a/b",
        "bad/key",
        "user name",
        "備考　欄",
        "bad?key",
        "bad\u{2003}key",
        "bad\u{85}key",
    ] {
        for strict in [false, true] {
            let tools = [Tool {
                name: "update_customer_remarks".into(),
                description: None,
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "custom_fields": {"type": "object", "additionalProperties": {"type": "string"}},
                        "count": {"type": "integer"},
                        "items": {"type": "array", "items": {"type": "object", "additionalProperties": {"type": "boolean"}}},
                    },
                    "required": ["custom_fields", "count", "items"],
                    "additionalProperties": false,
                }),
                strict: Some(strict),
            }];
            let input = format!(
                "<|tool_call>call:update_customer_remarks{{custom_fields:{{{key}:<|\"|>Prefers email contact<|\"|>}},count:2,items:[{{{key}:true}}]}}<tool_call|>"
            );
            let expected = serde_json::json!({
                "custom_fields": {key: "Prefers email contact"},
                "count": 2,
                "items": [{key: true}],
            });
            for chunks in chunkings(&input) {
                assert_adapters(
                    "gemma4",
                    &tools,
                    &chunks,
                    "",
                    &[("update_customer_remarks", expected.clone())],
                );
            }
        }
    }
}

#[test]
fn unicode_argument_keys_recover_after_an_unterminated_string() {
    for key in [
        "city",
        "備考",
        "field_備考",
        "cafe\u{301}",
        "🔑",
        "$ref",
        "@type",
        "a/b",
        "user name",
        "備考　欄",
    ] {
        let input = format!(
            "<|tool_call>call:broken{{note:<|\"|>unterminated<|tool_call>call:get_weather{{{key}:<|\"|>NYC<|\"|>}}<tool_call|>"
        );
        for chunks in chunkings(&input) {
            assert_adapters(
                "gemma4",
                &weather_tools(),
                &chunks,
                "",
                &[("get_weather", serde_json::json!({key: "NYC"}))],
            );
        }
    }
}

#[test]
fn unicode_argument_keys_preserve_top_level_source_order() {
    for key in [
        "city",
        "備考",
        "field_備考",
        "cafe\u{301}",
        "🔑",
        "$ref",
        "@type",
        "a/b",
        "user name",
        "備考　欄",
    ] {
        let input = format!("<|tool_call>call:get_weather{{{key}:1,count:2}}<tool_call|>");
        let expected = format!("{{\"{key}\":1,\"count\":2}}");
        for chunks in chunkings(&input) {
            let mut parser = create_tool_parser_for_family("gemma4", &weather_tools()).unwrap();
            let output = drive_tool(parser.as_mut(), &chunks);
            assert_eq!(output.normal_text, "");
            assert_eq!(output.calls.len(), 1, "key={key:?}, chunks={chunks:?}");
            assert_eq!(output.calls[0].arguments, expected, "chunks={chunks:?}");
        }
    }
}

#[test]
fn surrounding_unicode_whitespace_is_trimmed_from_argument_keys() {
    let input = "<|tool_call>call:get_weather{\u{3000}custom_fields\u{2003}:{\u{3000}備考\u{2003}:<|\"|>NYC<|\"|>},\u{3000}count\u{3000}:2\u{3000}}<tool_call|>";
    for chunks in chunkings(input) {
        assert_adapters(
            "gemma4",
            &weather_tools(),
            &chunks,
            "",
            &[(
                "get_weather",
                serde_json::json!({"custom_fields": {"備考": "NYC"}, "count": 2}),
            )],
        );
        let mut parser = create_tool_parser_for_family("gemma4", &weather_tools()).unwrap();
        let output = drive_tool(parser.as_mut(), &chunks);
        assert_eq!(
            output.calls[0].arguments,
            "{\"custom_fields\":{\"備考\":\"NYC\"},\"count\":2}"
        );
    }
}

#[test]
fn complete_padded_map_survives_both_policies_and_reject_detects_truncation() {
    use dynamo_parsers_v2::{MalformedToolCall, MalformedToolCallPolicy, ToolCallPolicy};

    let tools = [Tool {
        name: "save_labels".into(),
        parameters: serde_json::json!({"type":"object","properties":{
            "labels":{"type":"object","additionalProperties":{"type":"string"}}
        }}),
        description: None,
        strict: None,
    }];
    let input = r#"<|tool_call>call:save_labels{labels:{Zone:<|"|>central<|"|>,Zone :<|"|>harbor<|"|>}}<tool_call|>"#;
    let args = serde_json::json!({"labels":{"Zone":"central","Zone ":"harbor"}});
    let rejecting = || {
        let mut parser =
            dynamo_parsers_v2::create_unified_parser_for_family("gemma4", &tools).unwrap();
        parser
            .initialize_request(UnifiedParserInit::default())
            .unwrap();
        parser
            .set_tool_call_policy(ToolCallPolicy {
                malformed: MalformedToolCallPolicy::Reject,
                ..Default::default()
            })
            .unwrap();
        parser
    };
    for chunks in chunkings(input) {
        assert_adapters(
            "gemma4",
            &tools,
            &chunks,
            "",
            &[("save_labels", args.clone())],
        );
        assert_eq!(
            drive_unified(rejecting().as_mut(), &chunks),
            vec![UnifiedEvent::ToolCall {
                name: "save_labels".into(),
                arguments: args.clone()
            }]
        );
    }
    let mut truncated = rejecting();
    truncated
        .push(input.split_once("harbor").unwrap().0)
        .unwrap();
    assert!(truncated.finish().unwrap_err().is::<MalformedToolCall>());
}

#[test]
fn declared_empty_and_multiline_keys_keep_their_siblings() {
    let mut tools = weather_tools();
    tools[0].parameters["properties"][""] = serde_json::json!({"type": "null"});
    tools[0].parameters["properties"]["depth"] = serde_json::json!({
        "type": "object",
        "properties": {"offset\nmm": {"type": "integer"}, "": {"type": "integer"}}
    });
    let input = "<|tool_call>call:get_weather{city:<|\"|>Oslo<|\"|>,:null,depth:{offset\nmm:2,:-1}}<tool_call|>";
    for chunks in chunkings(input) {
        assert_adapters(
            "gemma4",
            &tools,
            &chunks,
            "",
            &[(
                "get_weather",
                serde_json::json!({
                    "city": "Oslo", "": null, "depth": {"offset\nmm": 2, "": -1}
                }),
            )],
        );
    }
}

#[test]
fn empty_or_multiline_argument_keys_keep_malformed_object_fallback() {
    for key in ["", " \t\u{3000}", "bad\nkey", "bad\rkey"] {
        let input = format!("<|tool_call>call:get_weather{{{key}:true}}<tool_call|>");
        for chunks in chunkings(&input) {
            assert_adapters(
                "gemma4",
                &weather_tools(),
                &chunks,
                "",
                &[("get_weather", serde_json::json!({}))],
            );
        }
    }
}

fn assert_both_adapters(input: &str, expected_text: &str) {
    for chunks in chunkings(input) {
        assert_adapters(
            "gemma4",
            &weather_tools(),
            &chunks,
            expected_text,
            &[("get_weather", serde_json::json!({"city": "NYC"}))],
        );
    }
}

fn assert_no_calls_at_every_split(input: &str) {
    for chunks in chunkings(input) {
        assert_adapters("gemma4", &weather_tools(), &chunks, "", &[]);
    }
}

fn assert_both_adapters_at_chunk_sizes(
    input: &str,
    chunk_sizes: &[usize],
    expected_calls: &[(&str, serde_json::Value)],
) {
    for &chunk_size in chunk_sizes {
        let chunks: Vec<_> = input
            .as_bytes()
            .chunks(chunk_size)
            .map(|chunk| std::str::from_utf8(chunk).expect("ASCII Gemma fixture"))
            .collect();
        assert_adapters("gemma4", &weather_tools(), &chunks, "", expected_calls);
    }
}

#[test]
fn cached_bare_header_does_not_transfer_to_an_earlier_multibyte_candidate() {
    assert_adapters(
        "gemma4",
        &weather_echo_tools(),
        &[
            "<|tool_call>call:fooébar! hello call:echo",
            "{value:<|\"|>Café<|\"|>}<tool_call|>",
        ],
        "",
        &[("echo", serde_json::json!({"value": "Café"}))],
    );
}

#[test]
fn guided_holdback_keeps_multibyte_response_prefix_at_every_split() {
    let input = "é call:f{[{\"name\":\"f\",\"arguments\":{\"x\":\"ok\"}}]";
    let tools = vec![Tool {
        name: "f".into(),
        description: None,
        parameters: serde_json::json!({
            "type": "object",
            "properties": { "x": { "type": "string" } },
            "required": ["x"]
        }),
        strict: None,
    }];
    for split in (0..=input.len()).filter(|at| input.is_char_boundary(*at)) {
        let mut parser =
            dynamo_parsers_v2::create_unified_parser_for_family("gemma4", &tools).expect("parser");
        parser
            .initialize_request(UnifiedParserInit {
                starting_state: UnifiedParserStartingState::Response,
                tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
                invalid_guided_payload: InvalidGuidedPayloadPolicy::RecoverAsText,
                ..Default::default()
            })
            .expect("guided response request");
        let mut events = parser.push(&input[..split]).expect("first push");
        events.extend(parser.push(&input[split..]).expect("second push"));
        events.extend(parser.finish().expect("finish").events);
        let assembled = assemble(&events);
        assert_eq!(
            assembled,
            vec![
                UnifiedEvent::Text { text: "é ".into() },
                UnifiedEvent::ToolCall {
                    name: "f".into(),
                    arguments: serde_json::json!({"x": "ok"}),
                },
            ],
            "split={split}"
        );
    }
}

#[test]
fn later_balanced_call_without_wrapper_close_recovers_at_eof_at_each_chunk_size() {
    let malformed = "<|tool_call>call:broken{note:<|\"|>unterminated";
    let later_balanced = "<|\"|>}<|tool_call>call:get_weather{city:<|\"|>NYC<|\"|>}";
    let input = format!("{malformed}{later_balanced}");
    assert_both_adapters_at_chunk_sizes(
        &input,
        &[1, 4, 16],
        &[("get_weather", serde_json::json!({"city": "NYC"}))],
    );
}

#[test]
fn prose_call_prefix_does_not_capture_a_later_wrapped_call() {
    let input = concat!(
        "I will call: you tomorrow",
        "<|tool_call>call:get_weather{city:<|\"|>NYC<|\"|>}<tool_call|>",
    );
    assert_both_adapters(input, "I will call: you tomorrow");
}

#[test]
fn malformed_block_resynchronizes_to_a_later_valid_block() {
    let input = concat!(
        "<|tool_call>call:broken{city:<|\"|>Paris<|\"|>}",
        "<|tool_call>call:get_weather{city:<|\"|>NYC<|\"|>}<tool_call|>",
    );
    assert_both_adapters(input, "");
}

#[test]
fn incomplete_intermediate_block_does_not_hide_a_later_valid_block() {
    let input = concat!(
        "<|tool_call>call:broken{city:<|\"|>Paris<|\"|>}",
        "<|tool_call>call:still_broken{nested:{",
        "<|tool_call>call:get_weather{city:<|\"|>NYC<|\"|>}<tool_call|>",
    );
    assert_both_adapters(input, "");
}

#[test]
fn malformed_outer_quote_closes_after_an_incomplete_candidate_key() {
    let input = concat!(
        "<|tool_call>call:broken{note:<|\"|>outer",
        "<|tool_call>call:fake{<|\"|>}",
        "<|tool_call>call:get_weather{city:<|\"|>NYC<|\"|>}<tool_call|>",
    );
    assert_both_adapters(input, "");
}

#[test]
fn malformed_outer_quote_keeps_a_later_candidate_after_an_incomplete_value() {
    for fake_value in ["x:", "x:[", "x:{y:"] {
        let input = format!(
            "<|tool_call>call:broken{{note:<|\"|>outer<|tool_call>call:fake{{{fake_value}<|\"|>}}<|tool_call>call:echo{{value:<|\"|>é<|\"|>}}<tool_call|>"
        );
        let tools = [Tool {
            name: "echo".into(),
            description: None,
            parameters: serde_json::json!({
                "type": "object",
                "properties": { "value": {"type": "string"} },
                "required": ["value"]
            }),
            strict: None,
        }];
        for chunks in chunkings(&input) {
            assert_adapters(
                "gemma4",
                &tools,
                &chunks,
                "",
                &[("echo", serde_json::json!({"value": "é"}))],
            );
        }
    }
}

#[test]
fn malformed_outer_quote_keeps_a_complete_call_with_malformed_arguments() {
    let input = concat!(
        "<|tool_call>call:broken{note:<|\"|>outer",
        "<|tool_call>call:echo{value:bogus}<tool_call|>",
    );
    for chunks in chunkings(input) {
        let mut parser = create_tool_parser_for_family("gemma4", &weather_echo_tools())
            .expect("Gemma tool parser");
        let output = drive_tool(parser.as_mut(), &chunks);
        assert_eq!(output.normal_text, "", "chunks={chunks:?}");
        assert_eq!(output.calls.len(), 1, "chunks={chunks:?}");
        let call = &output.calls[0];
        assert_eq!(call.tool_index, 0, "chunks={chunks:?}");
        assert!(call.complete, "chunks={chunks:?}");
        assert_eq!(call.name.as_deref(), Some("echo"), "chunks={chunks:?}");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&call.arguments).expect("arguments"),
            serde_json::json!({}),
            "chunks={chunks:?}"
        );
    }

    let incomplete = concat!(
        "<|tool_call>call:broken{note:<|\"|>outer",
        "<|tool_call>call:echo{value:bogus<tool_call|>",
    );
    for chunks in chunkings(incomplete) {
        let mut parser = create_tool_parser_for_family("gemma4", &weather_echo_tools())
            .expect("Gemma tool parser");
        let output = drive_tool(parser.as_mut(), &chunks);
        assert_eq!(output.normal_text, "", "chunks={chunks:?}");
        assert!(output.calls.is_empty(), "chunks={chunks:?}");
    }
}

#[test]
fn repeated_ambiguous_outer_quotes_keep_each_later_call() {
    for repeats in [2, 3, 8] {
        let values: Vec<_> = (0..repeats).map(|index| format!("value{index}")).collect();
        let input = values
            .iter()
            .map(|value| {
                format!(
                    "<|tool_call>call:broken{{note:<|\"|>x<|tool_call>call:fake{{x:<|\"|>}}<|tool_call>call:echo{{value:<|\"|>{value}<|\"|>}}<tool_call|>"
                )
            })
            .collect::<String>();
        let expected: Vec<_> = values
            .iter()
            .map(|value| ("echo", serde_json::json!({"value": value})))
            .collect();
        if repeats <= 3 {
            for chunks in chunkings(&input) {
                assert_adapters("gemma4", &weather_echo_tools(), &chunks, "", &expected);
            }
        } else {
            assert_both_adapters_at_chunk_sizes(&input, &[1, 7, 64], &expected);
        }
    }
}

#[test]
fn empty_nested_object_keeps_array_string_value_context() {
    let input = concat!(
        "<|tool_call>call:broken{note:<|\"|>outer",
        "<|tool_call>call:get_weather{city:<|\"|>NYC<|\"|>,vals:[{},<|\"|>x<|\"|>]}",
    );
    for chunks in chunkings(input) {
        assert_adapters(
            "gemma4",
            &weather_tools(),
            &chunks,
            "",
            &[(
                "get_weather",
                serde_json::json!({"city": "NYC", "vals": [{}, "x"]}),
            )],
        );
    }
}

#[test]
fn string_data_cannot_become_a_resynchronization_target() {
    let input = concat!(
        "<|tool_call>call:broken{note:<|\"|>",
        "<|tool_call>call:get_weather{city:<|\"|>TRAP1<|\"|>}<tool_call|>more",
        "<|tool_call>call:get_weather{city:<|\"|>TRAP2<|\"|>}<tool_call|>",
        "<|\"|>}",
        "<|tool_call>call:get_weather{city:<|\"|>NYC<|\"|>}<tool_call|>",
    );
    assert_both_adapters(input, "");
}

#[test]
fn closed_quoted_string_at_eof_cannot_recover_its_marker_text() {
    let input = concat!(
        "<|tool_call>call:broken{note:<|\"|>x",
        "<|tool_call>call:get_weather{city:<|\"|>TRAP<|\"|>}<tool_call|>y<|\"|>",
    );
    assert_no_calls_at_every_split(input);
}

#[test]
fn ambiguous_balanced_call_without_wrapper_close_recovers_at_eof() {
    let input = concat!(
        "<|tool_call>call:broken{note:<|\"|>unterminated",
        "<|tool_call>call:get_weather{city:<|\"|>NYC<|\"|>}",
    );
    assert_both_adapters(input, "");
}

#[test]
fn second_marker_inside_quoted_outer_value_stays_data_until_the_quote_closes() {
    let input = concat!(
        "<|tool_call>call:broken{note:<|\"|>x",
        "<|tool_call>call:fake{open",
        "<|tool_call>call:get_weather{city:<|\"|>TRAP<|\"|>}<tool_call|>",
        "<|\"|>}",
        "<|tool_call>call:get_weather{city:<|\"|>NYC<|\"|>}<tool_call|>",
    );
    assert_both_adapters(input, "");
}

#[test]
fn long_incremental_invokes_preserve_both_adapter_contracts() {
    let value = "x".repeat(32 * 1024);
    let valid = format!("<|tool_call>call:get_weather{{city:<|\"|>{value}<|\"|>}}<tool_call|>");
    let incomplete = format!("<|tool_call>call:get_weather{{city:<|\"|>{value}");
    assert_both_adapters_at_chunk_sizes(
        &valid,
        &[4, 16],
        &[("get_weather", serde_json::json!({"city": value}))],
    );
    assert_both_adapters_at_chunk_sizes(&incomplete, &[4, 16], &[]);
}

#[test]
fn repeated_unmatched_wrappers_recover_the_later_complete_call() {
    let malformed = "<|tool_call>call:broken{note:<|\"|>unterminated<|\"|>".repeat(256);
    let input =
        format!("{malformed}<|tool_call>call:get_weather{{city:<|\"|>NYC<|\"|>}}<tool_call|>");
    assert_both_adapters_at_chunk_sizes(
        &input,
        &[4, 16],
        &[("get_weather", serde_json::json!({"city": "NYC"}))],
    );
}

/// This cannot be represented by the shared corpus: its assertion is a bound on
/// scanner work, not parser output. Exercise each exported adapter factory so a
/// future wiring change cannot bypass Gemma's request-local resynchronizer.
#[cfg(feature = "test-utils")]
#[test]
fn repeated_closers_in_an_unterminated_string_resynchronize_in_linear_time() {
    for chunk_size in [1, 7, 64] {
        let mut tool_only_scans = Vec::new();
        let mut unified_scans = Vec::new();

        for repeats in [4 * 1024, 8 * 1024] {
            let input = format!(
                "<|tool_call>call:broken{{note:<|\"|>{}",
                "<tool_call|>".repeat(repeats)
            );
            let chunks: Vec<_> = input
                .as_bytes()
                .chunks(chunk_size)
                .map(|chunk| std::str::from_utf8(chunk).expect("ASCII Gemma fixture"))
                .collect();

            reset_boundary_examined_bytes();
            let mut tool_only =
                create_tool_parser_for_family("gemma4", &weather_tools()).expect("tool parser");
            assert_eq!(
                drive_tool(tool_only.as_mut(), &chunks),
                ToolParseResult::default()
            );
            tool_only_scans.push(boundary_examined_bytes());

            reset_boundary_examined_bytes();
            let mut unified =
                dynamo_parsers_v2::create_unified_parser_for_family("gemma4", &weather_tools())
                    .expect("unified parser");
            unified
                .initialize_request(UnifiedParserInit::default())
                .expect("native request");
            assert_eq!(drive_unified(unified.as_mut(), &chunks), vec![]);
            unified_scans.push(boundary_examined_bytes());
        }

        for (adapter, scans) in [("tool-only", tool_only_scans), ("unified", unified_scans)] {
            let [at_n, at_2n] = scans.as_slice() else {
                unreachable!("the N/2N measurement always has two inputs");
            };
            assert!(
                *at_2n <= *at_n * 3,
                "{adapter} rescanned superlinearly: N={at_n}, 2N={at_2n}, chunk_size={chunk_size}"
            );
        }
    }
}

#[cfg(feature = "test-utils")]
#[test]
fn repeated_ambiguous_value_openers_resynchronize_in_linear_time() {
    for chunk_size in [1, 7, 64] {
        for adapter in ["tool-only", "unified"] {
            let mut scans = Vec::new();
            for repeats in [128, 256] {
                let input = format!(
                    "<|tool_call>call:broken{{note:<|\"|>outer{}",
                    "<|tool_call>call:fake{x:<|\"|>}".repeat(repeats)
                );
                let chunks: Vec<_> = input
                    .as_bytes()
                    .chunks(chunk_size)
                    .map(|chunk| std::str::from_utf8(chunk).expect("ASCII Gemma fixture"))
                    .collect();

                reset_boundary_examined_bytes();
                if adapter == "tool-only" {
                    let mut parser =
                        create_tool_parser_for_family("gemma4", &weather_tools()).expect("parser");
                    let _ = drive_tool(parser.as_mut(), &chunks);
                } else {
                    let mut parser = dynamo_parsers_v2::create_unified_parser_for_family(
                        "gemma4",
                        &weather_tools(),
                    )
                    .expect("parser");
                    parser
                        .initialize_request(UnifiedParserInit::default())
                        .expect("initialize");
                    let _ = drive_unified(parser.as_mut(), &chunks);
                }
                scans.push(boundary_examined_bytes());
            }

            let [at_n, at_2n] = scans.as_slice() else {
                unreachable!("the N/2N measurement always has two inputs");
            };
            assert!(
                *at_2n <= *at_n * 3,
                "{adapter} rescanned superlinearly: N={at_n}, 2N={at_2n}, chunk_size={chunk_size}"
            );
        }
    }
}

#[cfg(feature = "test-utils")]
#[test]
fn repeated_incomplete_candidate_headers_resynchronize_in_linear_time() {
    let initial = "<|tool_call>call:broken{value:<|\"|>unfinished<|tool_call>call:";
    for adapter in ["tool-only", "unified"] {
        let mut scans = Vec::new();
        for repeats in [1024, 2048] {
            reset_boundary_examined_bytes();
            if adapter == "tool-only" {
                let mut parser =
                    create_tool_parser_for_family("gemma4", &[]).expect("Gemma tool parser");
                let mut output = parser.push(initial).expect("initial push");
                for _ in 0..repeats {
                    output.append(parser.push("x").expect("header push"));
                }
                output.append(parser.finish().expect("finish"));
                assert_eq!(output, ToolParseResult::default());
            } else {
                let mut parser = dynamo_parsers_v2::create_unified_parser_for_family("gemma4", &[])
                    .expect("Gemma Unified parser");
                parser
                    .initialize_request(UnifiedParserInit::default())
                    .expect("native request");
                let mut events = parser.push(initial).expect("initial push");
                for _ in 0..repeats {
                    events.extend(parser.push("x").expect("header push"));
                }
                events.extend(parser.finish().expect("finish").events);
                assert!(assemble(&events).is_empty());
            }
            assert!(
                (repeats..=repeats * 10 + 32).contains(&incomplete_header_examined_bytes()),
                "{adapter} must examine header bytes a bounded number of times"
            );
            scans.push(boundary_examined_bytes());
        }

        let [at_n, at_2n] = scans.as_slice() else {
            unreachable!("the N/2N measurement always has two inputs");
        };
        assert!(
            *at_2n <= *at_n * 3,
            "{adapter} rescanned incomplete candidate headers superlinearly: N={at_n}, 2N={at_2n}"
        );
    }
}

#[cfg(feature = "test-utils")]
#[test]
fn repeated_incomplete_bare_headers_resynchronize_in_linear_time() {
    for adapter in ["tool-only", "unified"] {
        let mut measurements = Vec::new();
        for repeats in [1024, 2048] {
            reset_boundary_examined_bytes();
            let mut output = ToolParseResult::default();
            let mut events = Vec::new();
            if adapter == "tool-only" {
                let mut parser = create_tool_parser_for_family("gemma4", &[]).expect("parser");
                output.append(parser.push("call:").expect("header push"));
                for _ in 0..repeats {
                    output.append(parser.push("x").expect("name push"));
                }
                output.append(parser.finish().expect("finish"));
            } else {
                let mut parser = dynamo_parsers_v2::create_unified_parser_for_family("gemma4", &[])
                    .expect("parser");
                parser
                    .initialize_request(UnifiedParserInit::default())
                    .expect("initialize");
                events.extend(parser.push("call:").expect("header push"));
                for _ in 0..repeats {
                    events.extend(parser.push("x").expect("name push"));
                }
                events.extend(parser.finish().expect("finish").events);
            }
            assert!(
                (repeats..=repeats * 3).contains(&incomplete_header_examined_bytes()),
                "{adapter} must examine each newly delivered bare-name byte a bounded number of times"
            );
            if adapter == "tool-only" {
                assert!(output.calls.is_empty());
                assert_eq!(output.normal_text, format!("call:{}", "x".repeat(repeats)));
            } else {
                assert_eq!(
                    assemble(&events),
                    vec![UnifiedEvent::Text {
                        text: format!("call:{}", "x".repeat(repeats))
                    }]
                );
            }
            measurements.push(incomplete_header_examined_bytes());
        }
        let [at_n, at_2n] = measurements.as_slice() else {
            unreachable!("the N/2N measurement always has two inputs");
        };
        assert!(
            *at_2n <= *at_n * 3,
            "{adapter} bare headers were superlinear: N={at_n}, 2N={at_2n}"
        );
    }
}

#[cfg(feature = "test-utils")]
#[test]
fn repeated_ambiguous_calls_resynchronize_in_linear_time() {
    let segment = |value: &str| {
        format!(
            "<|tool_call>call:broken{{note:<|\"|>x<|tool_call>call:fake{{x:<|\"|>}}<|tool_call>call:echo{{value:<|\"|>{value}<|\"|>}}<tool_call|>"
        )
    };
    for chunk_size in [1, 7, 64] {
        for adapter in ["tool-only", "unified"] {
            let mut scans = Vec::new();
            for repeats in [32, 64] {
                let input = (0..repeats)
                    .map(|index| segment(&format!("value{index}")))
                    .collect::<String>();
                let chunks: Vec<_> = input
                    .as_bytes()
                    .chunks(chunk_size)
                    .map(|chunk| std::str::from_utf8(chunk).expect("ASCII Gemma fixture"))
                    .collect();

                reset_boundary_examined_bytes();
                if adapter == "tool-only" {
                    let mut parser = create_tool_parser_for_family("gemma4", &weather_echo_tools())
                        .expect("parser");
                    let output = drive_tool(parser.as_mut(), &chunks);
                    assert_eq!(output.calls.len(), repeats);
                } else {
                    let mut parser = dynamo_parsers_v2::create_unified_parser_for_family(
                        "gemma4",
                        &weather_echo_tools(),
                    )
                    .expect("parser");
                    parser
                        .initialize_request(UnifiedParserInit::default())
                        .expect("initialize");
                    let output = drive_unified(parser.as_mut(), &chunks);
                    assert_eq!(output.len(), repeats);
                }
                scans.push(boundary_examined_bytes());
            }

            let [at_n, at_2n] = scans.as_slice() else {
                unreachable!("the N/2N measurement always has two inputs");
            };
            assert!(
                *at_2n <= *at_n * 3,
                "{adapter} rescanned superlinearly: N={at_n}, 2N={at_2n}, chunk_size={chunk_size}"
            );
        }
    }
}

#[test]
fn ambiguous_recovery_reset_cannot_contaminate_the_next_request() {
    let ambiguous = concat!(
        "<|tool_call>call:broken{note:<|\"|>unfinished",
        "<|tool_call>call:get_weather{city:<|\"|>OLD<|\"|>}<tool_call|>",
    );
    for finish_first in [false, true] {
        let mut parser =
            dynamo_parsers_v2::create_unified_parser_for_family("gemma4", &weather_tools())
                .expect("parser");
        parser
            .initialize_request(UnifiedParserInit::default())
            .expect("initialize");
        assert!(parser.push(ambiguous).expect("push").is_empty());
        if finish_first {
            assert_eq!(
                assemble(&parser.finish().expect("finish").events),
                vec![UnifiedEvent::ToolCall {
                    name: "get_weather".into(),
                    arguments: serde_json::json!({"city": "OLD"}),
                }]
            );
        }
        parser.reset();
        parser
            .initialize_request(UnifiedParserInit::default())
            .expect("reuse");
        assert_eq!(
            drive_unified(
                parser.as_mut(),
                &[
                    "fresh",
                    "<|tool_call>call:get_weather{city:<|\"|>NYC<|\"|>}<tool_call|>"
                ]
            ),
            vec![
                UnifiedEvent::Text {
                    text: "fresh".into()
                },
                UnifiedEvent::ToolCall {
                    name: "get_weather".into(),
                    arguments: serde_json::json!({"city": "NYC"})
                },
            ]
        );
    }
}
