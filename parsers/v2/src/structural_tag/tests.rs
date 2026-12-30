// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde_json::{Value, json};

use crate::Tool;
#[cfg(feature = "harmony")]
use crate::{UnifiedEvent, UnifiedParserExt, assemble, create_unified_parser_for_family};

#[cfg(feature = "harmony")]
use super::builders::HARMONY;
use super::builders::{DEEPSEEK_DSML, DEEPSEEK_DSML_V41, GLM47, KIMI_K2, KIMI_K3, QWEN3_CODER};
use super::test_support::{build, build_context, tools};
use super::{
    ReasoningBoundary, StructuralTagContext, StructuralTagOptions, StructuralTagSchemaMode,
    StructuralTagToolChoice,
};

fn empty_qwen_tool() -> Tool {
    Tool {
        name: "get_server_time".to_string(),
        description: None,
        parameters: json!({
            "type": "object", "properties": {}, "required": [], "additionalProperties": false
        }),
        // Dynamo normalizes an omitted strict field to true before calling v2.
        strict: Some(true),
    }
}

fn qwen_call_tag(tag: &Value) -> &Value {
    let format = &tag["format"];
    if format["type"] == "tag" {
        format
    } else {
        &format["tags"][0]
    }
}

fn qwen_argument_content(call: &Value) -> &Value {
    if call["end"] == "" && call["content"]["type"] == "or" {
        &call["content"]["elements"][1]["elements"][0]
    } else {
        &call["content"]
    }
}

#[test]
fn qwen_native_empty_call_has_no_blank_line_and_preserves_strict_false() {
    let native = "<tool_call>\n<function=get_server_time>\n</function>\n</tool_call>";
    for strict in [None, Some(true), Some(false)] {
        let mut tool = empty_qwen_tool();
        tool.strict = strict;
        for choice in [
            StructuralTagToolChoice::Auto,
            StructuralTagToolChoice::Required,
            StructuralTagToolChoice::Named("get_server_time"),
        ] {
            let tag = QWEN3_CODER
                .build_with_options(
                    &StructuralTagContext {
                        tool_choice: choice,
                        tools: std::slice::from_ref(&tool),
                        parallel_tool_calls: Some(false),
                        schema_mode: StructuralTagSchemaMode::Auto,
                        structured_output_schema: None,
                        starts_in_reasoning: false,
                    },
                    &StructuralTagOptions::default(),
                )
                .unwrap()
                .unwrap();
            let call = qwen_call_tag(&tag);
            assert_eq!(
                format!(
                    "{}{}",
                    call["begin"].as_str().unwrap(),
                    call["content"]["elements"][0]["value"].as_str().unwrap()
                ),
                native,
            );
            // v2 receives omitted-strict normalization from its caller; its
            // standalone policy treats None as non-strict. Preserve that too.
            if strict != Some(true) {
                assert_eq!(qwen_argument_content(call)["json_schema"], json!(true));
            } else {
                assert_eq!(
                    *qwen_argument_content(call),
                    json!({"type": "const_string", "value": ""})
                );
            }
        }
    }
}

#[test]
fn qwen_empty_tool_has_exact_empty_body() {
    for omit_required in [false, true] {
        let mut tool = empty_qwen_tool();
        if omit_required {
            tool.parameters.as_object_mut().unwrap().remove("required");
        }
        for choice in [
            StructuralTagToolChoice::Auto,
            StructuralTagToolChoice::Named("get_server_time"),
        ] {
            let tag = QWEN3_CODER
                .build_with_options(
                    &StructuralTagContext {
                        tool_choice: choice,
                        tools: std::slice::from_ref(&tool),
                        parallel_tool_calls: Some(false),
                        schema_mode: StructuralTagSchemaMode::Auto,
                        structured_output_schema: None,
                        starts_in_reasoning: false,
                    },
                    &StructuralTagOptions {
                        tool_arguments_any_order: true,
                        ..Default::default()
                    },
                )
                .unwrap()
                .unwrap();
            assert_eq!(
                *qwen_argument_content(qwen_call_tag(&tag)),
                json!({"type": "const_string", "value": ""}),
                "{choice:?}, omit_required={omit_required}"
            );
        }
    }
}

#[test]
fn qwen_empty_tool_preserves_other_constraints() {
    let mut tool = empty_qwen_tool();
    for schema in [
        json!({"type": "object", "properties": {"utc": {"type": "boolean"}}, "additionalProperties": false}),
        json!({"type": "object", "properties": {}}),
        json!({"type": "object", "properties": {}, "additionalProperties": true}),
        json!({"type": "object", "properties": {}, "additionalProperties": false, "minProperties": 1}),
        json!({"type": "object", "properties": {}, "additionalProperties": false, "$id": "https://example.com/tool"}),
        json!({"type": "object", "properties": {}, "additionalProperties": false, "required": ["missing"]}),
    ] {
        tool.parameters = schema.clone();
        let tag = QWEN3_CODER
            .build_with_options(
                &StructuralTagContext {
                    tool_choice: StructuralTagToolChoice::Named("get_server_time"),
                    tools: std::slice::from_ref(&tool),
                    parallel_tool_calls: None,
                    schema_mode: StructuralTagSchemaMode::Auto,
                    structured_output_schema: None,
                    starts_in_reasoning: false,
                },
                &StructuralTagOptions {
                    tool_arguments_any_order: true,
                    ..Default::default()
                },
            )
            .unwrap()
            .unwrap();
        let mut schema = schema;
        if schema.get("additionalProperties") == Some(&json!(true)) {
            schema["propertyNames"] = json!({
                "pattern": r#"^[^<>"'\s]([^<>\r\n]*[^<>"'\s])?$"#
            });
        }
        assert_eq!(
            *qwen_argument_content(qwen_call_tag(&tag)),
            json!({"type": "json_schema", "json_schema": schema, "style": "qwen_xml", "any_order": true})
        );
    }
}

#[test]
fn qwen_empty_tool_preserves_strict_policy_and_other_formats() {
    let mut tool = empty_qwen_tool();
    for (schema_mode, strict) in [
        (StructuralTagSchemaMode::Auto, None),
        (StructuralTagSchemaMode::Auto, Some(false)),
        // Global strict overrides the tool's explicit opt-out.
        (StructuralTagSchemaMode::Strict, Some(false)),
    ] {
        tool.strict = strict;
        let tag = build(
            &QWEN3_CODER,
            StructuralTagToolChoice::Named("get_server_time"),
            std::slice::from_ref(&tool),
            None,
            schema_mode,
            false,
        );
        let expected = if schema_mode == StructuralTagSchemaMode::Strict {
            json!({"type": "const_string", "value": ""})
        } else {
            json!({"type": "json_schema", "json_schema": true, "style": "qwen_xml"})
        };
        assert_eq!(
            *qwen_argument_content(qwen_call_tag(&tag)),
            expected,
            "{schema_mode:?}, strict={strict:?}"
        );
    }
    tool.strict = Some(true);
    let tag = build(
        &GLM47,
        StructuralTagToolChoice::Named("get_server_time"),
        std::slice::from_ref(&tool),
        None,
        StructuralTagSchemaMode::Auto,
        false,
    );
    assert_eq!(
        tag["format"]["content"],
        json!({"type": "json_schema", "json_schema": tool.parameters, "style": "glm_xml"})
    );
}

fn build_with_structured_output(
    builder: &super::StructuralTagBuilder,
    tool_choice: StructuralTagToolChoice<'_>,
    tools: &[Tool],
    parallel_tool_calls: Option<bool>,
    starts_in_reasoning: bool,
    schema: &Value,
) -> Value {
    build_context(
        builder,
        &StructuralTagContext {
            tool_choice,
            tools,
            parallel_tool_calls,
            schema_mode: StructuralTagSchemaMode::Auto,
            structured_output_schema: Some(schema),
            starts_in_reasoning,
        },
    )
}

// Response-format requests have no tools in dynamo#16787; parser-output
// fixtures cannot exercise the grammar that constrains generation beforehand.
#[cfg(feature = "harmony")]
#[test]
fn harmony_response_format_constrains_final_without_constraining_analysis() {
    let schemas = [
        json!({"type": "object"}),
        json!({
            "type": "object",
            "properties": {
                "location": {"type": "string", "enum": ["London", "New York"]},
                "temperature": {"type": "number"},
                "conditions": {"type": "string"}
            },
            "required": ["location", "temperature", "conditions"]
        }),
    ];
    let offered_tools = tools();
    for schema in schemas {
        for choice in [StructuralTagToolChoice::Auto, StructuralTagToolChoice::None] {
            for tools in [&[][..], &offered_tools[..]] {
                for starts_in_reasoning in [false, true] {
                    let actual = build_with_structured_output(
                        &HARMONY,
                        choice,
                        tools,
                        None,
                        starts_in_reasoning,
                        &schema,
                    );
                    let format = if starts_in_reasoning {
                        post_reasoning_format(
                            &actual["format"],
                            "harmony",
                            Some("<|start|>assistant"),
                        )
                    } else {
                        &actual["format"]["elements"][1]
                    };
                    if choice == StructuralTagToolChoice::None || tools.is_empty() {
                        assert_eq!(format["type"], "tag");
                        assert_eq!(format["begin"], "<|channel|>final<|message|>");
                        assert_eq!(format["end"], "");
                        assert_eq!(
                            format["content"],
                            json!({"type":"json_schema", "json_schema":schema, "style":"json", "max_whitespace_cnt":16})
                        );
                        continue;
                    }
                    assert_eq!(format["type"], "triggered_tags");
                    assert_eq!(format["at_least_one"], false);
                    assert!(
                        format["triggers"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .any(|trigger| trigger == "<|channel|>final")
                    );
                    let tags = format["tags"].as_array().unwrap();
                    let final_tag = tags
                        .iter()
                        .find(|tag| tag["begin"] == "<|channel|>final<|message|>")
                        .unwrap();
                    assert_eq!(final_tag["end"], "");
                    assert_eq!(
                        final_tag["content"],
                        json!({"type":"json_schema", "json_schema":schema, "style":"json", "max_whitespace_cnt":16})
                    );
                    assert_eq!(
                        tags.len(),
                        if choice == StructuralTagToolChoice::Auto {
                            tools.len() + 1
                        } else {
                            1
                        }
                    );
                }
            }
        }
    }
}

#[cfg(feature = "harmony")]
#[test]
fn harmony_structured_output_preserves_tool_policy_and_external_boundary() {
    let tools = tools();
    let schema = json!({"type": "object"});
    for parallel in [None, Some(false), Some(true)] {
        for choice in [
            StructuralTagToolChoice::Required,
            StructuralTagToolChoice::Named("get_weather"),
        ] {
            for starts_in_reasoning in [false, true] {
                assert_eq!(
                    build_with_structured_output(
                        &HARMONY,
                        choice,
                        &tools,
                        parallel,
                        starts_in_reasoning,
                        &schema
                    ),
                    build(
                        &HARMONY,
                        choice,
                        &tools,
                        parallel,
                        StructuralTagSchemaMode::Auto,
                        starts_in_reasoning
                    ),
                );
            }
        }
        let context = StructuralTagContext {
            tool_choice: StructuralTagToolChoice::Auto,
            tools: &tools,
            parallel_tool_calls: parallel,
            schema_mode: StructuralTagSchemaMode::Strict,
            structured_output_schema: Some(&schema),
            starts_in_reasoning: true,
        };
        let tag = HARMONY
            .build_with_options(
                &context,
                &StructuralTagOptions {
                    reasoning_boundary: ReasoningBoundary::External,
                    tool_arguments_any_order: true,
                    ..Default::default()
                },
            )
            .unwrap()
            .unwrap();
        assert_eq!(tag["format"]["type"], "triggered_tags");
        assert_eq!(tag["format"]["stop_after_first"], parallel == Some(false));
        for tool_tag in tag["format"]["tags"].as_array().unwrap().iter().skip(1) {
            assert_eq!(tool_tag["content"]["any_order"], true);
        }
        assert!(
            tag["format"]["tags"][0]["content"]
                .get("any_order")
                .is_none()
        );
    }
}

#[test]
fn schema_only_requests_keep_other_family_response_formats() {
    let schema = json!({"type":"object"});
    for builder in [&QWEN3_CODER, &DEEPSEEK_DSML, &DEEPSEEK_DSML_V41, &GLM47] {
        for choice in [StructuralTagToolChoice::Auto, StructuralTagToolChoice::None] {
            let actual = build_with_structured_output(builder, choice, &[], None, false, &schema);
            assert_eq!(
                actual["format"],
                json!({"type":"json_schema", "json_schema":schema, "style":"json"})
            );
        }
    }
}

#[cfg(feature = "harmony")]
#[test]
fn harmony_response_schema_envelope_round_trips_without_marker_leakage() {
    let schema = json!({"type": "object"});
    let tag = build_with_structured_output(
        &HARMONY,
        StructuralTagToolChoice::None,
        &[],
        None,
        false,
        &schema,
    );
    let final_tag = &tag["format"]["elements"][1];
    let body = r#"{"location":"London","temperature":12,"conditions":"cloudy"}"#;
    // The engine supplies the stop marker after the grammar has completed.
    let input = format!(
        "{}checking météo🙂<|end|><|start|>assistant{}{}{}",
        concat!("<|channel|>", "ana", "lysis<|message|>"),
        final_tag["begin"].as_str().unwrap(),
        body,
        "<|return|>",
    );
    let expected = vec![
        UnifiedEvent::Reasoning {
            text: "checking météo🙂".to_string(),
        },
        UnifiedEvent::Text {
            text: body.to_string(),
        },
    ];
    for split in input
        .char_indices()
        .map(|(index, _)| index)
        .chain(std::iter::once(input.len()))
    {
        let mut parser = create_unified_parser_for_family("gpt_oss", &[]).unwrap();
        parser.initialize(&[]).unwrap();
        let mut actual = parser.push(&input[..split]).unwrap();
        actual.extend(parser.push(&input[split..]).unwrap());
        actual.extend(parser.finish().unwrap().events);
        assert_eq!(assemble(&actual), expected, "split at {split}");
    }
}

#[cfg(feature = "harmony")]
#[test]
fn harmony_forced_calls_allow_optional_reasoning_before_stop_free_json() {
    let tools = tools();
    for choice in [
        StructuralTagToolChoice::Required,
        StructuralTagToolChoice::Named("get_weather"),
    ] {
        let actual = build(
            &HARMONY,
            choice,
            &tools,
            Some(false),
            StructuralTagSchemaMode::Strict,
            false,
        );
        let elements = actual["format"]["elements"].as_array().unwrap();
        assert_eq!(elements[0]["type"], "or");
        assert_eq!(
            elements[0]["elements"][0],
            json!({"type":"const_string","value":""})
        );
        let reasoning = &elements[0]["elements"][1]["elements"];
        assert_eq!(reasoning[0]["begin"], "<|channel|>analysis<|message|>");
        assert_eq!(reasoning[0]["end"], "<|end|>");
        assert_eq!(reasoning[1]["value"], "<|start|>assistant");
        let tags = if matches!(choice, StructuralTagToolChoice::Named(_)) {
            assert_eq!(elements[1]["type"], "tag");
            vec![&elements[1]]
        } else {
            assert_eq!(elements[1]["stop_after_first"], true);
            elements[1]["tags"].as_array().unwrap().iter().collect()
        };
        assert!(tags.iter().all(|tag| tag["end"] == ""));
        assert!(
            tags.iter()
                .all(|tag| tag["content"]["type"] == "json_schema")
        );
        assert_eq!(
            tags.len(),
            if matches!(choice, StructuralTagToolChoice::Required) {
                2
            } else {
                1
            }
        );
    }
}

fn call_sequence(format: &Value) -> &Value {
    match format["type"].as_str() {
        Some("tags_with_separator") => format,
        Some("tag") if format["content"]["type"] == "tags_with_separator" => &format["content"],
        other => panic!("expected a tool-calls-only sequence, got {other:?}"),
    }
}

fn post_reasoning_format<'a>(
    format: &'a Value,
    family: &str,
    reasoning_suffix: Option<&str>,
) -> &'a Value {
    let elements = format["elements"]
        .as_array()
        .unwrap_or_else(|| panic!("{family} should build a reasoning sequence"));
    if let Some(reasoning_suffix) = reasoning_suffix {
        assert_eq!(elements[1]["type"], "const_string", "{family}");
        assert_eq!(elements[1]["value"], reasoning_suffix, "{family}");
    }
    elements
        .last()
        .unwrap_or_else(|| panic!("{family} reasoning sequence should have a suffix"))
}

#[test]
fn common_builder_closes_prompt_opened_reasoning_before_tool_output() {
    let tools = tools();
    for (family, builder, tool_call_exclude, required_prefix, reasoning_suffix) in [
        (
            "qwen3_coder",
            &QWEN3_CODER,
            "<tool_call>",
            None,
            Some("\n\n"),
        ),
        (
            "deepseek_v4",
            &DEEPSEEK_DSML,
            "<｜DSML｜tool_calls>",
            Some("\n\n"),
            None,
        ),
        (
            "deepseek_v41",
            &DEEPSEEK_DSML_V41,
            "<｜DSML｜ calls>",
            Some("\n\n"),
            None,
        ),
        ("glm47", &GLM47, "<tool_call>", None, None),
    ] {
        for tool_choice in [
            StructuralTagToolChoice::Required,
            StructuralTagToolChoice::Named("get_weather"),
        ] {
            let actual = build(
                builder,
                tool_choice,
                &tools,
                None,
                StructuralTagSchemaMode::Auto,
                true,
            );

            assert_eq!(actual["format"]["type"], "sequence", "{family}");
            assert_eq!(actual["format"]["elements"][0]["type"], "tag", "{family}");
            assert_eq!(
                actual["format"]["elements"][0]["content"]["type"], "any_text",
                "{family}"
            );
            assert!(
                actual["format"]["elements"][0]["content"]["excludes"]
                    .as_array()
                    .is_some_and(|excludes| excludes
                        .iter()
                        .any(|exclude| exclude == tool_call_exclude)),
                "{family} reasoning must exclude {tool_call_exclude}"
            );
            assert_eq!(
                actual["format"]["elements"][0]["end"], "</think>",
                "{family}"
            );
            let output = post_reasoning_format(&actual["format"], family, reasoning_suffix);
            match (tool_choice, required_prefix) {
                (StructuralTagToolChoice::Required, Some(prefix)) => {
                    assert_eq!(output["type"], "sequence", "{family}");
                    assert_eq!(output["elements"][0]["value"], prefix, "{family}");
                    assert_eq!(output["elements"][1]["type"], "triggered_tags", "{family}");
                }
                (StructuralTagToolChoice::Required, None) => {
                    assert_eq!(output["type"], "triggered_tags", "{family}");
                }
                (StructuralTagToolChoice::Named(_), _) => {
                    assert_eq!(output["type"], "tag", "{family}");
                }
                _ => unreachable!(),
            }
        }
    }
}

#[test]
fn auto_closes_prompt_opened_reasoning_before_triggered_dispatch() {
    let tools = tools();
    for (family, builder, tool_call_exclude, reasoning_suffix) in [
        ("qwen3_coder", &QWEN3_CODER, "<tool_call>", Some("\n\n")),
        ("deepseek_v4", &DEEPSEEK_DSML, "<｜DSML｜tool_calls>", None),
        ("deepseek_v41", &DEEPSEEK_DSML_V41, "<｜DSML｜ calls>", None),
        ("glm47", &GLM47, "<tool_call>", None),
    ] {
        let actual = build(
            builder,
            StructuralTagToolChoice::Auto,
            &tools,
            None,
            StructuralTagSchemaMode::Auto,
            true,
        );

        assert_eq!(actual["format"]["type"], "sequence", "{family}");
        assert_eq!(actual["format"]["elements"][0]["end"], "</think>");
        assert!(
            actual["format"]["elements"][0]["content"]["excludes"]
                .as_array()
                .is_some_and(|excludes| excludes
                    .iter()
                    .any(|exclude| exclude == tool_call_exclude)),
            "{family} reasoning must exclude {tool_call_exclude}"
        );
        assert_eq!(
            post_reasoning_format(&actual["format"], family, reasoning_suffix)["type"],
            "triggered_tags",
            "{family}"
        );
    }
}

#[test]
fn auto_with_structured_output_offers_tool_calls_only_or_schema_constrained_response() {
    let tools = tools();
    let schema = serde_json::json!({
        "type": "object",
        "properties": {"response": {"type": "string"}},
        "required": ["response"]
    });

    for (family, builder) in [
        ("qwen3_coder", &QWEN3_CODER),
        ("deepseek_v4", &DEEPSEEK_DSML),
        ("deepseek_v41", &DEEPSEEK_DSML_V41),
        ("glm47", &GLM47),
    ] {
        let actual = build_with_structured_output(
            builder,
            StructuralTagToolChoice::Auto,
            &tools,
            None,
            false,
            &schema,
        );

        assert_eq!(actual["format"]["type"], "or", "{family}");
        let calls = &actual["format"]["elements"][0];
        let sequence = call_sequence(calls);
        assert_eq!(sequence["at_least_one"], true, "{family}");
        assert_eq!(sequence["stop_after_first"], false, "{family}");
        assert_eq!(
            actual["format"]["elements"][1],
            serde_json::json!({
                "type": "json_schema",
                "json_schema": schema,
                "style": "json"
            }),
            "{family}"
        );
    }
}

#[test]
fn auto_with_structured_output_honors_single_call_limit() {
    let tools = tools();
    let schema = serde_json::json!({"type": "object"});

    for (family, builder) in [
        ("qwen3_coder", &QWEN3_CODER),
        ("deepseek_v4", &DEEPSEEK_DSML),
        ("deepseek_v41", &DEEPSEEK_DSML_V41),
        ("glm47", &GLM47),
    ] {
        let actual = build_with_structured_output(
            builder,
            StructuralTagToolChoice::Auto,
            &tools,
            Some(false),
            false,
            &schema,
        );
        let calls = &actual["format"]["elements"][0];

        assert_eq!(call_sequence(calls)["stop_after_first"], true, "{family}");
    }
}

#[test]
fn auto_with_structured_output_closes_prompt_opened_reasoning_before_choice() {
    let tools = tools();
    let schema = serde_json::json!({"type": "object"});

    for (family, builder, reasoning_suffix) in [
        ("qwen3_coder", &QWEN3_CODER, Some("\n\n")),
        ("deepseek_v4", &DEEPSEEK_DSML, None),
        ("deepseek_v41", &DEEPSEEK_DSML_V41, None),
        ("glm47", &GLM47, None),
    ] {
        let actual = build_with_structured_output(
            builder,
            StructuralTagToolChoice::Auto,
            &tools,
            None,
            true,
            &schema,
        );

        assert_eq!(actual["format"]["type"], "sequence", "{family}");
        assert_eq!(actual["format"]["elements"][0]["end"], "</think>");
        assert_eq!(
            post_reasoning_format(&actual["format"], family, reasoning_suffix)["type"],
            "or"
        );
    }
}

#[test]
fn external_reasoning_boundary_builds_only_the_post_reasoning_suffix() {
    let tools = tools();
    for (family, builder) in [
        ("qwen3_coder", &QWEN3_CODER),
        ("deepseek_v4", &DEEPSEEK_DSML),
        ("deepseek_v41", &DEEPSEEK_DSML_V41),
        ("glm47", &GLM47),
    ] {
        let actual = builder
            .build_with_options(
                &StructuralTagContext {
                    tool_choice: StructuralTagToolChoice::Auto,
                    tools: &tools,
                    parallel_tool_calls: None,
                    schema_mode: StructuralTagSchemaMode::Auto,
                    structured_output_schema: None,
                    starts_in_reasoning: true,
                },
                &StructuralTagOptions {
                    reasoning_boundary: ReasoningBoundary::External,
                    ..Default::default()
                },
            )
            .unwrap_or_else(|error| panic!("{family} should build: {error}"))
            .unwrap_or_else(|| panic!("{family} should need a structural tag"));

        assert_eq!(actual["format"]["type"], "triggered_tags", "{family}");
    }
}

#[test]
fn any_order_override_applies_only_to_tool_arguments() {
    let tools = tools();
    let schema = serde_json::json!({
        "type": "object",
        "properties": {"response": {"type": "string"}},
        "required": ["response"]
    });
    let actual = QWEN3_CODER
        .build_with_options(
            &StructuralTagContext {
                tool_choice: StructuralTagToolChoice::Auto,
                tools: &tools,
                parallel_tool_calls: None,
                schema_mode: StructuralTagSchemaMode::Strict,
                structured_output_schema: Some(&schema),
                starts_in_reasoning: false,
            },
            &StructuralTagOptions {
                tool_arguments_any_order: true,
                ..Default::default()
            },
        )
        .expect("structural tag should build")
        .expect("request should need a structural tag");

    let elements = actual["format"]["elements"]
        .as_array()
        .expect("auto with structured output should build an alternation");
    let tool_tags = call_sequence(&elements[0])["tags"]
        .as_array()
        .expect("Qwen tool branch should contain tool tags");
    assert!(
        tool_tags
            .iter()
            .all(|tag| tag["content"]["any_order"] == true)
    );
    assert!(elements[1].get("any_order").is_none());
}

#[test]
fn required_and_named_choices_do_not_offer_final_response_branch() {
    let tools = tools();
    let schema = serde_json::json!({"type": "object"});

    for (family, builder) in [
        ("qwen3_coder", &QWEN3_CODER),
        ("deepseek_v4", &DEEPSEEK_DSML),
        ("deepseek_v41", &DEEPSEEK_DSML_V41),
        ("glm47", &GLM47),
    ] {
        for tool_choice in [
            StructuralTagToolChoice::Required,
            StructuralTagToolChoice::Named("get_weather"),
        ] {
            let actual =
                build_with_structured_output(builder, tool_choice, &tools, None, false, &schema);

            assert_ne!(actual["format"]["type"], "or", "{family}");
        }
    }
}

#[test]
fn auto_with_empty_tools_needs_no_structural_tag() {
    for (family, builder) in [
        ("qwen3_coder", &QWEN3_CODER),
        ("deepseek_v4", &DEEPSEEK_DSML),
        ("deepseek_v41", &DEEPSEEK_DSML_V41),
        ("glm47", &GLM47),
    ] {
        let result = builder
            .build(&StructuralTagContext {
                tool_choice: StructuralTagToolChoice::Auto,
                tools: &[],
                parallel_tool_calls: None,
                schema_mode: StructuralTagSchemaMode::Auto,
                structured_output_schema: None,
                starts_in_reasoning: false,
            })
            .unwrap_or_else(|error| panic!("{family} should build: {error}"));

        assert!(result.is_none(), "{family}");
    }
}

#[test]
fn strict_schema_mode_enforces_non_strict_tool_schema() {
    let tools = tools();
    let actual = build(
        &QWEN3_CODER,
        StructuralTagToolChoice::Named("add_numbers"),
        &tools,
        None,
        StructuralTagSchemaMode::Strict,
        false,
    );

    assert_eq!(
        actual["format"]["content"]["json_schema"],
        tools[0].parameters
    );
}

/// ai-dynamo/dynamo#17661: a JSON-pointer-escaped `$ref` target reaches the
/// grammar backend in the literal spelling it resolves, on every builder.
fn escaped_ref_tool() -> Tool {
    Tool {
        name: "select_model".to_string(),
        description: None,
        parameters: json!({
            "type": "object",
            "properties": {"model_name": {"$ref": "#/$defs/registry~1Model~0v1%20name"}},
            "$defs": {"registry/Model~v1 name": {"type": "string"}},
            "required": ["model_name"],
        }),
        strict: Some(true),
    }
}

#[test]
fn escaped_local_ref_targets_are_canonicalized_in_every_builder() {
    let tools = [escaped_ref_tool()];
    let actual = build(
        &QWEN3_CODER,
        StructuralTagToolChoice::Named("select_model"),
        &tools,
        None,
        StructuralTagSchemaMode::Auto,
        false,
    );
    assert_eq!(
        actual["format"]["content"]["json_schema"],
        json!({
            "type": "object",
            "properties": {"model_name": {"$ref": "#/$defs/registry_Model_v1_name"}},
            "$defs": {"registry_Model_v1_name": {"type": "string"}},
            "required": ["model_name"],
        })
    );

    // Builders that embed a JSON schema must carry the renamed definition and
    // its reference; Kimi K3 resolves the reference into a typed XTML argument.
    let canonical_ref = json!("#/$defs/registry_Model_v1_name");
    for builder in [
        &GLM47,
        &DEEPSEEK_DSML,
        #[cfg(feature = "harmony")]
        &HARMONY,
        &KIMI_K2,
    ] {
        let tag = build(
            builder,
            StructuralTagToolChoice::Required,
            &tools,
            None,
            StructuralTagSchemaMode::Auto,
            false,
        );
        let schemas = embedded_json_schemas(&tag);
        assert!(!schemas.is_empty(), "no json_schema in {tag}");
        for schema in schemas {
            assert_eq!(
                schema["$defs"]["registry_Model_v1_name"],
                json!({"type": "string"}),
                "{tag}"
            );
            assert_eq!(
                schema["properties"]["model_name"]["$ref"], canonical_ref,
                "{tag}"
            );
        }
        assert!(!tag.to_string().contains("registry~1Model"), "{tag}");
    }
    let k3 = build(
        &KIMI_K3,
        StructuralTagToolChoice::Required,
        &tools,
        None,
        StructuralTagSchemaMode::Auto,
        false,
    )
    .to_string();
    assert!(k3.contains(r#"key=\"model_name\" type=\"string\""#), "{k3}");
    assert!(!k3.contains("registry~1Model"), "{k3}");
}

#[test]
fn kimi_k3_receives_escaped_pointers_intact_and_canonicalizes_what_it_forwards() {
    // PR #516 review: K3 percent-decodes `#/properties/a%25b` itself; handing it
    // the pre-decoded `#/properties/a%b` broke its string resolution. The object
    // argument it forwards as JSON still carries the backend spelling.
    let tools = [Tool {
        name: "pick".to_string(),
        description: None,
        parameters: json!({
            "type": "object",
            "properties": {
                "a%b": {"type": "string"},
                "copy": {"$ref": "#/properties/a%25b"},
                "payload": {"$ref": "#/$defs/registry~1Model"}
            },
            "$defs": {"registry/Model": {"type": "object", "properties": {"id": {"type": "integer"}}}},
            "required": ["a%b", "copy", "payload"]
        }),
        strict: Some(true),
    }];
    for choice in [
        StructuralTagToolChoice::Required,
        StructuralTagToolChoice::Auto,
    ] {
        let tag = build(
            &KIMI_K3,
            choice,
            &tools,
            None,
            StructuralTagSchemaMode::Auto,
            false,
        );
        let text = tag.to_string();
        assert_eq!(
            text.matches(r#"key=\"copy\" type=\"string\""#).count(),
            1,
            "{text}"
        );
        let schemas = embedded_json_schemas(&tag);
        assert!(!schemas.is_empty(), "{text}");
        for schema in schemas {
            assert!(schema["$defs"]["registry_Model"].is_object(), "{schema}");
            assert!(!schema.to_string().contains("registry~1Model"), "{schema}");
        }
    }
}

/// Every `json_schema` value embedded anywhere in a structural tag.
fn embedded_json_schemas(tag: &Value) -> Vec<&Value> {
    let mut found = Vec::new();
    let mut stack = vec![tag];
    while let Some(node) = stack.pop() {
        match node {
            Value::Object(map) => {
                if let Some(schema) = map.get("json_schema") {
                    found.push(schema);
                }
                stack.extend(map.values());
            }
            Value::Array(items) => stack.extend(items),
            _ => {}
        }
    }
    found
}

#[test]
fn null_parameters_remain_unconstrained_even_in_strict_mode() {
    let tools = [Tool {
        name: "no_schema".to_string(),
        description: None,
        parameters: Value::Null,
        strict: Some(true),
    }];
    let actual = build(
        &QWEN3_CODER,
        StructuralTagToolChoice::Named("no_schema"),
        &tools,
        None,
        StructuralTagSchemaMode::Strict,
        false,
    );

    assert_eq!(
        qwen_argument_content(&actual["format"])["json_schema"],
        true
    );
}

#[test]
fn invalid_required_and_named_requests_fail() {
    let required = StructuralTagContext {
        tool_choice: StructuralTagToolChoice::Required,
        tools: &[],
        parallel_tool_calls: None,
        schema_mode: StructuralTagSchemaMode::Auto,
        structured_output_schema: None,
        starts_in_reasoning: false,
    };
    assert!(QWEN3_CODER.build(&required).is_err());

    let tools = tools();
    let named = StructuralTagContext {
        tool_choice: StructuralTagToolChoice::Named("missing"),
        tools: &tools,
        parallel_tool_calls: None,
        schema_mode: StructuralTagSchemaMode::Auto,
        structured_output_schema: None,
        starts_in_reasoning: false,
    };
    assert!(QWEN3_CODER.build(&named).is_err());
}

fn json_schema_formats(value: &Value) -> Vec<&Value> {
    fn visit<'a>(value: &'a Value, result: &mut Vec<&'a Value>) {
        match value {
            Value::Object(fields) => {
                if fields.get("type") == Some(&json!("json_schema")) {
                    result.push(value);
                }
                for child in fields.values() {
                    visit(child, result);
                }
            }
            Value::Array(children) => {
                for child in children {
                    visit(child, result);
                }
            }
            _ => {}
        }
    }
    let mut result = Vec::new();
    visit(value, &mut result);
    result
}

#[test]
fn v41_argument_exclusion_is_scoped_and_honors_the_opt_out() {
    let tools = tools();
    let response_schema = json!({"type": "string", "const": "literal </｜ marker"});
    for (family, builder) in [
        ("deepseek_v41", &DEEPSEEK_DSML_V41),
        ("deepseek_v4", &DEEPSEEK_DSML),
        ("qwen3_coder", &QWEN3_CODER),
        ("glm47", &GLM47),
    ] {
        for choice in [
            StructuralTagToolChoice::Auto,
            StructuralTagToolChoice::Required,
            StructuralTagToolChoice::Named("get_weather"),
        ] {
            for exclude_special_tokens in [None, Some(true), Some(false)] {
                for starts_in_reasoning in [false, true] {
                    let tag = builder
                        .build_with_options(
                            &StructuralTagContext {
                                tools: &tools,
                                tool_choice: choice,
                                parallel_tool_calls: Some(false),
                                schema_mode: StructuralTagSchemaMode::Strict,
                                structured_output_schema: Some(&response_schema),
                                starts_in_reasoning,
                            },
                            &StructuralTagOptions {
                                exclude_special_tokens,
                                ..Default::default()
                            },
                        )
                        .unwrap()
                        .unwrap();
                    let schemas = json_schema_formats(&tag);
                    assert!(!schemas.is_empty(), "{family}: {tag}");
                    for schema in schemas {
                        let guarded = family == "deepseek_v41"
                            && exclude_special_tokens != Some(false)
                            && schema["style"] == "deepseek_v4_1_xml";
                        if guarded {
                            assert_eq!(schema["excludes"], json!(["</｜"]));
                        } else {
                            assert!(schema.get("excludes").is_none(), "{family}: {schema}");
                        }
                        if schema["style"] == "json" {
                            assert_eq!(schema["json_schema"], response_schema);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn v41_argument_exclusion_skips_length_bounded_schemas() {
    let excludes = |parameters: Value| {
        let tool = Tool {
            name: "reply".to_string(),
            description: None,
            strict: Some(true),
            parameters,
        };
        let tag = DEEPSEEK_DSML_V41
            .build_with_options(
                &StructuralTagContext {
                    tools: std::slice::from_ref(&tool),
                    tool_choice: StructuralTagToolChoice::Named("reply"),
                    parallel_tool_calls: Some(false),
                    schema_mode: StructuralTagSchemaMode::Strict,
                    structured_output_schema: None,
                    starts_in_reasoning: false,
                },
                &StructuralTagOptions::default(),
            )
            .unwrap()
            .unwrap();
        let schemas = json_schema_formats(&tag);
        assert_eq!(schemas.len(), 1, "{tag}");
        schemas[0].get("excludes").cloned()
    };
    let object = |properties: Value| json!({"type": "object", "properties": properties, "additionalProperties": false});

    assert_eq!(
        excludes(object(json!({"text": {"type": "string"}}))),
        Some(json!(["</｜"]))
    );
    // A property named like the keyword is not a bound.
    assert_eq!(
        excludes(object(json!({"maxLength": {"type": "string"}}))),
        Some(json!(["</｜"]))
    );
    assert_eq!(
        excludes(object(json!({"text": {"type": "string", "maxLength": 80}}))),
        None
    );
    let mut nested = object(json!({"item": {"$ref": "#/$defs/item"}}));
    nested["$defs"] = json!({"item": object(json!({"title": {"type": "string", "minLength": 1}}))});
    assert_eq!(excludes(nested), None);
}

#[test]
fn kimi_k3_standalone_structured_output_wraps_native_response_envelope() {
    let schema = json!({
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": false
    });
    let expected_response = json!({
        "type": "sequence",
        "elements": [
            {
                "type": "optional",
                "content": {
                    "type": "const_string",
                    "value": "<|open|>response<|sep|>"
                }
            },
            {
                "type": "json_schema",
                "json_schema": schema,
                "style": "json"
            },
            {
                "type": "optional",
                "content": {
                    "type": "const_string",
                    "value": "<|close|>response<|sep|>"
                }
            },
            {
                "type": "optional",
                "content": {
                    "type": "const_string",
                    "value": "<|close|>message<|sep|>"
                }
            }
        ]
    });

    let offered_tools = tools();
    let cases = [
        (StructuralTagToolChoice::Auto, &[][..]),
        (StructuralTagToolChoice::None, &[][..]),
        (StructuralTagToolChoice::None, &offered_tools[..]),
    ];

    for (choice, request_tools) in cases {
        let with_thinking =
            build_with_structured_output(&KIMI_K3, choice, request_tools, None, true, &schema);
        assert_eq!(with_thinking["format"]["type"], "sequence");
        let elements = with_thinking["format"]["elements"].as_array().unwrap();
        assert_eq!(elements.len(), 2);
        assert_eq!(elements[0]["type"], "tag");
        assert_eq!(elements[0]["begin"], "");
        assert_eq!(elements[0]["end"], "<|close|>think<|sep|>");
        assert_eq!(elements[0]["content"]["type"], "any_text");
        assert_eq!(elements[1], expected_response);

        let without_thinking =
            build_with_structured_output(&KIMI_K3, choice, request_tools, None, false, &schema);
        assert_eq!(without_thinking["format"], expected_response);

        let external_boundary = KIMI_K3
            .build_with_options(
                &StructuralTagContext {
                    tool_choice: choice,
                    tools: request_tools,
                    parallel_tool_calls: None,
                    schema_mode: StructuralTagSchemaMode::Auto,
                    structured_output_schema: Some(&schema),
                    starts_in_reasoning: true,
                },
                &StructuralTagOptions {
                    reasoning_boundary: ReasoningBoundary::External,
                    tool_arguments_any_order: true,
                    ..Default::default()
                },
            )
            .expect("kimi_k3 external-boundary structured output should build")
            .expect("kimi_k3 standalone structured output should emit a tag");
        assert_eq!(external_boundary["format"], expected_response);
    }
}
