// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_parsers_v2::structural_tag::{
    ReasoningBoundary, StructuralTagContext, StructuralTagOptions, StructuralTagSchemaMode,
    StructuralTagToolChoice,
};
use dynamo_parsers_v2::{Tool, create_tool_parser_for_family, structural_tag_builder_for_family};
use serde_json::{Value, json};

fn tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "weather".into(),
            description: None,
            parameters: json!({
                "type": "object", "properties": {"days": {"type": "integer"}}, "required": ["days"], "additionalProperties": false
            }),
            strict: Some(true),
        },
        Tool {
            name: "other".into(),
            description: None,
            parameters: json!({"type":"object"}),
            strict: None,
        },
    ]
}
fn context(tools: &[Tool]) -> StructuralTagContext<'_> {
    StructuralTagContext {
        tools,
        tool_choice: StructuralTagToolChoice::Auto,
        parallel_tool_calls: None,
        schema_mode: StructuralTagSchemaMode::Auto,
        structured_output_schema: None,
        starts_in_reasoning: false,
    }
}
fn nodes<'a>(value: &'a Value, kind: &str) -> Vec<&'a Value> {
    let mut found = Vec::new();
    if value["type"] == kind {
        found.push(value);
    }
    match value {
        Value::Object(map) => {
            for v in map.values() {
                found.extend(nodes(v, kind));
            }
        }
        Value::Array(array) => {
            for v in array {
                found.extend(nodes(v, kind));
            }
        }
        _ => (),
    }
    found
}

#[test]
fn kimi_request_policy_matrix() {
    let mut tools = tools();
    for family in ["kimi_k2", "kimi_k3"] {
        let builder = structural_tag_builder_for_family(family).unwrap();
        assert!(builder.build(&context(&[])).unwrap().is_none());
        for choice in [
            StructuralTagToolChoice::Required,
            StructuralTagToolChoice::Named("missing"),
        ] {
            let mut ctx = context(&[]);
            ctx.tool_choice = choice;
            assert!(builder.build(&ctx).is_err());
        }
        for choice in [
            StructuralTagToolChoice::Auto,
            StructuralTagToolChoice::Required,
            StructuralTagToolChoice::Named("weather"),
        ] {
            for parallel in [None, Some(false), Some(true)] {
                let mut ctx = context(&tools);
                ctx.tool_choice = choice;
                ctx.parallel_tool_calls = parallel;
                let value = builder.build(&ctx).unwrap().unwrap();
                let sequences = nodes(&value, "tags_with_separator");
                assert_eq!(sequences.len(), 1);
                assert_eq!(
                    sequences[0]["stop_after_first"],
                    parallel == Some(false) || matches!(choice, StructuralTagToolChoice::Named(_))
                );
                assert_eq!(
                    sequences[0]["tags"].as_array().unwrap().len(),
                    if matches!(choice, StructuralTagToolChoice::Named(_)) {
                        1
                    } else {
                        2
                    }
                );
                assert_eq!(sequences[0]["at_least_one"], true);
            }
        }
        // Both generations retain their own defaults. V2 omitted strict is relaxed.
        for strict in [None, Some(false), Some(true)] {
            tools[0].strict = strict;
            for mode in [
                StructuralTagSchemaMode::Auto,
                StructuralTagSchemaMode::Strict,
            ] {
                let mut ctx = context(&tools);
                ctx.tool_choice = StructuralTagToolChoice::Named("weather");
                ctx.schema_mode = mode;
                let value = builder.build(&ctx).unwrap().unwrap();
                let schemas = nodes(&value, "json_schema");
                let enforced = mode == StructuralTagSchemaMode::Strict || strict == Some(true);
                if family == "kimi_k2" {
                    assert_eq!(
                        schemas[0]["json_schema"],
                        if enforced {
                            tools[0].parameters.clone()
                        } else {
                            json!(true)
                        }
                    );
                } else {
                    assert_eq!(!schemas.is_empty(), enforced);
                    if enforced {
                        assert_eq!(schemas[0]["json_schema"]["type"], "integer");
                    }
                }
            }
        }
    }
}

#[test]
fn kimi_reasoning_exclusions_and_argument_order() {
    let tools = tools();
    for (family, close) in [
        ("kimi_k2", "</think>"),
        ("kimi_k3", "<|close|>think<|sep|>"),
    ] {
        let builder = structural_tag_builder_for_family(family).unwrap();
        for choice in [
            StructuralTagToolChoice::Auto,
            StructuralTagToolChoice::Required,
            StructuralTagToolChoice::Named("weather"),
        ] {
            let mut ctx = context(&tools);
            ctx.tool_choice = choice;
            ctx.starts_in_reasoning = true;
            let value = builder.build(&ctx).unwrap().unwrap();
            assert_eq!(value["format"]["elements"][0]["end"], close);
            let external = builder
                .build_with_options(
                    &ctx,
                    &StructuralTagOptions {
                        reasoning_boundary: ReasoningBoundary::External,
                        ..Default::default()
                    },
                )
                .unwrap()
                .unwrap();
            assert_eq!(&value["format"]["elements"][1], &external["format"]);
            let relaxed = builder
                .build_with_options(
                    &ctx,
                    &StructuralTagOptions {
                        exclude_special_tokens: Some(false),
                        tool_arguments_any_order: true,
                        ..Default::default()
                    },
                )
                .unwrap()
                .unwrap();
            assert_eq!(
                relaxed["format"]["elements"][0]["content"]["excludes"],
                json!([])
            );
            for node in nodes(&relaxed, "json_schema") {
                assert_eq!(node["any_order"], true);
            }
        }
        let mut ctx = context(&tools);
        ctx.tool_choice = StructuralTagToolChoice::None;
        let value = builder.build(&ctx).unwrap().unwrap();
        assert!(
            !value["format"]["content"]["excludes"]
                .as_array()
                .unwrap()
                .is_empty()
        );
    }
}

#[test]
fn kimi_structured_response_keeps_schema_and_channel() {
    let tools = tools();
    let schema =
        json!({"type":"object", "properties":{"answer":{"type":"integer"}}, "required":["answer"]});
    for family in ["kimi_k2", "kimi_k3"] {
        let builder = structural_tag_builder_for_family(family).unwrap();
        let mut ctx = context(&tools);
        ctx.structured_output_schema = Some(&schema);
        let value = builder
            .build_with_options(
                &ctx,
                &StructuralTagOptions {
                    tool_arguments_any_order: true,
                    ..Default::default()
                },
            )
            .unwrap()
            .unwrap();
        let alternatives = &value["format"]["elements"];
        let response = &alternatives[1];
        let schemas = nodes(response, "json_schema");
        assert_eq!(schemas.len(), 1);
        assert_eq!(schemas[0]["json_schema"], schema);
        assert!(schemas[0].get("any_order").is_none());
        if family == "kimi_k3" {
            assert_eq!(
                response["elements"][2]["content"]["value"],
                "<|close|>response<|sep|>"
            );
        }
    }
}

fn call(family: &str, tool: &str, value: &str) -> String {
    if family == "kimi_k2" {
        format!(
            "<|tool_calls_section_begin|><|tool_call_begin|>functions.{tool}:0<|tool_call_argument_begin|>{{\"days\":{value}}}<|tool_call_end|><|tool_calls_section_end|>"
        )
    } else {
        format!(
            "<|close|>response<|sep|><|open|>tools<|sep|><|open|>call tool=\"{tool}\" index=\"1\"<|sep|><|open|>argument key=\"days\" type=\"number\"<|sep|>{value}<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|>"
        )
    }
}

/// Set KIMI_GRAMMAR_CASES to export these same cases for the XGrammar guard.
#[test]
fn native_outputs_parse_and_export_grammar_cases() {
    let tools = tools();
    let mut cases = Vec::new();
    for family in ["kimi_k2", "kimi_k3"] {
        let builder = structural_tag_builder_for_family(family).unwrap();
        let valid = call(family, "weather", "2");
        let mut parser = create_tool_parser_for_family(family, &tools).unwrap();
        let parsed = parser.parse_complete(&valid).unwrap().coalesce_calls();
        assert_eq!(parsed.calls.len(), 1, "{family}: {parsed:?}");
        assert_eq!(parsed.calls[0].name.as_deref(), Some("weather"));
        assert_eq!(
            serde_json::from_str::<Value>(&parsed.calls[0].arguments).unwrap(),
            json!({"days":2})
        );
        for choice in [
            StructuralTagToolChoice::Auto,
            StructuralTagToolChoice::Required,
            StructuralTagToolChoice::Named("weather"),
        ] {
            let mut ctx = context(&tools);
            ctx.tool_choice = choice;
            ctx.parallel_tool_calls = Some(false);
            let tag = builder.build(&ctx).unwrap().unwrap();
            let mut accepted = vec![valid.clone()];
            let mut rejected = vec![
                call(family, "missing", "2"),
                call(family, "weather", "false"),
            ];
            let (call_end, section_end, call_begin) = if family == "kimi_k2" {
                (
                    "<|tool_call_end|>",
                    "<|tool_calls_section_end|>",
                    "<|tool_call_begin|>",
                )
            } else {
                (
                    "<|close|>call<|sep|>",
                    "<|close|>tools<|sep|>",
                    "<|open|>call ",
                )
            };
            let first = valid.find(call_begin).unwrap();
            let last = valid.find(call_end).unwrap() + call_end.len();
            let second_call = &valid[first..last];
            let parallel = valid.replace(section_end, &format!("{second_call}{section_end}"));
            rejected.push(parallel.clone());
            if matches!(choice, StructuralTagToolChoice::Named(_)) {
                rejected.push(call(family, "other", "2"));
            }
            let text = if family == "kimi_k2" {
                "hello"
            } else {
                "hello<|close|>response<|sep|>"
            };
            if choice == StructuralTagToolChoice::Auto {
                accepted.push(text.into());
                if family == "kimi_k3" {
                    // Reserve the whole call prefix, even without a trailing space.
                    rejected.push("hello<|open|>call".into());
                }
            } else {
                rejected.push(text.into());
            }
            cases.push(json!({"family":family,"tag":tag,"accepted":accepted,"rejected":rejected}));
            if family == "kimi_k3" {
                let options = StructuralTagOptions {
                    exclude_special_tokens: Some(false),
                    ..Default::default()
                };
                cases.push(json!({"family":family,"tag":builder.build_with_options(&ctx, &options).unwrap().unwrap(),
                    "accepted":accepted,"rejected":rejected}));
            }
            ctx.parallel_tool_calls = Some(true);
            cases.push(json!({"family":family,"tag":builder.build(&ctx).unwrap().unwrap(),
                "accepted": if matches!(choice, StructuralTagToolChoice::Named(_)) { vec![valid.clone()] } else { vec![parallel.clone()] },
                "rejected": if matches!(choice, StructuralTagToolChoice::Named(_)) { vec![parallel] } else { vec![] }}));
            ctx.starts_in_reasoning = true;
            let close = if family == "kimi_k2" {
                "</think>"
            } else {
                "<|close|>think<|sep|>"
            };
            cases.push(json!({"family":family,"tag":builder.build(&ctx).unwrap().unwrap(),
                "accepted":[format!("thinking{close}{valid}")], "rejected":[format!("{valid}{close}")]}));
        }
        let schema = json!({"type":"object","properties":{"answer":{"type":"integer"}},"required":["answer"],"additionalProperties":false});
        let mut ctx = context(&tools);
        ctx.structured_output_schema = Some(&schema);
        let response = |body: &str| {
            if family == "kimi_k2" {
                body.to_owned()
            } else {
                format!("{body}<|close|>response<|sep|>")
            }
        };
        cases.push(json!({"family":family,"tag":builder.build(&ctx).unwrap().unwrap(),"accepted":[valid,response("{\"answer\":2}")],"rejected":[response("{\"answer\":false}")]}));
    }
    cases.extend(k3_argument_order_cases());
    cases.extend(k3_non_empty_required_string_cases());
    if let Some(path) = std::env::var_os("KIMI_GRAMMAR_CASES") {
        std::fs::write(path, serde_json::to_vec_pretty(&cases).unwrap()).unwrap();
    }
}

#[test]
fn k3_optional_exclusions_do_not_disable_tool_dispatch() {
    let tools = tools();
    let builder = structural_tag_builder_for_family("kimi_k3").unwrap();
    let tag = builder
        .build_with_options(
            &context(&tools),
            &StructuralTagOptions {
                exclude_special_tokens: Some(false),
                ..Default::default()
            },
        )
        .unwrap()
        .unwrap();
    let text = nodes(&tag, "any_text");
    assert_eq!(
        text[0]["excludes"],
        json!(["<|open|>tools<|sep|>", "<|open|>call"])
    );
}

fn k3_argument(key: &str, kind: &str, value: &str) -> String {
    format!("<|open|>argument key=\"{key}\" type=\"{kind}\"<|sep|>{value}<|close|>argument<|sep|>")
}

fn k3_call(arguments: &str) -> String {
    format!(
        "<|open|>tools<|sep|><|open|>call tool=\"f\" index=\"1\"<|sep|>{arguments}<|close|>call<|sep|><|close|>tools<|sep|>"
    )
}

fn k3_argument_order_cases() -> Vec<Value> {
    let schema = json!({"type":"object", "properties": {
        "a":{"type":"integer"}, "b":{"type":"integer"},
        "label":{"type":"string", "enum":["ok"]}
    }, "required":["a","b"], "additionalProperties":false});
    let a = k3_argument("a", "number", "1");
    let b = k3_argument("b", "number", "2");
    let label = k3_argument("label", "string", "ok");
    let mut cases = Vec::new();
    for parameters in [
        schema.clone(),
        json!({"$ref":"#/$defs/args", "$defs":{"args":schema}}),
    ] {
        let tools = [Tool {
            name: "f".into(),
            description: None,
            strict: Some(true),
            parameters,
        }];
        // The native parser must produce the same arguments for either tag order.
        for args in [format!("{a}{b}"), format!("{b}{a}")] {
            let parsed = create_tool_parser_for_family("kimi_k3", &tools)
                .unwrap()
                .parse_complete(&k3_call(&args))
                .unwrap()
                .coalesce_calls();
            assert_eq!(
                serde_json::from_str::<Value>(&parsed.calls[0].arguments).unwrap(),
                json!({"a":1,"b":2})
            );
        }
        for choice in [
            StructuralTagToolChoice::Auto,
            StructuralTagToolChoice::Required,
            StructuralTagToolChoice::Named("f"),
        ] {
            for any_order in [false, true] {
                let mut ctx = context(&tools);
                ctx.tool_choice = choice;
                let tag = structural_tag_builder_for_family("kimi_k3")
                    .unwrap()
                    .build_with_options(
                        &ctx,
                        &StructuralTagOptions {
                            tool_arguments_any_order: any_order,
                            ..Default::default()
                        },
                    )
                    .unwrap()
                    .unwrap();
                let mut accepted = vec![
                    k3_call(&format!("{a}{b}")),
                    k3_call(&format!("{a}{b}{label}")),
                ];
                let mut rejected = vec![
                    k3_call(&format!("{}{}", k3_argument("a", "number", "false"), b)),
                    k3_call(&format!("{a}{b}{}", k3_argument("unknown", "number", "3"))),
                    k3_call(&format!(
                        "{a}{b}{}",
                        k3_argument("label", "string", "wrong")
                    )),
                ];
                let reordered = [
                    k3_call(&format!("{b}{a}")),
                    k3_call(&format!("{label}{b}{a}")),
                ];
                if any_order {
                    accepted.extend(reordered);
                    // Match the documented relaxation of presence and uniqueness.
                    accepted.extend([k3_call(&a), k3_call(&format!("{b}{a}{a}"))]);
                } else {
                    rejected.extend(reordered);
                    rejected.extend([k3_call(&a), k3_call(&format!("{b}{a}{a}"))]);
                }
                cases.push(
                    json!({"family":"kimi_k3","tag":tag,"accepted":accepted,"rejected":rejected}),
                );
            }
        }
    }
    cases
}

/// `command` is required and its schema leaves the text unconstrained, `mode` is
/// required with an explicit empty enum value, and `note` is optional.
fn k3_command_tools() -> [Tool; 1] {
    [Tool {
        name: "f".into(),
        description: None,
        strict: Some(true),
        parameters: json!({"type":"object", "properties": {
            "command":{"type":"string"},
            "mode":{"type":"string", "enum":["", "fast"]},
            "note":{"type":"string"}
        }, "required":["command","mode"], "additionalProperties":false}),
    }]
}

fn k3_command_call(command: &str, note: Option<&str>) -> String {
    k3_call(&format!(
        "{}{}{}",
        k3_argument("command", "string", command),
        k3_argument("mode", "string", ""),
        note.map(|note| k3_argument("note", "string", note))
            .unwrap_or_default()
    ))
}

fn non_empty_required_strings() -> StructuralTagOptions {
    StructuralTagOptions {
        non_empty_required_string_arguments: true,
        ..Default::default()
    }
}

fn k3_non_empty_required_string_cases() -> Vec<Value> {
    let tools = k3_command_tools();
    let builder = structural_tag_builder_for_family("kimi_k3").unwrap();
    let non_empty = ["x", "<html>", "<<EOF", "<|im_start|>", "a<"];
    // The native parser returns each value the grammar still accepts unchanged.
    for value in non_empty {
        let parsed = create_tool_parser_for_family("kimi_k3", &tools)
            .unwrap()
            .parse_complete(&k3_command_call(value, None))
            .unwrap()
            .coalesce_calls();
        assert_eq!(
            serde_json::from_str::<Value>(&parsed.calls[0].arguments).unwrap(),
            json!({"command": value, "mode": ""}),
            "{value:?}"
        );
    }
    let mut cases = Vec::new();
    for choice in [
        StructuralTagToolChoice::Auto,
        StructuralTagToolChoice::Required,
        StructuralTagToolChoice::Named("f"),
    ] {
        let mut ctx = context(&tools);
        ctx.tool_choice = choice;
        for options in [
            StructuralTagOptions::default(),
            non_empty_required_strings(),
        ] {
            let tag = builder.build_with_options(&ctx, &options).unwrap().unwrap();
            let mut accepted: Vec<_> = non_empty
                .iter()
                .map(|value| k3_command_call(value, None))
                .collect();
            // An optional argument may stay empty either way.
            accepted.push(k3_command_call("x", Some("")));
            // Empty, or made only of `<` and a partial `<|close|>`.
            let empty = ["", "<", "<|clo"].map(|value| k3_command_call(value, None));
            let rejected = if options.non_empty_required_string_arguments {
                empty.to_vec()
            } else {
                accepted.extend(empty);
                Vec::new()
            };
            cases.push(
                json!({"family":"kimi_k3","tag":tag,"accepted":accepted,"rejected":rejected}),
            );
        }
    }
    cases
}

#[test]
fn k3_non_empty_required_strings_wrap_only_the_unconstrained_required_argument() {
    let tools = k3_command_tools();
    let builder = structural_tag_builder_for_family("kimi_k3").unwrap();
    let ctx = context(&tools);
    let default = builder.build(&ctx).unwrap().unwrap();
    let required = builder
        .build_with_options(&ctx, &non_empty_required_strings())
        .unwrap()
        .unwrap();
    // The option adds one regex, the non-empty prefix of `command`: `mode` has an
    // enum and `note` is optional, so neither changes.
    let is_prefix = |regex: &&Value| regex["pattern"].as_str().unwrap().starts_with("[^<]|<");
    assert_eq!(
        nodes(&default, "regex")
            .into_iter()
            .filter(is_prefix)
            .count(),
        0
    );
    let regexes = nodes(&required, "regex");
    assert_eq!(
        regexes.len(),
        nodes(&default, "regex").len() + 1,
        "{required}"
    );
    assert_eq!(regexes.into_iter().filter(is_prefix).count(), 1);
}

#[test]
fn non_empty_required_string_arguments_is_rejected_outside_k3() {
    let tools = tools();
    for family in ["kimi_k2", "qwen3_coder", "deepseek_v4", "glm47"] {
        // Tool choice `none` must not hide an option the family cannot honor.
        for choice in [StructuralTagToolChoice::Auto, StructuralTagToolChoice::None] {
            let mut ctx = context(&tools);
            ctx.tool_choice = choice;
            let error = structural_tag_builder_for_family(family)
                .unwrap()
                .build_with_options(&ctx, &non_empty_required_strings())
                .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("only supported by the Kimi K3 grammar"),
                "{family}: {error}"
            );
        }
    }
    // Any-order arguments are all optional, so K3 has nothing left to require.
    let error = structural_tag_builder_for_family("kimi_k3")
        .unwrap()
        .build_with_options(
            &context(&tools),
            &StructuralTagOptions {
                tool_arguments_any_order: true,
                ..non_empty_required_strings()
            },
        )
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("cannot be combined with tool_arguments_any_order"),
        "{error}"
    );
}
