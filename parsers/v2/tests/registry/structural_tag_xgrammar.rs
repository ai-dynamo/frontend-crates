// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Executable native structural-tag contracts. Run explicitly with --ignored.
use dynamo_parsers_v2::structural_tag::{
    ReasoningBoundary, StructuralTagContext, StructuralTagOptions, StructuralTagSchemaMode,
    StructuralTagToolChoice,
};
use dynamo_parsers_v2::{
    Tool, UnifiedEvent, UnifiedParserExt, UnifiedParserInit, UnifiedParserStartingState,
    UnifiedToolOutputMode, assemble, create_unified_parser_for_family,
    structural_tag_builder_for_family,
};
use serde_json::{Value, json};
use std::{
    io::Write,
    process::{Command, Stdio},
};

struct Case {
    id: String,
    family: &'static str,
    grammar: Value,
    input: String,
    // None means grammar-negative, not parser-negative.
    expected: Option<Vec<UnifiedEvent>>,
    tools: Vec<Tool>,
    reasoning: bool,
}

fn tools() -> Vec<Tool> {
    ["weather", "other"]
        .into_iter()
        .map(|name| Tool {
            name: name.into(),
            description: None,
            strict: Some(true),
            parameters: json!({"type":"object", "properties":{
            "city":{"type":"string", "enum":["Paris", "東京"]},
            "count":{"type":"integer"}}, "required":["city", "count"],
            "additionalProperties":false}),
        })
        .collect()
}

// Hand-authored native syntax, independent of the grammar AST and parser output.
fn arguments(family: &str, city: &str, count: &str) -> String {
    match family {
        "deepseek_v4" => format!(
            "<｜DSML｜parameter name=\"city\" string=\"true\">{city}</｜DSML｜parameter>\n<｜DSML｜parameter name=\"count\" string=\"false\">{count}</｜DSML｜parameter>\n"
        ),
        "qwen3_coder" => format!(
            "<parameter=city>\n{city}\n</parameter>\n<parameter=count>\n{count}\n</parameter>"
        ),
        "glm47" => format!(
            "<arg_key>city</arg_key><arg_value>{city}</arg_value><arg_key>count</arg_key><arg_value>{count}</arg_value>"
        ),
        _ => unreachable!(),
    }
}

fn call(family: &str, name: &str, args: &str) -> String {
    match family {
        "deepseek_v4" => format!("<｜DSML｜invoke name=\"{name}\">\n{args}</｜DSML｜invoke>\n"),
        "qwen3_coder" => {
            format!("<tool_call>\n<function={name}>\n{args}\n</function>\n</tool_call>")
        }
        "glm47" => format!("<tool_call>{name}{args}</tool_call>"),
        _ => unreachable!(),
    }
}
fn block(family: &str, calls: &[String]) -> String {
    match family {
        "deepseek_v4" => format!(
            "\n\n<｜DSML｜tool_calls>\n{}</｜DSML｜tool_calls>",
            calls.concat()
        ),
        "qwen3_coder" => calls.join("\n"),
        "glm47" => calls.concat(),
        _ => unreachable!(),
    }
}
fn events(family: &str, city: &str, names: &[&str]) -> Vec<UnifiedEvent> {
    let mut result = Vec::new();
    for (index, name) in names.iter().enumerate() {
        if family == "qwen3_coder" && index > 0 {
            result.push(UnifiedEvent::Text { text: "\n".into() });
        }
        result.push(UnifiedEvent::ToolCall {
            name: (*name).into(),
            arguments: json!({"city":city,"count":2}),
        });
    }
    result
}

fn cases() -> Vec<Case> {
    let mut cases = Vec::new();
    for family in ["deepseek_v4", "qwen3_coder", "glm47"] {
        let tools = tools();
        let builder = structural_tag_builder_for_family(family).unwrap();
        let base = StructuralTagContext {
            tool_choice: StructuralTagToolChoice::Required,
            tools: &tools,
            parallel_tool_calls: Some(false),
            schema_mode: StructuralTagSchemaMode::Auto,
            structured_output_schema: None,
            starts_in_reasoning: false,
        };
        let options = StructuralTagOptions::default();
        let one = block(
            family,
            &[call(family, "weather", &arguments(family, "Paris", "2"))],
        );
        let two = block(
            family,
            &[
                call(family, "weather", &arguments(family, "Paris", "2")),
                call(family, "other", &arguments(family, "Paris", "2")),
            ],
        );
        let mut add = |label: &str,
                       context: StructuralTagContext<'_>,
                       options: StructuralTagOptions,
                       input: String,
                       expected: Option<Vec<UnifiedEvent>>| {
            cases.push(Case {
                id: format!("{family}/{label}"),
                family,
                grammar: builder
                    .build_with_options(&context, &options)
                    .unwrap()
                    .expect("constrained request"),
                input,
                expected,
                tools: context.tools.to_vec(),
                reasoning: context.starts_in_reasoning
                    && options.reasoning_boundary == ReasoningBoundary::StructuralTag,
            });
        };
        for (label, choice) in [
            ("required", StructuralTagToolChoice::Required),
            ("named", StructuralTagToolChoice::Named("weather")),
            ("auto", StructuralTagToolChoice::Auto),
        ] {
            let context = StructuralTagContext {
                tool_choice: choice,
                ..base
            };
            add(
                label,
                context,
                options,
                one.clone(),
                Some(events(family, "Paris", &["weather"])),
            );
            add(
                &format!("{label}-truncated"),
                context,
                options,
                one[..one.len() - 1].into(),
                None,
            );
            add(
                &format!("{label}-wrong-name"),
                context,
                options,
                one.replace("weather", "unknown"),
                None,
            );
            add(
                &format!("{label}-parallel-disabled"),
                context,
                options,
                two.clone(),
                None,
            );
        }
        add("required-missing", base, options, String::new(), None);
        add("required-text", base, options, "hello".into(), None);
        add(
            "auto-text",
            StructuralTagContext {
                tool_choice: StructuralTagToolChoice::Auto,
                ..base
            },
            options,
            "hello".into(),
            Some(vec![UnifiedEvent::Text {
                text: "hello".into(),
            }]),
        );
        let none = StructuralTagContext {
            tool_choice: StructuralTagToolChoice::None,
            ..base
        };
        add(
            "none-text",
            none,
            options,
            "hello".into(),
            Some(vec![UnifiedEvent::Text {
                text: "hello".into(),
            }]),
        );
        add("none-call", none, options, one.clone(), None);
        add(
            "parallel",
            StructuralTagContext {
                parallel_tool_calls: Some(true),
                ..base
            },
            options,
            two.clone(),
            Some(events(family, "Paris", &["weather", "other"])),
        );
        add(
            "auto-parallel",
            StructuralTagContext {
                tool_choice: StructuralTagToolChoice::Auto,
                parallel_tool_calls: Some(true),
                ..base
            },
            options,
            two.clone(),
            Some(events(family, "Paris", &["weather", "other"])),
        );
        add(
            "auto-call-exclusions-disabled",
            StructuralTagContext {
                tool_choice: StructuralTagToolChoice::Auto,
                ..base
            },
            StructuralTagOptions {
                exclude_special_tokens: Some(false),
                ..options
            },
            one.clone(),
            Some(events(family, "Paris", &["weather"])),
        );
        if family == "qwen3_coder" {
            for (label, choice) in [
                (
                    "auto-missing-function-equals",
                    StructuralTagToolChoice::Auto,
                ),
                (
                    "required-missing-function-equals",
                    StructuralTagToolChoice::Required,
                ),
            ] {
                add(
                    label,
                    StructuralTagContext {
                        tool_choice: choice,
                        ..base
                    },
                    options,
                    one.replace("<function=", "<function"),
                    None,
                );
            }
            add(
                "parallel-missing-second-function-equals",
                StructuralTagContext {
                    parallel_tool_calls: Some(true),
                    ..base
                },
                options,
                two.replace("<function=other", "<functionother"),
                None,
            );
        }
        add(
            "named-other",
            StructuralTagContext {
                tool_choice: StructuralTagToolChoice::Named("weather"),
                ..base
            },
            options,
            one.replace("weather", "other"),
            None,
        );
        for (label, args) in [
            ("enum", arguments(family, "London", "2")),
            ("type", arguments(family, "Paris", "\"bad\"")),
            ("required-property", String::new()),
            (
                "extra-property",
                format!(
                    "{}{}",
                    arguments(family, "Paris", "2"),
                    arguments(family, "Paris", "2")
                        .replace("city", "extra_city")
                        .replace("count", "extra_count")
                ),
            ),
        ] {
            add(
                label,
                base,
                options,
                block(family, &[call(family, "weather", &args)]),
                None,
            );
        }
        add(
            "unicode",
            base,
            options,
            block(
                family,
                &[call(family, "weather", &arguments(family, "東京", "2"))],
            ),
            Some(events(family, "東京", &["weather"])),
        );
        let suffix = if family == "qwen3_coder" { "\n\n" } else { "" };
        let reasoning = StructuralTagContext {
            starts_in_reasoning: true,
            ..base
        };
        let mut expected = vec![UnifiedEvent::Reasoning {
            text: "checking".into(),
        }];
        if family == "qwen3_coder" {
            expected.push(UnifiedEvent::Text {
                text: suffix.into(),
            });
        }
        expected.extend(events(family, "Paris", &["weather"]));
        add(
            "reasoning",
            reasoning,
            options,
            format!("checking</think>{suffix}{one}"),
            Some(expected),
        );
        add(
            "reasoning-unclosed",
            reasoning,
            options,
            "checking".into(),
            None,
        );
        add(
            "external-reasoning",
            reasoning,
            StructuralTagOptions {
                reasoning_boundary: ReasoningBoundary::External,
                ..options
            },
            one.clone(),
            Some(events(family, "Paris", &["weather"])),
        );
        let schema = json!({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false});
        let response = StructuralTagContext {
            tool_choice: StructuralTagToolChoice::Auto,
            structured_output_schema: Some(&schema),
            ..base
        };
        add(
            "response",
            response,
            options,
            "{\"ok\":true}".into(),
            Some(vec![UnifiedEvent::Text {
                text: "{\"ok\":true}".into(),
            }]),
        );
        add(
            "response-tool",
            response,
            options,
            one.clone(),
            Some(events(family, "Paris", &["weather"])),
        );
        add(
            "response-invalid",
            response,
            options,
            "{\"ok\":3}".into(),
            None,
        );
        add(
            "response-mixed",
            response,
            options,
            format!("{{\"ok\":true}}{one}"),
            None,
        );
        let loose_tools: Vec<_> = tools
            .iter()
            .cloned()
            .map(|mut tool| {
                tool.strict = Some(false);
                tool
            })
            .collect();
        let loose = StructuralTagContext {
            tools: &loose_tools,
            ..base
        };
        add(
            "auto-nonstrict",
            loose,
            options,
            one.replace("Paris", "London"),
            Some(events(family, "London", &["weather"])),
        );
        add(
            "forced-strict",
            StructuralTagContext {
                schema_mode: StructuralTagSchemaMode::Strict,
                ..loose
            },
            options,
            one.replace("Paris", "London"),
            None,
        );
        let null_tools: Vec<_> = tools
            .iter()
            .cloned()
            .map(|mut tool| {
                tool.parameters = Value::Null;
                tool
            })
            .collect();
        let mut null_expected = events(family, "London", &["weather"]);
        // Qwen/GLM use the schema to type XML values; DSML carries string flags.
        if family != "deepseek_v4"
            && let Some(UnifiedEvent::ToolCall { arguments, .. }) = null_expected.last_mut()
        {
            arguments["count"] = json!("2");
        }
        add(
            "null-schema",
            StructuralTagContext {
                tools: &null_tools,
                ..base
            },
            options,
            one.replace("Paris", "London"),
            Some(null_expected),
        );
        add(
            "any-order",
            base,
            StructuralTagOptions {
                tool_arguments_any_order: true,
                ..options
            },
            one.clone(),
            Some(events(family, "Paris", &["weather"])),
        );
        let args = arguments(family, "Paris", "2");
        let count_marker = match family {
            "deepseek_v4" => "<｜DSML｜parameter name=\"count\"",
            "qwen3_coder" => "\n<parameter=count>",
            "glm47" => "<arg_key>count",
            _ => unreachable!(),
        };
        let city_only = args.split_once(count_marker).unwrap().0;
        let missing_count = block(family, &[call(family, "weather", city_only)]);
        add(
            "ordered-missing-required",
            base,
            options,
            missing_count.clone(),
            None,
        );
        let any_order = StructuralTagOptions {
            tool_arguments_any_order: true,
            ..options
        };
        // XGrammar keeps a minimum entry count equal to the number of required
        // keys, but permits duplicates to satisfy it while a required key is absent.
        add(
            "any-order-too-few-entries",
            base,
            any_order,
            missing_count.clone(),
            None,
        );
        let separator = if family == "qwen3_coder" { "\n" } else { "" };
        let repeated_city = block(
            family,
            &[call(
                family,
                "weather",
                &format!("{city_only}{separator}{city_only}"),
            )],
        );
        let count_only = &args[city_only.len()..];
        let reversed = block(
            family,
            &[call(
                family,
                "weather",
                &format!(
                    "{}{separator}{city_only}",
                    count_only.trim_start_matches('\n')
                ),
            )],
        );
        add("ordered-reversed", base, options, reversed.clone(), None);
        add(
            "any-order-reversed",
            base,
            any_order,
            reversed,
            Some(events(family, "Paris", &["weather"])),
        );
        let mut empty_events = events(family, "Paris", &["weather"]);
        if let Some(UnifiedEvent::ToolCall { arguments, .. }) = empty_events.last_mut() {
            *arguments = json!({"city":"Paris"});
        }
        if family == "glm47" {
            // The grammar admits duplicates; GLM extraction rejects them consistently.
            empty_events.retain(|event| !matches!(event, UnifiedEvent::ToolCall { .. }));
        }
        add(
            "any-order-duplicate-missing-required",
            base,
            StructuralTagOptions {
                tool_arguments_any_order: true,
                ..options
            },
            repeated_city,
            Some(empty_events),
        );
        let auto = StructuralTagContext {
            tool_choice: StructuralTagToolChoice::Auto,
            ..base
        };
        let bare_marker = match family {
            "deepseek_v4" => "<｜DSML｜invoke name=\"weather\">",
            "qwen3_coder" => "<function=weather>",
            "glm47" => "<arg_key>city</arg_key>",
            _ => unreachable!(),
        };
        add(
            "bare-call-marker",
            auto,
            options,
            format!("hello {bare_marker}"),
            None,
        );
        add(
            "excluded-marker",
            auto,
            options,
            "hello </think>".into(),
            None,
        );
        add(
            "allowed-marker",
            auto,
            StructuralTagOptions {
                exclude_special_tokens: Some(false),
                ..options
            },
            "hello </think>".into(),
            Some(vec![UnifiedEvent::Text {
                // Native extraction consumes the reasoning control marker.
                text: "hello ".into(),
            }]),
        );
    }
    cases
}

fn assert_parser(case: &Case) {
    let expected = case.expected.as_ref().unwrap();
    let boundaries: Vec<_> = case
        .input
        .char_indices()
        .map(|(i, _)| i)
        .chain([case.input.len()])
        .collect();
    let mut chunkings = vec![vec![case.input.as_str()]];
    chunkings.push(
        boundaries
            .windows(2)
            .map(|w| &case.input[w[0]..w[1]])
            .collect(),
    );
    for &at in &boundaries {
        chunkings.push(vec![&case.input[..at], &case.input[at..]]);
    }
    for (index, chunks) in chunkings.into_iter().enumerate() {
        let mut parser = create_unified_parser_for_family(case.family, &case.tools).unwrap();
        parser
            .initialize_request(UnifiedParserInit {
                starting_state: if case.reasoning {
                    UnifiedParserStartingState::Reasoning
                } else {
                    UnifiedParserStartingState::None
                },
                tool_output_mode: UnifiedToolOutputMode::Native,
                ..Default::default()
            })
            .unwrap();
        let mut deltas = Vec::new();
        for chunk in chunks {
            deltas.extend(parser.push(chunk).unwrap());
        }
        deltas.extend(parser.finish().unwrap().events);
        assert_eq!(
            &assemble(&deltas),
            expected,
            "parser {} chunking {index}",
            case.id
        );
    }
}

#[test]
#[ignore = "requires lean Python verifier; see tests/check_structural_tag_xgrammar.py"]
fn structural_tag_xgrammar() {
    let cases = cases();
    assert!(cases.len() >= 100, "empty or incomplete matrix");
    let requests: Vec<_> = cases
        .iter()
        .map(|c| json!({"id":c.id,"grammar":c.grammar,"input":c.input}))
        .collect();
    let results = run_xgrammar(requests);
    assert_eq!(results.len(), cases.len(), "worker skipped cases");
    let mut failures = Vec::new();
    for (case, result) in cases.iter().zip(results) {
        assert_eq!(result["id"], case.id);
        if case.id.ends_with("/named-truncated") {
            assert_eq!(
                result["accepted"], true,
                "negative control must be a valid prefix: {}",
                case.id
            );
            assert_eq!(
                result["complete"], false,
                "prefix acceptance is not completion"
            );
        }
        if result["complete"] != case.expected.is_some() {
            failures.push(format!("grammar {}: {result}", case.id));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));

    for case in cases.iter().filter(|c| c.expected.is_some()) {
        assert_parser(case);
    }
    eprintln!(
        "{} grammar cases passed; all positive cases passed Unified chunkings",
        cases.len()
    );
}

fn run_xgrammar(requests: Vec<Value>) -> Vec<Value> {
    let expected_count = requests.len();
    let python = std::env::var_os("CONFORMANCE_GRAMMAR_PYTHON").unwrap_or_else(|| "python3".into());
    let mut child = Command::new(python)
        .arg(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/check_structural_tag_xgrammar.py"
        ))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("start XGrammar worker");
    let mut stdin = child.stdin.take().unwrap();
    // Writing in a thread avoids a pipe deadlock if the worker emits a large result.
    let writer = std::thread::spawn(move || {
        stdin
            .write_all(&serde_json::to_vec(&requests).unwrap())
            .unwrap();
    });
    let output = child.wait_with_output().unwrap();
    writer.join().unwrap();
    assert!(
        output.status.success(),
        "XGrammar worker failed: {}",
        output.status
    );
    let results: Vec<Value> = serde_json::from_slice(&output.stdout).expect("worker JSON");
    assert_eq!(results.len(), expected_count, "worker skipped cases");
    results
}

#[test]
fn ergo_strict_root_union_schemas_fail_closed() {
    use dynamo_parsers_v2::structural_tag::ergo::build_ergo_structural_tag;
    use dynamo_parsers_v2::unified::ergo::ErgoProtocol;

    let protocol = ErgoProtocol {
        interaction_open: 256,
        interaction_close: 257,
        reasoning_open: 258,
        reasoning_close: 259,
        tool_call_open: 260,
        tool_call_close: 261,
        eos: 262,
    };
    // XGrammar treats root oneOf as anyOf, and ignores siblings of root unions.
    // Decline these non-finite roots before generation instead of widening them.
    let schemas = [
        (
            "overlapping-one-of",
            json!({"type":"object", "oneOf":[
                {"type":"object", "properties":{"city":{"type":"string"}}, "required":["city"]},
                {"type":"object", "properties":{"city":{"const":"Paris"}}, "required":["city"]}
            ]}),
        ),
        (
            "any-of-required-sibling",
            json!({"type":"object", "required":["country"], "anyOf":[
                {"type":"object", "properties":{"city":{"const":"Paris"}}, "required":["city"]},
                {"type":"object", "properties":{"city":{"const":"Rome"}}, "required":["city"]}
            ]}),
        ),
        (
            "required-sibling-outside-root-ref",
            json!({"type":"object", "$ref":"#/$defs/Args", "required":["country"],
            "$defs":{"Args":{"type":"object", "anyOf":[
                {"type":"object", "properties":{"city":{"const":"Paris"}}, "required":["city"]},
                {"type":"object", "properties":{"city":{"const":"Rome"}}, "required":["city"]}
            ]}}}),
        ),
    ];
    let mut admitted = Vec::new();
    for (label, parameters) in schemas {
        for wrapper in ["direct", "local-ref"] {
            let parameters = if wrapper == "local-ref" {
                let mut wrapped = parameters.clone();
                if label == "required-sibling-outside-root-ref" {
                    wrapped["$ref"] = json!("#/$defs/Envelope/$defs/Args");
                }
                json!({"$ref":"#/$defs/Envelope", "$defs":{"Envelope":wrapped}})
            } else {
                parameters.clone()
            };
            let tools = [Tool {
                name: "get_weather".into(),
                description: None,
                strict: Some(true),
                parameters,
            }];
            for (choice_label, tool_choice) in [
                ("named", StructuralTagToolChoice::Named("get_weather")),
                ("required", StructuralTagToolChoice::Required),
                ("auto", StructuralTagToolChoice::Auto),
            ] {
                let result = build_ergo_structural_tag(
                    &protocol,
                    &[256, 257, 258, 259, 260, 261, 262],
                    &StructuralTagContext {
                        tool_choice,
                        tools: &tools,
                        parallel_tool_calls: None,
                        schema_mode: StructuralTagSchemaMode::Strict,
                        structured_output_schema: None,
                        starts_in_reasoning: false,
                    },
                );
                if result.is_ok() {
                    admitted.push(format!("{label}/{wrapper}/{choice_label}"));
                }
            }
        }
    }
    assert!(
        admitted.is_empty(),
        "unsafe root schemas admitted: {admitted:?}"
    );
}

#[test]
#[ignore = "requires lean Python verifier; see tests/check_structural_tag_xgrammar.py"]
fn ergo_strict_argument_enum_xgrammar() {
    use dynamo_parsers_v2::structural_tag::ergo::build_ergo_structural_tag;
    use dynamo_parsers_v2::unified::ergo::{ErgoParser, ErgoProtocol};
    use dynamo_parsers_v2::{UnifiedParser, UnifiedParserOutput};

    // CONTROL identities are distinct from the byte vocabulary's ordinary text.
    let protocol = ErgoProtocol {
        interaction_open: 256,
        interaction_close: 257,
        reasoning_open: 258,
        reasoning_close: 259,
        tool_call_open: 260,
        tool_call_close: 261,
        eos: 262,
    };
    // Expectations come from each declared schema, independently of the builder.
    // Root arguments must be objects; nested scalar and mixed enums remain valid.
    let schemas = [
        (
            "reported-mixed-enum",
            json!({"type":"object", "additionalProperties":false, "enum":["Paris",{}]}),
            vec![
                ("object", json!({}), true),
                ("scalar", json!("Paris"), false),
                ("array", json!([]), false),
                ("null", json!(null), false),
            ],
        ),
        (
            "finite-enum-sibling-constraints",
            json!({
                "type":"object",
                "properties":{"city":{"type":"string", "enum":["Paris"]}},
                "required":["city"],
                "additionalProperties":false,
                "enum":["Paris",{}, {"city":"Paris"}, {"city":"Paris", "other":1}]
            }),
            vec![
                ("valid-object", json!({"city":"Paris"}), true),
                ("missing-required", json!({}), false),
                ("extra-property", json!({"city":"Paris", "other":1}), false),
                ("scalar", json!("Paris"), false),
                ("wrong-city", json!({"city":"Rome"}), false),
            ],
        ),
        (
            "object-const",
            json!({"type":"object", "const":{"city":"Paris"}}),
            vec![
                ("matching-object", json!({"city":"Paris"}), true),
                ("different-object", json!({"city":"Rome"}), false),
                ("empty-object", json!({}), false),
                ("scalar", json!("Paris"), false),
            ],
        ),
        (
            "nested-scalar-enum",
            json!({
                "type":"object",
                "properties":{"city":{"enum":["Paris","Tokyo"]}},
                "required":["city"],
                "additionalProperties":false
            }),
            vec![
                ("first-value", json!({"city":"Paris"}), true),
                ("second-value", json!({"city":"Tokyo"}), true),
                ("wrong-value", json!({"city":"Rome"}), false),
                ("scalar-root", json!("Paris"), false),
            ],
        ),
        (
            "nested-mixed-enum",
            json!({
                "type":"object",
                "properties":{"value":{"enum":["Paris",{},null]}},
                "required":["value"],
                "additionalProperties":false
            }),
            vec![
                ("string-value", json!({"value":"Paris"}), true),
                ("object-value", json!({"value":{}}), true),
                ("null-value", json!({"value":null}), true),
                ("wrong-string", json!({"value":"Rome"}), false),
                ("array-value", json!({"value":[]}), false),
                ("scalar-root", json!("Paris"), false),
            ],
        ),
        (
            "nested-property-unions",
            json!({"type":"object", "properties":{
                "city":{"oneOf":[{"const":"Paris"},{"type":"integer"}]},
                "country":{"anyOf":[{"const":"France"},{"type":"null"}]}
            }, "required":["city","country"], "additionalProperties":false}),
            vec![
                (
                    "string-variants",
                    json!({"city":"Paris","country":"France"}),
                    true,
                ),
                ("other-variants", json!({"city":2,"country":null}), true),
                (
                    "wrong-city",
                    json!({"city":"Rome","country":"France"}),
                    false,
                ),
                (
                    "wrong-country",
                    json!({"city":"Paris","country":"Italy"}),
                    false,
                ),
                ("scalar-root", json!("Paris"), false),
            ],
        ),
        (
            "escaped-local-ref",
            json!({
                "type":"object",
                "properties":{"city":{"$ref":"#/$defs/registry~1Model~0v1%20name"}},
                "required":["city"],
                "additionalProperties":false,
                "$defs":{"registry/Model~v1 name":{"const":"Paris"}}
            }),
            vec![
                ("matching-city", json!({"city":"Paris"}), true),
                ("wrong-city", json!({"city":"Rome"}), false),
                ("scalar-root", json!("Paris"), false),
            ],
        ),
        (
            "root-local-ref",
            json!({
                "$ref":"#/$defs/Args",
                "$defs":{"Args":{
                    "type":"object",
                    "properties":{"city":{"const":"Paris"}},
                    "required":["city"],
                    "additionalProperties":false
                }}
            }),
            vec![
                ("matching-object", json!({"city":"Paris"}), true),
                ("wrong-city", json!({"city":"Rome"}), false),
                ("missing-required", json!({}), false),
                ("scalar-root", json!("Paris"), false),
            ],
        ),
        (
            "all-object-any-of",
            json!({"anyOf":[
                {
                    "type":"object",
                    "properties":{"city":{"const":"Paris"}},
                    "required":["city"],
                    "additionalProperties":false
                },
                {
                    "type":"object",
                    "properties":{"count":{"type":"integer"}},
                    "required":["count"],
                    "additionalProperties":false
                }
            ]}),
            vec![
                ("city-variant", json!({"city":"Paris"}), true),
                ("count-variant", json!({"count":2}), true),
                ("empty-object", json!({}), false),
                ("scalar-root", json!("Paris"), false),
                ("wrong-count-type", json!({"count":"2"}), false),
                (
                    "combined-variants",
                    json!({"city":"Paris", "count":2}),
                    false,
                ),
            ],
        ),
        (
            "finite-enum-with-overlapping-one-of",
            json!({"type":"object", "enum":[{"city":"Paris"},{"city":"Rome"},{}],
            "oneOf":[
                {"type":"object", "properties":{"city":{"type":"string"}}, "required":["city"]},
                {"type":"object", "properties":{"city":{"const":"Paris"}}, "required":["city"]}
            ]}),
            vec![
                ("single-matching-branch", json!({"city":"Rome"}), true),
                ("two-matching-branches", json!({"city":"Paris"}), false),
                ("empty-object", json!({}), false),
                ("scalar-root", json!("Paris"), false),
            ],
        ),
        (
            "finite-enum-with-any-of-required-sibling",
            json!({"type":"object", "required":["country"],
            "enum":[{"city":"Paris"},{"city":"Paris","country":"France"}],
            "anyOf":[
                {"type":"object", "properties":{"city":{"const":"Paris"}}, "required":["city"]},
                {"type":"object", "properties":{"city":{"const":"Rome"}}, "required":["city"]}
            ]}),
            vec![
                (
                    "matching-branch-with-sibling",
                    json!({"city":"Paris","country":"France"}),
                    true,
                ),
                ("missing-required-sibling", json!({"city":"Paris"}), false),
                (
                    "not-enumerated",
                    json!({"city":"Rome","country":"Italy"}),
                    false,
                ),
                ("scalar-root", json!("Paris"), false),
            ],
        ),
    ];
    let mut requests = Vec::new();
    let mut expected = Vec::new();
    for (schema_label, parameters, samples) in schemas {
        let tools = [Tool {
            name: "get_weather".into(),
            description: None,
            strict: Some(true),
            parameters,
        }];
        for (choice_label, tool_choice) in [
            ("named", StructuralTagToolChoice::Named("get_weather")),
            ("required", StructuralTagToolChoice::Required),
            ("auto", StructuralTagToolChoice::Auto),
        ] {
            let grammar = build_ergo_structural_tag(
                &protocol,
                &[256, 257, 258, 259, 260, 261, 262],
                &StructuralTagContext {
                    tool_choice,
                    tools: &tools,
                    parallel_tool_calls: None,
                    schema_mode: StructuralTagSchemaMode::Strict,
                    structured_output_schema: None,
                    starts_in_reasoning: false,
                },
            )
            .unwrap()
            .unwrap();
            for (sample_label, arguments, valid) in &samples {
                let id = format!(
                    "ergo/strict-argument-enum/{schema_label}/{choice_label}/{sample_label}"
                );
                let payload = json!({"name":"get_weather", "arguments":arguments}).to_string();
                // Schema enforcement belongs to the grammar. For accepted inputs,
                // also prove that the concrete parser emits the intended call.
                if *valid {
                    let mut parser = ErgoParser::from_decoded_pieces(protocol, true).unwrap();
                    parser
                        .initialize_request(UnifiedParserInit {
                            starting_state: UnifiedParserStartingState::Response,
                            ..Default::default()
                        })
                        .unwrap();
                    let mut output = UnifiedParserOutput::default();
                    parser
                        .parse_token_piece_into(260, None, &mut output)
                        .unwrap();
                    parser.parse_text_piece_into(&payload, &mut output).unwrap();
                    parser
                        .parse_token_piece_into(261, None, &mut output)
                        .unwrap();
                    output.append(&mut parser.finish().unwrap());
                    assert!(parser.has_tool_calls(), "{id}");
                    assert_eq!(
                        output.assembled(),
                        vec![UnifiedEvent::ToolCall {
                            name: "get_weather".into(),
                            arguments: arguments.clone(),
                        }],
                        "{id}"
                    );
                }
                let ids: Vec<_> = [260]
                    .into_iter()
                    .chain(payload.bytes().map(u32::from))
                    .chain([261])
                    .collect();
                requests.push(json!({"id":id,"grammar":grammar,"tokens":[
                    "<interaction-open>","<interaction-close>","<reasoning-open>","<reasoning-close>",
                    "<tool-open>","<tool-close>","<eos>"],"token_ids":ids}));
                expected.push((id, *valid, *valid));
            }
        }
    }
    check_cases(&run_xgrammar(requests), &expected);
}

// These schemas deliberately distinguish the literal target from a second
// JSON Pointer decode. Expected schemas are authored independently of builders.
fn escaped_empty_argument_schemas() -> Vec<(&'static str, Value, bool)> {
    let empty = json!({"type":"object", "properties":{}, "additionalProperties":false});
    let required = json!({"type":"object", "properties":{"x":{"type":"string"}},
                          "required":["x"], "additionalProperties":false});
    vec![
        (
            "tilde-required",
            json!({"type":"object", "$ref":"#/properties/a~00b",
            "properties":{"a~b":empty, "a~0b":required}}),
            false,
        ),
        (
            "tilde-empty",
            json!({"type":"object", "$ref":"#/properties/a~0b",
            "properties":{"a~b":empty, "a~0b":required}}),
            true,
        ),
        (
            "tilde-reversed-empty",
            json!({"type":"object", "$ref":"#/properties/a~00b",
            "properties":{"a~b":required, "a~0b":empty}}),
            true,
        ),
        (
            "tilde-reversed-required",
            json!({"type":"object", "$ref":"#/properties/a~0b",
            "properties":{"a~b":required, "a~0b":empty}}),
            false,
        ),
        (
            "slash-required",
            json!({"type":"object", "$ref":"#/properties/a~01b",
            "properties":{"a/b":empty, "a~1b":required}}),
            false,
        ),
    ]
}

#[test]
fn qwen_empty_branch_resolves_escaped_local_refs_once() {
    let builder = structural_tag_builder_for_family("qwen3_coder").unwrap();
    for (label, schema, schema_accepts_empty) in escaped_empty_argument_schemas() {
        for (policy, strict, schema_mode, unconstrained) in [
            ("strict", Some(true), StructuralTagSchemaMode::Auto, false),
            ("relaxed", Some(false), StructuralTagSchemaMode::Auto, true),
            (
                "strict-override",
                Some(false),
                StructuralTagSchemaMode::Strict,
                false,
            ),
        ] {
            let tools = [Tool {
                name: "f".into(),
                description: None,
                parameters: schema.clone(),
                strict,
            }];
            for choice in [
                StructuralTagToolChoice::Auto,
                StructuralTagToolChoice::Required,
                StructuralTagToolChoice::Named("f"),
            ] {
                let grammar = builder
                    .build(&StructuralTagContext {
                        tool_choice: choice,
                        tools: &tools,
                        parallel_tool_calls: Some(false),
                        schema_mode,
                        structured_output_schema: None,
                        starts_in_reasoning: false,
                    })
                    .unwrap()
                    .unwrap();
                // Named requests use a direct Tag; auto/required use tags.
                let call = if grammar["format"]["type"] == "tag" {
                    &grammar["format"]
                } else {
                    &grammar["format"]["tags"][0]
                };
                assert_eq!(call["type"], "tag");
                assert_eq!(
                    call["end"] == "",
                    unconstrained || schema_accepts_empty,
                    "{label}/{policy}/{choice:?}: native empty branch must follow the declared target"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires lean Python verifier; see tests/check_structural_tag_xgrammar.py"]
fn escaped_local_ref_xml_xgrammar() {
    let builder = structural_tag_builder_for_family("qwen3_coder").unwrap();
    let mut requests = Vec::new();
    let mut expected = Vec::new();
    for (label, schema, schema_accepts_empty) in escaped_empty_argument_schemas() {
        for (policy, strict, schema_mode, unconstrained) in [
            ("strict", Some(true), StructuralTagSchemaMode::Auto, false),
            ("relaxed", Some(false), StructuralTagSchemaMode::Auto, true),
            (
                "strict-override",
                Some(false),
                StructuralTagSchemaMode::Strict,
                false,
            ),
        ] {
            let tools = [Tool {
                name: "f".into(),
                description: None,
                parameters: schema.clone(),
                strict,
            }];
            for choice in [
                StructuralTagToolChoice::Auto,
                StructuralTagToolChoice::Required,
                StructuralTagToolChoice::Named("f"),
            ] {
                let grammar = builder
                    .build(&StructuralTagContext {
                        tool_choice: choice,
                        tools: &tools,
                        parallel_tool_calls: Some(false),
                        schema_mode,
                        structured_output_schema: None,
                        starts_in_reasoning: false,
                    })
                    .unwrap()
                    .unwrap();
                for (body, input, accepted) in [
                    (
                        "native-empty",
                        "<tool_call>\n<function=f>\n</function>\n</tool_call>",
                        unconstrained || schema_accepts_empty,
                    ),
                    (
                        "legacy-empty",
                        "<tool_call>\n<function=f>\n\n</function>\n</tool_call>",
                        unconstrained || schema_accepts_empty,
                    ),
                    (
                        "required-x",
                        "<tool_call>\n<function=f>\n<parameter=x>\nok\n</parameter>\n</function>\n</tool_call>",
                        unconstrained || !schema_accepts_empty,
                    ),
                ] {
                    let id = format!("qwen3_coder/{label}/{policy}/{choice:?}/{body}");
                    requests.push(json!({"id":id, "grammar":grammar, "input":input}));
                    expected.push((id, accepted));
                }
            }
        }
    }
    let results = run_xgrammar(requests);
    let failures: Vec<_> = expected
        .iter()
        .zip(&results)
        .filter_map(|((id, accepted), result)| {
            assert_eq!(result["id"], *id);
            (result["accepted"] != *accepted || result["complete"] != *accepted)
                .then(|| format!("{id}: expected {accepted}; {result}"))
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    eprintln!(
        "{} escaped-reference v2 XML grammar cases passed",
        results.len()
    );
}

#[test]
#[ignore = "requires lean Python verifier; see tests/check_structural_tag_xgrammar.py"]
fn beam_dictionary_tool_parameter_with_inherited_definitions() {
    let builder = structural_tag_builder_for_family("beam").unwrap();
    let dictionary = json!({"type": "object"});
    let annotated = json!({"type": "object", "description": "Event payload"});
    let closed = json!({"type": "object", "additionalProperties": false});
    let empty_defs = ("$defs", json!({}));
    let legacy_defs = ("definitions", json!({"Other": {"type": "string"}}));
    let mut requests = Vec::new();
    let mut expected = Vec::new();
    for (case, definitions, payload_schema, allows_keys) in [
        ("no-defs", None, &dictionary, true),
        ("empty-defs", Some(&empty_defs), &dictionary, true),
        ("description", Some(&empty_defs), &annotated, true),
        ("legacy-defs", Some(&legacy_defs), &dictionary, true),
        ("closed", Some(&empty_defs), &closed, false),
    ] {
        let mut parameters = json!({
            "type": "object",
            "properties": {
                "automation_id": {"type": "string"},
                "payload": payload_schema,
                "request_id": {"type": "string"}
            },
            "required": ["automation_id", "request_id"],
            "additionalProperties": false
        });
        if let Some((key, value)) = definitions {
            parameters[*key] = value.clone();
        }
        let tool = Tool {
            name: "record".into(),
            description: None,
            strict: None,
            parameters,
        };
        let grammar = builder
            .build(&StructuralTagContext {
                tools: std::slice::from_ref(&tool),
                tool_choice: StructuralTagToolChoice::Auto,
                parallel_tool_calls: Some(false),
                schema_mode: StructuralTagSchemaMode::Strict,
                structured_output_schema: None,
                starts_in_reasoning: false,
            })
            .unwrap()
            .unwrap();
        for (sample, body, accepted) in [
            ("omitted", None, true),
            ("empty", Some("{}"), true),
            (
                "populated",
                Some(r#"{"city":"Paris","options":{"days":2}}"#),
                allows_keys,
            ),
            ("array", Some("[]"), false),
        ] {
            let payload = body
                .map(|body| format!("<rfl:parameter name=\"payload\">\n{body}\n</rfl:parameter>\n"))
                .unwrap_or_default();
            let input = format!(
                "<|channel|>analysis<|message|>record<|end|><|start|>assistant to=record<|channel|>analysis <|constrain|>xml<|message|>\n\
                 <rfl:parameter name=\"automation_id\">\na\n</rfl:parameter>\n{payload}\
                 <rfl:parameter name=\"request_id\">\nr\n</rfl:parameter><|call|>"
            );
            let id = format!("beam/tool-map/{case}/{sample}");
            requests.push(json!({"id": id, "grammar": grammar, "input": input}));
            expected.push((id, accepted, accepted));
        }
    }
    check_cases(&run_xgrammar(requests), &expected);
}

#[test]
#[ignore = "requires lean Python verifier; see tests/check_structural_tag_xgrammar.py"]
#[cfg(feature = "harmony")]
fn harmony_trigger_exclusions_xgrammar() {
    // The engine owns Harmony's <|call|> stop token, so it is intentionally
    // absent from the grammar terminals. These checks qualify the grammar;
    // the XML/DSML suite separately qualifies complete native parser inputs.
    let call = |name: &str| {
        format!(
            "<|channel|>commentary to=functions.{name}<|constrain|>json<|message|>{{\"city\":\"Paris\",\"count\":2}}"
        )
    };
    let one = call("weather");
    let two = format!("{one}<|start|>assistant{}", call("other"));
    // The observed runaway occurred between a JSON key and its colon.
    let gap = "\r\n  ".repeat(4);
    let argument_gap_at_limit = one.replace("\"count\":2", &format!("\"count\"{gap}:2"));
    let argument_gap_over_limit = one.replace("\"count\":2", &format!("\"count\"{gap} :2"));
    let tools = tools();
    let mut requests = Vec::new();
    let mut expected = Vec::new();
    for family in ["harmony", "harmony_text", "gpt_oss"] {
        let builder = structural_tag_builder_for_family(family).unwrap();
        for excluded in [None, Some(false), Some(true)] {
            for (choice, mode) in [
                (StructuralTagToolChoice::Auto, "auto"),
                (StructuralTagToolChoice::Required, "required"),
                (StructuralTagToolChoice::Named("weather"), "named"),
            ] {
                for parallel in [false, true] {
                    let grammar = builder
                        .build_with_options(
                            &StructuralTagContext {
                                tool_choice: choice,
                                tools: &tools,
                                parallel_tool_calls: Some(parallel),
                                schema_mode: StructuralTagSchemaMode::Auto,
                                structured_output_schema: None,
                                starts_in_reasoning: false,
                            },
                            &StructuralTagOptions {
                                exclude_special_tokens: excluded,
                                reasoning_boundary: ReasoningBoundary::External,
                                ..Default::default()
                            },
                        )
                        .unwrap()
                        .unwrap();
                    let mut samples = vec![
                        ("single", one.clone(), true),
                        ("wrong-name", call("unknown"), false),
                        (
                            "missing-recipient-dot",
                            one.replace("to=functions.", "to=functions"),
                            false,
                        ),
                    ];
                    // Named choice builds the same grammar for both parallel settings.
                    if mode != "named" || !parallel {
                        samples.extend([
                            (
                                "argument-whitespace-16",
                                argument_gap_at_limit.clone(),
                                true,
                            ),
                            (
                                "argument-whitespace-17",
                                argument_gap_over_limit.clone(),
                                false,
                            ),
                        ]);
                    }
                    if mode != "named" {
                        samples.push(("parallel", two.clone(), parallel));
                    }
                    if mode == "auto" {
                        samples.push((
                            "commentary-text",
                            "<|channel|>commentary<|message|>Checking the weather.".into(),
                            true,
                        ));
                        samples.push((
                            "bare-recipient-marker",
                            "hello to=functions.weather".into(),
                            excluded != Some(true),
                        ));
                    }
                    for (sample, input, accepted) in samples {
                        let id = format!(
                            "{family}/{mode}/exclusions-{excluded:?}/parallel-{parallel}/{sample}"
                        );
                        requests.push(json!({"id":id,"grammar":grammar,"input":input}));
                        expected.push((id, accepted));
                    }
                }
            }
        }
    }
    let results = run_xgrammar(requests);
    let mut failures = Vec::new();
    for ((id, accepted), result) in expected.iter().zip(results) {
        assert_eq!(&result["id"], id);
        if result["complete"] != *accepted {
            failures.push(format!("grammar {id}: {result}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    eprintln!("{} Harmony grammar cases passed", expected.len());
}

#[test]
#[ignore = "requires lean Python verifier; see tests/check_structural_tag_xgrammar.py"]
#[cfg(feature = "harmony")]
fn harmony_structured_output_bounds_whitespace_xgrammar() {
    let flat = json!({"type":"object", "additionalProperties":false,
        "required":["giftWrap", "shipping"], "properties":{
        "giftWrap":{"type":"boolean"},
        "shipping":{"type":"string", "enum":["standard", "express", "overnight"]}}});
    let leaf = |inner: Value| {
        json!({"type":"object", "additionalProperties":false,
            "required":["a"], "properties":{"a":inner}})
    };
    let nested = (0..7).fold(json!({"type":"boolean"}), |inner, _| leaf(inner));
    // Pretty-printed with a 2-space indent: the deepest gap is "\n" plus 14 spaces.
    let pretty_nested = (0..7).rev().fold("true".to_string(), |inner, depth| {
        let indent = |d: usize| format!("\n{}", "  ".repeat(d));
        format!("{{{}\"a\": {inner}{}}}", indent(depth + 1), indent(depth))
    });
    let gap = |n: usize| {
        format!(
            "{{{}\"giftWrap\":true,\"shipping\":\"express\"}}",
            " ".repeat(n)
        )
    };
    let header = "<|channel|>final<|message|>";
    let cases = [
        (
            "flat",
            &flat,
            vec![
                (
                    "compact",
                    r#"{"giftWrap":true,"shipping":"express"}"#.to_string(),
                    true,
                ),
                (
                    "pretty",
                    "{\n  \"giftWrap\": true,\n  \"shipping\": \"express\"\n}".into(),
                    true,
                ),
                ("gap-16", gap(16), true),
                ("gap-17", gap(17), false),
                (
                    "runaway",
                    format!(
                        "{{{}\"giftWrap\":true,\"shipping\":\"express\"}}",
                        " \n\t".repeat(200)
                    ),
                    false,
                ),
            ],
        ),
        (
            "nested",
            &nested,
            vec![("pretty-depth-7", pretty_nested, true)],
        ),
    ];
    let tools = tools();
    let mut requests = Vec::new();
    let mut expected = Vec::new();
    for family in ["harmony", "harmony_text", "gpt_oss"] {
        let builder = structural_tag_builder_for_family(family).unwrap();
        for (choice, mode) in [
            (StructuralTagToolChoice::None, "none"),
            (StructuralTagToolChoice::Auto, "auto"),
        ] {
            for (name, schema, samples) in &cases {
                let grammar = builder
                    .build_with_options(
                        &StructuralTagContext {
                            tool_choice: choice,
                            tools: &tools,
                            parallel_tool_calls: None,
                            schema_mode: StructuralTagSchemaMode::Auto,
                            structured_output_schema: Some(schema),
                            starts_in_reasoning: false,
                        },
                        &StructuralTagOptions {
                            reasoning_boundary: ReasoningBoundary::External,
                            ..Default::default()
                        },
                    )
                    .unwrap()
                    .unwrap();
                for (sample, body, accepted) in samples {
                    let id = format!("{family}/{mode}/{name}/{sample}");
                    requests.push(
                        json!({"id":id, "grammar":grammar, "input":format!("{header}{body}")}),
                    );
                    expected.push((id, *accepted));
                }
            }
        }
    }
    let results = run_xgrammar(requests);
    let failures: Vec<_> = expected
        .iter()
        .zip(&results)
        .filter_map(|((id, accepted), result)| {
            assert_eq!(result["id"], *id);
            (result["complete"] != *accepted)
                .then(|| format!("{id}: expected {accepted}; {result}"))
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
#[ignore = "requires lean Python verifier, see tests/check_structural_tag_xgrammar.py"]
#[cfg(feature = "harmony")]
fn harmony_auto_with_response_schema_bounds_tool_argument_whitespace_xgrammar() {
    let tools = [Tool {
        name: "record".into(),
        description: None,
        strict: Some(false),
        parameters: json!({
            "type": "object",
            "properties": {"details": {
                "type": "object",
                "properties": {"note": {"type": "string"}},
                "required": ["note"],
                "additionalProperties": false
            }},
            "required": ["details"],
            "additionalProperties": false
        }),
    }];
    let response_schema = json!({
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": false
    });
    let grammar = structural_tag_builder_for_family("harmony")
        .unwrap()
        .build_with_options(
            &StructuralTagContext {
                tool_choice: StructuralTagToolChoice::Auto,
                tools: &tools,
                parallel_tool_calls: Some(false),
                schema_mode: StructuralTagSchemaMode::Auto,
                structured_output_schema: Some(&response_schema),
                starts_in_reasoning: false,
            },
            &StructuralTagOptions {
                reasoning_boundary: ReasoningBoundary::External,
                ..Default::default()
            },
        )
        .unwrap()
        .unwrap();

    let prefix = concat!(
        "<|channel|>commentary to=functions.record<|constrain|>json<|message|>",
        "{\"details\":{\"note\""
    );
    let suffix = format!(":\"before{}after\"}}}}", " ".repeat(17));
    let at_limit = format!("{prefix}{}", " ".repeat(16));
    let rejected_prefix = format!("{at_limit} ");
    let results = run_xgrammar(vec![
        json!({"id": "combined-tool-gap-16", "grammar": grammar, "input": format!("{at_limit}{suffix}")}),
        json!({"id": "combined-tool-gap-17", "grammar": grammar, "input": format!("{rejected_prefix}{suffix}")}),
    ]);
    assert_eq!(results[0]["complete"], true, "{}", results[0]);
    assert_eq!(results[1]["accepted"], false, "{}", results[1]);
    assert_eq!(results[1]["rejected_prefix"], rejected_prefix);
}

fn assert_no_trigger_exclusion_conflict(node: &Value, family: &str) {
    match node {
        Value::Object(fields) => {
            if let (Some(triggers), Some(excludes)) = (
                fields.get("triggers").and_then(Value::as_array),
                fields.get("excludes").and_then(Value::as_array),
            ) {
                for trigger in triggers.iter().filter_map(Value::as_str) {
                    for excluded in excludes.iter().filter_map(Value::as_str) {
                        assert!(
                            excluded.is_empty() || !trigger.contains(excluded),
                            "{family}: trigger {trigger:?} contains free-text exclusion {excluded:?}"
                        );
                    }
                }
            }
            for child in fields.values() {
                assert_no_trigger_exclusion_conflict(child, family);
            }
        }
        Value::Array(elements) => {
            for child in elements {
                assert_no_trigger_exclusion_conflict(child, family);
            }
        }
        _ => {}
    }
}

#[test]
fn registered_builders_have_no_trigger_exclusion_conflicts() {
    let families: std::collections::BTreeSet<_> = dynamo_parsers_v2::REGISTERED_FAMILIES
        .iter()
        .chain(dynamo_parsers_v2::unified::builtin_unified_families())
        .copied()
        .collect();
    let tools = tools();
    let answer_schema = json!({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false});
    for family in families {
        let Some(builder) = structural_tag_builder_for_family(family) else {
            continue;
        };
        let mut family_tools = tools.clone();
        if matches!(family, "minimax_m3" | "minimax-m3") {
            // M3 declines non-ASCII enum literals for guided JSON fallback.
            // Exercise trigger exclusions with a schema its native grammar accepts.
            for tool in &mut family_tools {
                tool.parameters["properties"]["city"]["enum"] = json!(["Paris", "London"]);
            }
        }
        for choice in [
            StructuralTagToolChoice::Auto,
            StructuralTagToolChoice::Required,
        ] {
            for starts_in_reasoning in [false, true] {
                for schema in [None, Some(&answer_schema)] {
                    for boundary in [
                        ReasoningBoundary::StructuralTag,
                        ReasoningBoundary::External,
                    ] {
                        let result = builder.build_with_options(
                            &StructuralTagContext {
                                tool_choice: choice,
                                tools: &family_tools,
                                parallel_tool_calls: Some(true),
                                schema_mode: StructuralTagSchemaMode::Auto,
                                structured_output_schema: schema,
                                starts_in_reasoning,
                            },
                            &StructuralTagOptions {
                                exclude_special_tokens: Some(true),
                                reasoning_boundary: boundary,
                                ..Default::default()
                            },
                        );
                        // Spark deliberately requires grammar-owned reasoning.
                        if matches!(family, "muse_spark" | "muse_spark_open")
                            && boundary == ReasoningBoundary::External
                        {
                            assert!(
                                result.is_err(),
                                "{family}: external reasoning must be rejected"
                            );
                            continue;
                        }
                        let grammar = result.unwrap().unwrap();
                        assert_no_trigger_exclusion_conflict(&grammar, family);
                    }
                }
            }
        }
    }
}

#[test]
fn authored_positive_samples_match_unified() {
    for case in cases().iter().filter(|case| case.expected.is_some()) {
        assert_parser(case);
    }
}

// Schema rejection is a generation constraint. Unified still extracts native
// syntax, including a city outside the declared enum.
#[test]
fn grammar_negative_schema_is_still_extractable() {
    for mut case in cases()
        .into_iter()
        .filter(|case| case.id.ends_with("/enum"))
    {
        assert!(case.expected.is_none());
        case.expected = Some(events(case.family, "London", &["weather"]));
        assert_parser(&case);
    }
}

const V41_BAR: char = '\u{FF5C}';

fn v41_tool(parameters: Value) -> Tool {
    Tool {
        name: "reply".into(),
        description: None,
        strict: Some(true),
        parameters,
    }
}

fn text_tool() -> Tool {
    v41_tool(json!({
        "type":"object",
        "properties":{"text":{"type":"string"}},
        "required":["text"],
        "additionalProperties":false
    }))
}

fn v41_grammar(
    tool: &Tool,
    choice: StructuralTagToolChoice<'_>,
    exclude_special_tokens: bool,
    parallel_tool_calls: Option<bool>,
    structured_output_schema: Option<&Value>,
) -> Value {
    structural_tag_builder_for_family("deepseek_v41")
        .expect("deepseek_v41 builder")
        .build_with_options(
            &StructuralTagContext {
                tools: std::slice::from_ref(tool),
                tool_choice: choice,
                parallel_tool_calls,
                schema_mode: StructuralTagSchemaMode::Strict,
                structured_output_schema,
                starts_in_reasoning: false,
            },
            &StructuralTagOptions {
                exclude_special_tokens: Some(exclude_special_tokens),
                ..Default::default()
            },
        )
        .unwrap()
        .expect("constrained request")
}

fn v41_parameter(name: &str, string: bool, value: &str) -> String {
    let bar = V41_BAR;
    format!(
        "<{bar}DSML{bar} parameter name=\"{name}\" string=\"{string}\">{value}</{bar}DSML{bar} parameter>\n"
    )
}

fn v41_invoke(name: &str, arguments: &str) -> String {
    let bar = V41_BAR;
    format!("<{bar}DSML{bar} invoke name=\"{name}\">\n{arguments}</{bar}DSML{bar} invoke>\n")
}

fn v41_block(calls: &str) -> String {
    let bar = V41_BAR;
    format!("\n\n<{bar}DSML{bar} calls>\n{calls}</{bar}DSML{bar} calls>")
}

fn v41_arguments(text: &str) -> String {
    v41_parameter("text", true, text)
}

fn v41_input(text: &str) -> String {
    v41_block(&v41_invoke("reply", &v41_arguments(text)))
}

fn v41_open_input(text: &str) -> String {
    let bar = V41_BAR;
    format!(
        "\n\n<{bar}DSML{bar} calls>\n<{bar}DSML{bar} invoke name=\"reply\">\n<{bar}DSML{bar} parameter name=\"text\" string=\"true\">{text}"
    )
}

fn named_argument_schema(grammar: &Value) -> &Value {
    let format = &grammar["format"];
    let tags = if format["type"] == "tag" && format["content"]["type"] == "tags_with_separator" {
        &format["content"]["tags"]
    } else {
        &format["elements"][1]["tags"]
    };
    &tags.as_array().expect("tool call tags")[0]["content"]
}

fn check_cases(results: &[Value], expected: &[(String, bool, bool)]) {
    assert_eq!(expected.len(), results.len(), "worker skipped cases");
    let mut failures = Vec::new();
    for ((id, accepted, complete), result) in expected.iter().zip(results) {
        assert_eq!(&result["id"], id);
        if result["accepted"] != *accepted || result["complete"] != *complete {
            failures.push(format!("{id}: {result}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn v4_grammar(tool: &Tool) -> Value {
    structural_tag_builder_for_family("deepseek_v4")
        .expect("deepseek_v4 builder")
        .build_with_options(
            &StructuralTagContext {
                tools: std::slice::from_ref(tool),
                tool_choice: StructuralTagToolChoice::Named("reply"),
                parallel_tool_calls: Some(false),
                schema_mode: StructuralTagSchemaMode::Strict,
                structured_output_schema: None,
                starts_in_reasoning: false,
            },
            &StructuralTagOptions {
                exclude_special_tokens: Some(true),
                ..Default::default()
            },
        )
        .unwrap()
        .expect("constrained request")
}

fn v4_input(text: &str) -> String {
    let bar = V41_BAR;
    format!(
        "\n\n<{bar}DSML{bar}tool_calls>\n<{bar}DSML{bar}invoke name=\"reply\">\n<{bar}DSML{bar}parameter name=\"text\" string=\"true\">{text}</{bar}DSML{bar}parameter>\n</{bar}DSML{bar}invoke>\n</{bar}DSML{bar}tool_calls>"
    )
}

#[test]
#[ignore = "requires lean Python verifier; see tests/check_structural_tag_xgrammar.py"]
fn v41_argument_exclusion_xgrammar() {
    let tool = text_tool();
    let mut requests = Vec::new();
    let mut expected = Vec::new();
    for (mode, choice) in [
        ("auto", StructuralTagToolChoice::Auto),
        ("required", StructuralTagToolChoice::Required),
        ("named", StructuralTagToolChoice::Named("reply")),
    ] {
        for guarded in [true, false] {
            let grammar = v41_grammar(&tool, choice, guarded, Some(false), None);
            for (sample, input, guarded_case, free_case) in [
                ("valid", v41_input("hello 東京"), (true, true), (true, true)),
                ("empty", v41_input(""), (true, true), (true, true)),
                // A valid prefix stays acceptable; nothing force-closes it at a token limit.
                (
                    "unfinished",
                    v41_open_input("hello</"),
                    (true, false),
                    (true, false),
                ),
                (
                    "malformed-double-space",
                    v41_input("hello</｜  parameter> world"),
                    (false, false),
                    (true, true),
                ),
                (
                    "wrong-close-name",
                    v41_input("hello</｜ unknown> world"),
                    (false, false),
                    (true, true),
                ),
                (
                    "invoke-close-in-string",
                    v41_input("hello</｜ invoke> world"),
                    (false, false),
                    (true, true),
                ),
                (
                    "literal-marker",
                    v41_input("literal </｜ marker"),
                    (false, false),
                    (true, true),
                ),
                ("unicode", v41_input("東京🙂"), (true, true), (true, true)),
            ] {
                let id = format!("v41/{mode}/guarded={guarded}/{sample}");
                requests.push(json!({"id":id, "grammar":grammar, "input":input}));
                expected.push((id, guarded, guarded_case, free_case));
            }
        }
    }
    let results = run_xgrammar(requests);
    let supports = results[0]["excludes_supported"]
        .as_bool()
        .expect("worker capability");
    let adjusted: Vec<_> = expected
        .into_iter()
        .map(|(id, guarded, guarded_case, free_case)| {
            let case = if guarded && supports {
                guarded_case
            } else {
                free_case
            };
            (id, case.0, case.1)
        })
        .collect();
    check_cases(&results, &adjusted);
    eprintln!(
        "V4.1 argument exclusion cases passed on XGrammar {} (excludes supported: {supports})",
        results[0]["backend_version"].as_str().unwrap_or("unknown")
    );
}

#[test]
#[ignore = "requires lean Python verifier; see tests/check_structural_tag_xgrammar.py"]
fn v41_exclusion_token_boundaries_xgrammar() {
    let tool = text_tool();
    let bar = V41_BAR;
    let prefix = [
        format!("\n\n<{bar}DSML{bar} calls>\n"),
        format!("<{bar}DSML{bar} invoke name=\"reply\">\n"),
        format!("<{bar}DSML{bar} parameter name=\"text\" string=\"true\">"),
    ];
    let parameter_end = format!("</{bar}DSML{bar} parameter>");
    let suffix = format!("</{bar}DSML{bar} invoke>\n</{bar}DSML{bar} calls>");
    let mut requests = Vec::new();
    let mut expected = Vec::new();
    for guarded in [true, false] {
        let grammar = v41_grammar(
            &tool,
            StructuralTagToolChoice::Named("reply"),
            guarded,
            Some(false),
            None,
        );
        let cases = [
            // A token may cross the content/structural boundary and contain the complete
            // valid terminator, including the reserved prefix.
            (
                "content-and-terminator",
                prefix
                    .iter()
                    .cloned()
                    .chain([format!("hello{parameter_end}\n")])
                    .chain([suffix.clone()])
                    .collect::<Vec<_>>(),
                (true, true),
                (true, true),
            ),
            // The valid terminator may start a new token at the content boundary.
            (
                "terminator-starts-token",
                prefix
                    .iter()
                    .cloned()
                    .chain([
                        "hello".to_string(),
                        format!("{parameter_end}\n"),
                        suffix.clone(),
                    ])
                    .collect::<Vec<_>>(),
                (true, true),
                (true, true),
            ),
            // The reserved prefix may span tokens; malformed spacing is still rejected.
            (
                "malformed-close-split",
                prefix
                    .iter()
                    .cloned()
                    .chain([
                        "hello</".to_string(),
                        format!("{bar}  parameter>"),
                        " world".to_string(),
                        format!("{parameter_end}\n"),
                        suffix.clone(),
                    ])
                    .collect::<Vec<_>>(),
                (false, false),
                (true, true),
            ),
            // A literal marker split across tokens is representable without the guard.
            (
                "literal-marker-split",
                prefix
                    .iter()
                    .cloned()
                    .chain([
                        "hello</".to_string(),
                        format!("{bar} marker"),
                        format!("{parameter_end}\n"),
                        suffix.clone(),
                    ])
                    .collect::<Vec<_>>(),
                (false, false),
                (true, true),
            ),
            // A token may end inside the valid terminator after `</`; XGrammar 0.2.8
            // accepts the completed closing marker with the exclusion active.
            (
                "terminator-split-after-slash",
                prefix
                    .iter()
                    .cloned()
                    .chain([
                        "hello</".to_string(),
                        format!("{bar}DSML{bar} parameter>\n"),
                        suffix.clone(),
                    ])
                    .collect::<Vec<_>>(),
                (true, true),
                (true, true),
            ),
            // A token may end after the reserved prefix; XGrammar 0.2.8 accepts the
            // completed closing marker with the exclusion active.
            (
                "terminator-split-after-prefix",
                prefix
                    .iter()
                    .cloned()
                    .chain([
                        format!("hello</{bar}"),
                        format!("DSML{bar} parameter>\n"),
                        suffix.clone(),
                    ])
                    .collect::<Vec<_>>(),
                (true, true),
                (true, true),
            ),
            // The reserved prefix may begin a valid structural ending.
            (
                "unfinished-terminator",
                prefix
                    .iter()
                    .cloned()
                    .chain([format!("hello</{bar}")])
                    .collect::<Vec<_>>(),
                (true, false),
                (true, false),
            ),
        ];
        for (sample, tokens, guarded_case, free_case) in cases {
            let id = format!("v41/tokens/guarded={guarded}/{sample}");
            requests.push(json!({"id":id, "grammar":grammar, "tokens":tokens}));
            expected.push((id, guarded, guarded_case, free_case));
        }
    }
    let results = run_xgrammar(requests);
    let supports = results[0]["excludes_supported"]
        .as_bool()
        .expect("worker capability");
    let adjusted: Vec<_> = expected
        .into_iter()
        .map(|(id, guarded, guarded_case, free_case)| {
            let case = if guarded && supports {
                guarded_case
            } else {
                free_case
            };
            (id, case.0, case.1)
        })
        .collect();
    check_cases(&results, &adjusted);
}

#[test]
#[ignore = "requires lean Python verifier; see tests/check_structural_tag_xgrammar.py"]
fn v41_exclusion_length_bounds_xgrammar() {
    // XGrammar drops minLength/maxLength under `excludes` (mlc-ai/xgrammar#912), so a
    // bounded tool schema is left unguarded and keeps its bounds on every version.
    let schema = json!({
        "type":"object",
        "properties":{"text":{"type":"string","minLength":2,"maxLength":3}},
        "required":["text"],
        "additionalProperties":false
    });
    let tool = v41_tool(schema);
    let grammar = v41_grammar(
        &tool,
        StructuralTagToolChoice::Named("reply"),
        true,
        Some(false),
        None,
    );
    assert!(
        named_argument_schema(&grammar).get("excludes").is_none(),
        "a bounded schema must not receive the guard"
    );

    let mut requests = Vec::new();
    let mut expected = Vec::new();
    for (sample, text, accepted) in [
        ("empty", "", false),
        ("one", "a", false),
        ("two", "ab", true),
        ("three", "東京🙂", true),
        ("four", "abcd", false),
    ] {
        let id = format!("v41/bounds/{sample}");
        requests.push(json!({"id":id, "grammar":grammar, "input":v41_input(text)}));
        expected.push((id, accepted, accepted));
    }
    check_cases(&run_xgrammar(requests), &expected);
}

#[test]
#[ignore = "requires lean Python verifier; see tests/check_structural_tag_xgrammar.py"]
fn v41_exclusion_skips_patterned_strings_xgrammar() {
    // XGrammar applies `excludes` only to strings without `pattern` or `format`, so a
    // patterned argument keeps the #530 gap even though its schema carries the guard.
    let tool = v41_tool(json!({
        "type":"object",
        "properties":{"text":{"type":"string","pattern":"^.*$"}},
        "required":["text"],
        "additionalProperties":false
    }));
    let grammar = v41_grammar(
        &tool,
        StructuralTagToolChoice::Named("reply"),
        true,
        Some(false),
        None,
    );
    assert_eq!(named_argument_schema(&grammar)["excludes"], json!(["</｜"]));
    let requests = vec![json!({
        "id":"v41/pattern/malformed-close",
        "grammar":grammar,
        "input":v41_input("hello</｜  parameter> world"),
    })];
    check_cases(
        &run_xgrammar(requests),
        &[("v41/pattern/malformed-close".to_string(), true, true)],
    );
}

#[test]
#[ignore = "requires lean Python verifier; see tests/check_structural_tag_xgrammar.py"]
fn v41_argument_exclusion_does_not_leak_xgrammar() {
    let tool = text_tool();
    let v4 = v4_grammar(&tool);
    assert!(
        v4["format"]["content"]["tags"][0]["content"]
            .get("excludes")
            .is_none(),
        "V4 must not inherit V4.1 argument exclusions"
    );
    let v4_input = v4_input("hello</｜  parameter>world");

    let response_schema = json!({
        "type":"object",
        "properties":{"text":{"type":"string"}},
        "required":["text"],
        "additionalProperties":false
    });
    let tool = text_tool();
    let v41_response = v41_grammar(
        &tool,
        StructuralTagToolChoice::Auto,
        true,
        Some(false),
        Some(&response_schema),
    );
    assert!(
        v41_response["format"]["elements"][1]
            .get("excludes")
            .is_none(),
        "a structured-output response schema must not inherit argument exclusions"
    );
    let response_input = json!({"text":"literal </｜ marker"}).to_string();

    let requests = vec![
        json!({"id":"v4/argument-marker", "grammar":v4, "input":v4_input}),
        json!({"id":"v41/response-marker", "grammar":v41_response, "input":response_input}),
    ];
    let results = run_xgrammar(requests);
    check_cases(
        &results,
        &[
            ("v4/argument-marker".to_string(), true, true),
            ("v41/response-marker".to_string(), true, true),
        ],
    );
}

fn muse_city_tools(city: Value) -> Vec<Tool> {
    vec![Tool {
        name: "weather".into(),
        description: None,
        strict: Some(true),
        parameters: json!({
            "type": "object",
            "properties": {"city": city},
            "required": ["city"],
            "additionalProperties": false
        }),
    }]
}

fn muse_city_call(city: &str) -> String {
    format!(
        " to=weather<|message|><atem:function_calls>\n<atem:invoke name=\"weather\">\n<atem:parameter name=\"city\">{city}</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
    )
}

fn muse_raw_string_cases() -> Vec<Case> {
    let bounded = json!({"type":"string", "minLength":3, "maxLength":8});
    let exact_two = json!({"type":"string", "minLength":2, "maxLength":2});
    let exact_three = json!({"type":"string", "minLength":3, "maxLength":3});
    let min_only = json!({"type":"string", "minLength":3});
    let max_only = json!({"type":"string", "maxLength":4});
    let freeform = json!({"type":"string", "minLength":4, "contentMediaType":"text/plain"});
    let samples: [(&str, &Value, &str, bool); 29] = [
        ("bounded-word", &bounded, "Rome", true),
        ("bounded-lt-space", &bounded, "a < b", true),
        ("bounded-open-tag", &bounded, "<b>Rome", true),
        ("bounded-at-max", &bounded, "Brussels", true),
        ("bounded-leading-space", &bounded, " Rome", true),
        ("bounded-under-min", &bounded, "Ro", false),
        ("bounded-over-max", &bounded, "Rome, Italy", false),
        ("bounded-close-tag", &bounded, "a</b>", false),
        ("bounded-double-lt-close", &bounded, "a<</b>", false),
        ("bounded-channel-token", &bounded, "a<|eot|>", false),
        ("bounded-quoted", &bounded, "\"Rome\"", false),
        ("bounded-space-quoted", &bounded, " \"Rome\"", false),
        (
            "bounded-ideographic-space-quoted",
            &bounded,
            "\u{3000}\"Rome\"",
            false,
        ),
        ("exact-two-lt-letter", &exact_two, "<a", true),
        ("exact-two-letters", &exact_two, "ab", true),
        ("exact-two-three", &exact_two, "abc", false),
        ("exact-two-lt-overflow", &exact_two, "a<b", false),
        ("exact-three-lt-overflow", &exact_three, "ab<c", false),
        ("exact-three-unicode", &exact_three, "東京🙂", true),
        ("exact-three-trailing-lt", &exact_three, "ab<", false),
        ("exact-three-double-lt", &exact_three, "a<<", false),
        ("bounded-double-lt", &bounded, "a<<b", false),
        ("min-only-long", &min_only, &"x".repeat(5000), true),
        ("min-only-under", &min_only, "ab", false),
        (
            "min-only-double-lt-close",
            &min_only,
            "ab<</atem:parameter>c",
            false,
        ),
        ("max-only-at-max", &max_only, "a<b>", true),
        ("max-only-over", &max_only, "a<b>c", false),
        ("freeform-quoted", &freeform, "\"ab\"", true),
        ("freeform-under", &freeform, "\"a\"", false),
    ];
    let mut cases = Vec::new();
    for family in ["muse_spark", "muse_spark_open"] {
        let builder = structural_tag_builder_for_family(family).unwrap();
        for (label, city, value, positive) in &samples {
            let tools = muse_city_tools((*city).clone());
            for (choice_label, choice) in [
                ("required", StructuralTagToolChoice::Required),
                ("named", StructuralTagToolChoice::Named("weather")),
            ] {
                let grammar = builder
                    .build(&StructuralTagContext {
                        tool_choice: choice,
                        tools: &tools,
                        parallel_tool_calls: Some(false),
                        schema_mode: StructuralTagSchemaMode::Auto,
                        structured_output_schema: None,
                        starts_in_reasoning: false,
                    })
                    .unwrap()
                    .expect("constrained request");
                cases.push(Case {
                    id: format!("{family}/raw-string-{choice_label}-{label}"),
                    family,
                    grammar,
                    input: muse_city_call(value),
                    expected: positive.then(|| {
                        vec![UnifiedEvent::ToolCall {
                            name: "weather".into(),
                            arguments: json!({"city": value}),
                        }]
                    }),
                    tools: tools.clone(),
                    reasoning: false,
                });
            }
        }
    }
    cases
}

#[test]
#[ignore = "requires lean Python verifier; see tests/check_structural_tag_xgrammar.py"]
fn muse_raw_string_bounds_xgrammar() {
    let cases = muse_raw_string_cases();
    let requests: Vec<_> = cases
        .iter()
        .map(|c| json!({"id":c.id,"grammar":c.grammar,"input":c.input}))
        .collect();
    let results = run_xgrammar(requests);
    let failures: Vec<_> = cases
        .iter()
        .zip(results)
        .filter(|(case, result)| result["complete"] != case.expected.is_some())
        .map(|(case, result)| format!("grammar {}: {result}", case.id))
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    for case in cases.iter().filter(|c| c.expected.is_some()) {
        assert_parser(case);
    }
}

// INTELLECT-4: ported from vLLM's `TestToolCallGrammar` and
// `TestConstrainedOutput` (tests/parser/engine/test_intellect4.py).

fn int4_user(content: &str) -> String {
    format!("<｜user｜><｜content｜>{content}</｜content｜></｜user｜>")
}

fn int4_call(name: &str, arguments: &[(&str, &str)]) -> String {
    let arguments: String = arguments
        .iter()
        .map(|(key, value)| {
            format!(
                "<｜arg｜><｜name｜>{key}</｜name｜><｜content｜>{value}</｜content｜></｜arg｜>"
            )
        })
        .collect();
    format!(
        "<｜tool｜><｜name｜>{name}</｜name｜><｜content｜>{arguments}</｜content｜></｜tool｜>"
    )
}

fn int4_tools(strict: Option<bool>) -> Vec<Tool> {
    let weather = json!({"type": "object", "properties": {
        "city": {"type": "string"},
        "days": {"type": "integer"},
        "unit": {"type": "string", "enum": ["c", "f"]},
        "note": {"type": ["string", "null"]}
    }, "required": ["city"]});
    [("get_weather", weather), ("now", json!({"type": "object"}))]
        .into_iter()
        .map(|(name, parameters)| Tool {
            name: name.into(),
            description: None,
            strict,
            parameters,
        })
        .collect()
}

fn int4_grammar(
    tools: &[Tool],
    tool_choice: StructuralTagToolChoice<'_>,
    parallel_tool_calls: Option<bool>,
    structured_output_schema: Option<&Value>,
    starts_in_reasoning: bool,
) -> Value {
    structural_tag_builder_for_family("intellect4")
        .unwrap()
        .build(&StructuralTagContext {
            tools,
            tool_choice,
            parallel_tool_calls,
            schema_mode: StructuralTagSchemaMode::Auto,
            structured_output_schema,
            starts_in_reasoning,
        })
        .unwrap()
        .expect("a grammar")
}

fn int4_cases() -> Vec<Case> {
    let strict = int4_tools(Some(true));
    let free = int4_tools(None);
    let paris = [("city", "Paris")];
    let weather_call = int4_call("get_weather", &paris);
    let weather_event = || UnifiedEvent::ToolCall {
        name: "get_weather".into(),
        arguments: json!({"city": "Paris"}),
    };
    let reasoning = |text: &str| UnifiedEvent::Reasoning { text: text.into() };
    let content = |text: &str| UnifiedEvent::Text { text: text.into() };
    let answer_schema = json!({
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": false
    });
    let answer = int4_user(r#"{"city": "Paris"}"#);
    let mut cases = Vec::new();
    let mut add = |id: &str,
                   tools: &[Tool],
                   grammar: &Value,
                   input: String,
                   expected: Option<Vec<UnifiedEvent>>,
                   reasoning: bool| {
        cases.push(Case {
            id: format!("intellect4/{id}"),
            family: "intellect4",
            grammar: grammar.clone(),
            input,
            expected,
            tools: tools.to_vec(),
            reasoning,
        });
    };

    let required = int4_grammar(
        &strict,
        StructuralTagToolChoice::Required,
        None,
        None,
        false,
    );
    let positives: Vec<(&str, String, Vec<UnifiedEvent>)> = vec![
        ("required/one", weather_call.clone(), vec![weather_event()]),
        (
            // Arguments come in any order, a string raw and the others as JSON.
            "required/any-order",
            int4_call(
                "get_weather",
                &[("days", "3"), ("unit", "f"), ("city", "Paris")],
            ),
            vec![UnifiedEvent::ToolCall {
                name: "get_weather".into(),
                arguments: json!({"days": 3, "unit": "f", "city": "Paris"}),
            }],
        ),
        (
            "required/raw-string",
            int4_call("get_weather", &[("city", "New \"York\"\n<arg> 5")]),
            vec![UnifiedEvent::ToolCall {
                name: "get_weather".into(),
                arguments: json!({"city": "New \"York\"\n<arg> 5"}),
            }],
        ),
        (
            // A union type keeps its value free.
            "required/union",
            int4_call("get_weather", &[("note", "null"), ("city", "Paris")]),
            vec![UnifiedEvent::ToolCall {
                name: "get_weather".into(),
                arguments: json!({"note": null, "city": "Paris"}),
            }],
        ),
        (
            "required/two-calls",
            format!("{weather_call}{}", int4_call("now", &[])),
            vec![
                weather_event(),
                UnifiedEvent::ToolCall {
                    name: "now".into(),
                    arguments: json!({}),
                },
            ],
        ),
        (
            "required/untyped-tool",
            int4_call("now", &[("anything", "goes")]),
            vec![UnifiedEvent::ToolCall {
                name: "now".into(),
                arguments: json!({"anything": "goes"}),
            }],
        ),
        (
            "required/return",
            format!("{weather_call}<｜return｜>"),
            vec![weather_event()],
        ),
    ];
    for (id, input, expected) in positives {
        add(id, &strict, &required, input, Some(expected), false);
    }
    let negatives = [
        ("required/empty", String::new()),
        ("required/text", "Plain response".to_string()),
        ("required/message", int4_user("Hi")),
        ("required/unknown-tool", int4_call("get_time", &[])),
        ("required/missing-required", int4_call("get_weather", &[])),
        (
            "required/unknown-argument",
            int4_call("get_weather", &[("town", "Paris")]),
        ),
        (
            "required/not-integer",
            int4_call("get_weather", &[("days", "soon"), ("city", "Paris")]),
        ),
        (
            "required/not-in-enum",
            int4_call("get_weather", &[("unit", "k"), ("city", "Paris")]),
        ),
        (
            "required/text-between-calls",
            format!("{weather_call} then {}", int4_call("now", &[])),
        ),
        // Free text never spells a tag, which the parser would read.
        (
            "required/arg-closer-in-value",
            int4_call("get_weather", &[("city", "a</｜arg｜>b")]),
        ),
        (
            "required/tool-closer-in-value",
            int4_call("get_weather", &[("city", "a</｜tool｜>")]),
        ),
        (
            "required/return-in-union",
            int4_call(
                "get_weather",
                &[("note", "a<｜return｜>"), ("city", "Paris")],
            ),
        ),
        (
            "required/value-end-in-free-value",
            int4_call("now", &[("anything", "</｜content｜></｜arg｜>")]),
        ),
        (
            "required/name-end-in-free-key",
            int4_call("now", &[("a</｜name｜>", "b")]),
        ),
    ];
    for (id, input) in negatives {
        add(id, &strict, &required, input, None, false);
    }

    // A tool that is not held to its schema takes any arguments.
    let required_free = int4_grammar(&free, StructuralTagToolChoice::Required, None, None, false);
    add(
        "required-free/any-arguments",
        &free,
        &required_free,
        int4_call("get_weather", &[("town", "Paris"), ("days", "soon")]),
        Some(vec![UnifiedEvent::ToolCall {
            name: "get_weather".into(),
            arguments: json!({"town": "Paris", "days": "soon"}),
        }]),
        false,
    );
    add(
        "required-free/unknown-tool",
        &free,
        &required_free,
        int4_call("get_time", &[]),
        None,
        false,
    );

    // `auto` keeps the text around calls free.
    let auto = int4_grammar(&strict, StructuralTagToolChoice::Auto, None, None, false);
    add(
        "auto/message",
        &strict,
        &auto,
        format!("{}<｜return｜>", int4_user("On it.")),
        Some(vec![content("On it.")]),
        false,
    );
    add(
        "auto/message-text-calls",
        &strict,
        &auto,
        format!("{}more{weather_call}{weather_call}", int4_user("On it.")),
        Some(vec![
            content("On it."),
            reasoning("more"),
            weather_event(),
            weather_event(),
        ]),
        false,
    );
    add(
        "auto/unknown-tool",
        &strict,
        &auto,
        format!("hm{}", int4_call("get_time", &[])),
        None,
        false,
    );

    // A named choice, or parallel calls off, stops after one call.
    let named = int4_grammar(
        &strict,
        StructuralTagToolChoice::Named("get_weather"),
        None,
        None,
        false,
    );
    add(
        "named/one",
        &strict,
        &named,
        weather_call.clone(),
        Some(vec![weather_event()]),
        false,
    );
    add(
        "named/two",
        &strict,
        &named,
        format!("{weather_call}{weather_call}"),
        None,
        false,
    );
    add(
        "named/other",
        &strict,
        &named,
        int4_call("now", &[]),
        None,
        false,
    );
    let single = int4_grammar(
        &free,
        StructuralTagToolChoice::Auto,
        Some(false),
        None,
        false,
    );
    add(
        "single/one",
        &free,
        &single,
        format!("thinking{}{weather_call}", int4_user("On it.")),
        Some(vec![
            reasoning("thinking"),
            content("On it."),
            weather_event(),
        ]),
        false,
    );
    add(
        "single/two",
        &free,
        &single,
        format!("{weather_call}{weather_call}"),
        None,
        false,
    );

    // A structured answer is the content of a message.
    let structured = int4_grammar(
        &[],
        StructuralTagToolChoice::None,
        None,
        Some(&answer_schema),
        false,
    );
    for (id, input, expected) in [
        ("answer/message", answer.clone(), true),
        ("answer/return", format!("{answer}<｜return｜>"), true),
        (
            "answer/bare-json",
            r#"{"city": "Paris"}"#.to_string(),
            false,
        ),
        ("answer/wrong-key", int4_user(r#"{"town": "Paris"}"#), false),
        ("answer/more", format!("{answer}more"), false),
        ("answer/call", int4_call("get_weather", &paris), false),
        (
            "answer/tag-in-string",
            int4_user(r#"{"city": "a</｜user｜>"}"#),
            false,
        ),
        (
            "answer/tool-in-string",
            int4_user(r#"{"city": "<｜tool｜>"}"#),
            false,
        ),
    ] {
        add(
            id,
            &[],
            &structured,
            input,
            expected.then(|| vec![content(r#"{"city": "Paris"}"#)]),
            false,
        );
    }
    let answer_or_call = int4_grammar(
        &free,
        StructuralTagToolChoice::Auto,
        None,
        Some(&answer_schema),
        false,
    );
    add(
        "answer-or-call/answer",
        &free,
        &answer_or_call,
        answer.clone(),
        Some(vec![content(r#"{"city": "Paris"}"#)]),
        false,
    );
    add(
        "answer-or-call/calls",
        &free,
        &answer_or_call,
        format!("{weather_call}{weather_call}"),
        Some(vec![weather_event(), weather_event()]),
        false,
    );
    add(
        "answer-or-call/free-text",
        &free,
        &answer_or_call,
        int4_user("free text"),
        None,
        false,
    );
    add(
        "answer-or-call/both",
        &free,
        &answer_or_call,
        format!("{answer}{weather_call}"),
        None,
        false,
    );
    // A forced choice drops the structured answer.
    let forced = int4_grammar(
        &free,
        StructuralTagToolChoice::Required,
        None,
        Some(&answer_schema),
        false,
    );
    add(
        "forced-answer/call",
        &free,
        &forced,
        weather_call.clone(),
        Some(vec![weather_event()]),
        false,
    );
    add(
        "forced-answer/answer",
        &free,
        &forced,
        answer.clone(),
        None,
        false,
    );

    // A `$ref` argument is held to its definition.
    let go = vec![Tool {
        name: "go".into(),
        description: None,
        strict: Some(true),
        parameters: json!({
            "type": "object",
            "$defs": {"Loc": {"type": "object", "properties": {"lat": {"type": "number"}}}},
            "properties": {"to": {"$ref": "#/$defs/Loc"}}
        }),
    }];
    let go_grammar = int4_grammar(&go, StructuralTagToolChoice::Required, None, None, false);
    add(
        "ref/object",
        &go,
        &go_grammar,
        int4_call("go", &[("to", r#"{"lat": 1.5}"#)]),
        Some(vec![UnifiedEvent::ToolCall {
            name: "go".into(),
            arguments: json!({"to": {"lat": 1.5}}),
        }]),
        false,
    );
    add(
        "ref/text",
        &go,
        &go_grammar,
        int4_call("go", &[("to", "somewhere")]),
        None,
        false,
    );

    // Beyond vLLM, whose engine holds the grammar back while the model reasons: the
    // grammar can hold the reasoning too, free text up to the token that ends it.
    let reasoning_required =
        int4_grammar(&strict, StructuralTagToolChoice::Required, None, None, true);
    add(
        "reasoning/required-call",
        &strict,
        &reasoning_required,
        format!("thinking{weather_call}"),
        Some(vec![reasoning("thinking"), weather_event()]),
        true,
    );
    add(
        "reasoning/required-message",
        &strict,
        &reasoning_required,
        format!("thinking{}", int4_user("no")),
        None,
        true,
    );
    let reasoning_answer = int4_grammar(
        &[],
        StructuralTagToolChoice::None,
        None,
        Some(&answer_schema),
        true,
    );
    add(
        "reasoning/answer",
        &[],
        &reasoning_answer,
        format!("Let me think.{answer}<｜return｜>"),
        Some(vec![
            reasoning("Let me think."),
            content(r#"{"city": "Paris"}"#),
        ]),
        true,
    );
    add(
        "reasoning/answer-call",
        &[],
        &reasoning_answer,
        format!("Let me think.{weather_call}"),
        None,
        true,
    );
    cases
}

#[test]
#[ignore = "requires lean Python verifier; see tests/check_structural_tag_xgrammar.py"]
fn intellect4_xgrammar() {
    let cases = int4_cases();
    let mut requests: Vec<_> = cases
        .iter()
        .map(|c| json!({"id": c.id, "grammar": c.grammar, "input": c.input}))
        .collect();
    // Each tag is one token of the model's vocabulary: a call fed as those tokens.
    let tags = [
        "<｜tool｜>",
        "<｜name｜>",
        "</｜name｜>",
        "<｜content｜>",
        "<｜arg｜>",
        "</｜content｜>",
        "</｜arg｜>",
        "</｜tool｜>",
        "<｜return｜>",
    ];
    let required = int4_grammar(
        &int4_tools(Some(true)),
        StructuralTagToolChoice::Required,
        None,
        None,
        false,
    );
    let token = |text: &str| 256 + tags.iter().position(|tag| *tag == text).unwrap();
    let mut ids = vec![token("<｜tool｜>"), token("<｜name｜>")];
    ids.extend(b"get_weather".iter().map(|byte| usize::from(*byte)));
    ids.extend([
        token("</｜name｜>"),
        token("<｜content｜>"),
        token("<｜arg｜>"),
    ]);
    ids.push(token("<｜name｜>"));
    ids.extend(b"city".iter().map(|byte| usize::from(*byte)));
    ids.extend([token("</｜name｜>"), token("<｜content｜>")]);
    ids.extend(b"Paris".iter().map(|byte| usize::from(*byte)));
    ids.extend([
        token("</｜content｜>"),
        token("</｜arg｜>"),
        token("</｜content｜>"),
        token("</｜tool｜>"),
        token("<｜return｜>"),
    ]);
    requests.push(json!({
        "id": "intellect4/tokens/call",
        "grammar": required,
        "tokens": tags,
        "token_ids": ids,
    }));
    let results = run_xgrammar(requests);
    let mut failures: Vec<_> = cases
        .iter()
        .zip(&results)
        .filter(|(case, result)| result["complete"] != case.expected.is_some())
        .map(|(case, result)| format!("grammar {}: {result}", case.id))
        .collect();
    if results.last().unwrap()["complete"] != true {
        failures.push(format!("{}", results.last().unwrap()));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    for case in cases.iter().filter(|c| c.expected.is_some()) {
        assert_parser(case);
    }
    eprintln!("{} INTELLECT-4 grammar cases passed", results.len());
}

#[test]
fn intellect4_grammar_positives_parse() {
    for case in int4_cases().iter().filter(|case| case.expected.is_some()) {
        assert_parser(case);
    }
}

#[test]
fn intellect4_tool_choice_none_without_answer_has_no_grammar() {
    let builder = structural_tag_builder_for_family("intellect4").unwrap();
    let tools = int4_tools(None);
    assert!(
        builder
            .build(&StructuralTagContext {
                tools: &tools,
                tool_choice: StructuralTagToolChoice::None,
                parallel_tool_calls: None,
                schema_mode: StructuralTagSchemaMode::Auto,
                structured_output_schema: None,
                starts_in_reasoning: true,
            })
            .unwrap()
            .is_none()
    );
}
