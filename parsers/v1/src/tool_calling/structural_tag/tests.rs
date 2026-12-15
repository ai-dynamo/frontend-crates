// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    io::Write,
    process::{Command, Stdio},
};

use serde_json::{Value, json};

use super::TOOL_NAME_PLACEHOLDER;
use super::builder::{
    StructuralTagBuilder, StructuralTagSchemaMode, ToolCallFormatBuildContext,
    uses_declared_tool_schema,
};
use super::dsml::DsmlToolCallsConfig;
use super::format::JsonSchemaStyle;
use super::triggered_tags::TriggeredTagsConfig;
use crate::tool_calling::{ToolCallConfig, ToolChoice, ToolDefinition};

pub(super) fn run_xgrammar(requests: Vec<Value>) -> Vec<Value> {
    let expected_count = requests.len();
    let mut child = Command::new(
        std::env::var_os("CONFORMANCE_GRAMMAR_PYTHON").unwrap_or_else(|| "python3".into()),
    )
    .arg(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../v2/tests/check_structural_tag_xgrammar.py"
    ))
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::inherit())
    .spawn()
    .expect("start XGrammar verifier");
    let mut stdin = child.stdin.take().unwrap();
    let writer = std::thread::spawn(move || {
        stdin
            .write_all(&serde_json::to_vec(&requests).unwrap())
            .unwrap();
    });
    let output = child.wait_with_output().unwrap();
    writer.join().unwrap();
    assert!(output.status.success(), "XGrammar verifier failed");
    let results: Vec<Value> = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(results.len(), expected_count, "verifier skipped cases");
    results
}

fn sample_config() -> TriggeredTagsConfig {
    TriggeredTagsConfig {
        begin_template: format!("<function={}>", TOOL_NAME_PLACEHOLDER),
        end_template: "</function>".to_string(),
        triggers: vec!["<function=".to_string()],
        content_style: JsonSchemaStyle::Json,
        tool_call_ban_tokens: vec!["<tool_call>".to_string()],
        reasoning_end: Some("</think>".to_string()),
    }
}

fn sample_tools() -> Vec<ToolDefinition> {
    vec![
        ToolDefinition {
            name: "add_numbers".to_string(),
            parameters: Some(json!({
                "type": "object",
                "properties": {
                    "a": {"type": "integer"},
                    "b": {"type": "integer"},
                },
                "required": ["a", "b"],
            })),
            strict: None,
        },
        ToolDefinition {
            name: "get_weather".to_string(),
            parameters: Some(json!({
                "type": "object",
                "properties": {
                    "location": {"type": "string"},
                },
                "required": ["location"],
            })),
            strict: None,
        },
    ]
}

fn builder() -> StructuralTagBuilder {
    StructuralTagBuilder::TriggeredTags(sample_config())
}

fn ctx<'a>(
    tool_choice: &'a ToolChoice,
    tools: &'a [ToolDefinition],
    parallel_tool_calls: Option<bool>,
    schema_mode: StructuralTagSchemaMode,
) -> ToolCallFormatBuildContext<'a> {
    ToolCallFormatBuildContext {
        tool_choice,
        tools,
        parallel_tool_calls,
        schema_mode,
        starts_in_reasoning: false,
    }
}

fn ctx_starting_in_reasoning<'a>(
    tool_choice: &'a ToolChoice,
    tools: &'a [ToolDefinition],
) -> ToolCallFormatBuildContext<'a> {
    ToolCallFormatBuildContext {
        tool_choice,
        tools,
        parallel_tool_calls: None,
        schema_mode: StructuralTagSchemaMode::Auto,
        starts_in_reasoning: true,
    }
}

/// Helper: build and unwrap both Result and Option layers.
fn build_unwrap(
    builder: &StructuralTagBuilder,
    tool_choice: &ToolChoice,
    tools: &[ToolDefinition],
    parallel_tool_calls: Option<bool>,
    schema_mode: StructuralTagSchemaMode,
) -> Value {
    let c = ctx(tool_choice, tools, parallel_tool_calls, schema_mode);
    builder
        .build_tool_call_format(&c)
        .expect("build should not error")
        .expect("build should return Some")
}

#[test]
fn required_builds_all_tools_with_at_least_one() {
    let tools = sample_tools();
    let parsed = build_unwrap(
        &builder(),
        &ToolChoice::Required,
        &tools,
        None,
        StructuralTagSchemaMode::Auto,
    );

    assert_eq!(parsed["type"], "structural_tag");
    assert_eq!(parsed["format"]["type"], "triggered_tags");
    assert_eq!(parsed["format"]["at_least_one"], true);
    let tags = parsed["format"]["tags"].as_array().unwrap();
    assert_eq!(tags.len(), 2);
    // Each tag element must have "type": "tag" per xgrammar spec.
    assert_eq!(tags[0]["type"], "tag");
    assert_eq!(tags[0]["begin"], "<function=add_numbers>");
    assert_eq!(tags[1]["type"], "tag");
    assert_eq!(tags[1]["begin"], "<function=get_weather>");
    assert_eq!(tags[0]["end"], "</function>");
}

#[test]
fn auto_builds_all_tools_without_at_least_one() {
    let tools = sample_tools();
    let parsed = build_unwrap(
        &builder(),
        &ToolChoice::Auto,
        &tools,
        None,
        StructuralTagSchemaMode::Auto,
    );

    assert_eq!(parsed["format"]["at_least_one"], false);
    let tags = parsed["format"]["tags"].as_array().unwrap();
    assert_eq!(tags.len(), 2);
    assert_eq!(tags[0]["type"], "tag");
    assert_eq!(tags[1]["type"], "tag");
}

#[test]
fn named_builds_single_tool() {
    let tools = sample_tools();
    let named = ToolChoice::Named("get_weather".to_string());
    let parsed = build_unwrap(
        &builder(),
        &named,
        &tools,
        None,
        StructuralTagSchemaMode::Auto,
    );

    assert_eq!(parsed["format"]["at_least_one"], true);
    let tags = parsed["format"]["tags"].as_array().unwrap();
    assert_eq!(tags.len(), 1);
    assert_eq!(tags[0]["type"], "tag");
    assert_eq!(tags[0]["begin"], "<function=get_weather>");
}

#[test]
fn named_unknown_tool_returns_error() {
    let tools = sample_tools();
    let named = ToolChoice::Named("nonexistent".to_string());
    let c = ctx(&named, &tools, None, StructuralTagSchemaMode::Auto);
    let err = builder()
        .build_tool_call_format(&c)
        .expect_err("should error for unknown tool");
    assert!(
        err.to_string().contains("nonexistent"),
        "error should mention the missing tool name: {err}"
    );
}

fn empty_object_tool() -> ToolDefinition {
    ToolDefinition {
        name: "get_server_time".to_string(),
        parameters: Some(json!({
            "type": "object", "properties": {}, "required": [], "additionalProperties": false
        })),
        strict: None,
    }
}

// Independently authored JSON Pointer collisions: decoding ~0/~1 twice changes
// the target's required fields. Keep the request spelling, not backend refs.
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
    use crate::tool_calling::parsers::get_tool_parser_map;

    for parser in ["qwen3_coder", "nemotron_nano"] {
        let builder = get_tool_parser_map()[parser]
            .structural_tag_builder
            .as_ref()
            .unwrap();
        for (label, schema, schema_accepts_empty) in escaped_empty_argument_schemas() {
            for (policy, strict, mode, unconstrained) in [
                ("strict", Some(true), StructuralTagSchemaMode::Auto, false),
                ("relaxed", Some(false), StructuralTagSchemaMode::Auto, true),
                (
                    "strict-override",
                    Some(false),
                    StructuralTagSchemaMode::Strict,
                    false,
                ),
            ] {
                let tools = [ToolDefinition {
                    name: "f".into(),
                    parameters: Some(schema.clone()),
                    strict,
                }];
                for choice in [
                    ToolChoice::Auto,
                    ToolChoice::Required,
                    ToolChoice::Named("f".into()),
                ] {
                    let tag = build_unwrap(builder, &choice, &tools, Some(false), mode);
                    assert_eq!(tag["format"]["tags"][0]["type"], "tag");
                    assert_eq!(
                        tag["format"]["tags"][0]["end"] == "",
                        unconstrained || schema_accepts_empty,
                        "{parser}/{label}/{policy}/{choice:?}: native empty branch must follow the declared target"
                    );
                }
            }
        }
    }
}

// CONFORMANCE_GRAMMAR_PYTHON=/path/to/python CONFORMANCE_GRAMMAR_VERSION=0.2.7
// cargo test --locked -p dynamo-parsers --lib escaped_local_ref_xml_xgrammar -- --ignored --nocapture
#[test]
#[ignore = "requires lean CPU XGrammar; uses the shared v2 verifier"]
fn escaped_local_ref_xml_xgrammar() {
    use crate::tool_calling::parsers::get_tool_parser_map;
    use std::{
        io::Write,
        process::{Command, Stdio},
    };

    let mut requests = Vec::new();
    let mut expected = Vec::new();
    for parser in ["qwen3_coder", "nemotron_nano"] {
        let builder = get_tool_parser_map()[parser]
            .structural_tag_builder
            .as_ref()
            .unwrap();
        for (label, schema, schema_accepts_empty) in escaped_empty_argument_schemas() {
            for (policy, strict, mode, unconstrained) in [
                ("strict", Some(true), StructuralTagSchemaMode::Auto, false),
                ("relaxed", Some(false), StructuralTagSchemaMode::Auto, true),
                (
                    "strict-override",
                    Some(false),
                    StructuralTagSchemaMode::Strict,
                    false,
                ),
            ] {
                let tools = [ToolDefinition {
                    name: "f".into(),
                    parameters: Some(schema.clone()),
                    strict,
                }];
                for choice in [
                    ToolChoice::Auto,
                    ToolChoice::Required,
                    ToolChoice::Named("f".into()),
                ] {
                    let grammar = build_unwrap(builder, &choice, &tools, Some(false), mode);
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
                        let id = format!("{parser}/{label}/{policy}/{choice:?}/{body}");
                        requests.push(json!({"id":id, "grammar":grammar, "input":input}));
                        expected.push((id, accepted));
                    }
                }
            }
        }
    }
    let python = std::env::var_os("CONFORMANCE_GRAMMAR_PYTHON").unwrap_or_else(|| "python3".into());
    let mut child = Command::new(python)
        .arg(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../v2/tests/check_structural_tag_xgrammar.py"
        ))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("start lean CPU XGrammar verifier");
    let mut stdin = child.stdin.take().unwrap();
    let writer = std::thread::spawn(move || {
        stdin
            .write_all(&serde_json::to_vec(&requests).unwrap())
            .unwrap()
    });
    let output = child.wait_with_output().unwrap();
    writer.join().unwrap();
    assert!(
        output.status.success(),
        "XGrammar worker failed: {}",
        output.status
    );
    let results: Vec<Value> = serde_json::from_slice(&output.stdout).expect("worker JSON");
    assert_eq!(results.len(), expected.len(), "worker skipped cases");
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
        "{} escaped-reference v1 XML grammar cases passed",
        results.len()
    );
}

fn qwen_argument_content(call: &Value) -> &Value {
    if call["end"] == "" && call["content"]["type"] == "or" {
        &call["content"]["elements"][1]["elements"][0]
    } else {
        &call["content"]
    }
}

#[tokio::test]
async fn qwen_native_empty_call_has_no_blank_line_and_preserves_strict_false() {
    use crate::tool_calling::parsers::{get_tool_parser_map, try_tool_call_parse};

    let native = "<tool_call>\n<function=get_server_time>\n</function>\n</tool_call>";
    for parser in ["qwen3_coder", "nemotron_nano"] {
        let config = &get_tool_parser_map()[parser];
        for strict in [None, Some(true), Some(false)] {
            let mut tool = empty_object_tool();
            tool.strict = strict;
            let tools = [tool];
            for choice in [
                ToolChoice::Auto,
                ToolChoice::Required,
                ToolChoice::Named("get_server_time".to_string()),
            ] {
                let tag = build_unwrap(
                    config.structural_tag_builder.as_ref().unwrap(),
                    &choice,
                    &tools,
                    None,
                    StructuralTagSchemaMode::Auto,
                );
                let call = &tag["format"]["tags"][0];
                assert_eq!(
                    format!(
                        "{}{}",
                        call["begin"].as_str().unwrap(),
                        call["content"]["elements"][0]["value"].as_str().unwrap()
                    ),
                    native,
                );
                if strict == Some(false) {
                    assert_eq!(qwen_argument_content(call)["json_schema"], json!(true));
                } else {
                    assert_eq!(
                        *qwen_argument_content(call),
                        json!({"type": "const_string", "value": ""})
                    );
                }
            }
            let (calls, _) = try_tool_call_parse(native, config, Some(&tools))
                .await
                .unwrap();
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].function.name, "get_server_time");
            assert_eq!(
                serde_json::from_str::<Value>(&calls[0].function.arguments).unwrap(),
                json!({})
            );
        }
    }
}

// Opt-in CPU checks: XGRAMMAR_PYTHON=python3 cargo test -p dynamo-parsers --lib
// tool_calling::structural_tag::tests::empty_xml_tool -- --ignored --nocapture
fn check_empty_xml_grammar(check: &str) {
    use std::io::Write;
    use std::process::{Command, Stdio};

    use crate::tool_calling::parsers::get_tool_parser_map;

    let mut tool = empty_object_tool();
    if check == "framing" {
        tool.strict = Some(false);
    }
    let tools = [tool];
    let mut cases = Vec::new();
    for parser in ["qwen3_coder", "nemotron_nano"] {
        let builder = get_tool_parser_map()[parser]
            .structural_tag_builder
            .as_ref()
            .unwrap();
        for choice in [
            ToolChoice::Auto,
            ToolChoice::Required,
            ToolChoice::Named("get_server_time".to_string()),
        ] {
            let tag = build_unwrap(
                builder,
                &choice,
                &tools,
                Some(false),
                StructuralTagSchemaMode::Auto,
            );
            cases.push(json!({"parser": parser, "choice": format!("{choice:?}"), "tag": tag}));
        }
    }
    // Compile actual Rust tags with a byte vocabulary; no model, TRT, or GPU.
    let script = r#"
import importlib.metadata
import json
import sys
import xgrammar as xg

info = xg.TokenizerInfo([bytes([i]) for i in range(256)] + [b""], stop_token_ids=[256])
compiler = xg.GrammarCompiler(info, max_threads=1)
results = []
for case in json.load(sys.stdin):
    result = {"parser": case["parser"], "choice": case["choice"]}
    try:
        compiled = compiler.compile_structural_tag(json.dumps(case["tag"]))
        tag = case["tag"]["format"]["tags"][0]
        matcher = xg.GrammarMatcher(compiled)
        # Official Qwen3-Coder / Nemotron templates do not put a blank line
        # between an empty function's opening and closing tags.
        native = "<tool_call>\n<function=get_server_time>\n</function>\n</tool_call>"
        assert matcher.accept_string(native), "native empty call rejected"
        assert matcher.accept_token(256), "empty call cannot stop"
        assert matcher.is_terminated(), "empty call did not terminate"
        if sys.argv[1] == "bounded_body":
            # The native vLLM failure generated 2039 tabs inside this empty body.
            for body in ["\t", " " * 32, "\n" * 32, "<parameter=unexpected>x</parameter>"]:
                matcher = xg.GrammarMatcher(compiled)
                assert matcher.accept_string(tag["begin"]), "opening envelope rejected"
                assert not matcher.accept_string(body), f"empty tool admits {body!r}"
        if sys.argv[1] == "framing":
            # Non-strict arguments stay unconstrained, but a nonempty body
            # still needs the original newline before the function closer.
            opening = "<tool_call>\n<function=get_server_time>\n"
            body = "<parameter=city>\nParis\n</parameter>"
            closing = "</function>\n</tool_call>"
            for text, expected in [
                (opening + "\n" + closing, True),
                (opening + body + "\n" + closing, True),
                (opening + body + closing, False),
            ]:
                matcher = xg.GrammarMatcher(compiled)
                accepted = matcher.accept_string(text)
                assert accepted == expected, (text, accepted, expected)
                if accepted:
                    assert matcher.accept_token(256)
        result["passed"] = True
    except Exception as exc:
        result.update(passed=False, error=str(exc))
    results.append(result)
print(json.dumps({"xgrammar": importlib.metadata.version("xgrammar"), "checks": results}, indent=2))
assert all(result["passed"] for result in results), "empty XML grammar regression"
"#;
    let python = std::env::var("XGRAMMAR_PYTHON").unwrap_or_else(|_| "python3".to_string());
    let mut child = Command::new(python)
        .env("TVM_FFI_DISABLE_TORCH_C_DLPACK", "1")
        .args(["-c", script, check])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start Python with CPU XGrammar installed");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(&serde_json::to_vec(&cases).unwrap())
        .unwrap();
    let output = child.wait_with_output().unwrap();
    println!("{}", String::from_utf8_lossy(&output.stdout));
    assert!(
        output.status.success(),
        "CPU XGrammar {check} regression failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
#[ignore = "requires CPU XGrammar installed for XGRAMMAR_PYTHON"]
fn empty_xml_tool_compiles_and_terminates() {
    check_empty_xml_grammar("termination");
}

#[test]
#[ignore = "requires CPU XGrammar installed for XGRAMMAR_PYTHON"]
fn empty_xml_tool_rejects_argument_whitespace_loop() {
    check_empty_xml_grammar("bounded_body");
}

#[test]
#[ignore = "requires CPU XGrammar installed for XGRAMMAR_PYTHON"]
fn native_empty_qwen_call_preserves_nonempty_framing() {
    check_empty_xml_grammar("framing");
}

#[tokio::test]
async fn closed_empty_xml_body_round_trips_empty_arguments() {
    use crate::tool_calling::parsers::{get_tool_parser_map, try_tool_call_parse};

    for parser in ["qwen3_coder", "nemotron_nano"] {
        let config = &get_tool_parser_map()[parser];
        for omit_required in [false, true] {
            let mut tool = empty_object_tool();
            if omit_required {
                tool.parameters
                    .as_mut()
                    .unwrap()
                    .as_object_mut()
                    .unwrap()
                    .remove("required");
            }
            let tools = [tool];
            let tag = build_unwrap(
                config.structural_tag_builder.as_ref().unwrap(),
                &ToolChoice::Named("get_server_time".to_string()),
                &tools,
                None,
                StructuralTagSchemaMode::Auto,
            );
            let call = &tag["format"]["tags"][0];
            assert_eq!(
                *qwen_argument_content(call),
                json!({"type": "const_string", "value": ""})
            );
            let native = format!(
                "{}{}",
                call["begin"].as_str().unwrap(),
                call["content"]["elements"][0]["value"].as_str().unwrap()
            );
            let (calls, _) = try_tool_call_parse(&native, config, Some(&tools))
                .await
                .unwrap();
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].function.name, "get_server_time");
            assert_eq!(
                serde_json::from_str::<Value>(&calls[0].function.arguments).unwrap(),
                json!({})
            );
        }
    }
}

#[test]
fn empty_xml_rewrite_preserves_other_schema_constraints() {
    let xml_builder = ToolCallConfig::qwen3_coder()
        .structural_tag_builder
        .unwrap();
    for patch in [
        json!({"properties": {"unit": {"type": "string"}}}),
        json!({"additionalProperties": true}),
        json!({"required": ["missing"]}),
        json!({"minProperties": 1}),
        json!({"patternProperties": {".*": {"type": "string"}}}),
        json!({"$ref": "#/$defs/args", "$defs": {"args": {"type": "object"}}}),
        json!({"allOf": [{"minProperties": 1}]}),
        json!({"not": {}}),
        json!({"description": "Empty arguments"}),
    ] {
        let mut tool = empty_object_tool();
        let schema = tool.parameters.as_mut().unwrap().as_object_mut().unwrap();
        schema.extend(patch.as_object().unwrap().clone());
        let tag = build_unwrap(
            &xml_builder,
            &ToolChoice::Required,
            &[tool.clone()],
            None,
            StructuralTagSchemaMode::Auto,
        );
        assert_eq!(
            qwen_argument_content(&tag["format"]["tags"][0])["json_schema"],
            tool.parameters.unwrap()
        );
    }
}

#[test]
fn empty_xml_rewrite_respects_style_and_schema_policy() {
    let mut tool = empty_object_tool();
    for style in [
        JsonSchemaStyle::Json,
        JsonSchemaStyle::MinimaxXml,
        JsonSchemaStyle::DeepseekXml,
    ] {
        let config = TriggeredTagsConfig {
            content_style: style,
            ..sample_config()
        };
        let tag = build_unwrap(
            &StructuralTagBuilder::TriggeredTags(config),
            &ToolChoice::Required,
            &[tool.clone()],
            None,
            StructuralTagSchemaMode::Auto,
        );
        assert_eq!(
            tag["format"]["tags"][0]["content"]["json_schema"],
            tool.parameters.as_ref().unwrap().clone()
        );
    }
    tool.strict = Some(false);
    let xml_builder = ToolCallConfig::qwen3_coder()
        .structural_tag_builder
        .unwrap();
    let relaxed = build_unwrap(
        &xml_builder,
        &ToolChoice::Required,
        &[tool.clone()],
        None,
        StructuralTagSchemaMode::Auto,
    );
    assert_eq!(
        qwen_argument_content(&relaxed["format"]["tags"][0])["json_schema"],
        json!(true)
    );
    let strict = build_unwrap(
        &xml_builder,
        &ToolChoice::Required,
        &[tool],
        None,
        StructuralTagSchemaMode::Strict,
    );
    assert_eq!(
        *qwen_argument_content(&strict["format"]["tags"][0]),
        json!({"type": "const_string", "value": ""})
    );
}

#[test]
fn required_with_empty_tools_returns_error() {
    let c = ctx(
        &ToolChoice::Required,
        &[],
        None,
        StructuralTagSchemaMode::Auto,
    );
    let err = builder()
        .build_tool_call_format(&c)
        .expect_err("should error for empty tools");
    assert!(
        err.to_string().contains("empty"),
        "error should mention empty tools: {err}"
    );
}

#[test]
fn none_returns_ok_none() {
    let tools = sample_tools();
    let c = ctx(
        &ToolChoice::None,
        &tools,
        None,
        StructuralTagSchemaMode::Auto,
    );
    let result = builder()
        .build_tool_call_format(&c)
        .expect("should not error");
    assert!(result.is_none());
}

#[test]
fn auto_with_empty_tools_returns_ok_none() {
    let c = ctx(&ToolChoice::Auto, &[], None, StructuralTagSchemaMode::Auto);
    let result = builder()
        .build_tool_call_format(&c)
        .expect("should not error");
    assert!(result.is_none());
}

#[test]
fn parallel_false_sets_stop_after_first() {
    let tools = sample_tools();
    let parsed = build_unwrap(
        &builder(),
        &ToolChoice::Required,
        &tools,
        Some(false),
        StructuralTagSchemaMode::Auto,
    );

    assert_eq!(parsed["format"]["stop_after_first"], true);
}

#[test]
fn parallel_true_does_not_stop_after_first() {
    let tools = sample_tools();
    let parsed = build_unwrap(
        &builder(),
        &ToolChoice::Required,
        &tools,
        Some(true),
        StructuralTagSchemaMode::Auto,
    );

    assert_eq!(parsed["format"]["stop_after_first"], false);
}

#[test]
fn omitted_strict_uses_declared_schema() {
    let tools = sample_tools();
    let parsed = build_unwrap(
        &builder(),
        &ToolChoice::Required,
        &tools,
        None,
        StructuralTagSchemaMode::Auto,
    );

    let tags = parsed["format"]["tags"].as_array().unwrap();
    assert!(tags[0]["content"]["json_schema"]["properties"]["a"].is_object());
    assert!(tags[1]["content"]["json_schema"]["properties"]["location"].is_object());
}

#[test]
fn explicit_strict_false_uses_unconstrained_schema() {
    let mut tools = sample_tools();
    tools[0].strict = Some(false);
    let parsed = build_unwrap(
        &builder(),
        &ToolChoice::Required,
        &tools,
        None,
        StructuralTagSchemaMode::Auto,
    );

    let tags = parsed["format"]["tags"].as_array().unwrap();
    assert_eq!(tags[0]["content"]["json_schema"], json!(true));
    assert!(tags[1]["content"]["json_schema"]["properties"]["location"].is_object());
}

#[test]
fn strict_schema_mode_uses_real_schema_for_all() {
    let mut tools = sample_tools();
    tools[0].strict = Some(false);
    let parsed = build_unwrap(
        &builder(),
        &ToolChoice::Required,
        &tools,
        None,
        StructuralTagSchemaMode::Strict,
    );

    let tags = parsed["format"]["tags"].as_array().unwrap();
    assert!(tags[0]["content"]["json_schema"]["properties"]["a"].is_object());
    assert!(tags[1]["content"]["json_schema"]["properties"]["location"].is_object());
}

#[test]
fn schema_policy_treats_only_explicit_false_as_opt_out() {
    let mut tool = sample_tools().remove(0);

    tool.strict = None;
    assert!(uses_declared_tool_schema(&tool, false));

    tool.strict = Some(true);
    assert!(uses_declared_tool_schema(&tool, false));

    tool.strict = Some(false);
    assert!(!uses_declared_tool_schema(&tool, false));
    assert!(uses_declared_tool_schema(&tool, true));
}

/// ai-dynamo/dynamo#17661: a JSON-pointer-escaped `$ref` target reaches the
/// grammar backend in the literal spelling it resolves, on every builder.
fn escaped_ref_tool() -> ToolDefinition {
    ToolDefinition {
        name: "select_model".to_string(),
        parameters: Some(json!({
            "type": "object",
            "properties": {"model_name": {"$ref": "#/$defs/registry~1Model~0v1%20name"}},
            "$defs": {"registry/Model~v1 name": {"type": "string"}},
            "required": ["model_name"],
        })),
        strict: Some(true),
    }
}

#[test]
fn escaped_local_ref_targets_are_canonicalized_in_every_builder() {
    let tools = vec![escaped_ref_tool()];
    let parsed = build_unwrap(
        &builder(),
        &ToolChoice::Required,
        &tools,
        None,
        StructuralTagSchemaMode::Auto,
    );
    let schema = &parsed["format"]["tags"][0]["content"]["json_schema"];
    assert_eq!(
        schema["properties"]["model_name"]["$ref"],
        "#/$defs/registry_Model_v1_name"
    );
    assert_eq!(
        schema["$defs"],
        json!({"registry_Model_v1_name": {"type": "string"}})
    );

    // K2 and Inkling forward JSON schemas; K3 resolves typed XTML arguments.
    // None may carry the escaped reference spelling.
    let serialized_tag = |native: StructuralTagBuilder| {
        build_unwrap(
            &native,
            &ToolChoice::Required,
            &tools,
            None,
            StructuralTagSchemaMode::Auto,
        )
        .to_string()
    };
    let k2 = serialized_tag(StructuralTagBuilder::KimiK2);
    assert!(!k2.contains("registry~1Model"), "{k2}");
    assert!(k2.contains("#/$defs/registry_Model_v1_name"), "{k2}");
    let inkling = serialized_tag(StructuralTagBuilder::Inkling);
    assert!(!inkling.contains("registry~1Model"), "{inkling}");
    assert!(
        inkling.contains("#/$defs/registry_Model_v1_name"),
        "{inkling}"
    );
    let k3 = serialized_tag(StructuralTagBuilder::KimiK3);
    assert!(!k3.contains("registry~1Model"), "{k3}");
    assert!(k3.contains(r#"key=\"model_name\" type=\"string\""#), "{k3}");
}

#[test]
fn tool_call_ban_tag_bans_tokens() {
    let result = builder()
        .build_tool_call_ban()
        .expect("should serialize")
        .expect("should build");

    assert_eq!(result["type"], "structural_tag");
    assert_eq!(result["format"]["type"], "tag");
    assert_eq!(result["format"]["content"]["type"], "any_tokens");
    assert_eq!(
        result["format"]["content"]["exclude_tokens"][0],
        "<tool_call>"
    );
}

#[test]
fn tool_call_ban_empty_tokens_returns_none() {
    let mut config = sample_config();
    config.tool_call_ban_tokens = vec![];
    let b = StructuralTagBuilder::TriggeredTags(config);
    assert!(b.build_tool_call_ban().expect("should serialize").is_none());
}

#[test]
fn required_starting_in_reasoning_wraps_tool_calls_in_sequence() {
    let tools = sample_tools();
    let c = ctx_starting_in_reasoning(&ToolChoice::Required, &tools);

    let parsed = builder()
        .build_tool_call_format(&c)
        .expect("build should not error")
        .expect("build should return Some");

    assert_eq!(parsed["format"]["type"], "sequence");
    assert_eq!(parsed["format"]["elements"][0]["type"], "tag");
    assert_eq!(parsed["format"]["elements"][0]["begin"], "");
    assert_eq!(
        parsed["format"]["elements"][0]["content"]["type"],
        "any_text"
    );
    assert_eq!(parsed["format"]["elements"][0]["end"], "</think>");
    assert_eq!(parsed["format"]["elements"][1]["type"], "triggered_tags");
}

#[test]
fn auto_starting_in_reasoning_keeps_plain_tool_call_format() {
    let tools = sample_tools();
    let c = ctx_starting_in_reasoning(&ToolChoice::Auto, &tools);

    let parsed = builder()
        .build_tool_call_format(&c)
        .expect("build should not error")
        .expect("build should return Some");

    assert_eq!(parsed["format"]["type"], "triggered_tags");
}

// ---- DSML builder tests ----

fn dsml_config() -> DsmlToolCallsConfig {
    DsmlToolCallsConfig {
        trigger: "<｜DSML｜function_calls>".to_string(),
        block_begin: "<｜DSML｜function_calls>\n".to_string(),
        block_end: "</｜DSML｜function_calls>".to_string(),
        invoke_begin_template: format!("<｜DSML｜invoke name=\"{}\">\n", TOOL_NAME_PLACEHOLDER),
        invoke_end: "</｜DSML｜invoke>\n".to_string(),
        separator: "".to_string(),
        tool_call_ban_tokens: vec![],
        reasoning_end: Some("</think>".to_string()),
    }
}

fn dsml_builder() -> StructuralTagBuilder {
    StructuralTagBuilder::DsmlToolCalls(dsml_config())
}

fn dsml_build_unwrap(
    tool_choice: &ToolChoice,
    tools: &[ToolDefinition],
    parallel_tool_calls: Option<bool>,
    schema_mode: StructuralTagSchemaMode,
) -> Value {
    let c = ctx(tool_choice, tools, parallel_tool_calls, schema_mode);
    dsml_builder()
        .build_tool_call_format(&c)
        .expect("build should not error")
        .expect("build should return Some")
}

#[test]
fn dsml_required_builds_nested_structure() {
    let tools = sample_tools();
    let parsed = dsml_build_unwrap(
        &ToolChoice::Required,
        &tools,
        None,
        StructuralTagSchemaMode::Auto,
    );

    // Top level: structural_tag
    assert_eq!(parsed["type"], "structural_tag");

    // Outer: triggered_tags with one block tag
    let fmt = &parsed["format"];
    assert_eq!(fmt["type"], "triggered_tags");
    assert_eq!(fmt["triggers"][0], "<｜DSML｜function_calls>");
    assert_eq!(fmt["at_least_one"], true);
    assert_eq!(fmt["stop_after_first"], false);
    assert!(fmt.get("excludes").is_none());

    let outer_tags = fmt["tags"].as_array().unwrap();
    assert_eq!(outer_tags.len(), 1);

    // Block tag wrapping the invokes
    let block = &outer_tags[0];
    assert_eq!(block["type"], "tag");
    assert_eq!(block["begin"], "<｜DSML｜function_calls>\n");
    assert_eq!(block["end"], "</｜DSML｜function_calls>");

    // Inner: tags_with_separator
    let inner = &block["content"];
    assert_eq!(inner["type"], "tags_with_separator");
    assert_eq!(inner["separator"], "");
    assert_eq!(inner["at_least_one"], true);
    assert_eq!(inner["stop_after_first"], false);

    // Per-tool invoke tags
    let invoke_tags = inner["tags"].as_array().unwrap();
    assert_eq!(invoke_tags.len(), 2);
    assert_eq!(invoke_tags[0]["type"], "tag");
    assert_eq!(
        invoke_tags[0]["begin"],
        "<｜DSML｜invoke name=\"add_numbers\">\n"
    );
    assert_eq!(invoke_tags[0]["end"], "</｜DSML｜invoke>\n");
    assert_eq!(invoke_tags[0]["content"]["type"], "json_schema");
    assert_eq!(invoke_tags[0]["content"]["style"], "deepseek_xml");

    assert_eq!(
        invoke_tags[1]["begin"],
        "<｜DSML｜invoke name=\"get_weather\">\n"
    );
}

#[test]
fn dsml_auto_sets_inner_at_least_one() {
    let tools = sample_tools();
    let parsed = dsml_build_unwrap(
        &ToolChoice::Auto,
        &tools,
        None,
        StructuralTagSchemaMode::Auto,
    );

    assert_eq!(parsed["format"]["at_least_one"], false);
    assert_eq!(parsed["format"]["stop_after_first"], false);
    let inner = &parsed["format"]["tags"][0]["content"];
    assert_eq!(inner["at_least_one"], true);
}

#[test]
fn dsml_named_builds_single_invoke() {
    let tools = sample_tools();
    let named = ToolChoice::Named("get_weather".to_string());
    let parsed = dsml_build_unwrap(&named, &tools, None, StructuralTagSchemaMode::Auto);

    let invoke_tags = parsed["format"]["tags"][0]["content"]["tags"]
        .as_array()
        .unwrap();
    assert_eq!(invoke_tags.len(), 1);
    assert_eq!(
        invoke_tags[0]["begin"],
        "<｜DSML｜invoke name=\"get_weather\">\n"
    );
}

#[test]
fn dsml_parallel_false_sets_stop_after_first() {
    let tools = sample_tools();
    let parsed = dsml_build_unwrap(
        &ToolChoice::Required,
        &tools,
        Some(false),
        StructuralTagSchemaMode::Auto,
    );

    assert_eq!(parsed["format"]["stop_after_first"], true);
    let inner = &parsed["format"]["tags"][0]["content"];
    assert_eq!(inner["stop_after_first"], true);
}

#[test]
fn dsml_none_returns_ok_none() {
    let tools = sample_tools();
    let c = ctx(
        &ToolChoice::None,
        &tools,
        None,
        StructuralTagSchemaMode::Auto,
    );
    let result = dsml_builder()
        .build_tool_call_format(&c)
        .expect("should not error");
    assert!(result.is_none());
}

#[test]
fn dsml_required_starting_in_reasoning_wraps_tool_calls_in_sequence() {
    let tools = sample_tools();
    let c = ctx_starting_in_reasoning(&ToolChoice::Required, &tools);

    let parsed = dsml_builder()
        .build_tool_call_format(&c)
        .expect("build should not error")
        .expect("build should return Some");

    assert_eq!(parsed["format"]["type"], "sequence");
    assert_eq!(parsed["format"]["elements"][0]["end"], "</think>");
    assert_eq!(parsed["format"]["elements"][1]["type"], "triggered_tags");
    assert_eq!(
        parsed["format"]["elements"][1]["triggers"][0],
        "<｜DSML｜function_calls>"
    );
}

#[test]
fn deepseek_v4_config_builds_tool_calls_block() {
    let tools = sample_tools();
    let config = ToolCallConfig::deepseek_v4();
    let builder = config
        .structural_tag_builder
        .as_ref()
        .expect("deepseek_v4 should provide a structural tag builder");
    let c = ctx(
        &ToolChoice::Required,
        &tools,
        None,
        StructuralTagSchemaMode::Auto,
    );
    let parsed = builder
        .build_tool_call_format(&c)
        .expect("build should not error")
        .expect("build should return Some");

    let fmt = &parsed["format"];
    assert_eq!(fmt["type"], "triggered_tags");
    assert_eq!(fmt["triggers"][0], "<｜DSML｜tool_calls>");
    assert_eq!(fmt["at_least_one"], true);
    assert!(fmt.get("excludes").is_none());

    let block = &fmt["tags"][0];
    assert_eq!(block["type"], "tag");
    assert_eq!(block["begin"], "<｜DSML｜tool_calls>\n");
    assert_eq!(block["end"], "</｜DSML｜tool_calls>");

    let inner = &block["content"];
    assert_eq!(inner["type"], "tags_with_separator");
    assert_eq!(inner["at_least_one"], true);
    assert_eq!(inner["separator"], "");

    let invoke_tags = inner["tags"].as_array().unwrap();
    assert_eq!(invoke_tags.len(), 2);
    assert_eq!(
        invoke_tags[0]["begin"],
        "<｜DSML｜invoke name=\"add_numbers\">\n"
    );
    assert_eq!(invoke_tags[0]["end"], "</｜DSML｜invoke>\n");
    assert_eq!(invoke_tags[0]["content"]["style"], "deepseek_xml");
}

/// Round-trip every supported parser through the real parser map.
#[test]
fn parser_map_structural_tag_smoke() {
    fn check_json_nodes(format: &Value, parser: &str) -> usize {
        match format {
            Value::Object(_) if format["type"] == "json_schema" => {
                assert_eq!(format["max_whitespace_cnt"], 16, "{parser}: {format}");
                1
            }
            Value::Object(fields) => fields
                .values()
                .map(|node| check_json_nodes(node, parser))
                .sum(),
            Value::Array(elements) => elements
                .iter()
                .map(|node| check_json_nodes(node, parser))
                .sum(),
            _ => 0,
        }
    }

    let map = crate::tool_calling::parsers::get_tool_parser_map();
    let names: std::collections::BTreeSet<_> = [
        "hermes",
        "qwen25",
        "qwen3_coder",
        "deepseek_v3_2",
        "deepseek_v4",
        "kimi_k2",
        "kimi_k3",
        "inkling",
    ]
    .into_iter()
    .chain(
        map.iter()
            .filter_map(|(&name, cfg)| cfg.structural_tag_builder.as_ref().map(|_| name)),
    )
    .collect();
    let tools = sample_tools();
    let mut relaxed_tools = tools.clone();
    relaxed_tools[1].strict = Some(false);
    for name in names {
        let builder = map[name]
            .structural_tag_builder
            .as_ref()
            .unwrap_or_else(|| panic!("'{name}' has no structural_tag_builder"));
        for choice in [
            ToolChoice::Auto,
            ToolChoice::Required,
            ToolChoice::Named("add_numbers".into()),
        ] {
            for tools in [&tools, &relaxed_tools] {
                let c = ctx(&choice, tools, None, StructuralTagSchemaMode::Auto);
                let tag = builder
                    .build_tool_call_format(&c)
                    .unwrap_or_else(|e| panic!("'{name}' failed: {e}"))
                    .unwrap_or_else(|| panic!("'{name}' returned no grammar for {choice:?}"));
                assert_eq!(tag["type"], "structural_tag", "'{name}'");
                assert!(
                    check_json_nodes(&tag, name) > 0,
                    "'{name}' emitted no JSON schema"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires lean CPU XGrammar; uses the shared v2 verifier"]
fn legacy_tool_argument_whitespace_xgrammar() {
    let note = format!("left{}right", " ".repeat(32));
    let tools = [ToolDefinition {
        name: "record".into(),
        parameters: Some(json!({
            "type": "object",
            "properties": {"details": {
                "type": "object",
                "properties": {"note": {"type": "string"}},
                "required": ["note"],
                "additionalProperties": false
            }},
            "required": ["details"],
            "additionalProperties": false
        })),
        strict: Some(true),
    }];
    let request = ctx(
        &ToolChoice::Required,
        &tools,
        Some(false),
        StructuralTagSchemaMode::Auto,
    );
    let map = crate::tool_calling::parsers::get_tool_parser_map();
    let cases = [
        (
            "hermes",
            "<tool_call>\n{\"name\": \"record\", \"arguments\": {\"details\":{",
            "}}}\n</tool_call>",
        ),
        (
            "qwen3_coder",
            "<tool_call>\n<function=record>\n<parameter=details>\n{",
            "}\n</parameter>\n</function>\n</tool_call>",
        ),
        (
            "deepseek_v3_2",
            "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"record\">\n<｜DSML｜parameter name=\"details\" string=\"false\">{",
            "}</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>",
        ),
        (
            "deepseek_v4",
            "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"record\">\n<｜DSML｜parameter name=\"details\" string=\"false\">{",
            "}</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
        ),
        (
            "glm47",
            "<tool_call>record<arg_key>details</arg_key><arg_value>{",
            "}</arg_value></tool_call>",
        ),
        (
            "kimi_k2",
            "<|tool_calls_section_begin|><|tool_call_begin|>functions.record:0<|tool_call_argument_begin|>{\"details\":{",
            "}}<|tool_call_end|><|tool_calls_section_end|>",
        ),
        (
            "kimi_k3",
            "<|open|>tools<|sep|><|open|>call tool=\"record\" index=\"1\"<|sep|><|open|>argument key=\"details\" type=\"object\"<|sep|>{",
            "}<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|>",
        ),
        (
            "inkling",
            "<|content_invoke_tool_json|>{\"name\":\"record\",\"args\":{\"details\":{",
            "}}}<|end_message|>",
        ),
    ];
    let mut requests = Vec::new();
    let mut rejected_prefixes = Vec::new();
    for (family, prefix, suffix) in cases {
        let grammar = map[family]
            .structural_tag_builder
            .as_ref()
            .unwrap()
            .build_tool_call_format(&request)
            .unwrap()
            .unwrap();
        let mut gaps = vec![(family, prefix, format!("\"note\":\"{note}\"{suffix}"))];
        if family == "inkling" {
            gaps.push((
                "inkling-envelope",
                "<|content_invoke_tool_json|>{",
                format!("\"name\":\"record\",\"args\":{{\"details\":{{\"note\":\"{note}\"}}}}}}<|end_message|>"),
            ));
        }
        for (label, prefix, suffix) in gaps {
            let accepted_prefix = format!("{prefix}{}", "\t".repeat(16));
            rejected_prefixes.push(format!("{accepted_prefix}\t"));
            requests.extend([
                json!({"id": format!("{label}/at-limit"), "grammar": grammar, "input": format!("{accepted_prefix}{suffix}")}),
                json!({"id": format!("{label}/overflow"), "grammar": grammar, "input": format!("{prefix}{}{suffix}", "\t".repeat(4096))}),
            ]);
        }
    }
    let results = run_xgrammar(requests);
    let mut failures = Vec::new();
    for (pair, rejected_prefix) in results.chunks_exact(2).zip(rejected_prefixes) {
        if pair[0]["complete"] != true {
            failures.push(format!("valid call was rejected: {}", pair[0]));
        }
        if pair[1]["accepted"] != false || pair[1]["rejected_prefix"] != rejected_prefix {
            failures.push(format!("17th formatting tab was not rejected: {}", pair[1]));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
