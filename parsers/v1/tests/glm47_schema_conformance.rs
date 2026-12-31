// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[path = "../../tests/glm47_schema_matrix.rs"]
mod matrix;

use dynamo_parsers::tool_calling::jail::{Annotated, JailedStream};
use dynamo_parsers::tool_calling::{
    StructuralTagSchemaMode, ToolCallConfig, ToolCallFormatBuildContext, ToolChoice,
    ToolDefinition, try_tool_call_parse_aggregate,
};
use dynamo_protocols::types::CreateChatCompletionStreamResponse;
use futures::{StreamExt, stream};
use serde_json::value::RawValue;
use serde_json::{Value, json};
use std::collections::HashMap;

fn probe_tool(parameters: Value) -> ToolDefinition {
    ToolDefinition {
        name: "probe".into(),
        parameters: Some(parameters),
        strict: Some(true),
    }
}

fn tool(case: &matrix::Case) -> ToolDefinition {
    probe_tool(case.parameters())
}

fn property_schema(parameter: Value) -> Value {
    json!({"type": "object", "properties": {"value": parameter}})
}

fn build(tools: &[ToolDefinition], mode: StructuralTagSchemaMode) -> anyhow::Result<Value> {
    ToolCallConfig::glm47()
        .structural_tag_builder
        .unwrap()
        .build_tool_call_format(&ToolCallFormatBuildContext {
            tools,
            tool_choice: &ToolChoice::Named("probe".into()),
            parallel_tool_calls: Some(false),
            schema_mode: mode,
            starts_in_reasoning: false,
        })?
        .ok_or_else(|| anyhow::anyhow!("GLM schema matrix must build a tool format"))
}

// Preserve these parser-positive inputs while asserting that v1 never emits a
// grammar which silently discards their constraining $ref siblings.
fn expects_builder_error(case: &matrix::Case) -> bool {
    matches!(
        case.name.as_str(),
        "ref_sibling_integer" | "unresolved_ref_with_type" | "cyclic_ref_with_type"
    )
}

async fn raw_arguments(wire: &str, tool: ToolDefinition) -> String {
    let (mut calls, _) = try_tool_call_parse_aggregate(wire, Some("glm47"), Some(&[tool]))
        .await
        .unwrap();
    assert_eq!(calls.len(), 1, "{wire}");
    calls.pop().unwrap().function.arguments
}

async fn arguments(case: &matrix::Case) -> Value {
    serde_json::from_str(&raw_arguments(&case.wire(), tool(case)).await).unwrap()
}

#[tokio::test]
async fn authored_schema_matrix_preserves_types_and_literals() {
    let mut failures = Vec::new();
    let mut results = Vec::new();
    for case in matrix::cases() {
        let actual = arguments(&case).await;
        let built = build(&[tool(&case)], StructuralTagSchemaMode::Auto);
        let (tag, builder_error) = if expects_builder_error(&case) {
            let error = format!("{:#}", built.unwrap_err());
            assert!(
                error.contains("$ref sibling `type`"),
                "{}: {error}",
                case.name
            );
            (None, Some(error))
        } else {
            (Some(built.unwrap()), None)
        };
        let expected = case.json_first_expected();
        results.push(
            json!({"name":case.name, "schema":case.parameters(), "wire":case.wire(),
            "expected":expected, "actual":actual,
            "tag":tag, "builder_error":builder_error}),
        );
        if actual != expected {
            failures.push(format!("{}: expected {expected}, got {actual}", case.name));
        }
    }
    matrix::write_report("v1", &results);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[tokio::test]
async fn glm47_unions_prefer_json_values() {
    for (schema, raw, expected) in [
        (
            json!({"type": ["string", "integer"]}),
            "-4200",
            json!(-4200),
        ),
        (
            json!({"anyOf": [{"type": "string"}, {"type": "integer"}]}),
            "4821907365",
            json!(4821907365_u64),
        ),
        (
            json!({"oneOf": [{"type": "string"}, {"type": "boolean"}]}),
            "false",
            json!(false),
        ),
        (
            json!({"type": ["string", "integer"]}),
            "hello",
            json!("hello"),
        ),
    ] {
        let actual = raw_arguments(&matrix::wire(raw), probe_tool(property_schema(schema))).await;
        assert_eq!(
            serde_json::from_str::<Value>(&actual).unwrap(),
            json!({"value": expected})
        );
    }
}

#[tokio::test]
async fn glm47_types_relative_refs_from_the_enclosing_resource() {
    let tool = probe_tool(json!({
        "$id": "https://example.org/root",
        "type": "object",
        "$defs": {
            "a": {
                "$id": "nested/",
                "$ref": "shared",
                "$defs": {
                    "text": {"$id": "shared", "type": "string"},
                    "empty": {"type": "null"}
                }
            },
            "z": {"$id": "shared", "type": "integer"}
        },
        "properties": {
            "text": {"$ref": "nested/"},
            "count": {"$ref": "shared"},
            "empty": {"$ref": "./nested/#/$defs/empty"}
        }
    }));
    let wire = concat!(
        "<tool_call>probe",
        "<arg_key>text</arg_key><arg_value>42</arg_value>",
        "<arg_key>count</arg_key><arg_value>42</arg_value>",
        "<arg_key>empty</arg_key><arg_value>null</arg_value>",
        "</tool_call>"
    );
    let actual = raw_arguments(wire, tool).await;
    assert_eq!(
        serde_json::from_str::<Value>(&actual).unwrap(),
        json!({"text": "42", "count": 42, "empty": null})
    );
}

#[tokio::test]
async fn glm47_jail_types_arguments_split_inside_values() {
    let tool = probe_tool(json!({"type": "object", "properties": {
        "count": {"type": ["string", "integer"]},
        "enabled": {"oneOf": [{"type": "string"}, {"type": "boolean"}]}
    }}));
    let chunks = [
        "<tool_call>probe<arg_key>count</arg_key><arg_value>-42",
        "00</arg_value><arg_key>enabled</arg_key><arg_value>fa",
        "lse</arg_value></tool_call>",
    ]
    .map(|content| {
        serde_json::from_value::<Annotated<CreateChatCompletionStreamResponse>>(json!({
            "data": {"id": "test", "object": "chat.completion.chunk", "created": 0, "model": "test",
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": content}}]}
        }))
        .unwrap()
    });
    let responses: Vec<_> = JailedStream::builder()
        .tool_call_parser("glm47")
        .tool_definitions(vec![tool])
        .build()
        .apply_with_finish_reason(stream::iter(chunks))
        .collect()
        .await;
    let calls: Vec<_> = responses
        .into_iter()
        .filter_map(|response| response.data)
        .flat_map(|response| response.choices)
        .filter_map(|choice| choice.delta.tool_calls)
        .flatten()
        .collect();
    assert_eq!(calls.len(), 1);
    let function = calls[0].function.as_ref().unwrap();
    assert_eq!(function.name.as_deref(), Some("probe"));
    let actual: Value = serde_json::from_str(function.arguments.as_deref().unwrap()).unwrap();
    assert_eq!(actual, json!({"count": -4200, "enabled": false}));
}

#[tokio::test]
async fn glm47_uses_only_root_properties_and_keeps_untyped_fallbacks() {
    let mut cases = vec![
        (property_schema(json!({})), "37", json!("37")),
        (
            property_schema(json!({"description": "A value"})),
            "37",
            json!("37"),
        ),
        (
            property_schema(json!({"description": "A value"})),
            "null",
            Value::Null,
        ),
        (property_schema(json!({})), "[1,2]", json!([1, 2])),
        (
            json!({"type": "object", "properties": {}}),
            "null",
            json!("null"),
        ),
    ];
    for keyword in ["anyOf", "oneOf"] {
        let schema = json!({keyword: [
            property_schema(json!({"type": "number"})),
            property_schema(json!({"type": "boolean"}))
        ]});
        cases.push((schema, "-5.5", json!("-5.5")));
    }
    for (schema, raw, expected) in cases {
        let actual = raw_arguments(&matrix::wire(raw), probe_tool(schema)).await;
        assert_eq!(
            serde_json::from_str::<Value>(&actual).unwrap(),
            json!({"value": expected})
        );
    }
}

#[tokio::test]
async fn glm47_numbers_keep_exact_digits_at_integer_boundaries() {
    let text_or_integer = json!({"type": ["string", "integer"]});
    let nullable_integer = json!({"type": ["integer", "null"]});
    for (schema, raw, expected) in [
        (
            text_or_integer.clone(),
            "9007199254740993",
            "9007199254740993",
        ),
        (
            text_or_integer.clone(),
            "18446744073709551615",
            "18446744073709551615",
        ),
        (
            text_or_integer,
            "18446744073709551617",
            r#""18446744073709551617""#,
        ),
        (
            nullable_integer.clone(),
            "18446744073709551617",
            "18446744073709551617",
        ),
        (
            nullable_integer.clone(),
            "-9223372036854775809",
            "-9223372036854775809",
        ),
        (
            nullable_integer.clone(),
            "9007199254740993.0",
            "9007199254740993",
        ),
        (nullable_integer.clone(), "42.0", "42"),
        (nullable_integer, "1e3", "1000"),
        (
            json!({"type": ["string", "number"]}),
            "9007199254740992.5",
            r#""9007199254740992.5""#,
        ),
        (
            json!({"type": "number"}),
            "9007199254740992.5",
            "9007199254740992.5",
        ),
        (
            json!({"type": "number"}),
            "+9007199254740992.5",
            "9007199254740992.5",
        ),
        (json!({"type": "number"}), "+1e2000", "1e2000"),
        (
            json!({"type": "object"}),
            r#"{"n":[9007199254740992.5,1e-400]}"#,
            r#"{"n":[9007199254740992.5,1e-400]}"#,
        ),
    ] {
        let serialized =
            raw_arguments(&matrix::wire(raw), probe_tool(property_schema(schema))).await;
        let actual: HashMap<String, &RawValue> = serde_json::from_str(&serialized).unwrap();
        assert_eq!(actual["value"].get(), expected, "{raw}");
    }
}

#[tokio::test]
#[ignore = "requires python3 with xgrammar and jsonschema"]
async fn authored_schemas_accept_valid_and_reject_invalid_wires() {
    let mut probes = Vec::new();
    for case in matrix::cases().into_iter().filter(|case| case.grammar) {
        let actual = arguments(&case).await;
        assert_eq!(actual, case.json_first_expected(), "{}", case.name);
        let built = build(&[tool(&case)], StructuralTagSchemaMode::Auto);
        if expects_builder_error(&case) {
            let error = format!("{:#}", built.unwrap_err());
            assert!(
                error.contains("$ref sibling `type`"),
                "{}: {error}",
                case.name
            );
        } else {
            probes.push(case.probe(built.unwrap(), actual));
        }
    }
    let case = matrix::cases()
        .into_iter()
        .find(|case| case.name == "const_plain_bare")
        .unwrap();
    for strict in [None, Some(false), Some(true)] {
        for mode in [
            StructuralTagSchemaMode::Auto,
            StructuralTagSchemaMode::Strict,
        ] {
            let mut tool = tool(&case);
            tool.strict = strict;
            let enforce = mode == StructuralTagSchemaMode::Strict || strict != Some(false);
            let mut probe = case.probe(build(&[tool], mode).unwrap(), case.json_first_expected());
            probe["name"] = json!(format!("strict_{strict:?}_{mode:?}"));
            if !enforce {
                probe["accept"] = probe["reject"].take();
                probe["reject"] = json!([]);
            }
            probes.push(probe);
        }
    }
    matrix::check_grammar(&probes);
}

#[test]
fn schema_modes_preserve_declared_schema_unless_explicitly_relaxed() {
    let schema = json!({"type":"object", "properties":{"value":{"const":"auto"}}, "required":["value"], "additionalProperties":false});
    for strict in [None, Some(false), Some(true)] {
        for mode in [
            StructuralTagSchemaMode::Auto,
            StructuralTagSchemaMode::Strict,
        ] {
            let tools = [ToolDefinition {
                name: "probe".into(),
                parameters: Some(schema.clone()),
                strict,
            }];
            let enforce = mode == StructuralTagSchemaMode::Strict || strict != Some(false);
            assert_eq!(
                build(&tools, mode).unwrap()["format"]["content"]["json_schema"],
                if enforce { schema.clone() } else { json!(true) }
            );
        }
    }
}
