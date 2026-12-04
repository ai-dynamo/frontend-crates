// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// GLM-4.7 and MiniMax-M3 write argument values as bare text. These cases pin
// how that text is typed against the tool schema through the public parsers.

use dynamo_parsers_v2::{
    Tool, UnifiedEvent, UnifiedParserExt, UnifiedParserInit, assemble,
    create_unified_parser_for_family,
};
use serde_json::{Map, Value, json};

fn parse(family: &str, schema: Value, input: &str) -> Value {
    let tools = vec![Tool {
        name: "record".into(),
        description: None,
        parameters: schema,
        strict: None,
    }];
    let mut parser = create_unified_parser_for_family(family, &tools).unwrap();
    parser
        .initialize_request(UnifiedParserInit::default())
        .unwrap();
    let mut events = parser.push(input).unwrap();
    events.extend(parser.finish().unwrap().events);
    match assemble(&events).as_slice() {
        [UnifiedEvent::ToolCall { arguments, .. }] => arguments.clone(),
        other => panic!("expected one tool call, got {other:?}"),
    }
}

fn minimax_m3(schema: Value, body: &str) -> Value {
    let body = body.replace('<', "]<]minimax[>[<");
    let input = format!(
        "]<]minimax[>[<tool_call>]<]minimax[>[<invoke name=\"record\">{body}]<]minimax[>[</invoke>]<]minimax[>[</tool_call>"
    );
    parse("minimax_m3", schema, &input)
}

fn glm47(schema: Value, value: &str) -> Value {
    let input = format!(
        "<tool_call>record<arg_key>value</arg_key><arg_value>{value}</arg_value></tool_call>"
    );
    parse("glm47", schema, &input)
}

fn object(property: Value) -> Value {
    json!({"type": "object", "properties": {"value": property}})
}

// Many `$defs` models must not stop references from resolving: the `$id`
// resources are found by one pass over the whole schema.
#[test]
fn references_resolve_in_large_schemas() {
    let mut defs = Map::new();
    for model in 0..300 {
        let fields: Map<String, Value> = (0..15)
            .map(|field| (format!("f{field}"), json!({"type": "string"})))
            .collect();
        defs.insert(
            format!("M{model}"),
            json!({"type": "object", "properties": fields}),
        );
    }
    defs.insert("Int".into(), json!({"type": "integer"}));
    defs.insert("Nullable".into(), json!({"type": ["string", "null"]}));
    let schema = json!({
        "type": "object",
        "$defs": defs,
        "properties": {
            "count": {"$ref": "#/$defs/Int"},
            "note": {"$ref": "#/$defs/Nullable"},
            "payload": {"type": "object", "properties": {"count": {"$ref": "#/$defs/Int"}}}
        }
    });
    assert_eq!(
        minimax_m3(
            schema,
            "<count>3</count><note>null</note><payload><count>3</count></payload>"
        ),
        json!({"count": 3, "note": null, "payload": {"count": 3}})
    );
}

// A fragment reference resolves against the nearest enclosing `$id`
// resource, not the root.
#[test]
fn references_resolve_against_the_enclosing_resource() {
    let schema = json!({
        "type": "object",
        "$defs": {"T": {"type": "integer"}},
        "properties": {
            "payload": {
                "$id": "https://example.test/payload",
                "$defs": {"T": {"type": "string"}},
                "type": "object",
                "properties": {"count": {"$ref": "#/$defs/T"}}
            },
            "count": {"$ref": "#/$defs/T"}
        }
    });
    assert_eq!(
        minimax_m3(
            schema,
            "<payload><count>42</count></payload><count>42</count>"
        ),
        json!({"payload": {"count": "42"}, "count": 42})
    );
}

// An array item is typed like a scalar parameter with the same schema.
#[test]
fn array_items_follow_the_scalar_policy() {
    let schema = json!({
        "type": "object",
        "properties": {
            "scalar": {"type": ["string", "integer"]},
            "items": {"type": "array", "items": {"type": ["string", "integer"]}}
        }
    });
    assert_eq!(
        minimax_m3(
            schema,
            "<scalar>42</scalar><items><item>42</item><item>007</item></items>"
        ),
        json!({"scalar": 42, "items": [42, "007"]})
    );
}

// A string-only schema keeps text whose JSON reading it does not type, even
// when its `enum` rejects the text.
#[test]
fn string_only_schemas_keep_text() {
    let schema = object(json!({"type": ["string"], "enum": ["auto"]}));
    assert_eq!(glm47(schema.clone(), "[]"), json!({"value": "[]"}));
    assert_eq!(
        minimax_m3(schema, "<value>[]</value>"),
        json!({"value": "[]"})
    );
}

// Numeric bounds decide which branch of a union admits the number.
#[test]
fn numeric_bounds_select_the_union_branch() {
    let schema = object(json!({"anyOf": [
        {"type": "string"},
        {"type": "integer", "minimum": 0}
    ]}));
    for (text, want) in [("42", json!(42)), ("-5", json!("-5"))] {
        assert_eq!(
            glm47(schema.clone(), text),
            json!({"value": want}),
            "glm47 {text}"
        );
        assert_eq!(
            minimax_m3(schema.clone(), &format!("<value>{text}</value>")),
            json!({"value": want}),
            "minimax_m3 {text}"
        );
    }
}
