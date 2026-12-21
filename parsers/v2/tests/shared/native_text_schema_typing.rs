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

#[test]
fn dynamic_parameters_use_their_schema_for_native_text() {
    let schema = json!({
        "type": "object",
        "properties": {"station": {"type": "string"}},
        "patternProperties": {
            "^table_[0-9]+$": {"type": "integer"},
            "^code_": {"type": "string"}
        },
        "additionalProperties": {"type": "integer"}
    });
    let want = json!({"station": "007", "table_4": 3, "code_a": "12", "rain_mm": 12});
    let glm = concat!(
        "<tool_call>record<arg_key>station</arg_key><arg_value>007</arg_value>",
        "<arg_key>table_4</arg_key><arg_value>3</arg_value>",
        "<arg_key>code_a</arg_key><arg_value>12</arg_value>",
        "<arg_key>rain_mm</arg_key><arg_value>12</arg_value></tool_call>"
    );
    let m3 = "<station>007</station><table_4>3</table_4><code_a>12</code_a><rain_mm>12</rain_mm>";
    assert_eq!(parse("glm47", schema.clone(), glm), want);
    assert_eq!(minimax_m3(schema, m3), want);
}

#[test]
fn dynamic_parameters_do_not_guess_from_digits() {
    for schema in [
        json!({"additionalProperties": true}),
        json!({"additionalProperties": false}),
        json!({"patternProperties": {"^other": {"type": "integer"}}}),
        json!({"patternProperties": {"val": true}, "additionalProperties": {"type": "integer"}}),
        json!({"patternProperties": {"[": {}}, "additionalProperties": {"type": "integer"}}),
        json!({"patternProperties": {"^va": {"type": "integer"}, "ue$": {"type": "string"}}}),
    ] {
        let want = json!({"value": "007"});
        assert_eq!(glm47(schema.clone(), "007"), want, "{schema}");
        assert_eq!(
            minimax_m3(schema.clone(), "<value>007</value>"),
            want,
            "{schema}"
        );
    }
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
// resource, not the root. The nested resource types the number, so a missing
// reference or a dropped `$id` would both leave the text a string.
#[test]
fn references_resolve_against_the_enclosing_resource() {
    let schema = json!({
        "type": "object",
        "$defs": {"T": {"type": "string"}},
        "properties": {
            "payload": {
                "$id": "https://example.test/payload",
                "$defs": {"T": {"type": "integer"}},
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
        json!({"payload": {"count": 42}, "count": "42"})
    );
}

// Equal declarations in several root variants are one schema when they lie in
// one `$id` resource, so nested tags keep their child types.
#[test]
fn equal_variant_declarations_merge_within_a_resource() {
    let payload = json!({"type": "object", "properties": {"n": {"type": "integer"}}});
    let schema = json!({
        "type": "object",
        "properties": {},
        "oneOf": [
            {"required": ["mode"], "properties": {"mode": {"const": "a"}, "payload": payload}},
            {"required": ["mode"], "properties": {"mode": {"const": "b"}, "payload": payload}}
        ]
    });
    let body = "<mode>a</mode><payload><n>42</n></payload>";
    let want = json!({"mode": "a", "payload": {"n": 42}});
    assert_eq!(minimax_m3(schema.clone(), body), want);
    assert_eq!(minimax_m3(with_nested_resource(schema), body), want);
}

// Equal `$ref` text in two `$id` resources names two schemas: here a string
// and an integer, so the number is typed by their union.
#[test]
fn equal_references_in_two_resources_stay_distinct() {
    let variant = |id: &str, kind: &str| {
        json!({
            "$id": id,
            "$defs": {"T": {"type": kind}},
            "properties": {"n": {"$ref": "#/$defs/T"}}
        })
    };
    let schema = json!({
        "type": "object",
        "oneOf": [variant("https://e.test/a", "string"), variant("https://e.test/b", "integer")]
    });
    assert_eq!(minimax_m3(schema, "<n>42</n>"), json!({"n": 42}));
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

// An item keeps the text when the scalar policy does: the integer reading
// breaks both branches, and only the string fits.
#[test]
fn array_items_keep_text_the_scalar_policy_keeps() {
    let item = json!({"anyOf": [{"const": "42"}, {"type": "integer", "minimum": 100}]});
    let schema = json!({
        "type": "object",
        "properties": {"value": item, "list": {"type": "array", "items": item}}
    });
    assert_eq!(
        minimax_m3(schema, "<value>42</value><list><item>42</item></list>"),
        json!({"value": "42", "list": ["42"]})
    );
}

// Items decide on the intersection of their item schemas, as a scalar does on
// the intersection of its declarations: only the string fits both here.
#[test]
fn intersected_item_schemas_keep_text_the_scalar_policy_keeps() {
    let a = json!({"anyOf": [{"const": "42"}, {"type": "integer", "minimum": 100}]});
    let b = json!({"type": ["string", "integer"]});
    let schema = json!({
        "type": "object",
        "properties": {
            "value": {"allOf": [a, b]},
            "list": {"allOf": [{"type": "array", "items": a}, {"type": "array", "items": b}]}
        }
    });
    assert_eq!(
        minimax_m3(schema, "<value>42</value><list><item>42</item></list>"),
        json!({"value": "42", "list": ["42"]})
    );
}

// Array `oneOf` branches keep their own `items`: the integer item would match
// both branches, so only the text fits exactly one, as for the scalar.
#[test]
fn array_one_of_branches_keep_their_own_items() {
    let schema = json!({
        "type": "object",
        "properties": {
            "value": {"oneOf": [{"type": ["string", "integer"]}, {"type": "integer"}]},
            "list": {"oneOf": [
                {"type": "array", "items": {"type": ["string", "integer"]}},
                {"type": "array", "items": {"type": "integer"}}
            ]},
            "either": {"anyOf": [
                {"type": "array", "items": {"type": "integer"}},
                {"type": "array", "items": {"type": "string"}}
            ]}
        }
    });
    // An item may not pick a different branch from its neighbours: `42` stays
    // text because the string branch admits it, so the array fits that branch.
    assert_eq!(
        minimax_m3(
            schema,
            "<value>42</value><list><item>42</item></list><either><item>42</item><item>hello</item></either>"
        ),
        json!({"value": "42", "list": ["42"], "either": ["42", "hello"]})
    );
}

// `uniqueItems` ties items to each other, so they keep their text rather than
// becoming equal numbers; a plain item array types an object item like a
// scalar.
#[test]
fn linked_items_keep_text_and_plain_items_take_objects() {
    let schema = json!({
        "type": "object",
        "properties": {
            "unique": {"type": "array", "uniqueItems": true, "items": {"type": ["string", "integer"]}},
            "objects": {"type": "array", "items": {"type": ["string", "object"]}}
        }
    });
    assert_eq!(
        minimax_m3(
            schema,
            r#"<unique><item>42</item><item> 42 </item></unique><objects><item>{"x":1}</item></objects>"#
        ),
        json!({"unique": ["42", " 42 "], "objects": [{"x": 1}]})
    );
}

// `uniqueItems: false` constrains nothing, so items stay typed.
#[test]
fn unique_items_false_does_not_link_items() {
    let schema = object(json!({
        "type": "array",
        "uniqueItems": false,
        "items": {"type": ["string", "integer"]}
    }));
    assert_eq!(
        minimax_m3(schema, "<value><item>42</item></value>"),
        json!({"value": [42]})
    );
}

// Without a declared item type, an item keeps its text, as an untyped scalar does.
#[test]
fn untyped_array_items_keep_text() {
    let schema = json!({
        "type": "object",
        "properties": {
            "bare": {"type": "array"},
            "open": {"type": "array", "items": {}}
        }
    });
    assert_eq!(
        minimax_m3(
            schema,
            "<bare><item>42</item></bare><open><item>42</item></open>"
        ),
        json!({"bare": ["42"], "open": ["42"]})
    );
}

// A float whose digits exceed its f64 is not equal to the rounded constant,
// so the text the schema admits stays a string.
#[test]
fn inexact_floats_do_not_match_float_literals() {
    let raw = "1.00000000000000000001";
    let schema = object(json!({"anyOf": [{"const": 1.0}, {"type": "string"}]}));
    assert_eq!(glm47(schema.clone(), raw), json!({"value": raw}));
    assert_eq!(
        minimax_m3(schema, &format!("<value>{raw}</value>")),
        json!({"value": raw})
    );
    let schema = object(json!({"anyOf": [{"enum": [1.5]}, {"type": "string"}]}));
    // An equal spelling such as `1.50` still matches; arbitrary precision keeps it.
    assert_eq!(glm47(schema, "1.50")["value"].as_f64(), Some(1.5));
    // Inside an object or array, too.
    let raw = r#"{"n":1.00000000000000000001}"#;
    let schema = object(json!({"anyOf": [{"const": {"n": 1.0}}, {"type": "string"}]}));
    assert_eq!(glm47(schema.clone(), raw), json!({"value": raw}));
    assert_eq!(
        minimax_m3(schema, &format!("<value>{raw}</value>")),
        json!({"value": raw})
    );
    let raw = "[1.00000000000000000001]";
    let schema = object(json!({"anyOf": [{"const": [1.0]}, {"type": "string"}]}));
    assert_eq!(glm47(schema, raw), json!({"value": raw}));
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

// From 2^53 a float's spelling can differ from its f64: this text is stored
// as 2^63, which meets the bound, but the number written exceeds it.
#[test]
fn large_floats_compare_by_their_written_value() {
    let raw = "9223372036854776000.0";
    let schema = object(json!({"type": ["string", "number"], "maximum": 9223372036854775808u64}));
    assert_eq!(glm47(schema.clone(), raw), json!({"value": raw}));
    assert_eq!(
        minimax_m3(schema, &format!("<value>{raw}</value>")),
        json!({"value": raw})
    );
}

// The same holds for `multipleOf` and for equality inside a literal: the
// written values leave remainder 192 and differ from the constant.
#[test]
fn large_floats_match_literals_and_multiples_by_their_written_value() {
    let raw = "9223372036854776000.0";
    let schema = object(json!({"type": ["string", "number"], "multipleOf": 1024}));
    assert_eq!(glm47(schema.clone(), raw), json!({"value": raw}));
    assert_eq!(
        minimax_m3(schema, &format!("<value>{raw}</value>")),
        json!({"value": raw})
    );
    let raw = r#"{"n":9223372036854776000.0}"#;
    let schema = object(json!({"anyOf": [
        {"const": {"n": 9223372036854775808u64}},
        {"type": "string"}
    ]}));
    assert_eq!(glm47(schema, raw), json!({"value": raw}));
}

// A float whose f64 is not exactly its spelling, such as `1e30`, is still
// emitted as written, so it types as a number.
#[test]
fn large_floats_without_literals_stay_numbers() {
    let schema = object(json!({"type": ["string", "number"]}));
    let value = glm47(schema.clone(), "1e30")["value"].clone();
    assert!(value.is_number(), "{value}");
    let value = minimax_m3(schema, "<value>1e30</value>")["value"].clone();
    assert!(value.is_number(), "{value}");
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

// A schema the parser composes from several declarations keeps resolving
// `$ref` against the resource each declaration came from, even when the tool
// schema embeds an unrelated `$id` resource.
fn with_nested_resource(mut schema: Value) -> Value {
    schema["properties"]["other"] = json!({"$id": "https://e.test/o"});
    schema
}

#[test]
fn composed_declarations_resolve_references() {
    let schema = |id: Value| {
        with_nested_resource(json!({
            "type": "object",
            "$defs": {"I": id},
            "properties": {"text": {"$ref": "#/$defs/I"}},
            "allOf": [{"properties": {"text": {"minimum": 0}}}]
        }))
    };
    assert_eq!(
        minimax_m3(schema(json!({"type": "integer"})), "<text>42</text>"),
        json!({"text": 42})
    );
    assert_eq!(
        minimax_m3(
            schema(json!({"type": ["integer", "null"]})),
            "<text>null</text>"
        ),
        json!({"text": null})
    );
}

#[test]
fn composed_alternatives_resolve_references() {
    let schema = with_nested_resource(json!({
        "type": "object",
        "$defs": {"I": {"type": "integer"}, "J": {"type": "integer", "minimum": 0}},
        "anyOf": [
            {"properties": {"text": {"$ref": "#/$defs/I"}}},
            {"properties": {"text": {"$ref": "#/$defs/J"}}}
        ]
    }));
    assert_eq!(minimax_m3(schema, "<text>42</text>"), json!({"text": 42}));
}

#[test]
fn composed_array_items_resolve_references() {
    let schema = with_nested_resource(json!({
        "type": "object",
        "$defs": {"I": {"type": "integer"}, "J": {"type": "integer", "minimum": 0}},
        "properties": {"list": {"type": "array", "items": {"$ref": "#/$defs/I"}}},
        "allOf": [{"properties": {"list": {"items": {"$ref": "#/$defs/J"}}}}]
    }));
    assert_eq!(
        minimax_m3(schema, "<list><item>42</item></list>"),
        json!({"list": [42]})
    );
}

// An omitted required parameter is filled with `null` when its composed
// schema provably admits null.
#[test]
fn composed_required_parameter_admits_null() {
    let schema = with_nested_resource(json!({
        "type": "object",
        "required": ["text"],
        "$defs": {"I": {"type": ["integer", "null"]}},
        "properties": {"text": {"$ref": "#/$defs/I"}, "note": {"type": "string"}},
        "allOf": [{"properties": {"text": {"minimum": 0}}}]
    }));
    assert_eq!(
        minimax_m3(schema, "<note>hi</note>"),
        json!({"note": "hi", "text": null})
    );
}

// A declaration taken from a nested resource keeps that resource's `$defs`,
// even though the root defines the same name differently.
#[test]
fn composed_declarations_keep_their_own_resource() {
    let schema = json!({
        "type": "object",
        "$defs": {"T": {"type": "string"}},
        "properties": {
            "text": {"minimum": 0},
            "other": {
                "$id": "https://e.test/o",
                "$defs": {"T": {"type": "integer"}},
                "properties": {"text": {"$ref": "#/$defs/T"}}
            }
        },
        "allOf": [{"$ref": "https://e.test/o"}]
    });
    assert_eq!(minimax_m3(schema, "<text>42</text>"), json!({"text": 42}));
}
