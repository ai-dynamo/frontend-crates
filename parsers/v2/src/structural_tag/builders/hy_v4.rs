// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tencent Hy4 (`hy_v4`) tool-call structural tag.
//!
//! Mirrors stock vLLM's `get_hy_v4_structural_tag`: Hy4 writes argument values
//! verbatim, so without a strict schema only the skeleton (tool names, argument
//! keys, tag order) is constrained and every `<arg_value>` body stays free text.
//! Required keys come first in declaration order; optional keys may follow in
//! any order. A strict schema also types each value (see [`value_format`]).

use std::collections::{HashMap, HashSet};

use serde_json::Value;

use super::{StructuralTagBuilder, ToolCallGrammar, triggered_calls_format};
use crate::Tool;
use crate::structural_tag::StructuralTagSchemaMode;
use crate::structural_tag::policy::{
    ResolvedToolCallingPolicy, ToolCallingMode, resolve_tool_schema,
};
use crate::structural_tag::wire::{
    AnyTextFormat, ConstStringFormat, Format, JsonSchemaFormat, JsonSchemaStyle, NestedFormat,
    OrFormat, SequenceFormat, TagFormat, TagsWithSeparatorFormat,
};
use crate::tool_calling::hy_v4::{
    ARG_KEY_END, ARG_KEY_START, ARG_VALUE_END, ARG_VALUE_START, BLOCK_END, BLOCK_START, INVOKE_END,
    INVOKE_START, THINK_END, THINK_START,
};

pub(crate) static HY_V4: StructuralTagBuilder = StructuralTagBuilder::new(&HyV4Format);

const TOOL_CALL_MARKERS: &[&str] = &[
    BLOCK_START,
    BLOCK_END,
    INVOKE_START,
    INVOKE_END,
    ARG_KEY_START,
    ARG_KEY_END,
    ARG_VALUE_START,
    ARG_VALUE_END,
];

/// Reserved outside tool calls; the block opener is the trigger itself.
const FREE_TEXT_EXCLUDES: &[&str] = &[
    BLOCK_END,
    INVOKE_START,
    INVOKE_END,
    ARG_KEY_START,
    ARG_KEY_END,
    ARG_VALUE_START,
    ARG_VALUE_END,
];

struct HyV4Format;

fn any_text() -> Format {
    Format::AnyText(AnyTextFormat {
        excludes: Vec::new(),
    })
}

fn const_string(value: &str) -> Format {
    Format::ConstString(ConstStringFormat {
        value: value.to_string(),
    })
}

fn arg_pair(key: &str, value: Format) -> Format {
    Format::Sequence(SequenceFormat {
        elements: vec![
            const_string(ARG_KEY_START),
            const_string(key),
            const_string(ARG_KEY_END),
            const_string(ARG_VALUE_START),
            value,
            const_string(ARG_VALUE_END),
        ],
    })
}

/// Upper bound on schema nodes one property's classification may visit.
const ADMISSION_BUDGET: usize = 256;

/// Whether a value may be a string, which Hy4 writes raw rather than as JSON.
///
/// Every keyword on a schema object constrains the value, so a `$ref` is one
/// constraint intersected with its siblings. Reference targets are memoized and
/// a shared budget bounds the walk. Cycles, an exhausted budget, unresolvable
/// references and unknown keywords count as strings, so strict mode never
/// rejects a value the schema allows.
struct StringAdmission<'a> {
    root: &'a Value,
    memo: HashMap<*const Value, bool>,
    active: HashSet<*const Value>,
    budget: usize,
}

impl<'a> StringAdmission<'a> {
    fn new(root: &'a Value) -> Self {
        Self {
            root,
            memo: HashMap::new(),
            active: HashSet::new(),
            budget: ADMISSION_BUDGET,
        }
    }

    fn admits(&mut self, schema: &'a Value) -> bool {
        if self.budget == 0 {
            return true;
        }
        self.budget -= 1;
        let Some(object) = schema.as_object() else {
            return schema != &Value::Bool(false);
        };
        if let Some(target) = object
            .get("$ref")
            .and_then(Value::as_str)
            .and_then(|reference| reference.strip_prefix('#'))
            .and_then(|pointer| self.root.pointer(pointer))
            && !self.reference(target)
        {
            return false;
        }
        if let Some(kind) = object.get("type") {
            let string = match kind {
                Value::String(kind) => kind == "string",
                Value::Array(kinds) => kinds.iter().any(|kind| kind == "string"),
                _ => true,
            };
            if !string {
                return false;
            }
        }
        if let Some(branches) = object.get("allOf").and_then(Value::as_array)
            && !branches.iter().all(|branch| self.admits(branch))
        {
            return false;
        }
        for keyword in ["anyOf", "oneOf"] {
            if let Some(branches) = object.get(keyword).and_then(Value::as_array)
                && !branches.iter().any(|branch| self.admits(branch))
            {
                return false;
            }
        }
        if let Some(values) = object.get("enum").and_then(Value::as_array)
            && !values.iter().any(Value::is_string)
        {
            return false;
        }
        object.get("const").is_none_or(Value::is_string)
    }

    fn reference(&mut self, target: &'a Value) -> bool {
        let key: *const Value = target;
        if let Some(&admits) = self.memo.get(&key) {
            return admits;
        }
        if !self.active.insert(key) {
            return true;
        }
        let admits = self.admits(target);
        self.active.remove(&key);
        self.memo.insert(key, admits);
        admits
    }
}

/// String choices a value must take: its own `enum`/`const`, or those of a
/// bare `$ref` target.
fn string_choices<'a>(property: &'a Value, root: &'a Value) -> Option<Vec<&'a str>> {
    let schema = match property.as_object() {
        Some(object) if object.len() == 1 => object
            .get("$ref")
            .and_then(Value::as_str)
            .and_then(|reference| reference.strip_prefix('#'))
            .and_then(|pointer| root.pointer(pointer))
            .unwrap_or(property),
        _ => property,
    };
    match (schema.get("enum"), schema.get("const")) {
        (Some(Value::Array(values)), _) => values.iter().map(Value::as_str).collect(),
        (None, Some(Value::String(value))) => Some(vec![value.as_str()]),
        _ => None,
    }
    .filter(|choices: &Vec<&str>| !choices.is_empty())
}

/// Whether every `$ref` under `schema` targets the tool's local definitions,
/// which travel with the property schema.
fn references_stay_in_definitions(schema: &Value) -> bool {
    match schema {
        Value::Object(object) => object.iter().all(|(key, value)| {
            if key == "$ref" {
                value.as_str().is_some_and(|reference| {
                    reference.starts_with("#/$defs/") || reference.starts_with("#/definitions/")
                })
            } else {
                references_stay_in_definitions(value)
            }
        }),
        Value::Array(values) => values.iter().all(references_stay_in_definitions),
        _ => true,
    }
}

/// One argument value. Non-strict requests leave every value free, as stock
/// vLLM does. A strict schema types each value: string choices become literal
/// alternatives, other strings stay free text (pattern and length are not
/// enforced), and values that cannot be strings follow their JSON schema.
fn value_format(property: Option<&Value>, root: &Value) -> Format {
    let Some(property) = property else {
        return any_text();
    };
    if root == &Value::Bool(true) {
        return any_text();
    }
    if StringAdmission::new(root).admits(property) {
        return match string_choices(property, root) {
            Some(choices) => Format::Or(OrFormat {
                elements: choices.into_iter().map(const_string).collect(),
            }),
            None => any_text(),
        };
    }
    // A reference outside the local definitions would not resolve once the
    // property is detached from its tool schema.
    if !references_stay_in_definitions(property) {
        return any_text();
    }
    let mut schema = property.clone();
    // Keep the tool's local definitions resolvable from the property schema.
    if let (Some(schema), Some(root)) = (schema.as_object_mut(), root.as_object()) {
        for keyword in ["$defs", "definitions"] {
            if let Some(definitions) = root.get(keyword) {
                schema.entry(keyword).or_insert_with(|| definitions.clone());
            }
        }
    }
    Format::JsonSchema(JsonSchemaFormat {
        json_schema: schema,
        style: JsonSchemaStyle::Json,
        any_order: false,
        max_whitespace_cnt: None,
        excludes: Vec::new(),
    })
}

/// Splits argument keys into `(required, optional)`, both in declaration order.
/// Required keys missing from `properties` are still required.
fn argument_keys(parameters: &Value) -> (Vec<&str>, Vec<&str>) {
    let properties: Vec<&str> = parameters
        .get("properties")
        .and_then(Value::as_object)
        .map(|properties| properties.keys().map(String::as_str).collect())
        .unwrap_or_default();
    let required: Vec<&str> = parameters
        .get("required")
        .and_then(Value::as_array)
        .map(|required| required.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let mut required_keys: Vec<&str> = properties
        .iter()
        .copied()
        .filter(|key| required.contains(key))
        .collect();
    required_keys.extend(required.iter().filter(|key| !properties.contains(key)));
    let optional_keys = properties
        .into_iter()
        .filter(|key| !required.contains(key))
        .collect();
    (required_keys, optional_keys)
}

fn one_of(mut pairs: Vec<Format>) -> Format {
    if pairs.len() == 1 {
        pairs.remove(0)
    } else {
        Format::Or(OrFormat { elements: pairs })
    }
}

fn tool_call_tag(tool: &Tool, schema_mode: StructuralTagSchemaMode, any_order: bool) -> TagFormat {
    let root = resolve_tool_schema(tool, schema_mode);
    let (required_keys, optional_keys) = argument_keys(&tool.parameters);
    let pair = |key: &str| {
        let property = root
            .get("properties")
            .and_then(|properties| properties.get(key));
        arg_pair(key, value_format(property, &root))
    };
    let mut elements: Vec<Format> = Vec::new();
    if any_order && !required_keys.is_empty() {
        // Like XGrammar's own any-order styles: one slot per required key, each
        // accepting any declared pair, then any number of further pairs.
        let all: Vec<&str> = required_keys
            .iter()
            .chain(&optional_keys)
            .copied()
            .collect();
        for _ in &required_keys {
            elements.push(one_of(all.iter().map(|key| pair(key)).collect()));
        }
        elements.push(Format::Star(NestedFormat {
            content: Box::new(one_of(all.iter().map(|key| pair(key)).collect())),
        }));
    } else {
        elements.extend(required_keys.iter().map(|key| pair(key)));
        if !optional_keys.is_empty() {
            elements.push(Format::Star(NestedFormat {
                content: Box::new(one_of(optional_keys.iter().map(|key| pair(key)).collect())),
            }));
        }
    }
    let content = if elements.is_empty() {
        any_text()
    } else {
        Format::Sequence(SequenceFormat { elements })
    };
    TagFormat {
        begin: [INVOKE_START, &tool.name].concat(),
        content: Box::new(content),
        end: INVOKE_END.to_string(),
    }
}

fn tool_calls_block(policy: &ResolvedToolCallingPolicy<'_>, any_order: bool) -> TagFormat {
    TagFormat {
        begin: BLOCK_START.to_string(),
        content: Box::new(Format::TagsWithSeparator(TagsWithSeparatorFormat {
            tags: policy
                .tools
                .iter()
                .map(|tool| tool_call_tag(tool, policy.schema_mode, any_order))
                .collect(),
            separator: String::new(),
            at_least_one: true,
            stop_after_first: policy.stop_after_first(),
        })),
        end: BLOCK_END.to_string(),
    }
}

impl ToolCallGrammar for HyV4Format {
    fn reasoning_begin(&self) -> Option<&'static str> {
        Some(THINK_START)
    }

    fn reasoning_end(&self) -> Option<&'static str> {
        Some(THINK_END)
    }

    fn tool_call_excludes(&self) -> &'static [&'static str] {
        TOOL_CALL_MARKERS
    }

    fn build_triggered_calls(
        &self,
        policy: &ResolvedToolCallingPolicy<'_>,
        exclude_special_tokens: bool,
        tool_arguments_any_order: bool,
    ) -> anyhow::Result<Format> {
        match policy.mode {
            // Stock vLLM emits the block immediately for required choice.
            ToolCallingMode::Required => Ok(Format::Tag(tool_calls_block(
                policy,
                tool_arguments_any_order,
            ))),
            ToolCallingMode::Auto => Ok(triggered_calls_format(
                BLOCK_START,
                vec![tool_calls_block(policy, tool_arguments_any_order)],
                self.reasoning_begin(),
                self.reasoning_end(),
                FREE_TEXT_EXCLUDES,
                exclude_special_tokens,
                policy,
            )),
            _ => anyhow::bail!("auto or required policy expected"),
        }
    }

    fn build_tool_calls_only(
        &self,
        policy: &ResolvedToolCallingPolicy<'_>,
        tool_arguments_any_order: bool,
    ) -> anyhow::Result<Format> {
        Ok(Format::Tag(tool_calls_block(
            policy,
            tool_arguments_any_order,
        )))
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::HY_V4;
    use crate::Tool;
    use crate::structural_tag::test_support::{build, tools};
    use crate::structural_tag::{StructuralTagSchemaMode, StructuralTagToolChoice};

    fn pair(key: &str) -> serde_json::Value {
        json!({"type": "sequence", "elements": [
            {"type": "const_string", "value": "<arg_key:opensource>"},
            {"type": "const_string", "value": key},
            {"type": "const_string", "value": "</arg_key:opensource>"},
            {"type": "const_string", "value": "<arg_value:opensource>"},
            {"type": "any_text", "excludes": []},
            {"type": "const_string", "value": "</arg_value:opensource>"}
        ]})
    }

    #[test]
    fn auto_triggers_on_the_tool_calls_block() {
        let actual = build(
            &HY_V4,
            StructuralTagToolChoice::Auto,
            &tools(),
            None,
            StructuralTagSchemaMode::Auto,
            false,
        );
        let format = &actual["format"];
        assert_eq!(format["type"], "triggered_tags");
        assert_eq!(format["triggers"], json!(["<tool_calls:opensource>"]));
        assert_eq!(format["at_least_one"], false);
        let block = &format["tags"][0];
        assert_eq!(block["begin"], "<tool_calls:opensource>");
        assert_eq!(block["end"], "</tool_calls:opensource>");
        assert_eq!(block["content"]["type"], "tags_with_separator");
        assert_eq!(block["content"]["separator"], "");
        let call = &block["content"]["tags"][1];
        assert_eq!(call["begin"], "<tool_call:opensource>get_weather");
        assert_eq!(call["end"], "</tool_call:opensource>");
        assert_eq!(
            call["content"],
            json!({"type": "sequence", "elements": [pair("city")]})
        );
        let excludes = format["excludes"].as_array().expect("excludes");
        assert!(excludes.contains(&json!("</think:opensource>")));
        assert!(!excludes.contains(&json!("<tool_calls:opensource>")));
    }

    #[test]
    fn required_emits_the_block_without_leading_text() {
        let actual = build(
            &HY_V4,
            StructuralTagToolChoice::Required,
            &tools(),
            Some(false),
            StructuralTagSchemaMode::Auto,
            false,
        );
        let format = &actual["format"];
        assert_eq!(format["type"], "tag");
        assert_eq!(format["begin"], "<tool_calls:opensource>");
        assert_eq!(format["content"]["at_least_one"], true);
        assert_eq!(format["content"]["stop_after_first"], true);
    }

    #[test]
    fn named_builds_one_call_for_the_selected_tool() {
        let actual = build(
            &HY_V4,
            StructuralTagToolChoice::Named("get_weather"),
            &tools(),
            Some(true),
            StructuralTagSchemaMode::Auto,
            false,
        );
        let format = &actual["format"];
        assert_eq!(format["begin"], "<tool_calls:opensource>");
        let tags = format["content"]["tags"].as_array().expect("tags");
        assert_eq!(tags.len(), 1);
        assert_eq!(tags[0]["begin"], "<tool_call:opensource>get_weather");
        assert_eq!(format["content"]["stop_after_first"], true);
    }

    #[test]
    fn required_keys_lead_and_optional_keys_repeat_in_any_order() {
        let tools = [Tool {
            name: "search".to_string(),
            description: None,
            parameters: json!({
                "type": "object",
                "properties": {"limit": {"type": "integer"}, "query": {"type": "string"}, "lang": {"type": "string"}},
                "required": ["query", "extra"]
            }),
            strict: None,
        }];
        let actual = build(
            &HY_V4,
            StructuralTagToolChoice::Named("search"),
            &tools,
            Some(true),
            StructuralTagSchemaMode::Auto,
            false,
        );
        assert_eq!(
            actual["format"]["content"]["tags"][0]["content"],
            json!({"type": "sequence", "elements": [
                pair("query"),
                pair("extra"),
                {"type": "star", "content": {"type": "or", "elements": [pair("limit"), pair("lang")]}}
            ]})
        );
    }

    fn typed_pair(key: &str, value: serde_json::Value) -> serde_json::Value {
        let mut pair = pair(key);
        pair["elements"][4] = value;
        pair
    }

    fn strict_tool() -> Tool {
        Tool {
            name: "book".to_string(),
            description: None,
            parameters: json!({
                "type": "object",
                "properties": {
                    "city": {"type": "string", "enum": ["Paris", "東京"]},
                    "count": {"$ref": "#/$defs/count"},
                    "note": {"type": ["string", "null"]}
                },
                "required": ["city", "count"],
                "$defs": {"count": {"type": "integer"}}
            }),
            strict: Some(true),
        }
    }

    #[test]
    fn strict_schema_types_each_value() {
        let actual = build(
            &HY_V4,
            StructuralTagToolChoice::Named("book"),
            &[strict_tool()],
            Some(true),
            StructuralTagSchemaMode::Auto,
            false,
        );
        let city = json!({"type": "or", "elements": [
            {"type": "const_string", "value": "Paris"},
            {"type": "const_string", "value": "東京"}
        ]});
        // A local `$ref` to an integer follows its JSON schema, definitions attached.
        let count = json!({"type": "json_schema", "style": "json", "json_schema": {
            "$ref": "#/$defs/count", "$defs": {"count": {"type": "integer"}}
        }});
        assert_eq!(
            actual["format"]["content"]["tags"][0]["content"],
            json!({"type": "sequence", "elements": [
                typed_pair("city", city),
                typed_pair("count", count),
                {"type": "star", "content": pair("note")}
            ]})
        );
    }

    #[test]
    fn strict_non_string_value_follows_its_json_schema() {
        let mut tool = strict_tool();
        tool.parameters["properties"]["count"] = json!({"type": "integer", "minimum": 1});
        let actual = build(
            &HY_V4,
            StructuralTagToolChoice::Named("book"),
            &[tool],
            Some(true),
            StructuralTagSchemaMode::Auto,
            false,
        );
        assert_eq!(
            actual["format"]["content"]["tags"][0]["content"]["elements"][1],
            typed_pair(
                "count",
                json!({"type": "json_schema", "style": "json", "json_schema": {
                    "type": "integer", "minimum": 1, "$defs": {"count": {"type": "integer"}}
                }})
            )
        );
    }

    fn strict_value(property: serde_json::Value, defs: serde_json::Value) -> serde_json::Value {
        let tools = [Tool {
            name: "f".to_string(),
            description: None,
            parameters: json!({
                "type": "object",
                "properties": {"x": property},
                "required": ["x"],
                "$defs": defs
            }),
            strict: Some(true),
        }];
        let actual = build(
            &HY_V4,
            StructuralTagToolChoice::Named("f"),
            &tools,
            Some(true),
            StructuralTagSchemaMode::Auto,
            false,
        );
        actual["format"]["content"]["tags"][0]["content"]["elements"][0]["elements"][4].clone()
    }

    #[test]
    fn sibling_constraints_narrow_a_referenced_union() {
        let union = json!({"either": {"type": ["string", "integer"]}});
        let narrowed = strict_value(
            json!({"$ref": "#/$defs/either", "type": "integer"}),
            union.clone(),
        );
        assert_eq!(narrowed["type"], "json_schema");
        let all_of = strict_value(
            json!({"type": ["string", "integer"], "allOf": [{"type": "integer"}]}),
            union.clone(),
        );
        assert_eq!(all_of["type"], "json_schema");
        // Without a narrowing sibling the union still admits raw strings.
        let open = strict_value(json!({"$ref": "#/$defs/either"}), union);
        assert_eq!(open, json!({"type": "any_text", "excludes": []}));
    }

    #[test]
    fn shared_and_cyclic_references_stay_bounded() {
        // Seventeen definitions, each referencing the next four times: without
        // memoization this is billions of visits.
        let mut defs = serde_json::Map::new();
        for level in 0..16 {
            let next = json!({"$ref": format!("#/$defs/d{}", level + 1)});
            defs.insert(
                format!("d{level}"),
                json!({"allOf": [next.clone(), next.clone(), next.clone(), next]}),
            );
        }
        defs.insert("d16".to_string(), json!({"type": "integer"}));
        let deep = strict_value(
            json!({"$ref": "#/$defs/d0"}),
            serde_json::Value::Object(defs),
        );
        assert_eq!(deep["type"], "json_schema");
        // A cycle has no proof of a non-string type, so the value stays free.
        let cyclic = strict_value(
            json!({"$ref": "#/$defs/loop"}),
            json!({"loop": {"allOf": [{"$ref": "#/$defs/loop"}]}}),
        );
        assert_eq!(cyclic, json!({"type": "any_text", "excludes": []}));
    }

    #[test]
    fn non_strict_values_stay_free_text() {
        let mut tool = strict_tool();
        tool.strict = Some(false);
        let actual = build(
            &HY_V4,
            StructuralTagToolChoice::Named("book"),
            &[tool],
            Some(true),
            StructuralTagSchemaMode::Auto,
            false,
        );
        assert_eq!(
            actual["format"]["content"]["tags"][0]["content"],
            json!({"type": "sequence", "elements": [
                pair("city"), pair("count"), {"type": "star", "content": pair("note")}
            ]})
        );
    }

    #[test]
    fn any_order_keeps_one_slot_per_required_key() {
        let mut tool = strict_tool();
        tool.strict = None;
        let context = crate::structural_tag::StructuralTagContext {
            tool_choice: StructuralTagToolChoice::Named("book"),
            tools: std::slice::from_ref(&tool),
            parallel_tool_calls: Some(true),
            schema_mode: StructuralTagSchemaMode::Auto,
            structured_output_schema: None,
            starts_in_reasoning: false,
        };
        let options = crate::structural_tag::StructuralTagOptions {
            tool_arguments_any_order: true,
            ..Default::default()
        };
        let actual = HY_V4
            .build_with_options(&context, &options)
            .unwrap()
            .expect("constrained request");
        let any = json!({"type": "or", "elements": [pair("city"), pair("count"), pair("note")]});
        assert_eq!(
            actual["format"]["content"]["tags"][0]["content"],
            json!({"type": "sequence", "elements": [
                any.clone(), any.clone(), {"type": "star", "content": any}
            ]})
        );
    }

    #[test]
    fn tool_without_properties_takes_free_text() {
        let tools = [Tool {
            name: "now".to_string(),
            description: None,
            parameters: json!({"type": "object", "properties": {}}),
            strict: None,
        }];
        let actual = build(
            &HY_V4,
            StructuralTagToolChoice::Named("now"),
            &tools,
            Some(true),
            StructuralTagSchemaMode::Auto,
            false,
        );
        assert_eq!(
            actual["format"]["content"]["tags"][0]["content"],
            json!({"type": "any_text", "excludes": []})
        );
    }

    #[test]
    fn none_excludes_every_tool_marker() {
        let actual = build(
            &HY_V4,
            StructuralTagToolChoice::None,
            &tools(),
            None,
            StructuralTagSchemaMode::Auto,
            false,
        );
        assert_eq!(actual["format"]["content"]["type"], "any_text");
        assert_eq!(
            actual["format"]["content"]["excludes"]
                .as_array()
                .expect("excludes")
                .len(),
            8
        );
    }
}
