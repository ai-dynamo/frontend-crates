// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Private serialization model for the xgrammar formats used by v2 builders.

use serde::ser::SerializeMap;
use serde::{Serialize, Serializer};
use serde_json::Value;

pub(crate) use dynamo_structural_tag::format::RegexFormat;

#[derive(Debug, Clone)]
pub(crate) struct StructuralTag {
    pub format: Format,
}

impl Serialize for StructuralTag {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(2))?;
        map.serialize_entry("type", "structural_tag")?;
        map.serialize_entry("format", &self.format)?;
        map.end()
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum Format {
    ConstString(ConstStringFormat),
    Regex(dynamo_structural_tag::format::RegexFormat),
    Optional(NestedFormat),
    Star(NestedFormat),
    Tag(TagFormat),
    TriggeredTags(TriggeredTagsFormat),
    TagsWithSeparator(TagsWithSeparatorFormat),
    Sequence(SequenceFormat),
    JsonSchema(JsonSchemaFormat),
    AnyText(AnyTextFormat),
    AnyTokens(dynamo_structural_tag::format::AnyTokensFormat),
    Or(OrFormat),
    // Native ATEM needs repeated call messages with bounded cardinality.
    Repeat(RepeatFormat),
    // Bounded raw strings use an XGrammar rule character budget.
    Grammar(GrammarFormat),
}

/// `grammar` format: an EBNF grammar (XGrammar `GrammarFormat`, default `ebnf` syntax).
#[derive(Debug, Clone, Serialize)]
pub(crate) struct GrammarFormat {
    pub grammar: String,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct ConstStringFormat {
    pub value: String,
}

#[derive(Debug, Clone)]
pub(crate) struct TagFormat {
    pub begin: String,
    pub content: Box<Format>,
    pub end: String,
}

impl Serialize for TagFormat {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(4))?;
        map.serialize_entry("type", "tag")?;
        map.serialize_entry("begin", &self.begin)?;
        map.serialize_entry("content", &self.content)?;
        map.serialize_entry("end", &self.end)?;
        map.end()
    }
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct TriggeredTagsFormat {
    pub triggers: Vec<String>,
    pub tags: Vec<TagFormat>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub excludes: Vec<String>,
    pub at_least_one: bool,
    pub stop_after_first: bool,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct TagsWithSeparatorFormat {
    pub tags: Vec<TagFormat>,
    pub separator: String,
    pub at_least_one: bool,
    pub stop_after_first: bool,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct SequenceFormat {
    pub elements: Vec<Format>,
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum JsonSchemaStyle {
    Json,
    QwenXml,
    MinimaxM3Xml,
    DeepseekXml,
    #[serde(rename = "deepseek_v4_1_xml")]
    DeepseekV41Xml,
    GlmXml,
    MinimaxXml,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct JsonSchemaFormat {
    pub json_schema: Value,
    pub style: JsonSchemaStyle,
    #[serde(skip_serializing_if = "is_false")]
    pub any_order: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_whitespace_cnt: Option<usize>,
    /// Substrings that must not occur inside string values.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub excludes: Vec<String>,
}

fn is_false(value: &bool) -> bool {
    !value
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct AnyTextFormat {
    pub excludes: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct OrFormat {
    pub elements: Vec<Format>,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct RepeatFormat {
    pub content: Box<Format>,
    // Bound repetition to enforce required calls and single-call choices.
    pub min: usize,
    /// XGrammar uses -1 for an unbounded upper limit.
    pub max: i64,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct NestedFormat {
    pub content: Box<Format>,
}

/// Import a shared native grammar and apply v2's argument-order option.
/// This is a typed translation, so new shared nodes require an explicit decision.
pub(super) fn import_native(
    format: dynamo_structural_tag::format::Format,
    any_order: bool,
) -> Format {
    use dynamo_structural_tag::format as native;
    match format {
        native::Format::Tag(tag) => Format::Tag(import_tag(tag, any_order)),
        native::Format::TriggeredTags(f) => Format::TriggeredTags(TriggeredTagsFormat {
            triggers: f.triggers,
            tags: f
                .tags
                .into_iter()
                .map(|t| import_tag(t, any_order))
                .collect(),
            excludes: vec![],
            at_least_one: f.at_least_one,
            stop_after_first: f.stop_after_first,
        }),
        native::Format::TagsWithSeparator(f) => {
            Format::TagsWithSeparator(TagsWithSeparatorFormat {
                tags: f
                    .tags
                    .into_iter()
                    .map(|t| import_tag(t, any_order))
                    .collect(),
                separator: f.separator,
                at_least_one: f.at_least_one,
                stop_after_first: f.stop_after_first,
            })
        }
        native::Format::Sequence(f) => Format::Sequence(SequenceFormat {
            elements: f
                .elements
                .into_iter()
                .map(|f| import_native(f, any_order))
                .collect(),
        }),
        native::Format::JsonSchema(f) => Format::JsonSchema(JsonSchemaFormat {
            json_schema: f.json_schema,
            style: match f.style {
                native::JsonSchemaStyle::Json => JsonSchemaStyle::Json,
                native::JsonSchemaStyle::QwenXml => JsonSchemaStyle::QwenXml,
                native::JsonSchemaStyle::MinimaxXml => JsonSchemaStyle::MinimaxXml,
                native::JsonSchemaStyle::DeepseekXml => JsonSchemaStyle::DeepseekXml,
            },
            any_order,
            max_whitespace_cnt: None,
            excludes: Vec::new(),
        }),
        native::Format::AnyTokens(f) => Format::AnyTokens(f),
        native::Format::AnyText(f) => Format::AnyText(AnyTextFormat {
            excludes: f.excludes,
        }),
        native::Format::ConstString(f) => Format::ConstString(ConstStringFormat { value: f.value }),
        native::Format::Regex(f) => Format::Regex(f),
        native::Format::Optional(f) => Format::Optional(NestedFormat {
            content: Box::new(import_native(*f.content, any_order)),
        }),
        native::Format::Star(f) => Format::Star(NestedFormat {
            content: Box::new(import_native(*f.content, any_order)),
        }),
        native::Format::Or(f) => Format::Or(OrFormat {
            elements: f
                .elements
                .into_iter()
                .map(|f| import_native(f, any_order))
                .collect(),
        }),
    }
}

pub(super) fn import_tag(
    tag: dynamo_structural_tag::format::TagFormat,
    any_order: bool,
) -> TagFormat {
    TagFormat {
        begin: tag.begin,
        content: Box::new(import_native(*tag.content, any_order)),
        end: tag.end,
    }
}

/// Keep the original declaration order and add at most one more order.
/// XGrammar's any_order also admits duplicates in place of required keys.
fn optional_last(schema: &JsonSchemaFormat) -> Option<JsonSchemaFormat> {
    let object = &schema.json_schema;
    let props = object.get("properties")?.as_object()?;
    if props.len() < 2
        || object.get("type")? != "object"
        || object
            .get("additionalProperties")
            .is_some_and(|v| v != false)
        || object.get("patternProperties").is_some()
    {
        return None;
    }

    let required: std::collections::HashSet<_> = object
        .get("required")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    let mut keys: Vec<_> = props.keys().collect();
    if required.is_empty() {
        // When all keys are optional, the reverse covers either order of
        // any two selected fields, even with omitted fields between them.
        keys.reverse();
    } else {
        let (mut first, rest): (Vec<_>, Vec<_>) = keys
            .into_iter()
            .partition(|k| required.contains(k.as_str()));
        first.extend(rest);
        keys = first;
    }
    if keys.iter().copied().eq(props.keys()) {
        return None;
    }

    let mut alternate = schema.clone();
    let target = alternate
        .json_schema
        .get_mut("properties")?
        .as_object_mut()?;
    let mut values = std::mem::take(target);
    for key in keys {
        let (name, rule) = values.swap_remove_entry(key)?;
        target.insert(name, rule);
    }
    Some(alternate)
}

/// Apply XML tool policies once, including schemas nested under the Qwen
/// empty-call branch. Leave structured JSON response schemas alone.
pub(super) fn prepare_xml_arguments(format: &mut Format, exclude_special_tokens: bool) {
    let visit = |node: &mut Format| prepare_xml_arguments(node, exclude_special_tokens);
    match format {
        Format::JsonSchema(schema) => match schema.style {
            // XGrammar drops string length bounds when excludes is active (#912).
            JsonSchemaStyle::DeepseekV41Xml
                if exclude_special_tokens && !declares_length_bounds(&schema.json_schema) =>
            {
                schema.excludes.push("</｜".to_string());
            }
            JsonSchemaStyle::DeepseekXml | JsonSchemaStyle::QwenXml | JsonSchemaStyle::GlmXml
                if !schema.any_order =>
            {
                if let Some(alternate) = optional_last(schema) {
                    *format = Format::Or(OrFormat {
                        elements: vec![
                            Format::JsonSchema(schema.clone()),
                            Format::JsonSchema(alternate),
                        ],
                    });
                }
            }
            _ => {}
        },
        Format::Tag(tag) => visit(&mut tag.content),
        Format::TriggeredTags(tags) => {
            for tag in &mut tags.tags {
                visit(&mut tag.content);
            }
        }
        Format::TagsWithSeparator(tags) => {
            for tag in &mut tags.tags {
                visit(&mut tag.content);
            }
        }
        Format::Sequence(sequence) => {
            for element in &mut sequence.elements {
                visit(element);
            }
        }
        Format::Or(alternatives) => {
            for element in &mut alternatives.elements {
                visit(element);
            }
        }
        Format::Optional(nested) | Format::Star(nested) => {
            visit(&mut nested.content);
        }
        Format::Repeat(repeat) => visit(&mut repeat.content),
        Format::ConstString(_)
        | Format::Regex(_)
        | Format::AnyText(_)
        | Format::AnyTokens(_)
        | Format::Grammar(_) => {}
    }
}

/// Whether any subschema, including `$defs` targets, declares a string length bound.
fn declares_length_bounds(schema: &Value) -> bool {
    match schema {
        Value::Object(fields) => fields.iter().any(|(key, value)| {
            (matches!(key.as_str(), "minLength" | "maxLength") && value.is_number())
                || declares_length_bounds(value)
        }),
        Value::Array(items) => items.iter().any(declares_length_bounds),
        _ => false,
    }
}
