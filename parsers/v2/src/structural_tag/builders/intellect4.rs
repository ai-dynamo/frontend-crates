// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! INTELLECT-4 structural tags, as vLLM's `get_intellect4_structural_tag` builds them.
//!
//! A call is `<｜tool｜><｜name｜>NAME</｜name｜><｜content｜>` ARGUMENTS
//! `</｜content｜></｜tool｜>`, each argument
//! `<｜arg｜><｜name｜>KEY</｜name｜><｜content｜>VALUE</｜content｜></｜arg｜>`. Arguments
//! come in any order; a string value is raw text and any other single type is JSON, as
//! the parser types them back. Text the grammar leaves free never spells a tag, which
//! the parser would read as structure.
//!
//! Reasoning is untagged and ends at the first `<｜user｜>` or `<｜tool｜>`, the tokens
//! that open what the grammar constrains. When the grammar also holds the reasoning, it
//! is free text up to one of those tokens.

use serde_json::{Map, Value};

use super::{StructuralTagBuilder, ToolCallGrammar};
use crate::structural_tag::policy::{
    ResolvedToolCallingPolicy, ToolCallingMode, resolve_tool_schema,
};
use crate::structural_tag::wire::{
    AnyTextFormat, ConstStringFormat, Format, JsonSchemaFormat, JsonSchemaStyle, NestedFormat,
    OrFormat, RepeatFormat, SequenceFormat, TagFormat, TagsWithSeparatorFormat,
    TriggeredTagsFormat,
};

pub(crate) const INTELLECT4: StructuralTagBuilder = StructuralTagBuilder::new(&Intellect4);

struct Intellect4;

const USER_START: &str = "<｜user｜>";
const USER_END: &str = "</｜user｜>";
const TOOL_START: &str = "<｜tool｜>";
const TOOL_END: &str = "</｜tool｜>";
const NAME_START: &str = "<｜name｜>";
const NAME_END: &str = "</｜name｜>";
const FIELD_START: &str = "<｜content｜>";
const FIELD_END: &str = "</｜content｜>";
const ARG_START: &str = "<｜arg｜>";
const VALUE_END: &str = "</｜content｜></｜arg｜>";
const RETURN: &str = "<｜return｜>";

/// Every tag of the format, each one special token of the INTELLECT-4 tokenizer.
const TAGS: [&str; 17] = [
    "<｜environment｜>",
    "</｜environment｜>",
    "<｜system｜>",
    "</｜system｜>",
    "<｜user｜>",
    "</｜user｜>",
    "<｜tool｜>",
    "</｜tool｜>",
    "<｜name｜>",
    "</｜name｜>",
    "<｜content｜>",
    "</｜content｜>",
    "<｜metadata｜>",
    "</｜metadata｜>",
    "<｜arg｜>",
    "</｜arg｜>",
    "<｜return｜>",
];

const JSON_TYPES: [&str; 6] = ["integer", "number", "boolean", "null", "object", "array"];

fn no_tags() -> Vec<String> {
    TAGS.iter().map(|tag| (*tag).to_string()).collect()
}

fn raw_text() -> Format {
    Format::AnyText(AnyTextFormat {
        excludes: no_tags(),
    })
}

fn const_string(value: impl Into<String>) -> Format {
    Format::ConstString(ConstStringFormat {
        value: value.into(),
    })
}

fn one_of(mut elements: Vec<Format>) -> Format {
    if elements.len() == 1 {
        elements.pop().expect("one element")
    } else {
        Format::Or(OrFormat { elements })
    }
}

/// The name of a call or argument, up to the start of its content.
fn named(name: &str) -> String {
    format!("{NAME_START}{name}{NAME_END}{FIELD_START}")
}

/// The schema a chain of local `$ref`s (`#/$defs/...` or `#/definitions/...`) leads
/// to, with each referring schema's other keys kept. A cycle or a reference that
/// cannot be followed ends the chain.
fn resolve_ref(schema: &Value, root_defs: &Map<String, Value>) -> Value {
    let mut schema = schema.clone();
    let mut seen = Vec::new();
    while let Some(object) = schema.as_object() {
        let Some(reference) = object.get("$ref").and_then(Value::as_str) else {
            break;
        };
        if seen.iter().any(|seen| seen == reference) {
            break;
        }
        seen.push(reference.to_string());
        let path = reference.strip_prefix("#/").unwrap_or(reference);
        let (kind, name) = path.split_once('/').unwrap_or((path, ""));
        let target = match kind {
            "$defs" | "definitions" => root_defs
                .get(kind)
                .and_then(Value::as_object)
                .and_then(|definitions| definitions.get(name))
                .and_then(Value::as_object),
            _ => None,
        };
        let Some(target) = target else {
            break;
        };
        let mut merged = target.clone();
        for (key, value) in object {
            if key != "$ref" {
                merged.insert(key.clone(), value.clone());
            }
        }
        schema = Value::Object(merged);
    }
    schema
}

/// One argument value as the parser reads it: a string raw, any other single type as
/// JSON. Any other schema is free text: the parser reads a union as whichever of its
/// types the text parses as, and an untyped schema as the JSON value it spells.
fn value_format(schema: &Value, root_defs: &Map<String, Value>, any_order: bool) -> Format {
    let json_type = schema.get("type").and_then(Value::as_str);
    if json_type == Some("string") {
        let choices = match schema.get("const") {
            Some(value) => Some(vec![value.clone()]),
            None => schema.get("enum").and_then(Value::as_array).cloned(),
        };
        if let Some(choices) = choices
            && !choices.is_empty()
            && choices.iter().all(|choice| {
                choice
                    .as_str()
                    .is_some_and(|choice| !TAGS.iter().any(|tag| choice.contains(tag)))
            })
        {
            return one_of(
                choices
                    .iter()
                    .filter_map(Value::as_str)
                    .map(const_string)
                    .collect(),
            );
        }
        return raw_text();
    }
    if let Some(json_type) = json_type
        && JSON_TYPES.contains(&json_type)
    {
        let mut json_schema = root_defs.clone();
        if let Some(schema) = schema.as_object() {
            json_schema.extend(schema.clone());
        }
        return Format::JsonSchema(JsonSchemaFormat {
            json_schema: Value::Object(json_schema),
            style: JsonSchemaStyle::Json,
            any_order,
            max_whitespace_cnt: None,
            excludes: no_tags(),
        });
    }
    raw_text()
}

/// The arguments of a call, in any order. At least one is written when the schema
/// requires any; which ones, and that none repeats, is not enforced.
fn arguments_format(parameters: &Value, any_order: bool) -> Format {
    let properties = parameters
        .get("properties")
        .and_then(Value::as_object)
        .filter(|properties| !properties.is_empty());
    let Some(properties) = properties else {
        // No declared arguments: any names and values, or none.
        return Format::Star(NestedFormat {
            content: Box::new(Format::Sequence(SequenceFormat {
                elements: vec![
                    Format::Tag(TagFormat {
                        begin: format!("{ARG_START}{NAME_START}"),
                        content: Box::new(raw_text()),
                        end: format!("{NAME_END}{FIELD_START}"),
                    }),
                    Format::Tag(TagFormat {
                        begin: String::new(),
                        content: Box::new(raw_text()),
                        end: VALUE_END.to_string(),
                    }),
                ],
            })),
        });
    };
    // A property sliced out of the schema loses the definitions it refers to.
    let root_defs: Map<String, Value> = ["$defs", "definitions"]
        .into_iter()
        .filter_map(|key| {
            parameters
                .get(key)
                .filter(|value| value.is_object())
                .map(|value| (key.to_string(), value.clone()))
        })
        .collect();
    let argument = one_of(
        properties
            .iter()
            .map(|(key, schema)| {
                Format::Tag(TagFormat {
                    begin: format!("{ARG_START}{}", named(key)),
                    content: Box::new(value_format(
                        &resolve_ref(schema, &root_defs),
                        &root_defs,
                        any_order,
                    )),
                    end: VALUE_END.to_string(),
                })
            })
            .collect(),
    );
    let required = parameters
        .get("required")
        .and_then(Value::as_array)
        .is_some_and(|required| !required.is_empty());
    if required {
        Format::Repeat(RepeatFormat {
            content: Box::new(argument),
            min: 1,
            max: -1,
        })
    } else {
        Format::Star(NestedFormat {
            content: Box::new(argument),
        })
    }
}

/// One tag per tool. A tool that is not held to its schema takes any arguments.
fn call_tags(policy: &ResolvedToolCallingPolicy<'_>, any_order: bool) -> Vec<TagFormat> {
    policy
        .tools
        .iter()
        .map(|tool| TagFormat {
            begin: format!("{TOOL_START}{}", named(&tool.name)),
            content: Box::new(arguments_format(
                &resolve_tool_schema(tool, policy.schema_mode),
                any_order,
            )),
            end: format!("{FIELD_END}{TOOL_END}"),
        })
        .collect()
}

impl ToolCallGrammar for Intellect4 {
    /// Calls are disabled and nothing else is constrained: the output stays free.
    fn build_without_tools(&self) -> Option<Format> {
        None
    }

    fn reasoning_begin(&self) -> Option<&'static str> {
        None
    }

    /// Reasoning has no closing marker: it ends at the token that opens a message or a
    /// call, which the constrained suffix starts with.
    fn reasoning_end(&self) -> Option<&'static str> {
        Some("")
    }

    /// The tokens that end reasoning, kept out of it.
    fn tool_call_excludes(&self) -> &'static [&'static str] {
        &[USER_START, TOOL_START]
    }

    /// A structured answer is the content of a `<｜user｜>` message, then the end of
    /// the turn.
    fn build_structured_output(&self, schema: &Value) -> Format {
        Format::Sequence(SequenceFormat {
            elements: vec![
                const_string(format!("{USER_START}{FIELD_START}")),
                Format::JsonSchema(JsonSchemaFormat {
                    json_schema: schema.clone(),
                    style: JsonSchemaStyle::Json,
                    any_order: false,
                    max_whitespace_cnt: None,
                    excludes: no_tags(),
                }),
                const_string(format!("{FIELD_END}{USER_END}")),
                optional_return(),
            ],
        })
    }

    /// `auto` keeps the text around calls free: messages to the user, and the
    /// reasoning between them. Any other choice allows only calls.
    fn build_triggered_calls(
        &self,
        policy: &ResolvedToolCallingPolicy<'_>,
        _exclude_special_tokens: bool,
        any_order: bool,
    ) -> anyhow::Result<Format> {
        if policy.mode != ToolCallingMode::Auto {
            return self.build_tool_calls_only(policy, any_order);
        }
        Ok(Format::TriggeredTags(TriggeredTagsFormat {
            triggers: vec![TOOL_START.to_string()],
            tags: call_tags(policy, any_order),
            excludes: Vec::new(),
            at_least_one: false,
            stop_after_first: policy.stop_after_first(),
        }))
    }

    fn build_tool_calls_only(
        &self,
        policy: &ResolvedToolCallingPolicy<'_>,
        any_order: bool,
    ) -> anyhow::Result<Format> {
        Ok(Format::Sequence(SequenceFormat {
            elements: vec![
                Format::TagsWithSeparator(TagsWithSeparatorFormat {
                    tags: call_tags(policy, any_order),
                    separator: String::new(),
                    at_least_one: true,
                    stop_after_first: policy.stop_after_first(),
                }),
                // The model yields with this token, which the grammar would
                // otherwise mask once the calls are complete.
                optional_return(),
            ],
        }))
    }
}

fn optional_return() -> Format {
    Format::Optional(NestedFormat {
        content: Box::new(const_string(RETURN)),
    })
}
