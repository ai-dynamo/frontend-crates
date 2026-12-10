// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! MiniMax M2 native XML tool-call grammar.

use crate::Tool;
use crate::format::{
    Format, JsonSchemaFormat, JsonSchemaStyle, TagFormat, TagsWithSeparatorFormat,
};
use serde_json::Value;

pub const BLOCK_BEGIN: &str = "<minimax:tool_call>";
pub const BLOCK_END: &str = "</minimax:tool_call>";
pub const INVOKE_PREFIX: &str = "<invoke name=";
pub const INVOKE_BEGIN: &str = "<invoke name=\"";
pub const INVOKE_END: &str = "</invoke>";

/// Build a native call block from selected tools and resolved argument schemas.
pub fn block(tools: &[Tool<'_>], stop_after_first: bool) -> anyhow::Result<TagFormat> {
    for tool in tools {
        validate_native_schema(
            tool.parameters,
            tool.parameters,
            Encoding::ParameterList,
            0,
            &mut 1024,
        )
        .map_err(|error| {
            anyhow::anyhow!(
                "MiniMax M2 tool {:?} requires guided JSON: {error}",
                tool.name
            )
        })?;
    }
    Ok(TagFormat {
        begin: format!("{BLOCK_BEGIN}\n"),
        content: Box::new(Format::TagsWithSeparator(TagsWithSeparatorFormat {
            tags: tools
                .iter()
                .map(|tool| TagFormat {
                    begin: format!("{INVOKE_BEGIN}{}\">\n", tool.name),
                    content: Box::new(Format::JsonSchema(JsonSchemaFormat {
                        json_schema: tool.parameters.clone(),
                        style: JsonSchemaStyle::MinimaxXml,
                    })),
                    end: format!("\n{INVOKE_END}"),
                })
                .collect(),
            separator: "\n".into(),
            at_least_one: true,
            stop_after_first,
        })),
        end: format!("\n{BLOCK_END}"),
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Encoding {
    ParameterList,
    RawParameter,
    Json,
}

#[derive(Default)]
struct ValueKinds {
    string: bool,
    non_string: bool,
}

impl ValueKinds {
    const STRING: Self = Self {
        string: true,
        non_string: false,
    };
    const NON_STRING: Self = Self {
        string: false,
        non_string: true,
    };
}

// XGrammar removes JSON quotes from top-level parameter strings. A branch's
// schema cannot recover those quotes: the parser coerces against the combined
// types, even if the other branch would reject the resulting value.
fn validate_alternatives(
    alternatives: impl Iterator<Item = anyhow::Result<ValueKinds>>,
    encoding: Encoding,
) -> anyhow::Result<ValueKinds> {
    let mut kinds = ValueKinds::default();
    for alternative in alternatives {
        let alternative = alternative?;
        kinds.string |= alternative.string;
        kinds.non_string |= alternative.non_string;
        anyhow::ensure!(
            encoding == Encoding::Json || !(kinds.string && kinds.non_string),
            "mixed string and non-string alternatives require guided JSON"
        );
    }
    Ok(kinds)
}

fn validate_native_schema(
    root: &Value,
    schema: &Value,
    encoding: Encoding,
    depth: usize,
    remaining: &mut usize,
) -> anyhow::Result<ValueKinds> {
    anyhow::ensure!(
        *remaining > 0 && depth <= 64,
        "schema exceeds native eligibility work limit"
    );
    *remaining -= 1;
    if schema == &Value::Bool(false) {
        return Ok(ValueKinds::default());
    }
    let object = schema
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("unconstrained values require guided JSON"))?;
    if let Some(reference) = object.get("$ref") {
        let target = reference
            .as_str()
            .and_then(|s| s.strip_prefix('#'))
            .and_then(|pointer| root.pointer(pointer))
            .ok_or_else(|| anyhow::anyhow!("unresolved native schema reference {reference}"))?;
        return validate_native_schema(root, target, encoding, depth + 1, remaining);
    }
    if let Some(literal) = object.get("const") {
        return validate_literal(literal);
    }
    if let Some(literals) = object.get("enum").and_then(Value::as_array) {
        return validate_alternatives(literals.iter().map(validate_literal), encoding);
    }
    if let Some(alternatives) = object
        .get("anyOf")
        .or_else(|| object.get("oneOf"))
        .and_then(Value::as_array)
    {
        return validate_alternatives(
            alternatives
                .iter()
                .map(|child| validate_native_schema(root, child, encoding, depth + 1, remaining)),
            encoding,
        );
    }
    // XGrammar dispatches on allOf before type, so a sibling type cannot prove
    // which values its XML grammar will generate.
    anyhow::ensure!(!object.contains_key("allOf"), "allOf requires guided JSON");
    let kinds: Vec<&str> = match object.get("type") {
        Some(Value::String(kind)) => vec![kind],
        Some(Value::Array(kinds)) => kinds.iter().filter_map(Value::as_str).collect(),
        _ => vec![],
    };
    anyhow::ensure!(
        !kinds.is_empty() && !kinds.contains(&"string"),
        "unrestricted strings require guided JSON"
    );
    if kinds.contains(&"object") {
        anyhow::ensure!(
            object.get("additionalProperties") == Some(&Value::Bool(false)),
            "unconstrained object properties require guided JSON"
        );
        if let Some(properties) = object.get("properties").and_then(Value::as_object) {
            let value_encoding = if encoding == Encoding::ParameterList {
                Encoding::RawParameter
            } else {
                Encoding::Json
            };
            for child in properties.values() {
                validate_native_schema(root, child, value_encoding, depth + 1, remaining)?;
            }
        }
    }
    if kinds.contains(&"array") {
        let items = object
            .get("items")
            .ok_or_else(|| anyhow::anyhow!("unconstrained array items require guided JSON"))?;
        validate_native_schema(root, items, Encoding::Json, depth + 1, remaining)?;
    }
    Ok(ValueKinds::NON_STRING)
}

fn validate_literal(value: &Value) -> anyhow::Result<ValueKinds> {
    match value {
        Value::String(text)
            if text.is_ascii() && text.trim() == text && !text.contains(['<', '&']) =>
        {
            Ok(ValueKinds::STRING)
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => Ok(ValueKinds::NON_STRING),
        _ => anyhow::bail!(
            "string literals with non-ASCII text, XML syntax, or surrounding whitespace, and composite literals require guided JSON"
        ),
    }
}
