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
        validate_native_schema(tool.parameters).map_err(|error| {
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

// XGrammar emits raw strings in minimax_xml, but the parser trims values,
// decodes XML entities, and scans markers before parsing arguments. Unbounded
// strings therefore cannot round trip. Decline them rather than narrowing the
// caller's schema or generating calls with silently changed arguments.
fn validate_native_schema(root: &Value) -> anyhow::Result<()> {
    let mut pending = vec![(root, 0)];
    let mut remaining = 1024;
    while let Some((schema, depth)) = pending.pop() {
        anyhow::ensure!(
            remaining > 0 && depth <= 64,
            "schema exceeds native eligibility work limit"
        );
        remaining -= 1;
        if schema == &Value::Bool(false) {
            continue;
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
            pending.push((target, depth + 1));
        } else if let Some(literal) = object.get("const") {
            validate_literal(literal)?;
        } else if let Some(literals) = object.get("enum").and_then(Value::as_array) {
            for literal in literals {
                validate_literal(literal)?;
            }
        } else if let Some(alternatives) = object
            .get("anyOf")
            .or_else(|| object.get("oneOf"))
            .and_then(Value::as_array)
        {
            pending.extend(alternatives.iter().map(|child| (child, depth + 1)));
        } else {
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
                    pending.extend(properties.values().map(|child| (child, depth + 1)));
                }
            }
            if kinds.contains(&"array") {
                let items = object.get("items").ok_or_else(|| {
                    anyhow::anyhow!("unconstrained array items require guided JSON")
                })?;
                pending.push((items, depth + 1));
            }
        }
    }
    Ok(())
}

fn validate_literal(value: &Value) -> anyhow::Result<()> {
    let safe = match value {
        Value::String(text) => text.is_ascii() && text.trim() == text && !text.contains(['<', '&']),
        Value::Null | Value::Bool(_) | Value::Number(_) => true,
        _ => false,
    };
    anyhow::ensure!(
        safe,
        "string literals with XML syntax, whitespace, or composite values require guided JSON"
    );
    Ok(())
}
