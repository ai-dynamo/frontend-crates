// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Kimi K3 XTML structural-tag generation.
//!
//! K3 does not emit the generic JSON shape used by legacy forced-tool guided
//! decoding. Tool calls live in a native XTML `tools` channel with one or more
//! nested `call` and typed `argument` elements. This builder mirrors that wire
//! format so named and required tool choices can be constrained without
//! changing what the K3 parser expects.

use std::collections::HashSet;

use anyhow::{Context, bail};
use serde_json::{Map, Value};

use super::format::{
    AnyTextFormat, ConstStringFormat, Format, JsonSchemaFormat, JsonSchemaStyle, OptionalFormat,
    OrFormat, RegexFormat, SequenceFormat, StarFormat, StructuralTag, TagFormat,
    TagsWithSeparatorFormat,
};
use crate::Tool;

pub const OPEN: &str = "<|open|>";
pub const CLOSE: &str = "<|close|>";
const SEP: &str = "<|sep|>";
pub const RESPONSE_OPEN: &str = "<|open|>response<|sep|>";
pub const RESPONSE_CLOSE: &str = "<|close|>response<|sep|>";
pub const THINK_OPEN: &str = "<|open|>think<|sep|>";
pub const THINK_CLOSE: &str = "<|close|>think<|sep|>";
pub const TOOLS_OPEN: &str = "<|open|>tools<|sep|>";
pub const TOOLS_CLOSE: &str = "<|close|>tools<|sep|>";
pub const CALL_OPEN: &str = "<|open|>call";
const CALL_CLOSE: &str = "<|close|>call<|sep|>";
const ARGUMENT_CLOSE: &str = "<|close|>argument<|sep|>";
const MESSAGE_CLOSE: &str = "<|close|>message<|sep|>";

const STRING_ATOM: &str = r"(?:[^<]|<[^|])";
const CALL_INDEX_PATTERN: &str = "[1-9][0-9]*";
const MAX_SCHEMA_REF_DEPTH: usize = 16;
const MAX_SCHEMA_NODES: usize = 4096;

/// Optional restrictions on the arguments of a K3 call.
///
/// Non-exhaustive so that a later switch is not an API break: start from
/// `ArgumentOptions::default()` and set the fields you need.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ArgumentOptions {
    /// Accept the declared arguments in any order; see [`call_tag`].
    pub any_order: bool,
    /// Reject an empty value for a required string argument whose schema leaves
    /// its text unconstrained. A string with an `enum`, `const`, `pattern`,
    /// `minLength` or `maxLength` keeps exactly what its schema allows, so an
    /// explicit `minLength: 0` still admits `""`.
    ///
    /// The grammar proves non-emptiness on a short prefix that must not stop
    /// inside a possible `<|close|>`, so a value made only of `<` and partial
    /// `<|close|>` markers (`<`, `<<`, `<|clo`) cannot be generated either.
    ///
    /// Has no effect with `any_order`, which makes every argument optional.
    pub non_empty_required_strings: bool,
}

fn escape_attr(value: &str) -> String {
    value.replace('&', "&amp;").replace('"', "&quot;")
}

fn optional(content: Format) -> Format {
    Format::Optional(OptionalFormat {
        content: Box::new(content),
    })
}

fn star(content: Format) -> Format {
    Format::Star(StarFormat {
        content: Box::new(content),
    })
}

fn one_of(elements: Vec<Format>) -> Format {
    if elements.len() == 1 {
        elements.into_iter().next().expect("one element")
    } else {
        Format::Or(OrFormat { elements })
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum JsonType {
    String,
    Number,
    Integer,
    Boolean,
    Array,
    Object,
    Null,
}

const JSON_TYPES: [JsonType; 7] = [
    JsonType::String,
    JsonType::Number,
    JsonType::Integer,
    JsonType::Boolean,
    JsonType::Array,
    JsonType::Object,
    JsonType::Null,
];

fn is_integral_number(number: &serde_json::Number) -> bool {
    number.is_i64()
        || number.is_u64()
        || number
            .as_f64()
            .is_some_and(|value| value.is_finite() && value.fract() == 0.0)
}

impl JsonType {
    fn from_name(value: &str) -> Option<Self> {
        match value {
            "string" => Some(Self::String),
            "number" => Some(Self::Number),
            "integer" => Some(Self::Integer),
            "boolean" => Some(Self::Boolean),
            "array" => Some(Self::Array),
            "object" => Some(Self::Object),
            "null" => Some(Self::Null),
            _ => None,
        }
    }

    fn for_value(value: &Value) -> Self {
        match value {
            Value::Null => Self::Null,
            Value::Bool(_) => Self::Boolean,
            Value::Number(number) if is_integral_number(number) => Self::Integer,
            Value::Number(_) => Self::Number,
            Value::String(_) => Self::String,
            Value::Array(_) => Self::Array,
            Value::Object(_) => Self::Object,
        }
    }

    fn xtml_name(self) -> &'static str {
        match self {
            Self::String => "string",
            Self::Number | Self::Integer => "number",
            Self::Boolean => "boolean",
            Self::Array => "array",
            Self::Object => "object",
            Self::Null => "null",
        }
    }

    fn json_name(self) -> &'static str {
        match self {
            Self::String => "string",
            Self::Number => "number",
            Self::Integer => "integer",
            Self::Boolean => "boolean",
            Self::Array => "array",
            Self::Object => "object",
            Self::Null => "null",
        }
    }

    fn accepts(self, value: &Value) -> bool {
        match self {
            Self::String => value.is_string(),
            Self::Number => value.is_number(),
            Self::Integer => value.as_number().is_some_and(is_integral_number),
            Self::Boolean => value.is_boolean(),
            Self::Array => value.is_array(),
            Self::Object => value.is_object(),
            Self::Null => value.is_null(),
        }
    }
}

fn resolve_local_ref<'a>(reference: &str, root: &'a Value) -> Option<&'a Value> {
    // URI percent-decoding precedes JSON Pointer's ~0/~1 unescaping.
    let pointer = reference.strip_prefix('#')?;
    let decoded;
    let pointer = if pointer.contains('%') {
        let mut bytes = pointer.bytes();
        let mut result = Vec::with_capacity(pointer.len());
        while let Some(byte) = bytes.next() {
            result.push(if byte == b'%' {
                let high = char::from(bytes.next()?).to_digit(16)?;
                let low = char::from(bytes.next()?).to_digit(16)?;
                ((high << 4) | low) as u8
            } else {
                byte
            });
        }
        decoded = String::from_utf8(result).ok()?;
        &decoded
    } else {
        pointer
    };
    let value = root.pointer(pointer)?;
    matches!(value, Value::Bool(_) | Value::Object(_)).then_some(value)
}

fn schema_types(schema: &Value, root: &Value, seen_refs: &HashSet<String>) -> Vec<JsonType> {
    let mut remaining = MAX_SCHEMA_NODES;
    schema_types_inner(schema, root, seen_refs, 0, &mut remaining)
}

fn has_unsupported_ref_scope(schema: &Map<String, Value>) -> bool {
    ["$id", "$dynamicRef", "$recursiveRef"]
        .iter()
        .any(|key| schema.contains_key(*key))
}

fn schema_types_inner(
    schema: &Value,
    root: &Value,
    seen_refs: &HashSet<String>,
    depth: usize,
    remaining: &mut usize,
) -> Vec<JsonType> {
    let Some(next) = (*remaining).checked_sub(1) else {
        return JSON_TYPES.to_vec();
    };
    *remaining = next;
    if depth >= MAX_SCHEMA_REF_DEPTH {
        return JSON_TYPES.to_vec();
    }
    if let Some(allowed) = schema.as_bool() {
        return if allowed {
            JSON_TYPES.to_vec()
        } else {
            Vec::new()
        };
    }
    let Some(schema) = schema.as_object() else {
        return JSON_TYPES.to_vec();
    };

    if !has_unsupported_ref_scope(schema)
        && let Some(reference) = schema.get("$ref").and_then(Value::as_str)
        && !seen_refs.contains(reference)
        && let Some(target) = resolve_local_ref(reference, root)
    {
        let mut nested_seen = seen_refs.clone();
        nested_seen.insert(reference.to_string());
        return schema_types_inner(target, root, &nested_seen, depth + 1, remaining);
    }

    if let Some(schema_type) = schema.get("type") {
        if let Some(schema_type) = schema_type.as_str() {
            return JsonType::from_name(schema_type)
                .map(|value| vec![value])
                .unwrap_or_else(|| JSON_TYPES.to_vec());
        }
        if let Some(schema_types) = schema_type.as_array() {
            return JSON_TYPES
                .into_iter()
                .filter(|candidate| {
                    schema_types.iter().any(|value| {
                        value
                            .as_str()
                            .and_then(JsonType::from_name)
                            .is_some_and(|value| value == *candidate)
                    })
                })
                .collect();
        }
    }

    for keyword in ["anyOf", "oneOf"] {
        if let Some(options) = schema.get(keyword).and_then(Value::as_array) {
            let option_types: HashSet<_> = options
                .iter()
                .filter(|option| matches!(option, Value::Bool(_) | Value::Object(_)))
                .flat_map(|option| schema_types_inner(option, root, seen_refs, depth, remaining))
                .collect();
            return JSON_TYPES
                .into_iter()
                .filter(|candidate| option_types.contains(candidate))
                .collect();
        }
    }

    if let Some(options) = schema.get("allOf").and_then(Value::as_array) {
        let all_types: HashSet<_> = JSON_TYPES.into_iter().collect();
        let mut constrained = options
            .iter()
            .filter(|option| matches!(option, Value::Bool(_) | Value::Object(_)))
            .map(|option| {
                schema_types_inner(option, root, seen_refs, depth, remaining)
                    .into_iter()
                    .collect::<HashSet<_>>()
            })
            .filter(|types| types != &all_types);
        if let Some(mut result) = constrained.next() {
            if result.contains(&JsonType::Number) {
                result.insert(JsonType::Integer);
            }
            for mut types in constrained {
                if types.contains(&JsonType::Number) {
                    types.insert(JsonType::Integer);
                }
                result.retain(|value| types.contains(value));
            }
            if result.contains(&JsonType::Number) {
                result.remove(&JsonType::Integer);
            }
            return JSON_TYPES
                .into_iter()
                .filter(|candidate| result.contains(candidate))
                .collect();
        }
    }

    if let Some(value) = schema.get("const") {
        return vec![JsonType::for_value(value)];
    }
    if let Some(values) = schema.get("enum").and_then(Value::as_array) {
        let enum_types: HashSet<_> = values.iter().map(JsonType::for_value).collect();
        return JSON_TYPES
            .into_iter()
            .filter(|candidate| enum_types.contains(candidate))
            .collect();
    }

    const OBJECT_KEYWORDS: [&str; 9] = [
        "additionalProperties",
        "dependentRequired",
        "dependentSchemas",
        "maxProperties",
        "minProperties",
        "patternProperties",
        "properties",
        "propertyNames",
        "required",
    ];
    const ARRAY_KEYWORDS: [&str; 8] = [
        "contains",
        "items",
        "maxContains",
        "maxItems",
        "minContains",
        "minItems",
        "prefixItems",
        "uniqueItems",
    ];
    const STRING_KEYWORDS: [&str; 4] = ["format", "maxLength", "minLength", "pattern"];
    const NUMBER_KEYWORDS: [&str; 5] = [
        "exclusiveMaximum",
        "exclusiveMinimum",
        "maximum",
        "minimum",
        "multipleOf",
    ];
    if OBJECT_KEYWORDS.iter().any(|key| schema.contains_key(*key)) {
        vec![JsonType::Object]
    } else if ARRAY_KEYWORDS.iter().any(|key| schema.contains_key(*key)) {
        vec![JsonType::Array]
    } else if STRING_KEYWORDS.iter().any(|key| schema.contains_key(*key)) {
        vec![JsonType::String]
    } else if NUMBER_KEYWORDS.iter().any(|key| schema.contains_key(*key)) {
        vec![JsonType::Number]
    } else {
        JSON_TYPES.to_vec()
    }
}

fn xtml_types(schema: &Value, root: &Value) -> Vec<&'static str> {
    let mut seen = HashSet::new();
    schema_types(schema, root, &HashSet::new())
        .into_iter()
        .map(JsonType::xtml_name)
        .filter(|xtml_type| seen.insert(*xtml_type))
        .collect()
}

fn string_length_regex(schema: &Map<String, Value>) -> Option<String> {
    let min_len = match schema.get("minLength") {
        Some(value) => value.as_u64()?,
        None => 0,
    };
    let max_len = match schema.get("maxLength") {
        Some(value) => Some(value.as_u64()?),
        None => None,
    };
    if min_len > 4096 || max_len.is_some_and(|max_len| max_len > 4096 || min_len > max_len) {
        return None;
    }
    match max_len {
        Some(max_len) => Some(format!("{STRING_ATOM}{{{min_len},{max_len}}}")),
        None if schema.contains_key("minLength") => Some(format!("{STRING_ATOM}{{{min_len},}}")),
        None => None,
    }
}

fn has_unescaped_trailing_dollar(pattern: &str) -> bool {
    let Some(prefix) = pattern.strip_suffix('$') else {
        return false;
    };
    prefix
        .as_bytes()
        .iter()
        .rev()
        .take_while(|byte| **byte == b'\\')
        .count()
        % 2
        == 0
}

fn merge_compatible_all_of(
    schema: &Map<String, Value>,
) -> anyhow::Result<Option<Map<String, Value>>> {
    let Some(options) = schema.get("allOf") else {
        return Ok(None);
    };
    let options = options.as_array().context("allOf must be an array")?;
    let mut merged = schema.clone();
    merged.remove("allOf");

    for option in options {
        let option = match option {
            Value::Bool(true) => continue,
            Value::Object(option) => {
                merge_compatible_all_of(option)?.unwrap_or_else(|| option.clone())
            }
            _ => bail!("cannot translate this allOf branch to XTML"),
        };
        for (key, value) in option {
            match merged.get_mut(&key) {
                Some(existing) if *existing == value => {}
                Some(existing) if key == "enum" => {
                    // The raw XTML string path can enumerate this intersection.
                    let allowed = value.as_array().context("enum must be an array")?;
                    let candidates = existing.as_array_mut().context("enum must be an array")?;
                    if !allowed.iter().all(Value::is_string)
                        || !candidates.iter().all(Value::is_string)
                    {
                        bail!("cannot intersect non-string enums in an XTML allOf");
                    }
                    candidates.retain(|item| allowed.contains(item));
                }
                Some(existing) if key == "minLength" || key == "maxLength" => {
                    let left = existing
                        .as_u64()
                        .context("string length must be a nonnegative integer")?;
                    let right = value
                        .as_u64()
                        .context("string length must be a nonnegative integer")?;
                    *existing = Value::from(if key == "minLength" {
                        left.max(right)
                    } else {
                        left.min(right)
                    });
                }
                Some(_) => bail!("cannot intersect allOf constraints for {key}"),
                None => {
                    merged.insert(key, value);
                }
            }
        }
    }
    Ok(Some(merged))
}

fn string_content_format(schema: &Value) -> anyhow::Result<Option<Format>> {
    let root = schema;
    let Some(schema) = schema.as_object() else {
        return Ok(Some(Format::AnyText(AnyTextFormat {
            excludes: vec![CLOSE.to_string()],
        })));
    };
    // XTML string arguments contain raw text rather than a JSON string, so they
    // cannot use JsonSchemaFormat. Flatten compatible allOf branches before
    // translating their string constraints to raw-text formats.
    let merged_schema = merge_compatible_all_of(schema)?;
    let schema = merged_schema.as_ref().unwrap_or(schema);
    if let (Some(min), Some(max)) = (
        schema.get("minLength").and_then(Value::as_u64),
        schema.get("maxLength").and_then(Value::as_u64),
    ) && min > max
    {
        return Ok(None);
    }

    // Apply outer constraints to each union branch before choosing a raw XTML
    // string format. A top-level length regex alone would discard an inner enum.
    for keyword in ["anyOf", "oneOf"] {
        let Some(options) = schema.get(keyword).and_then(Value::as_array) else {
            continue;
        };
        let common = Value::Object(
            schema
                .iter()
                .filter(|(key, _)| key.as_str() != keyword)
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect(),
        );
        let mut formats = Vec::new();
        for option in options {
            if schema_types(option, root, &HashSet::new()).contains(&JsonType::String)
                && let Some(format) =
                    string_content_format(&serde_json::json!({"allOf": [common.clone(), option]}))?
            {
                formats.push(format);
            }
        }
        return Ok((!formats.is_empty()).then(|| one_of(formats)));
    }

    let enum_values = schema
        .get("enum")
        .and_then(Value::as_array)
        .cloned()
        .or_else(|| {
            schema
                .get("const")
                .and_then(Value::as_str)
                .map(|value| vec![Value::String(value.to_string())])
        });
    if let Some(values) = enum_values {
        if values.is_empty() {
            return Ok(None);
        }
        let pattern = schema.get("pattern").and_then(Value::as_str);
        let compiled_pattern = pattern.map(regex::Regex::new);
        if values.len() <= 256
            && values.iter().all(|value| value.as_str().is_some())
            && compiled_pattern.as_ref().is_none_or(Result::is_ok)
        {
            let min_len = schema.get("minLength").and_then(Value::as_u64);
            let max_len = schema.get("maxLength").and_then(Value::as_u64);
            let const_value = schema.get("const").and_then(Value::as_str);
            let formats = values
                .iter()
                .filter_map(Value::as_str)
                .filter(|value| !value.contains("<|"))
                .filter(|value| {
                    let len = value.chars().count() as u64;
                    min_len.is_none_or(|min| len >= min)
                        && max_len.is_none_or(|max| len <= max)
                        && const_value.is_none_or(|constant| *value == constant)
                        && compiled_pattern.as_ref().is_none_or(|pattern| {
                            pattern.as_ref().is_ok_and(|re| re.is_match(value))
                        })
                })
                .map(|value| {
                    Format::ConstString(ConstStringFormat {
                        value: value.to_string(),
                    })
                })
                .collect::<Vec<_>>();
            return Ok((!formats.is_empty()).then(|| one_of(formats)));
        }
    }

    if let Some(pattern) = schema.get("pattern").and_then(Value::as_str) {
        // XGrammar 0.2.3 regexes do not support lookahead, so a general
        // intersection of `pattern` and length bounds cannot be expressed.
        // Match XGrammar's JSON-schema policy: `pattern` takes precedence when
        // both are present instead of silently discarding the pattern.
        let anchored_start = pattern.starts_with('^');
        let anchored_end = has_unescaped_trailing_dollar(pattern);
        let pattern = pattern.strip_prefix('^').unwrap_or(pattern);
        let pattern = if anchored_end {
            pattern
                .strip_suffix('$')
                .expect("anchored pattern ends with a dollar")
        } else {
            pattern
        };
        let prefix = if anchored_start {
            String::new()
        } else {
            format!("{STRING_ATOM}*")
        };
        let suffix = if anchored_end {
            String::new()
        } else {
            format!("{STRING_ATOM}*")
        };
        return Ok(Some(Format::Regex(RegexFormat {
            pattern: format!("{prefix}(?:{pattern}){suffix}"),
        })));
    }

    if let Some(pattern) = string_length_regex(schema) {
        return Ok(Some(Format::Regex(RegexFormat { pattern })));
    }

    Ok(Some(Format::AnyText(AnyTextFormat {
        excludes: vec![CLOSE.to_string()],
    })))
}

fn resolved_root_parameters(root: &Value) -> anyhow::Result<Option<Value>> {
    let Some(resolved) = resolve_local_refs(root, root, &HashSet::new()) else {
        bail!("cannot resolve tool parameter references");
    };
    let Some(object) = resolved.as_object() else {
        return Ok(None);
    };
    Ok(Some(match merge_compatible_all_of(object)? {
        Some(merged) => Value::Object(merged),
        None => resolved,
    }))
}

fn permissive_argument_tag() -> TagFormat {
    TagFormat {
        begin: format!("{OPEN}argument "),
        content: Box::new(Format::Sequence(SequenceFormat {
            elements: vec![
                Format::Regex(RegexFormat {
                    pattern: format!(r"[^<]*{}", SEP.replace('|', r"\|")),
                }),
                Format::AnyText(AnyTextFormat {
                    excludes: vec![CLOSE.to_string()],
                }),
            ],
        })),
        end: ARGUMENT_CLOSE.to_string(),
    }
}

fn resolve_schema_map(
    value: &Value,
    root: &Value,
    seen_refs: &HashSet<String>,
    depth: usize,
    remaining: &mut usize,
) -> Option<Value> {
    let Some(values) = value.as_object() else {
        return Some(value.clone());
    };
    values
        .iter()
        .map(|(key, value)| {
            resolve_local_refs_inner(value, root, seen_refs, depth, remaining)
                .map(|value| (key.clone(), value))
        })
        .collect::<Option<Map<_, _>>>()
        .map(Value::Object)
}

// JSON Schema documents mix subschemas with arbitrary JSON data. These JSON Schema
// 2020-12 keywords, plus draft-07 compatibility forms, identify the positions where
// local `$ref` values have schema semantics and are therefore safe to resolve.

// Each property of these keyword values is a subschema.
const SCHEMA_MAP_KEYWORDS: &[&str] = &[
    "$defs",
    "definitions",
    "dependentSchemas",
    "dependencies",
    "patternProperties",
    "properties",
];

// The keyword value itself is a subschema.
const SCHEMA_VALUE_KEYWORDS: &[&str] = &[
    "additionalItems",
    "additionalProperties",
    "contains",
    "contentSchema",
    "else",
    "if",
    "items",
    "not",
    "propertyNames",
    "then",
    "unevaluatedItems",
    "unevaluatedProperties",
];

// Each array element in these keyword values is a subschema.
const SCHEMA_ARRAY_KEYWORDS: &[&str] = &["allOf", "anyOf", "oneOf", "prefixItems"];

fn local_ref_with_prefix(reference: &str, prefix: &str) -> Option<String> {
    if reference == "#" {
        Some(prefix.to_string())
    } else {
        reference
            .strip_prefix("#/")
            .map(|suffix| format!("{prefix}/{suffix}"))
    }
}

fn rewrite_local_schema_refs(schema: &mut Value, prefix: &str) {
    let Some(object) = schema.as_object_mut() else {
        return;
    };

    if let Some(reference) = object.get_mut("$ref")
        && let Some(rewritten) = reference
            .as_str()
            .and_then(|reference| local_ref_with_prefix(reference, prefix))
    {
        *reference = Value::String(rewritten);
    }
    for key in SCHEMA_MAP_KEYWORDS {
        if let Some(values) = object.get_mut(*key).and_then(Value::as_object_mut) {
            for value in values.values_mut() {
                rewrite_local_schema_refs(value, prefix);
            }
        }
    }
    for key in SCHEMA_VALUE_KEYWORDS {
        if let Some(value) = object.get_mut(*key) {
            rewrite_local_schema_refs(value, prefix);
        }
    }
    for key in SCHEMA_ARRAY_KEYWORDS {
        if let Some(values) = object.get_mut(*key).and_then(Value::as_array_mut) {
            for value in values {
                rewrite_local_schema_refs(value, prefix);
            }
        }
    }
}

fn has_local_schema_refs(schema: &Value) -> bool {
    let Some(object) = schema.as_object() else {
        return false;
    };

    if object
        .get("$ref")
        .and_then(Value::as_str)
        .is_some_and(|reference| reference == "#" || reference.starts_with("#/"))
    {
        return true;
    }
    SCHEMA_MAP_KEYWORDS.iter().any(|key| {
        object
            .get(*key)
            .and_then(Value::as_object)
            .is_some_and(|values| values.values().any(has_local_schema_refs))
    }) || SCHEMA_VALUE_KEYWORDS
        .iter()
        .any(|key| object.get(*key).is_some_and(has_local_schema_refs))
        || SCHEMA_ARRAY_KEYWORDS.iter().any(|key| {
            object
                .get(*key)
                .and_then(Value::as_array)
                .is_some_and(|values| values.iter().any(has_local_schema_refs))
        })
}

fn preserve_recursive_root_refs(mut schema: Value, root: &Value) -> Value {
    if !has_local_schema_refs(&schema) {
        return schema;
    }

    let Some(schema_object) = schema.as_object_mut() else {
        return schema;
    };
    let definitions = schema_object
        .entry("$defs")
        .or_insert_with(|| Value::Object(Map::new()));
    let Some(definitions) = definitions.as_object_mut() else {
        return schema;
    };
    let mut definition_name = "__dynamo_root".to_string();
    let mut suffix = 2;
    while definitions.contains_key(&definition_name) {
        definition_name = format!("__dynamo_root_{suffix}");
        suffix += 1;
    }
    let escaped_name = definition_name.replace('~', "~0").replace('/', "~1");
    let prefix = format!("#/$defs/{escaped_name}");

    // A cycle can leave a reference to a location outside the extracted
    // argument schema (for example, `#/properties/node`). Preserve the original
    // root under a private definition and rebase only schema-position refs to it.
    rewrite_local_schema_refs(&mut schema, &prefix);
    let mut embedded_root = root.clone();
    rewrite_local_schema_refs(&mut embedded_root, &prefix);
    schema
        .as_object_mut()
        .and_then(|schema| schema.get_mut("$defs"))
        .and_then(Value::as_object_mut)
        .expect("definitions were initialized above")
        .insert(definition_name, embedded_root);
    schema
}

fn resolve_schema_keyword(
    key: &str,
    value: &Value,
    root: &Value,
    seen_refs: &HashSet<String>,
    depth: usize,
    remaining: &mut usize,
) -> Option<Value> {
    if SCHEMA_MAP_KEYWORDS.contains(&key) {
        return resolve_schema_map(value, root, seen_refs, depth, remaining);
    }
    if SCHEMA_VALUE_KEYWORDS.contains(&key) {
        return resolve_local_refs_inner(value, root, seen_refs, depth, remaining);
    }
    if SCHEMA_ARRAY_KEYWORDS.contains(&key) {
        let Some(values) = value.as_array() else {
            return Some(value.clone());
        };
        return values
            .iter()
            .map(|value| resolve_local_refs_inner(value, root, seen_refs, depth, remaining))
            .collect::<Option<Vec<_>>>()
            .map(Value::Array);
    }

    // Unknown keywords and values under `const`, `enum`, `default`, and `examples`
    // may contain arbitrary JSON data, where a `$ref` object is not a schema reference.
    Some(value.clone())
}

fn resolve_local_refs(schema: &Value, root: &Value, seen_refs: &HashSet<String>) -> Option<Value> {
    let mut remaining = MAX_SCHEMA_NODES;
    resolve_local_refs_inner(schema, root, seen_refs, 0, &mut remaining)
}

fn resolve_local_refs_inner(
    schema: &Value,
    root: &Value,
    seen_refs: &HashSet<String>,
    depth: usize,
    remaining: &mut usize,
) -> Option<Value> {
    *remaining = (*remaining).checked_sub(1)?;
    if depth >= MAX_SCHEMA_REF_DEPTH {
        return None;
    }
    match schema {
        Value::Array(values) => values
            .iter()
            .map(|value| resolve_local_refs_inner(value, root, seen_refs, depth, remaining))
            .collect::<Option<Vec<_>>>()
            .map(Value::Array),
        Value::Object(object) => {
            if has_unsupported_ref_scope(object) {
                return None;
            }
            if let Some(reference) = object.get("$ref").and_then(Value::as_str) {
                if seen_refs.contains(reference) {
                    return Some(schema.clone());
                }
                let target = resolve_local_ref(reference, root)?;
                let mut nested_seen = seen_refs.clone();
                nested_seen.insert(reference.to_string());
                let resolved =
                    resolve_local_refs_inner(target, root, &nested_seen, depth + 1, remaining)?;
                let siblings = object
                    .iter()
                    .filter(|(key, _)| key.as_str() != "$ref")
                    .map(|(key, value)| {
                        resolve_schema_keyword(key, value, root, seen_refs, depth, remaining)
                            .map(|value| (key.clone(), value))
                    })
                    .collect::<Option<Map<_, _>>>()?;
                if siblings.is_empty() {
                    return Some(resolved);
                }
                return Some(serde_json::json!({
                    "allOf": [resolved, Value::Object(siblings)]
                }));
            }

            object
                .iter()
                .map(|(key, value)| {
                    resolve_schema_keyword(key, value, root, seen_refs, depth, remaining)
                        .map(|value| (key.clone(), value))
                })
                .collect::<Option<Map<_, _>>>()
                .map(Value::Object)
        }
        _ => Some(schema.clone()),
    }
}

fn intersect_json_types(candidates: &[JsonType], requested: &[JsonType]) -> Vec<JsonType> {
    let candidate_has_number = candidates.contains(&JsonType::Number);
    let requested_has_number = requested.contains(&JsonType::Number);
    let accepts_integer = (candidate_has_number || candidates.contains(&JsonType::Integer))
        && (requested_has_number || requested.contains(&JsonType::Integer));
    JSON_TYPES
        .into_iter()
        .filter(|json_type| match json_type {
            JsonType::Number => candidate_has_number && requested_has_number,
            JsonType::Integer => accepts_integer && !(candidate_has_number && requested_has_number),
            _ => candidates.contains(json_type) && requested.contains(json_type),
        })
        .collect()
}

fn json_type_constraint(json_types: &[JsonType]) -> Value {
    match json_types {
        [json_type] => Value::String(json_type.json_name().to_string()),
        _ => Value::Array(
            json_types
                .iter()
                .map(|json_type| Value::String(json_type.json_name().to_string()))
                .collect(),
        ),
    }
}

fn narrow_resolved_schema(
    schema: Value,
    root: &Value,
    requested_types: &[JsonType],
) -> Option<Map<String, Value>> {
    let candidates = schema_types(&schema, root, &HashSet::new());
    let json_types = intersect_json_types(&candidates, requested_types);
    if json_types.is_empty() {
        return None;
    }

    let mut narrowed = match schema {
        Value::Bool(true) => Map::new(),
        Value::Object(object) => object,
        _ => return None,
    };
    for keyword in ["anyOf", "oneOf"] {
        let Some(options) = narrowed.get(keyword).and_then(Value::as_array) else {
            continue;
        };
        let options = options
            .iter()
            .filter_map(|option| {
                narrow_resolved_schema(option.clone(), root, &json_types).map(Value::Object)
            })
            .collect::<Vec<_>>();
        if options.is_empty() {
            return None;
        }
        narrowed.insert(keyword.to_string(), Value::Array(options));
    }
    if let Some(values) = narrowed.get_mut("enum").and_then(Value::as_array_mut) {
        values.retain(|value| json_types.iter().any(|json_type| json_type.accepts(value)));
        if values.is_empty() {
            return None;
        }
    }
    if narrowed
        .get("const")
        .is_some_and(|value| !json_types.iter().any(|json_type| json_type.accepts(value)))
    {
        return None;
    }
    narrowed.insert("type".to_string(), json_type_constraint(&json_types));
    Some(narrowed)
}

fn schema_for_xtml_type(
    schema: &Value,
    root: &Value,
    xtml_type: &str,
) -> anyhow::Result<Option<Value>> {
    let Some(resolved) = resolve_local_refs(schema, root, &HashSet::new()) else {
        // Raw strings cannot delegate unresolved references to JsonSchemaFormat.
        if xtml_type == "string" {
            bail!("cannot resolve references for raw XTML string");
        }
        // Keep an explicitly typed JSON schema intact when scoped references or
        // bounded expansion prevent safe inlining.
        let Some(original) = schema
            .as_object()
            .filter(|schema| !schema.contains_key("$ref"))
        else {
            return Ok(None);
        };
        let Some(declared_type) = original
            .get("type")
            .and_then(Value::as_str)
            .and_then(JsonType::from_name)
        else {
            return Ok(None);
        };
        if declared_type.xtml_name() != xtml_type {
            return Ok(None);
        }
        let mut original = original.clone();
        if let Some(root) = root.as_object() {
            for key in ["$defs", "definitions"] {
                if let Some(value) = root.get(key) {
                    original
                        .entry(key.to_string())
                        .or_insert_with(|| value.clone());
                }
            }
        }
        return Ok(Some(Value::Object(original)));
    };
    let mut json_types = schema_types(&resolved, &resolved, &HashSet::new())
        .into_iter()
        .filter(|json_type| json_type.xtml_name() == xtml_type)
        .collect::<Vec<_>>();
    if json_types.contains(&JsonType::Number) {
        json_types.retain(|json_type| *json_type != JsonType::Integer);
    }
    let Some(mut narrowed) = narrow_resolved_schema(resolved, root, &json_types) else {
        return Ok(None);
    };
    if let Some(root) = root.as_object() {
        for key in ["$defs", "definitions"] {
            if let Some(value) = root.get(key) {
                narrowed
                    .entry(key.to_string())
                    .or_insert_with(|| value.clone());
            }
        }
    }
    Ok(Some(preserve_recursive_root_refs(
        Value::Object(narrowed),
        root,
    )))
}

/// Regex for the shortest non-empty prefix of a raw string after which no
/// start of [`CLOSE`] is pending.
///
/// A raw string ends at the first [`CLOSE`]. The text after this prefix is
/// matched by an `any_text` node that looks for the marker from scratch, so
/// the prefix must not end inside a possible marker or that node would miss
/// it. The pattern walks the marker's prefix automaton: `<` opens a candidate
/// marker, another `<` restarts it, and any other mismatch ends the prefix.
fn non_empty_prefix_regex() -> String {
    let marker: Vec<char> = CLOSE.chars().collect();
    let first = marker[0];
    // The automaton below restarts only on the first character.
    debug_assert!(!marker[1..].contains(&first));
    let mut restarts = Vec::new();
    let mut exits = Vec::new();
    for matched in 1..marker.len() {
        let pending: String = marker[1..matched]
            .iter()
            .map(|character| regex::escape(&character.to_string()))
            .collect();
        restarts.push(format!("{pending}{first}"));
        exits.push(format!("{pending}[^{first}{}]", marker[matched]));
    }
    format!(
        "[^{first}]|{first}(?:{})*(?:{})",
        restarts.join("|"),
        exits.join("|")
    )
}

/// Requires at least one character wherever `content` accepts any raw text.
/// Content the schema constrains is returned unchanged.
fn non_empty_string_content(content: Format) -> Format {
    match content {
        Format::AnyText(text) => Format::Sequence(SequenceFormat {
            elements: vec![
                Format::Regex(RegexFormat {
                    pattern: non_empty_prefix_regex(),
                }),
                Format::AnyText(text),
            ],
        }),
        Format::Or(or) => Format::Or(OrFormat {
            elements: or
                .elements
                .into_iter()
                .map(non_empty_string_content)
                .collect(),
        }),
        constrained => constrained,
    }
}

fn argument_format(key: &str, schema: &Value, root: &Value) -> anyhow::Result<Option<Format>> {
    argument_format_with(key, schema, root, false)
}

fn argument_format_with(
    key: &str,
    schema: &Value,
    root: &Value,
    non_empty_string: bool,
) -> anyhow::Result<Option<Format>> {
    let mut alternatives = Vec::new();
    for xtml_type in xtml_types(schema, root) {
        let Some(schema) = schema_for_xtml_type(schema, root, xtml_type)
            .with_context(|| format!("cannot constrain argument {key}"))?
        else {
            continue;
        };
        let content = if xtml_type == "string" {
            let Some(content) = string_content_format(&schema)
                .with_context(|| format!("cannot constrain argument {key}"))?
            else {
                continue;
            };
            if non_empty_string {
                non_empty_string_content(content)
            } else {
                content
            }
        } else {
            Format::JsonSchema(JsonSchemaFormat {
                json_schema: schema,
                style: JsonSchemaStyle::Json,
            })
        };
        alternatives.push(Format::Tag(TagFormat {
            begin: format!(
                "{OPEN}argument key=\"{}\" type=\"{xtml_type}\"{SEP}",
                escape_attr(key)
            ),
            content: Box::new(content),
            end: ARGUMENT_CLOSE.to_string(),
        }));
    }
    Ok((!alternatives.is_empty()).then(|| one_of(alternatives)))
}

fn optional_arguments(
    properties: &Map<String, Value>,
    required_keys: &[&str],
    root: &Value,
) -> anyhow::Result<Option<Format>> {
    let mut arguments = Vec::new();
    for (key, schema) in properties {
        if !required_keys.contains(&key.as_str())
            && matches!(schema, Value::Bool(_) | Value::Object(_))
            && let Some(argument) = argument_format(key, schema, root)?
        {
            arguments.push(argument);
        }
    }
    Ok((!arguments.is_empty()).then(|| star(one_of(arguments))))
}

fn canonical_required_arguments(
    mut arguments: Vec<Format>,
    optional_arguments: Option<Format>,
) -> Format {
    // Guided decoding only needs one schema-valid order. Keep the schema's
    // required-array order, then allow only complete, declared optional
    // argument tags. Arbitrary text would be accepted by the grammar but
    // rejected by the K3 parser, while a permissive argument tag could repeat
    // a required key and overwrite its constrained value.
    if let Some(optional_arguments) = optional_arguments {
        arguments.push(optional_arguments);
    }
    Format::Sequence(SequenceFormat {
        elements: arguments,
    })
}

fn arguments_block(tool: &Tool<'_>, options: ArgumentOptions) -> anyhow::Result<Format> {
    let root = tool.parameters;
    let resolved_root = root
        .as_object()
        .filter(|object| object.contains_key("$ref") || object.contains_key("allOf"))
        .map(|_| resolved_root_parameters(root))
        .transpose()?
        .flatten();
    let Some(parameters) = resolved_root.as_ref().unwrap_or(root).as_object() else {
        return Ok(star(Format::Tag(permissive_argument_tag())));
    };
    let Some(properties) = parameters.get("properties").and_then(Value::as_object) else {
        return Ok(star(Format::Tag(permissive_argument_tag())));
    };
    let required = match parameters.get("required") {
        None => Vec::new(),
        Some(Value::Array(required)) if required.iter().all(|value| value.as_str().is_some()) => {
            required
                .iter()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>()
        }
        Some(_) => return Ok(star(Format::Tag(permissive_argument_tag()))),
    };
    if options.any_order {
        // Match v2's relaxed any-order contract: allow repeated declared arguments
        // in any order, including omission of required arguments. Keep each
        // argument's type and value constraints without enumerating permutations.
        return Ok(
            optional_arguments(properties, &[], root)?.unwrap_or_else(|| {
                Format::ConstString(ConstStringFormat {
                    value: String::new(),
                })
            }),
        );
    }
    let optional_arguments = optional_arguments(properties, &required, root)?;

    if required.is_empty() {
        return Ok(optional_arguments.unwrap_or_else(|| {
            Format::ConstString(ConstStringFormat {
                value: String::new(),
            })
        }));
    }

    let mut arguments = Vec::with_capacity(required.len());
    for key in &required {
        let Some(schema) = properties.get(*key) else {
            return Ok(star(Format::Tag(permissive_argument_tag())));
        };
        if !matches!(schema, Value::Bool(_) | Value::Object(_)) {
            return Ok(star(Format::Tag(permissive_argument_tag())));
        }
        let argument = argument_format_with(key, schema, root, options.non_empty_required_strings)?
            .with_context(|| format!("required argument {key} has no representable values"))?;
        arguments.push(argument);
    }
    Ok(canonical_required_arguments(arguments, optional_arguments))
}

pub fn build_auto(tools: &[Tool<'_>], stop_after_first: bool) -> anyhow::Result<StructuralTag> {
    let call_tags = tools
        .iter()
        .map(|tool| call_tag(tool, false))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let parallel_tool_calls = !stop_after_first;
    let calls = if parallel_tool_calls {
        Format::TagsWithSeparator(TagsWithSeparatorFormat {
            tags: call_tags,
            separator: String::new(),
            at_least_one: true,
            stop_after_first: false,
        })
    } else {
        one_of(call_tags.into_iter().map(Format::Tag).collect())
    };
    let tools_tag = TagFormat {
        begin: TOOLS_OPEN.to_string(),
        content: Box::new(calls),
        end: TOOLS_CLOSE.to_string(),
    };
    // Express the optional tools suffix with existing public format nodes.
    // Adding `excludes` to the public `TriggeredTagsFormat` struct would break
    // downstream struct literals in the published parser crate.
    let suffix = Format::Sequence(SequenceFormat {
        elements: vec![
            Format::AnyText(AnyTextFormat {
                excludes: vec![
                    TOOLS_OPEN.to_string(),
                    THINK_OPEN.to_string(),
                    THINK_CLOSE.to_string(),
                    CALL_OPEN.to_string(),
                ],
            }),
            optional(Format::Tag(tools_tag)),
        ],
    });
    Ok(StructuralTag { format: suffix })
}

pub fn call_tag(tool: &Tool<'_>, any_order: bool) -> anyhow::Result<TagFormat> {
    call_tag_with_options(
        tool,
        ArgumentOptions {
            any_order,
            ..ArgumentOptions::default()
        },
    )
}

/// [`call_tag`] with every argument restriction selectable.
pub fn call_tag_with_options(
    tool: &Tool<'_>,
    options: ArgumentOptions,
) -> anyhow::Result<TagFormat> {
    let begin = format!("{OPEN}call tool=\"{}\" index=\"", escape_attr(tool.name));
    Ok(TagFormat {
        begin,
        content: Box::new(Format::Sequence(SequenceFormat {
            elements: vec![
                Format::Regex(RegexFormat {
                    pattern: CALL_INDEX_PATTERN.to_string(),
                }),
                Format::ConstString(ConstStringFormat {
                    value: format!("\"{SEP}"),
                }),
                arguments_block(tool, options)
                    .with_context(|| format!("cannot constrain tool {}", tool.name))?,
            ],
        })),
        end: CALL_CLOSE.to_string(),
    })
}

/// Build the format-style xgrammar tag for K3's response + tools channels.
pub fn build(
    tools: &[Tool<'_>],
    at_least_one: bool,
    stop_after_first: bool,
    response_content: Format,
    any_order: bool,
) -> anyhow::Result<StructuralTag> {
    build_with_options(
        tools,
        at_least_one,
        stop_after_first,
        response_content,
        ArgumentOptions {
            any_order,
            ..ArgumentOptions::default()
        },
    )
}

/// [`build`] with every argument restriction selectable.
pub fn build_with_options(
    tools: &[Tool<'_>],
    at_least_one: bool,
    stop_after_first: bool,
    response_content: Format,
    options: ArgumentOptions,
) -> anyhow::Result<StructuralTag> {
    let calls = Format::TagsWithSeparator(TagsWithSeparatorFormat {
        tags: tools
            .iter()
            .map(|tool| call_tag_with_options(tool, options))
            .collect::<anyhow::Result<_>>()?,
        separator: String::new(),
        at_least_one: true,
        stop_after_first,
    });
    let tools_channel = Format::Tag(TagFormat {
        begin: TOOLS_OPEN.to_string(),
        content: Box::new(calls),
        end: TOOLS_CLOSE.to_string(),
    });

    let tools_part = if at_least_one {
        tools_channel
    } else {
        optional(tools_channel)
    };
    let mut elements = response_elements(response_content);
    elements.push(tools_part);
    elements.push(optional(Format::ConstString(ConstStringFormat {
        value: MESSAGE_CLOSE.to_string(),
    })));

    Ok(StructuralTag {
        format: Format::Sequence(SequenceFormat { elements }),
    })
}

/// A final response without tool calls, including the native channel envelope.
pub fn response(content: Format) -> Format {
    let mut elements = response_elements(content);
    elements.push(optional(Format::ConstString(ConstStringFormat {
        value: MESSAGE_CLOSE.to_string(),
    })));
    Format::Sequence(SequenceFormat { elements })
}

fn response_elements(response_content: Format) -> Vec<Format> {
    vec![
        optional(Format::ConstString(ConstStringFormat {
            value: RESPONSE_OPEN.to_string(),
        })),
        response_content,
        optional(Format::ConstString(ConstStringFormat {
            value: RESPONSE_CLOSE.to_string(),
        })),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn string_content_enforces_min_length_without_a_maximum() {
        let value = serde_json::to_value(
            string_content_format(&json!({
                "type": "string",
                "minLength": 2
            }))
            .unwrap(),
        )
        .unwrap();

        assert_eq!(value["type"], "regex");
        assert_eq!(value["pattern"], format!("{STRING_ATOM}{{2,}}"));
    }

    #[test]
    fn string_content_uses_xgrammar_pattern_precedence_over_length_bounds() {
        let value = serde_json::to_value(
            string_content_format(&json!({
                "type": "string",
                "pattern": "^item-[0-9]+$",
                "minLength": 6,
                "maxLength": 12
            }))
            .unwrap(),
        )
        .unwrap();

        assert_eq!(value["type"], "regex");
        assert_eq!(value["pattern"], "(?:item-[0-9]+)");
    }

    #[test]
    fn string_content_preserves_an_escaped_trailing_dollar() {
        assert!(!has_unescaped_trailing_dollar(r"^price\$"));
        assert!(has_unescaped_trailing_dollar(r"^path\\$"));

        let value = serde_json::to_value(
            string_content_format(&json!({
                "type": "string",
                "pattern": r"^price\$"
            }))
            .unwrap(),
        )
        .unwrap();

        assert_eq!(value["type"], "regex");
        assert_eq!(value["pattern"], format!(r"(?:price\$){STRING_ATOM}*"));
    }

    #[test]
    fn string_all_of_intersects_distinct_enums() {
        let format = string_content_format(&json!({
            "allOf": [
                {"type": "string", "enum": ["safe", "other"]},
                {"enum": ["safe", "third"]}
            ]
        }))
        .unwrap();
        let value = serde_json::to_value(format).unwrap();
        assert_eq!(value["type"], "const_string");
        assert_eq!(value["value"], "safe");
    }

    #[test]
    fn string_outer_bounds_intersect_any_of_enum_restrictions() {
        let format = string_content_format(&json!({
            "type": "string",
            "minLength": 2,
            "maxLength": 6,
            "anyOf": [
                {"minLength": 3, "maxLength": 4, "enum": ["a", "safe", "longer"]},
                {"enum": ["other"]}
            ]
        }))
        .unwrap();
        let value = serde_json::to_value(format).unwrap();
        assert_eq!(value["type"], "or");
        let values = value["elements"].as_array().unwrap();
        assert_eq!(values.len(), 2);
        assert!(values.iter().any(|item| item["value"] == "safe"));
        assert!(values.iter().any(|item| item["value"] == "other"));
    }

    #[test]
    fn impossible_optional_string_enum_does_not_emit_empty_or() {
        let root = json!({
            "type": "object",
            "properties": {"value": {"type": "string", "enum": ["a"], "minLength": 2}}
        });
        assert!(
            argument_format("value", &root["properties"]["value"], &root)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn recursive_root_hash_retains_original_parameter_scope() {
        let root = json!({
            "type": "object",
            "properties": {
                "value": {
                    "type": "object",
                    "properties": {"parent": {"$ref": "#"}},
                    "additionalProperties": false
                }
            },
            "additionalProperties": false
        });
        let schema = schema_for_xtml_type(&root["properties"]["value"], &root, "object")
            .unwrap()
            .expect("object argument schema");
        assert_eq!(
            schema["properties"]["parent"]["properties"]["value"]["properties"]["parent"]["$ref"],
            "#/$defs/__dynamo_root"
        );
        assert_eq!(schema["$defs"]["__dynamo_root"]["type"], "object");
    }

    #[test]
    fn recursive_property_reference_remains_resolvable_after_extraction() {
        let root = json!({
            "type": "object",
            "properties": {
                "node": {
                    "type": "object",
                    "properties": {
                        "next": {"$ref": "#/properties/node"},
                        "metadata": {
                            "type": "object",
                            "const": {"$ref": "literal"}
                        }
                    }
                }
            }
        });
        let schema = schema_for_xtml_type(&root["properties"]["node"], &root, "object")
            .unwrap()
            .unwrap();
        let reference = schema["properties"]["next"]["properties"]["next"]["$ref"]
            .as_str()
            .unwrap();

        assert!(resolve_local_ref(reference, &schema).is_some());
        assert!(has_local_schema_refs(&schema));
        assert!(reference.starts_with("#/$defs/__dynamo_root"));
        assert_eq!(
            schema["properties"]["metadata"]["const"],
            json!({"$ref": "literal"})
        );
    }

    #[test]
    fn root_reference_resolves_to_the_original_schema() {
        let root = json!({"type": "object"});

        assert_eq!(resolve_local_ref("#", &root), Some(&root));
    }

    #[test]
    fn array_index_reference_keeps_the_argument_constraint() {
        let root = json!({
            "type": "object",
            "properties": {
                "operations": {
                    "items": {
                        "anyOf": [
                            {"type": "null"},
                            {"properties": {"kind": {"type": "integer", "enum": [7]}}}
                        ]
                    }
                },
                "marker": {"$ref": "#/properties/operations/items/anyOf/1/properties/kind"}
            }
        });
        let format = serde_json::to_value(
            argument_format("marker", &root["properties"]["marker"], &root)
                .unwrap()
                .unwrap(),
        )
        .unwrap();

        assert!(
            format["begin"]
                .as_str()
                .unwrap()
                .contains("type=\"number\"")
        );
        assert_eq!(format["content"]["json_schema"]["enum"], json!([7]));
    }

    #[test]
    fn percent_encoded_reference_keeps_the_argument_constraint() {
        let root = json!({
            "$defs": {
                "café name": {"type": "integer", "minimum": 1},
                "a/b~c": {"type": "boolean"}
            },
            "properties": {
                "id": {"$ref": "#/$defs/caf%C3%A9%20name"}
            }
        });
        let schema = schema_for_xtml_type(&root["properties"]["id"], &root, "number")
            .unwrap()
            .unwrap();

        assert_eq!(schema["type"], "integer");
        assert_eq!(schema["minimum"], 1);
        assert_eq!(
            resolve_local_ref("#/$defs/a%7E1b%7E0c", &root),
            Some(&root["$defs"]["a/b~c"])
        );
        for malformed in ["#/$defs/%FF", "#/$defs/%2", "#/$defs/%GG"] {
            assert!(resolve_local_ref(malformed, &root).is_none());
        }
    }

    #[test]
    fn scoped_reference_keeps_the_original_typed_schema() {
        let root = json!({
            "type": "object",
            "properties": {
                "data": {
                    "type": "object",
                    "$id": "nested",
                    "$defs": {"item": {"type": "integer"}},
                    "properties": {"item": {"$ref": "#/$defs/item"}}
                }
            }
        });
        let format = serde_json::to_value(
            argument_format("data", &root["properties"]["data"], &root)
                .unwrap()
                .unwrap(),
        )
        .unwrap();

        assert!(
            format["begin"]
                .as_str()
                .unwrap()
                .contains("type=\"object\"")
        );
        assert_eq!(format["content"]["json_schema"], root["properties"]["data"]);
    }

    #[test]
    fn expansion_limit_keeps_the_original_typed_schema() {
        let mut properties = Map::new();
        for index in 0..MAX_SCHEMA_NODES {
            properties.insert(format!("item_{index}"), json!({"type": "integer"}));
        }
        let schema = json!({"type": "object", "properties": properties});
        let format =
            serde_json::to_value(argument_format("data", &schema, &schema).unwrap().unwrap())
                .unwrap();

        assert!(
            format["begin"]
                .as_str()
                .unwrap()
                .contains("type=\"object\"")
        );
        assert_eq!(format["content"]["json_schema"], schema);
    }

    #[test]
    fn reference_depth_limit_keeps_the_original_typed_schema() {
        let mut definitions = Map::new();
        for index in 0..MAX_SCHEMA_REF_DEPTH {
            definitions.insert(
                format!("step_{index}"),
                json!({"$ref": format!("#/$defs/step_{}", index + 1)}),
            );
        }
        definitions.insert(
            format!("step_{MAX_SCHEMA_REF_DEPTH}"),
            json!({"type": "integer"}),
        );
        let root = json!({
            "$defs": definitions,
            "type": "object",
            "properties": {
                "data": {
                    "type": "object",
                    "properties": {"item": {"$ref": "#/$defs/step_0"}}
                }
            }
        });
        let schema = schema_for_xtml_type(&root["properties"]["data"], &root, "object")
            .unwrap()
            .unwrap();

        assert_eq!(schema["type"], "object");
        assert_eq!(schema["properties"]["item"]["$ref"], "#/$defs/step_0");
        assert_eq!(schema["$defs"], root["$defs"]);
    }

    #[test]
    fn integer_union_keeps_integral_float_enum_values() {
        let schema = json!({
            "type": ["integer", "null"],
            "enum": [1.0, null]
        });
        let narrowed = schema_for_xtml_type(&schema, &schema, "number")
            .unwrap()
            .unwrap();

        assert_eq!(narrowed["type"], "integer");
        assert_eq!(narrowed["enum"], json!([1.0]));
    }

    #[test]
    fn union_composition_removes_other_xtml_types() {
        let schema = json!({
            "anyOf": [
                {"type": "integer", "enum": [1]},
                {"type": "null"}
            ]
        });
        let narrowed = schema_for_xtml_type(&schema, &schema, "number")
            .unwrap()
            .unwrap();
        let options = narrowed["anyOf"].as_array().unwrap();

        assert_eq!(narrowed["type"], "integer");
        assert_eq!(options.len(), 1);
        assert_eq!(options[0]["type"], "integer");
        assert_eq!(options[0]["enum"], json!([1]));
    }

    #[test]
    fn string_all_of_preserves_compatible_enum_constraints() {
        let schema = json!({
            "allOf": [
                {"type": "string"},
                {"enum": ["safe"]}
            ]
        });
        let narrowed = schema_for_xtml_type(&schema, &schema, "string")
            .unwrap()
            .unwrap();
        let format = serde_json::to_value(string_content_format(&narrowed).unwrap()).unwrap();

        assert_eq!(format["type"], "const_string");
        assert_eq!(format["value"], "safe");
    }

    #[test]
    fn string_enum_intersects_length_and_pattern_constraints() {
        let schema = json!({
            "allOf": [
                {"type": "string", "enum": ["x", "code-42", "other"]},
                {"minLength": 3, "pattern": "^code-[0-9]+$"}
            ]
        });
        let narrowed = schema_for_xtml_type(&schema, &schema, "string")
            .unwrap()
            .unwrap();
        let format = serde_json::to_value(string_content_format(&narrowed).unwrap()).unwrap();

        assert_eq!(format["type"], "const_string");
        assert_eq!(format["value"], "code-42");
    }

    /// Length of the shortest non-empty prefix of `text` after which no start
    /// of `CLOSE` is pending. `None` when the marker completes first or the
    /// text ends inside a candidate marker. Written without the regex.
    fn first_settled_prefix(text: &str) -> Option<usize> {
        let marker: Vec<char> = CLOSE.chars().collect();
        let mut matched = 0;
        for (index, character) in text.char_indices() {
            matched = if character == marker[matched] {
                matched + 1
            } else if character == marker[0] {
                1
            } else {
                0
            };
            if matched == marker.len() {
                return None;
            }
            if matched == 0 {
                return Some(index + character.len_utf8());
            }
        }
        None
    }

    #[test]
    fn non_empty_prefix_regex_follows_the_close_marker() {
        let pattern = non_empty_prefix_regex();
        assert_eq!(
            pattern,
            concat!(
                r"[^<]|<(?:<|\|<|\|c<|\|cl<|\|clo<|\|clos<|\|close<|\|close\|<)*",
                r"(?:[^<|]|\|[^<c]|\|c[^<l]|\|cl[^<o]|\|clo[^<s]|\|clos[^<e]",
                r"|\|close[^<|]|\|close\|[^<>])"
            )
        );
        let prefix = regex::Regex::new(&format!("^(?:{pattern})")).unwrap();

        // Every text of up to six characters over part of the marker's alphabet.
        let mut texts = vec![String::new()];
        let mut longest = vec![String::new()];
        for _ in 0..6 {
            longest = longest
                .iter()
                .flat_map(|text| ['<', '|', 'c', '>', 'x'].map(|next| format!("{text}{next}")))
                .collect();
            texts.extend(longest.iter().cloned());
        }
        // Every marker prefix, which the short texts above cannot reach, then a
        // continuation that restarts, leaves or completes the marker.
        for matched in 0..=CLOSE.len() {
            for tail in [
                "",
                "x",
                "<",
                "<x",
                "|",
                ">",
                "e",
                "é",
                "\n",
                CLOSE,
                "x<|close|>",
            ] {
                texts.push(format!("{}{tail}", &CLOSE[..matched]));
                texts.push(format!("<|c{}{tail}", &CLOSE[..matched]));
            }
        }

        for text in &texts {
            assert_eq!(
                prefix.find(text).map(|found| found.end()),
                first_settled_prefix(text),
                "{text:?}"
            );
        }
        // The cases the option exists for, and the documented gap.
        assert_eq!(first_settled_prefix(""), None);
        assert_eq!(first_settled_prefix("<|close|>argument<|sep|>"), None);
        assert_eq!(first_settled_prefix("<<|close|>argument<|sep|>"), None);
        assert_eq!(first_settled_prefix("<|im_start|>"), Some(3));
        assert_eq!(first_settled_prefix("<html>"), Some(2));
    }

    /// Content of the `key` argument tag of the given XTML type.
    fn argument_content(tag: &Value, key: &str, kind: &str) -> Value {
        let begin = format!("{OPEN}argument key=\"{key}\" type=\"{kind}\"{SEP}");
        let mut pending = vec![tag];
        while let Some(node) = pending.pop() {
            if node["begin"] == begin.as_str() {
                return node["content"].clone();
            }
            match node {
                Value::Object(map) => pending.extend(map.values()),
                Value::Array(array) => pending.extend(array),
                _ => (),
            }
        }
        panic!("no {kind} argument {key} in {tag}");
    }

    #[test]
    fn non_empty_required_strings_leave_schema_constrained_strings_alone() {
        let parameters = json!({
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "path": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "mode": {"type": "string", "enum": ["", "fast"]},
                "prefix": {"type": "string", "minLength": 0},
                "note": {"type": "string"}
            },
            "required": ["command", "path", "mode", "prefix"]
        });
        let tool = Tool {
            name: "run",
            parameters: &parameters,
        };
        let call = |options: ArgumentOptions| {
            serde_json::to_value(Format::Tag(call_tag_with_options(&tool, options).unwrap()))
                .unwrap()
        };
        let any_text = json!({"type": "any_text", "excludes": [CLOSE]});
        let non_empty = json!({"type": "sequence", "elements": [
            {"type": "regex", "pattern": non_empty_prefix_regex()},
            any_text
        ]});

        let default = call(ArgumentOptions::default());
        assert_eq!(
            default,
            serde_json::to_value(Format::Tag(call_tag(&tool, false).unwrap())).unwrap()
        );
        for key in ["command", "path", "note"] {
            assert_eq!(argument_content(&default, key, "string"), any_text, "{key}");
        }

        let required = call(ArgumentOptions {
            non_empty_required_strings: true,
            ..ArgumentOptions::default()
        });
        for key in ["command", "path"] {
            assert_eq!(
                argument_content(&required, key, "string"),
                non_empty,
                "{key}"
            );
        }
        // An optional argument and a string the schema constrains are unchanged.
        for key in ["note", "mode", "prefix"] {
            assert_eq!(
                argument_content(&required, key, "string"),
                argument_content(&default, key, "string"),
                "{key}"
            );
        }

        // Any-order arguments are all optional, so there is nothing to require.
        let any_order = ArgumentOptions {
            any_order: true,
            ..ArgumentOptions::default()
        };
        assert_eq!(
            call(ArgumentOptions {
                non_empty_required_strings: true,
                ..any_order
            }),
            call(any_order)
        );
    }
}
