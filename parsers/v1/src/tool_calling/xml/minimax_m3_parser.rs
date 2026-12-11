// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use percent_encoding::percent_decode_str;
use serde_json::{Map, Number, Value};
use std::{borrow::Cow, collections::HashMap};
use uuid::Uuid;

use super::super::ToolDefinition;
use super::super::config::MiniMaxM3ParserConfig;
use super::parsed_value::{coerce_integer_literal, raw_number_literal};
use super::response::{CalledFunction, ToolCallResponse, ToolCallType};

const MIN_PARTIAL_TOOL_CALL_START_LEN: usize = 3;

// Used by the streaming jail to detect a complete or split MiniMax M3 tool-call opener.
pub fn detect_tool_call_start_minimax_m3(chunk: &str, config: &MiniMaxM3ParserConfig) -> bool {
    let tool_call_start = tool_call_start(config);
    let invoke_start = invoke_start(config);

    for token in [tool_call_start.as_str(), invoke_start.as_str()] {
        if chunk.contains(token) || chunk_ends_with_partial_m3_marker(chunk, token) {
            return true;
        }
    }

    false
}

fn chunk_ends_with_partial_m3_marker(chunk: &str, marker: &str) -> bool {
    for (i, _) in marker.char_indices().skip(1) {
        if i < MIN_PARTIAL_TOOL_CALL_START_LEN {
            continue;
        }
        if chunk.ends_with(&marker[..i]) {
            return true;
        }
    }

    false
}

// Used by streaming jail to split the completed tool-call block from trailing content.
pub fn find_tool_call_end_position_minimax_m3(
    chunk: &str,
    config: &MiniMaxM3ParserConfig,
) -> usize {
    let tool_call_end = tool_call_end(config);
    chunk
        .find(tool_call_end.as_str())
        .map(|pos| pos + tool_call_end.len())
        .unwrap_or(chunk.len())
}

// Main entry point: strips normal prefix text and turns M3 tool markup into tool-call responses.
pub fn try_tool_call_parse_minimax_m3(
    message: &str,
    config: &MiniMaxM3ParserConfig,
    tools: Option<&[ToolDefinition]>,
) -> anyhow::Result<(Vec<ToolCallResponse>, Option<String>)> {
    let Some(start_pos) = message.find(tool_call_start(config).as_str()) else {
        if let Some(marker_idx) = first_orphan_minimax_m3_marker_index(message, config) {
            if let Some((prefix, calls)) = recover_orphan_invokes_in_span(message, config, tools)? {
                return Ok((calls, Some(prefix)));
            }
            return Ok((vec![], Some(message[..marker_idx].trim_end().to_string())));
        }
        return Ok((vec![], Some(message.to_string())));
    };

    let pre_block_span = &message[..start_pos];
    let (prefix, mut calls) = if let Some((prefix, recovered)) =
        recover_orphan_invokes_in_span(pre_block_span, config, tools)?
    {
        (prefix, recovered)
    } else if let Some(marker_idx) = first_orphan_minimax_m3_marker_index(pre_block_span, config) {
        (
            pre_block_span[..marker_idx].trim_end().to_string(),
            Vec::new(),
        )
    } else {
        (pre_block_span.to_string(), Vec::new())
    };

    let block_start = start_pos + tool_call_start(config).len();
    let tool_call_end = tool_call_end(config);
    let (block, complete) =
        if let Some(end_rel) = message[block_start..].find(tool_call_end.as_str()) {
            let block_end = block_start + end_rel;
            (&message[block_start..block_end], true)
        } else {
            (&message[block_start..], false)
        };

    if !complete && !config.allow_eof_recovery {
        return Ok((vec![], Some(prefix)));
    }

    calls.extend(parse_invokes(block, config, tools)?);
    Ok((calls, Some(prefix)))
}

// Builds the configured outer tool-call start marker.
fn tool_call_start(config: &MiniMaxM3ParserConfig) -> String {
    format!("{}<{}>", config.namespace_token, config.tool_call_tag)
}

// Builds the configured outer tool-call end marker.
fn tool_call_end(config: &MiniMaxM3ParserConfig) -> String {
    format!("{}</{}>", config.namespace_token, config.tool_call_tag)
}

// Builds the marker that introduces an individual function invocation before attributes.
fn invoke_start(config: &MiniMaxM3ParserConfig) -> String {
    format!("{}<invoke", config.namespace_token)
}

// Builds the marker that closes an individual function invocation.
fn invoke_end(config: &MiniMaxM3ParserConfig) -> String {
    format!("{}</invoke>", config.namespace_token)
}

// Builds the shared namespace prefix that starts any M3 XML-ish tag.
fn parameter_start(config: &MiniMaxM3ParserConfig) -> String {
    format!("{}<", config.namespace_token)
}

fn first_orphan_minimax_m3_marker_index(
    text: &str,
    config: &MiniMaxM3ParserConfig,
) -> Option<usize> {
    [
        tool_call_end(config),
        invoke_start(config),
        invoke_end(config),
        parameter_start(config),
    ]
    .iter()
    .filter_map(|marker| text.find(marker.as_str()))
    .min()
}

fn recover_orphan_invokes_in_span(
    span: &str,
    config: &MiniMaxM3ParserConfig,
    tools: Option<&[ToolDefinition]>,
) -> anyhow::Result<Option<(String, Vec<ToolCallResponse>)>> {
    let Some(marker_idx) = first_orphan_minimax_m3_marker_index(span, config) else {
        return Ok(None);
    };

    let marker_tail = &span[marker_idx..];
    if !marker_tail.starts_with(invoke_start(config).as_str()) {
        return Ok(None);
    }
    if !marker_tail.contains(tool_call_end(config).as_str()) && !config.allow_eof_recovery {
        return Ok(None);
    }

    let calls = parse_invokes(marker_tail, config, tools)?;
    if calls.is_empty() {
        return Ok(None);
    }

    Ok(Some((span[..marker_idx].trim_end().to_string(), calls)))
}

// Extracts one or more `<invoke name="...">` blocks from the outer tool-call block.
fn parse_invokes(
    block: &str,
    config: &MiniMaxM3ParserConfig,
    tools: Option<&[ToolDefinition]>,
) -> anyhow::Result<Vec<ToolCallResponse>> {
    let invoke_start = invoke_start(config);
    let invoke_end = invoke_end(config);
    let mut calls = Vec::new();
    let mut cursor = 0;

    while let Some(start_rel) = block[cursor..].find(invoke_start.as_str()) {
        let tag_attrs_start = cursor + start_rel + invoke_start.len();
        let Some(tag_end_rel) = block[tag_attrs_start..].find('>') else {
            break;
        };
        let tag_attrs = &block[tag_attrs_start..tag_attrs_start + tag_end_rel];
        let function_name = parse_invoke_name(tag_attrs);
        let body_start = tag_attrs_start + tag_end_rel + 1;
        let Some(body_end_rel) = block[body_start..].find(invoke_end.as_str()) else {
            break;
        };
        let body_end = body_start + body_end_rel;
        let function_body = &block[body_start..body_end];

        // A malformed invoke is dropped on its own; its siblings still parse.
        if let Some(function_name) = function_name
            && !function_name.is_empty()
            && let Some(arguments) = parse_parameters(&function_name, function_body, config, tools)?
        {
            calls.push(ToolCallResponse {
                id: format!("call-{}", Uuid::new_v4()),
                tp: ToolCallType::Function,
                function: CalledFunction {
                    name: function_name,
                    arguments: serde_json::to_string(&Value::Object(arguments))?,
                },
            });
        }

        cursor = body_end + invoke_end.len();
    }

    Ok(calls)
}

// Reads the `name` attribute from `<invoke ...>` using vLLM-compatible quoting variants.
fn parse_invoke_name(tag_attrs: &str) -> Option<String> {
    let attrs = tag_attrs.trim_start();
    let after_name = attrs.strip_prefix("name")?.trim_start();
    let value = after_name.strip_prefix('=')?.trim_start();

    if let Some(value) = value.strip_prefix('"') {
        return value.find('"').map(|end| value[..end].trim().to_string());
    }
    if let Some(value) = value.strip_prefix('\'') {
        return value.find('\'').map(|end| value[..end].trim().to_string());
    }

    let end = value.find(char::is_whitespace).unwrap_or(value.len());
    if end == 0 || value[..end].contains(['\'', '"']) {
        None
    } else {
        Some(value[..end].trim().to_string())
    }
}

// Extracts MiniMax M3 parameter tags, where each parameter name is the tag name itself.
// `None` marks a malformed invoke: a closing tag that names no open tag.
fn parse_parameters(
    function_name: &str,
    body: &str,
    config: &MiniMaxM3ParserConfig,
    tools: Option<&[ToolDefinition]>,
) -> anyhow::Result<Option<Map<String, Value>>> {
    let parameter_start = parameter_start(config);
    let root_schema = get_arguments_config(function_name, tools).unwrap_or(&Value::Null);
    let param_config = root_schema
        .get("properties")
        .filter(|value| value.is_object())
        .unwrap_or(root_schema);
    // A declared property, not a schema keyword read through the bare-map fallback.
    let declared = |name: &str| {
        let (required, alternatives) = SchemaWalker::new(root_schema).parameter_schemas(name);
        !required.is_empty()
            || !alternatives.is_empty()
            || match root_schema.get("properties").and_then(Value::as_object) {
                Some(properties) => properties.contains_key(name),
                // A plain parameter map (no `properties` or `type`) declares its entries.
                None => {
                    root_schema.get("type").is_none()
                        && root_schema.get(name).is_some_and(Value::is_object)
                }
            }
    };
    let mut closers = Closers::new(body, &config.namespace_token);
    let mut parameters = Map::new();
    let mut cursor = 0;

    while let Some(start_rel) = body[cursor..].find(parameter_start.as_str()) {
        let tag_start = cursor + start_rel;
        let Some((parameter_name, value_start)) = complete_tag(body, tag_start, &parameter_start)
        else {
            cursor = tag_start + parameter_start.len();
            continue;
        };
        if parameter_name.starts_with('/') {
            // v1 skips a tag whose name holds whitespace, so it skips its closer too.
            if parameter_name.contains(char::is_whitespace) {
                cursor = value_start;
                continue;
            }
            return Ok(None);
        }
        if parameter_name.is_empty() || parameter_name.contains(char::is_whitespace) {
            cursor = value_start;
            continue;
        }

        let framing_schema = parameter_schema(root_schema, param_config, parameter_name);
        let (value_end, after_close) = match parameter_value_end(
            body,
            value_start,
            &config.namespace_token,
            parameter_name,
            framing_schema.as_deref(),
            root_schema,
            &mut closers,
        ) {
            ValueEnd::Closed(value_end, after_close) => (value_end, after_close),
            ValueEnd::Unclosed => break,
            ValueEnd::Malformed => return Ok(None),
        };
        let raw_value = &body[value_start..value_end];
        // The opener names the key, unless only the closer's spelling is declared.
        let closer = &body[value_end + config.namespace_token.len() + 2..after_close - 1];
        let parameter_name =
            if closer != parameter_name && !declared(parameter_name) && declared(closer) {
                closer
            } else {
                parameter_name
            };
        let schema = parameter_schema(root_schema, param_config, parameter_name);
        let value = parse_parameter_value(raw_value, schema.as_deref(), root_schema, config);
        insert_parameter(&mut parameters, parameter_name.to_string(), value);

        cursor = after_close;
    }

    Ok(Some(parameters))
}

// A parameter's schema: its required declaration, else its property, else the union
// of its alternatives. Framing and conversion share this lookup.
fn parameter_schema<'a>(
    root_schema: &'a Value,
    param_config: &'a Value,
    name: &str,
) -> Option<Cow<'a, Value>> {
    let (required, alternatives) = SchemaWalker::new(root_schema).parameter_schemas(name);
    match (required.first(), alternatives.as_slice()) {
        (Some(schema), _) => Some(Cow::Borrowed(*schema)),
        (None, []) => param_config.get(name).map(Cow::Borrowed),
        (None, [schema]) => Some(Cow::Borrowed(*schema)),
        (None, _) => Some(Cow::Owned(serde_json::json!({ "anyOf": alternatives }))),
    }
}

enum ValueEnd {
    /// (value end, end of its closing tag)
    Closed(usize, usize),
    Unclosed,
    /// A closing tag names no open tag.
    Malformed,
}

// Where the value of parameter `name` ends. A string, at any depth, ends at its
// first closer that names it; other values pair their nested tags on a stack, so a
// child may reuse the parameter's name.
fn parameter_value_end<'v>(
    body: &str,
    value_start: usize,
    namespace_token: &str,
    name: &str,
    schema: Option<&'v Value>,
    root_schema: &'v Value,
    closers: &mut Closers,
) -> ValueEnd {
    // A string with no equivalent closer is paired structurally, as in v2.
    if is_string_only(schema, root_schema)
        && let Some((end, after)) = closers.first(name, value_start)
    {
        return ValueEnd::Closed(end, after);
    }
    let tag_open = format!("{namespace_token}<");
    let mut open = vec![(name, schema)];
    let mut cursor = value_start;
    while let Some(rel) = body[cursor..].find(tag_open.as_str()) {
        let tag_start = cursor + rel;
        let Some((tag, tag_end)) = complete_tag(body, tag_start, &tag_open) else {
            cursor = tag_start + tag_open.len();
            continue;
        };
        cursor = tag_end;
        match tag.strip_prefix('/') {
            Some(close) => {
                let Some(at) = open
                    .iter()
                    .rposition(|(tag, _)| closing_tag_matches(tag, close))
                else {
                    return ValueEnd::Malformed;
                };
                if at == 0 {
                    return ValueEnd::Closed(tag_start, tag_end);
                }
                open.truncate(at);
            }
            // A nameless opener is no tag, so a nameless closer stays unmatched.
            None if tag.is_empty() => {}
            None => {
                let parent = open.last().and_then(|(_, schema)| *schema);
                let mut walker = SchemaWalker::new(root_schema);
                let child = match walker.array_item(parent) {
                    Some(item) if tag == "item" => Some(item),
                    _ => parent.and_then(|schema| walker.object_child(schema, tag)),
                };
                if is_string_only(child, root_schema)
                    && let Some((_, end)) = closers.first(tag, tag_end)
                {
                    cursor = end;
                } else {
                    open.push((tag, child));
                }
            }
        }
    }
    ValueEnd::Unclosed
}

// Whether a closer names its opener: the same name once each `_x` is read as `X`,
// so `timeout_ms` and `timeoutMs` match in either order.
fn closing_tag_matches(open: &str, close: &str) -> bool {
    camel_case_chars(open).eq(camel_case_chars(close))
}

fn camel_case_chars(name: &str) -> impl Iterator<Item = char> + '_ {
    let mut chars = name.chars();
    std::iter::from_fn(move || match chars.next()? {
        '_' => Some(chars.next().map_or('_', |next| next.to_ascii_uppercase())),
        ch => Some(ch),
    })
}

// The complete tag that starts at `tag_start` (a `{namespace_token}<` opener), as the
// text between `<` and `>` and the tag's end. `None` when no `>` arrives before the next
// tag opener: those bytes are text, not a tag. The bound keeps every scan linear.
fn complete_tag<'b>(body: &'b str, tag_start: usize, tag_open: &str) -> Option<(&'b str, usize)> {
    let name_start = tag_start + tag_open.len();
    // A token containing `>` cannot occur inside a tag name, so the next token ends
    // the search; otherwise the next `{token}<` does.
    let token = tag_open.strip_suffix('<').unwrap_or_default();
    let bound = if token.contains('>') { token } else { tag_open };
    let limit = body[name_start..]
        .find(bound)
        .map_or(body.len(), |at| name_start + at);
    let gt = name_start + body[name_start..limit].find('>')?;
    Some((&body[name_start..gt], gt + 1))
}

// Complete closers in one invoke body by canonical name, each in text order, with a
// cursor. Lookups move forward, so together they stay linear in the body.
struct Closers(HashMap<String, (Vec<(usize, usize)>, usize)>);

impl Closers {
    fn new(body: &str, namespace_token: &str) -> Self {
        let tag_open = format!("{namespace_token}<");
        let mut closers: HashMap<String, (Vec<(usize, usize)>, usize)> = HashMap::new();
        let mut cursor = 0;
        while let Some(rel) = body[cursor..].find(tag_open.as_str()) {
            let start = cursor + rel;
            cursor = start + tag_open.len();
            if let Some((tag, end)) = complete_tag(body, start, &tag_open)
                && let Some(close) = tag.strip_prefix('/')
            {
                closers
                    .entry(camel_case_chars(close).collect())
                    .or_default()
                    .0
                    .push((start, end));
            }
        }
        Self(closers)
    }

    // The first closer at or after `from` whose name `closing_tag_matches` `name`.
    // `from` never decreases between lookups of one name.
    fn first(&mut self, name: &str, from: usize) -> Option<(usize, usize)> {
        let (spans, next) = self
            .0
            .get_mut(&camel_case_chars(name).collect::<String>())?;
        while spans.get(*next).is_some_and(|&(start, _)| start < from) {
            *next += 1;
        }
        spans.get(*next).copied()
    }
}

// Preserves duplicate XML tags by collecting repeated values into arrays.
fn insert_parameter(parameters: &mut Map<String, Value>, key: String, value: Value) {
    if let Some(existing) = parameters.remove(&key) {
        let merged = match existing {
            Value::Array(mut values) => {
                values.push(value);
                Value::Array(values)
            }
            existing => Value::Array(vec![existing, value]),
        };
        parameters.insert(key, merged);
    } else {
        parameters.insert(key, value);
    }
}

// Chooses scalar conversion or nested XML parsing based on whether the value contains M3 tags.
fn parse_parameter_value(
    raw: &str,
    schema: Option<&Value>,
    root_schema: &Value,
    config: &MiniMaxM3ParserConfig,
) -> Value {
    if !is_string_only(schema, root_schema) && raw.contains(parameter_start(config).as_str()) {
        parse_nested_minimax_xml(raw, schema, root_schema, config)
    } else {
        convert_scalar_value(raw, schema, root_schema)
    }
}

// A string owns its bytes, markers included, up to its own closer.
fn is_string_only(schema: Option<&Value>, root_schema: &Value) -> bool {
    let mut walker = SchemaWalker::new(root_schema);
    walker.has_type(schema, "string")
        && !walker.has_type(schema, "object")
        && !walker.has_type(schema, "array")
}

// Parses nested parameter bodies such as arrays of `<item>` objects into JSON values.
fn parse_nested_minimax_xml(
    raw: &str,
    schema: Option<&Value>,
    root_schema: &Value,
    config: &MiniMaxM3ParserConfig,
) -> Value {
    let chunks: Vec<&str> = raw.split(config.namespace_token.as_str()).collect();
    let leading_text = chunks.first().copied().unwrap_or_default();
    let root_value = if SchemaWalker::new(root_schema).has_type(schema, "array")
        && chunks
            .get(1)
            .is_some_and(|chunk| chunk.starts_with("<item>"))
    {
        Some(StackValue::Array(Vec::new()))
    } else {
        Some(StackValue::Object(Map::new()))
    };
    let mut stack = vec![StackItem {
        tag: None,
        value: root_value,
        // Whitespace-only text before the first tag is formatting, not data.
        texts: if leading_text.trim().is_empty() {
            Vec::new()
        } else {
            vec![leading_text.to_string()]
        },
        schema,
        root_schema,
    }];

    for (chunk_index, chunk) in chunks.iter().enumerate().skip(1) {
        // A string owns its bytes, markers included, up to its own complete closer.
        if let Some(item) = stack.last_mut()
            && let Some(tag) = &item.tag
            && is_string_only(item.schema, root_schema)
            && !chunk.find('>').is_some_and(|gt| {
                chunk[..gt]
                    .strip_prefix("</")
                    .is_some_and(|close| closing_tag_matches(tag, close))
            })
        {
            item.append_text(&config.namespace_token);
            item.append_text(chunk);
            continue;
        }
        if chunk.starts_with("</") && chunk.contains('>') {
            let (tag, trailing_text) = split_end_tag_chunk(chunk);
            while stack.len() > 1 {
                let item = stack.pop().expect("stack has child item");
                let matched = item
                    .tag
                    .as_deref()
                    .is_some_and(|open| closing_tag_matches(open, &tag));
                stack
                    .last_mut()
                    .expect("stack has parent item")
                    .append(item);
                if matched {
                    break;
                }
            }
            // Skip whitespace-only formatting between tags; otherwise it would
            // append a spurious array element (or `$text`) to the parent node.
            if !trailing_text.trim().is_empty() {
                stack
                    .last_mut()
                    .expect("stack has current item")
                    .append_text(trailing_text);
            }
        } else if chunk.starts_with('<') && !chunk.starts_with("</") && chunk.contains('>') {
            let (tag, trailing_text) = split_start_tag_chunk(chunk);
            if tag.is_empty() {
                continue;
            }
            let child_schema = stack
                .last()
                .expect("stack has current item")
                .schema_for_child(tag.as_str());
            let child_value = if SchemaWalker::new(root_schema).has_type(child_schema, "array")
                && chunks
                    .get(chunk_index + 1)
                    .is_some_and(|next| next.starts_with("<item>"))
            {
                Some(StackValue::Array(Vec::new()))
            } else {
                None
            };
            // Whitespace before a child tag is formatting; before `</tag>` (or at the end of a
            // truncated value) it is the leaf value.
            let closes_leaf = chunks
                .get(chunk_index + 1)
                .is_none_or(|next| next.starts_with("</"));
            stack.push(StackItem {
                tag: Some(tag),
                value: child_value,
                texts: if trailing_text.is_empty()
                    || (trailing_text.trim().is_empty()
                        && !closes_leaf
                        && !is_string_only(child_schema, root_schema))
                {
                    Vec::new()
                } else {
                    vec![trailing_text.to_string()]
                },
                schema: child_schema,
                root_schema,
            });
        } else if !chunk.trim().is_empty() {
            stack
                .last_mut()
                .expect("stack has current item")
                .append_text(chunk);
        }
    }

    while stack.len() > 1 {
        let item = stack.pop().expect("stack has child item");
        stack
            .last_mut()
            .expect("stack has parent item")
            .append(item);
    }

    stack.pop().expect("root item exists").into_value()
}

// Splits a start-tag chunk into its tag name and any text after `>`.
fn split_start_tag_chunk(chunk: &str) -> (String, &str) {
    let Some(gt) = chunk.find('>') else {
        return (chunk.trim_start_matches('<').to_string(), "");
    };
    (chunk[1..gt].to_string(), &chunk[gt + 1..])
}

// Splits an end-tag chunk into its tag name and any text after `>`.
fn split_end_tag_chunk(chunk: &str) -> (String, &str) {
    let Some(gt) = chunk.find('>') else {
        return (chunk.trim_start_matches("</").to_string(), "");
    };
    (chunk[2..gt].to_string(), &chunk[gt + 1..])
}

#[derive(Debug)]
enum StackValue {
    Object(Map<String, Value>),
    Array(Vec<Value>),
}

#[derive(Debug)]
struct StackItem<'a> {
    tag: Option<String>,
    value: Option<StackValue>,
    texts: Vec<String>,
    schema: Option<&'a Value>,
    root_schema: &'a Value,
}

impl<'a> StackItem<'a> {
    // Converts a stack node into the JSON value it represents.
    fn into_value(self) -> Value {
        match self.value {
            None => {
                convert_scalar_value(self.texts.join("").as_str(), self.schema, self.root_schema)
            }
            Some(StackValue::Object(mut map)) => {
                if !self.texts.is_empty() {
                    let mut text_key = "$text".to_string();
                    while map.contains_key(&text_key) {
                        text_key = format!("${text_key}");
                    }
                    map.insert(text_key, Value::String(self.texts.join("")));
                }
                Value::Object(map)
            }
            Some(StackValue::Array(values)) => Value::Array(values),
        }
    }

    // Attaches a completed child node to the current object, array, or implicit object.
    fn append(&mut self, item: StackItem) {
        let key = item.tag.clone().unwrap_or_default();
        let value = item.into_value();
        match self.value.as_mut() {
            None => {
                let mut map = Map::new();
                map.insert(key, value);
                self.value = Some(StackValue::Object(map));
            }
            Some(StackValue::Object(map)) => insert_parameter(map, key, value),
            Some(StackValue::Array(values)) => values.push(value),
        }
    }

    // Adds text to the current node, coercing array items through item schema when available.
    fn append_text(&mut self, text: &str) {
        if let Some(StackValue::Array(values)) = self.value.as_mut() {
            let item_schema = SchemaWalker::new(self.root_schema).array_item(self.schema);
            values.push(convert_scalar_value(text, item_schema, self.root_schema));
        } else {
            self.texts.push(text.to_string());
        }
    }

    // Finds the schema that should be used for a nested child tag.
    fn schema_for_child(&self, tag: &str) -> Option<&'a Value> {
        let mut schemas = SchemaWalker::new(self.root_schema);
        if tag == "item"
            && let Some(item_schema) = schemas.array_item(self.schema)
        {
            return Some(item_schema);
        }

        self.schema
            .and_then(|schema| schemas.object_child(schema, tag))
    }
}

// Looks up the selected tool's parameter schema so parsed strings can be type-coerced.
fn get_arguments_config<'a>(
    func_name: &str,
    tools: Option<&'a [ToolDefinition]>,
) -> Option<&'a Value> {
    let tools = tools?;
    if let Some(tool) = tools.iter().find(|tool| tool.name == func_name) {
        return tool.parameters.as_ref();
    }
    tracing::warn!("Tool '{}' is not defined in the tools list.", func_name);
    None
}

// Converts a scalar XML text value into the schema-expected JSON type when possible.
fn convert_scalar_value(raw: &str, schema: Option<&Value>, root_schema: &Value) -> Value {
    let mut schemas = SchemaWalker::new(root_schema);
    let value = html_unescape(raw);
    let trimmed = value.trim();

    // Without a schema, preserve the literal text instead of inventing a type.
    let Some(schema) = schema else {
        return Value::String(value);
    };

    if trimmed.eq_ignore_ascii_case("null") {
        return if schemas.permits_null(schema) {
            Value::Null
        } else {
            Value::String(value)
        };
    }

    if schemas.has_type(Some(schema), "string") || schemas.has_type(Some(schema), "enum") {
        return Value::String(value);
    }
    if schemas.has_type(Some(schema), "integer") {
        return coerce_integer_literal(trimmed)
            .and_then(|parsed| serde_json::to_value(parsed).ok())
            .unwrap_or(Value::String(value));
    }
    if schemas.has_type(Some(schema), "number") {
        if let Some(parsed) = coerce_integer_literal(trimmed)
            && let Ok(json) = serde_json::to_value(parsed)
        {
            return json;
        }
        if let Ok(number) = trimmed.parse::<f64>()
            && let Some(number) = Number::from_f64(number)
        {
            return Value::Number(number);
        }
        if let Some(parsed) = raw_number_literal(trimmed)
            && let Ok(json) = serde_json::to_value(parsed)
        {
            return json;
        }
        return Value::String(value);
    }
    if schemas.has_type(Some(schema), "boolean") {
        return match trimmed.to_ascii_lowercase().as_str() {
            "true" => Value::Bool(true),
            "1" => Value::Bool(true),
            "false" => Value::Bool(false),
            "0" => Value::Bool(false),
            _ => Value::String(value),
        };
    }
    if schemas.has_type(Some(schema), "object") {
        if trimmed.is_empty() {
            return Value::Object(Map::new());
        }
        if let Ok(json) = serde_json::from_str::<Value>(trimmed) {
            return json;
        }
    }
    if schemas.has_type(Some(schema), "array") {
        if trimmed.is_empty() {
            return Value::Array(Vec::new());
        }
        if let Ok(json) = serde_json::from_str::<Value>(trimmed) {
            return json;
        }
    }

    Value::String(value)
}

// Bound graph traversal as well as recursion: shared references can expand
// exponentially even when there are no cycles. Exhaustion preserves untyped output.
const MAX_SCHEMA_WORK: usize = 1024;
const MAX_SCHEMA_DEPTH: usize = 64;

// Each lookup tracks its own schema path: recursive schemas may be revisited
// after consuming another XML child, but reference/composition cycles cannot loop.
struct SchemaWalker<'a> {
    root: &'a Value,
    path: Vec<&'a Value>,
    remaining_work: usize,
    exhausted: bool,
}

impl<'a> SchemaWalker<'a> {
    fn new(root: &'a Value) -> Self {
        Self {
            root,
            path: Vec::new(),
            remaining_work: MAX_SCHEMA_WORK,
            exhausted: false,
        }
    }

    fn spend_work(&mut self) -> bool {
        if self.exhausted || self.remaining_work == 0 {
            self.exhausted = true;
            return false;
        }
        self.remaining_work -= 1;
        true
    }

    // Leave unknown references and cycles untouched; do not discard sibling constraints.
    fn resolve_ref(&mut self, schema: &'a Value) -> Option<&'a Value> {
        let mut current = schema;
        let mut visited = Vec::new();
        while let Some(reference) = current.get("$ref").and_then(Value::as_str) {
            if !self.spend_work() {
                return None;
            }
            if current.as_object().is_some_and(|object| {
                object.keys().any(|key| {
                    !matches!(
                        key.as_str(),
                        "$ref" | "title" | "description" | "default" | "examples" | "$comment"
                    )
                })
            }) || visited.contains(&reference)
            {
                return Some(schema);
            }
            let Some(fragment) = reference.strip_prefix('#') else {
                return Some(schema);
            };
            // percent_decode_str preserves invalid escapes, so reject them before lookup.
            if fragment.as_bytes().iter().enumerate().any(|(index, byte)| {
                *byte == b'%'
                    && !fragment
                        .as_bytes()
                        .get(index + 1..index + 3)
                        .is_some_and(|digits| digits.iter().all(u8::is_ascii_hexdigit))
            }) {
                return Some(schema);
            }
            let Ok(pointer) = percent_decode_str(fragment).decode_utf8() else {
                return Some(schema);
            };
            let Some(target) = self.root.pointer(&pointer) else {
                return Some(schema);
            };
            visited.push(reference);
            current = target;
        }
        Some(current)
    }

    fn with_schema<T: Copy>(
        &mut self,
        schema: &'a Value,
        fallback: T,
        query: impl FnOnce(&mut Self, &'a Value) -> T,
    ) -> T {
        if !self.spend_work() || self.path.len() >= MAX_SCHEMA_DEPTH {
            self.exhausted = true;
            return fallback;
        }
        let Some(schema) = self.resolve_ref(schema) else {
            return fallback;
        };
        if self.path.iter().any(|seen| std::ptr::eq(*seen, schema)) {
            return fallback;
        }
        self.path.push(schema);
        let result = query(self, schema);
        self.path.pop();
        if self.exhausted { fallback } else { result }
    }

    // Unknown constraints remain possible, preserving object-union ambiguity.
    fn may_describe_object(&mut self, schema: &'a Value) -> bool {
        self.with_schema(schema, true, |walker, schema| {
            if schema == &Value::Bool(false) {
                return false;
            }
            if let Some(ty) = schema.get("type") {
                let object = ty.as_str() == Some("object")
                    || ty
                        .as_array()
                        .is_some_and(|types| types.iter().any(|ty| ty == "object"));
                if !object {
                    return false;
                }
            }
            if schema.get("const").is_some_and(|value| !value.is_object())
                || schema
                    .get("enum")
                    .and_then(Value::as_array)
                    .is_some_and(|values| !values.iter().any(Value::is_object))
            {
                return false;
            }
            for keyword in ["allOf", "anyOf", "oneOf"] {
                if let Some(branches) = schema.get(keyword).and_then(Value::as_array) {
                    let possible = if keyword == "allOf" {
                        branches
                            .iter()
                            .all(|branch| walker.may_describe_object(branch))
                    } else {
                        branches
                            .iter()
                            .any(|branch| walker.may_describe_object(branch))
                    };
                    if !possible {
                        return false;
                    }
                }
            }
            true
        })
    }

    // Tool parameters may be declared at the root, under allOf, or under anyOf/oneOf
    // variants. Root and allOf declarations always apply, so they win over variant
    // declarations; a parameter declared only by several variants is typed by their union.
    // Variants that omit the parameter add nothing: a value typed by the declaring variants
    // stays valid in a variant whose additional properties are unconstrained. A variant whose
    // declarations must hold together (several through allOf, or one beside a nested
    // anyOf/oneOf that also declares it) would need their conjunction, so the variants are not
    // used and the parameter keeps its untyped fallback.
    fn parameter_schemas(&mut self, tag: &str) -> (Vec<&'a Value>, Vec<&'a Value>) {
        let mut required = Vec::new();
        let mut alternatives = Vec::new();
        let mut conjunctive_variant = false;
        self.collect_parameter_schemas(
            self.root,
            tag,
            &mut required,
            &mut alternatives,
            &mut conjunctive_variant,
            &mut false,
        );
        if self.exhausted {
            (Vec::new(), Vec::new())
        } else if conjunctive_variant {
            (required, Vec::new())
        } else {
            (required, alternatives)
        }
    }

    // `declared` collects the declarations that apply together: the root and allOf members
    // extend it, while each anyOf/oneOf branch starts its own variant. `nested` records that a
    // variant below this group declared the parameter.
    fn collect_parameter_schemas(
        &mut self,
        schema: &'a Value,
        tag: &str,
        declared: &mut Vec<&'a Value>,
        alternatives: &mut Vec<&'a Value>,
        conjunctive_variant: &mut bool,
        nested: &mut bool,
    ) {
        self.with_schema(schema, (), |walker, schema| {
            if let Some(child) = schema.get("properties").and_then(|props| props.get(tag))
                && !declared.contains(&child)
            {
                declared.push(child);
            }
            for keyword in ["allOf", "anyOf", "oneOf"] {
                let Some(branches) = schema.get(keyword).and_then(Value::as_array) else {
                    continue;
                };
                for branch in branches {
                    if keyword == "allOf" {
                        walker.collect_parameter_schemas(
                            branch,
                            tag,
                            declared,
                            alternatives,
                            conjunctive_variant,
                            nested,
                        );
                        continue;
                    }
                    let mut variant = Vec::new();
                    let mut variant_nested = false;
                    walker.collect_parameter_schemas(
                        branch,
                        tag,
                        &mut variant,
                        alternatives,
                        conjunctive_variant,
                        &mut variant_nested,
                    );
                    *nested |= variant_nested || !variant.is_empty();
                    match variant.as_slice() {
                        [] => {}
                        [child] if !variant_nested => {
                            if !alternatives.contains(child) {
                                alternatives.push(child);
                            }
                        }
                        _ => *conjunctive_variant = true,
                    }
                }
            }
        })
    }

    // Nested XML identifies an object, but does not choose among object variants.
    fn object_child(&mut self, schema: &'a Value, tag: &str) -> Option<&'a Value> {
        self.with_schema(schema, None, |walker, schema| {
            if let Some(child) = schema.get("properties").and_then(|props| props.get(tag)) {
                return Some(child);
            }
            if let Some(additional) = schema
                .get("additionalProperties")
                .filter(|value| value.is_object())
            {
                return Some(additional);
            }
            let branches = match (schema.get("anyOf"), schema.get("oneOf")) {
                (Some(branches), None) | (None, Some(branches)) => branches.as_array()?,
                _ => return None,
            };
            let mut objects = branches
                .iter()
                .filter(|branch| walker.may_describe_object(branch));
            let object = objects.next()?;
            if objects.next().is_some() {
                return None;
            }
            walker.object_child(object, tag)
        })
    }

    fn permits_null(&mut self, schema: &'a Value) -> bool {
        let permitted = self.with_schema(schema, true, |walker, schema| {
            if let Some(allowed) = schema.as_bool() {
                return allowed;
            }
            if let Some(ty) = schema.get("type") {
                let nullable = schema.get("nullable").and_then(Value::as_bool) == Some(true);
                if !nullable
                    && ty.as_str() != Some("null")
                    && !ty
                        .as_array()
                        .is_some_and(|types| types.iter().any(|ty| ty == "null"))
                {
                    return false;
                }
            }
            if schema.get("const").is_some_and(|value| !value.is_null())
                || schema
                    .get("enum")
                    .and_then(Value::as_array)
                    .is_some_and(|values| !values.iter().any(Value::is_null))
            {
                return false;
            }
            for keyword in ["allOf", "anyOf", "oneOf"] {
                if let Some(branches) = schema.get(keyword).and_then(Value::as_array) {
                    let matches = branches
                        .iter()
                        .filter(|branch| walker.permits_null(branch))
                        .count();
                    if !match keyword {
                        "allOf" => matches == branches.len(),
                        "anyOf" => matches > 0,
                        _ => matches == 1,
                    } {
                        return false;
                    }
                }
            }
            !schema
                .get("not")
                .is_some_and(|schema| walker.permits_null(schema))
        });
        permitted && !self.exhausted
    }

    fn has_type(&mut self, schema: Option<&'a Value>, expected: &str) -> bool {
        let Some(schema) = schema else {
            return false;
        };
        self.with_schema(schema, false, |walker, schema| {
            if let Some(ty) = schema.get("type")
                && (ty.as_str() == Some(expected)
                    || ty
                        .as_array()
                        .is_some_and(|types| types.iter().any(|ty| ty.as_str() == Some(expected))))
            {
                return true;
            }
            for key in ["anyOf", "oneOf"] {
                if let Some(options) = schema.get(key).and_then(Value::as_array)
                    && options
                        .iter()
                        .any(|option| walker.has_type(Some(option), expected))
                {
                    return true;
                }
            }
            false
        })
    }

    fn array_item(&mut self, schema: Option<&'a Value>) -> Option<&'a Value> {
        self.with_schema(schema?, None, |walker, schema| {
            if let Some(items) = schema.get("items") {
                return Some(items);
            }
            for key in ["anyOf", "oneOf"] {
                if let Some(options) = schema.get(key).and_then(Value::as_array) {
                    for option in options {
                        if let Some(items) = walker.array_item(Some(option)) {
                            return Some(items);
                        }
                    }
                }
            }
            None
        })
    }
}

// Decodes common XML/HTML entities so tool arguments receive the intended literal text.
fn html_unescape(s: &str) -> String {
    s.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
        .replace("&quot;", "\"")
        .replace("&#x27;", "'")
        .replace("&#39;", "'")
}

#[cfg(test)]
mod tests {
    #[test]
    fn closing_tag_variants_pair_both_ways_and_malformed_invokes_drop_alone() {
        let ns = "]<]minimax[>[";
        let tool = |name: &str, parameters| ToolDefinition {
            name: name.into(),
            parameters: Some(parameters),
            strict: None,
        };
        let tools = vec![
            tool(
                "run",
                serde_json::json!({"properties": {
                    "timeout_ms": {"type": "integer"},
                    "workdir": {"type": "string"},
                    "work_dir": {"type": "string"},
                    "payload": {"type": "object"},
                    "cfg": {"type": "object", "properties": {
                        "work_dir": {"type": "string"}, "time_out": {"type": "integer"}
                    }}
                }}),
            ),
            tool(
                "camel",
                serde_json::json!({"properties": {"timeoutMs": {"type": "integer"}}}),
            ),
            tool(
                "dir",
                serde_json::json!({"properties": {"workDir": {"type": "string"}}}),
            ),
            tool(
                "loose",
                serde_json::json!({"type": "object", "additionalProperties": {"type": "integer"}}),
            ),
            tool(
                "plain",
                serde_json::json!({"timeoutMs": {"type": "integer"}}),
            ),
            tool(
                "composed",
                serde_json::json!({"allOf": [{"properties": {"cfg": {
                    "type": "object", "properties": {"work_dir": {"type": "string"}}
                }}}]}),
            ),
        ];
        let invoke =
            |name: &str, body: &str| format!("{ns}<invoke name=\"{name}\">{body}{ns}</invoke>");
        let bad_nested = invoke(
            "run",
            &format!("{ns}<payload>{ns}<broken>1{ns}</wrong>raw-text-not-xml{ns}</payload>"),
        );
        let bad_top = invoke(
            "run",
            &format!("{ns}<timeout_ms>1{ns}</timeout>{ns}<workdir>/tmp{ns}</workdir>"),
        );
        let workdir = invoke("run", &format!("{ns}<workdir>/tmp{ns}</workdir>"));
        for (invokes, expected) in [
            (
                invoke(
                    "run",
                    &format!(
                        "{ns}<timeout_ms>10800000{ns}</timeoutMs>{ns}<workdir>/tmp{ns}</workdir>"
                    ),
                ),
                vec![(
                    "run",
                    serde_json::json!({"timeout_ms":10800000,"workdir":"/tmp"}),
                )],
            ),
            (
                invoke(
                    "run",
                    &format!("{ns}<timeoutMs>1{ns}</timeout_ms>{ns}<workdir>/tmp{ns}</workdir>"),
                ),
                vec![("run", serde_json::json!({"timeout_ms":1,"workdir":"/tmp"}))],
            ),
            (
                invoke("camel", &format!("{ns}<timeout_ms>1{ns}</timeoutMs>")),
                vec![("camel", serde_json::json!({"timeoutMs":1}))],
            ),
            (
                invoke(
                    "run",
                    &format!("{ns}<work_dir>/tmp{ns}</workDir>{ns}<timeout_ms>1{ns}</timeout_ms>"),
                ),
                vec![("run", serde_json::json!({"work_dir":"/tmp","timeout_ms":1}))],
            ),
            (
                invoke(
                    "run",
                    &format!("{ns}<cfg>{ns}<work_dir>/tmp{ns}</workDir>{ns}</cfg>"),
                ),
                vec![("run", serde_json::json!({"cfg":{"work_dir":"/tmp"}}))],
            ),
            (
                invoke(
                    "run",
                    &format!("{ns}<cfg>{ns}<time_out>5{ns}</timeOut>{ns}</cfg>"),
                ),
                vec![("run", serde_json::json!({"cfg":{"time_out":5}}))],
            ),
            (
                invoke("dir", &format!("{ns}<work_dir>/tmp{ns}</workDir>")),
                vec![("dir", serde_json::json!({"workDir": "/tmp"}))],
            ),
            (
                invoke(
                    "camel",
                    &format!("{ns}<timeout_ms>1{ns}</timeoutMs>{ns}<timeoutMs>2{ns}</timeoutMs>"),
                ),
                vec![("camel", serde_json::json!({"timeoutMs": [1, 2]}))],
            ),
            (
                invoke(
                    "run",
                    &format!(
                        "{ns}<work_dir>/a{ns}</work_dir>{ns}</unfinished{ns} text{ns}<timeout_ms>1{ns}</timeout_ms>"
                    ),
                ),
                vec![("run", serde_json::json!({"work_dir":"/a","timeout_ms":1}))],
            ),
            (
                invoke(
                    "run",
                    &format!("{ns}<unfinished{ns}<work_dir>x{ns}</workDir>"),
                ),
                vec![("run", serde_json::json!({"work_dir":"x"}))],
            ),
            (invoke("run", &format!("{ns}<>{ns}</>")), vec![]),
            (
                invoke("plain", &format!("{ns}<timeout_ms>1{ns}</timeoutMs>")),
                vec![("plain", serde_json::json!({"timeoutMs":1}))],
            ),
            (
                invoke(
                    "run",
                    &format!(
                        "{ns}<cfg>{ns}<work_dir>x{ns}</cfg>{ns}<timeout_ms>2{ns}</timeout_ms>"
                    ),
                ),
                vec![(
                    "run",
                    serde_json::json!({"cfg":{"work_dir":"x"},"timeout_ms":2}),
                )],
            ),
            (
                invoke("run", &format!("{ns}<work_dir>x{ns}</wrong>")),
                vec![],
            ),
            // v1 skips a name with whitespace, opener and closer alike.
            (
                invoke(
                    "run",
                    &format!(
                        "{ns}<postal code>94107{ns}</postal code>{ns}<workdir>/tmp{ns}</workdir>"
                    ),
                ),
                vec![("run", serde_json::json!({"workdir":"/tmp"}))],
            ),
            (
                invoke("run", &format!("{ns}<payload>{ns}<>{ns}</>{ns}</payload>")),
                vec![],
            ),
            (
                invoke(
                    "loose",
                    &format!("{ns}<additional_properties>1{ns}</additionalProperties>"),
                ),
                vec![("loose", serde_json::json!({"additional_properties": "1"}))],
            ),
            // A nested string keeps its leading whitespace.
            (
                invoke(
                    "run",
                    &format!("{ns}<cfg>{ns}<work_dir>  {ns}<x>q{ns}</workDir>{ns}</cfg>"),
                ),
                vec![(
                    "run",
                    serde_json::json!({"cfg": {"work_dir": format!("  {ns}<x>q")}}),
                )],
            ),
            // Framing finds a property declared through `allOf`, as conversion does.
            (
                invoke(
                    "composed",
                    &format!("{ns}<cfg>{ns}<work_dir>a{ns}</other>b{ns}</workDir>{ns}</cfg>"),
                ),
                vec![(
                    "composed",
                    serde_json::json!({"cfg": {"work_dir": format!("a{ns}</other>b")}}),
                )],
            ),
            (
                invoke(
                    "run",
                    &format!(
                        "{ns}<work_dir>/a{ns}</work_dir>{ns}</unfinished{ns}<timeout_ms>1{ns}</timeout_ms>"
                    ),
                ),
                vec![("run", serde_json::json!({"work_dir":"/a","timeout_ms":1}))],
            ),
            (
                invoke(
                    "run",
                    &format!("{ns}<cfg>{ns}<work_dir>a{ns}</other> b{ns}</work_dir>{ns}</cfg>"),
                ),
                vec![(
                    "run",
                    serde_json::json!({"cfg": {"work_dir": format!("a{ns}</other> b")}}),
                )],
            ),
            // A same-name child pairs with its own closer, not the parameter's.
            (
                invoke(
                    "run",
                    &format!(
                        "{ns}<cfg>{ns}<cfg>1{ns}</cfg>{ns}</cfg>{ns}<workdir>/tmp{ns}</workdir>"
                    ),
                ),
                vec![(
                    "run",
                    serde_json::json!({"cfg":{"cfg":"1"},"workdir":"/tmp"}),
                )],
            ),
            (
                format!(
                    "{}{}",
                    invoke("run", &format!("{ns}<work_dir>/tmp{ns}</workDir>")),
                    invoke("run", &format!("{ns}<work_dir>/var{ns}</work_dir>"))
                ),
                vec![
                    ("run", serde_json::json!({"work_dir":"/tmp"})),
                    ("run", serde_json::json!({"work_dir":"/var"})),
                ],
            ),
            (
                format!("{bad_nested}{workdir}"),
                vec![("run", serde_json::json!({"workdir":"/tmp"}))],
            ),
            (
                format!("{bad_top}{workdir}"),
                vec![("run", serde_json::json!({"workdir":"/tmp"}))],
            ),
            (bad_nested.clone(), vec![]),
            (bad_top.clone(), vec![]),
            (
                invoke(
                    "run",
                    &format!("{ns}<work_dir>echo {ns}</workDir> tail{ns}</work_dir>"),
                ),
                vec![],
            ),
        ] {
            let message = format!("Before.{ns}<tool_call>{invokes}{ns}</tool_call>");
            let (calls, normal) = try_tool_call_parse_minimax_m3(
                &message,
                &MiniMaxM3ParserConfig::default(),
                Some(&tools),
            )
            .unwrap();
            let actual: Vec<_> = calls
                .iter()
                .map(|call| {
                    (
                        call.function.name.as_str(),
                        serde_json::from_str::<Value>(&call.function.arguments).unwrap(),
                    )
                })
                .collect();
            assert_eq!(actual, expected, "{message:?}");
            assert_eq!(normal.as_deref(), Some("Before."), "{message:?}");
        }

        // A custom token without `>` may start a tag name.
        let config = MiniMaxM3ParserConfig {
            namespace_token: "NS".into(),
            ..MiniMaxM3ParserConfig::default()
        };
        let (calls, _) = try_tool_call_parse_minimax_m3(
            "NS<tool_call>NS<invoke name=\"run\">NS<NSCount>1NS</NSCount>NS</invoke>NS</tool_call>",
            &config,
            Some(&tools),
        )
        .unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].function.arguments).unwrap(),
            serde_json::json!({"NSCount":"1"})
        );

        // An empty namespace token is plain XML; every scan still advances.
        let config = MiniMaxM3ParserConfig {
            namespace_token: String::new(),
            ..MiniMaxM3ParserConfig::default()
        };
        let (calls, _) = try_tool_call_parse_minimax_m3(
            "<tool_call><invoke name=\"run\"><timeout_ms>1</timeoutMs><work_dir>/tmp</work_dir></invoke></tool_call>",
            &config,
            Some(&tools),
        )
        .unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].function.arguments).unwrap(),
            serde_json::json!({"timeout_ms":1,"work_dir":"/tmp"})
        );
    }

    use super::*;

    #[test]
    fn unquoted_invoke_names_reject_escaped_quotation() {
        for attrs in [
            r#"name=\"lookup\""#,
            r#"name=\'lookup\'"#,
            r#"name=lookup"bad"#,
            "name=lookup'bad",
        ] {
            assert_eq!(parse_invoke_name(attrs), None, "{attrs}");
        }
        for attrs in [
            r#"name="外部.lookup-v2""#,
            r#"name='外部.lookup-v2'"#,
            "name=外部.lookup-v2",
        ] {
            assert_eq!(
                parse_invoke_name(attrs).as_deref(),
                Some("外部.lookup-v2"),
                "{attrs}"
            );
        }
        assert_eq!(
            parse_invoke_name(r#"name="it's.valid""#).as_deref(),
            Some("it's.valid")
        );
    }

    fn recovery_config() -> MiniMaxM3ParserConfig {
        MiniMaxM3ParserConfig {
            allow_eof_recovery: true,
            ..Default::default()
        }
    }

    fn call_name_and_args(call: &ToolCallResponse) -> (String, Value) {
        (
            call.function.name.clone(),
            serde_json::from_str(&call.function.arguments).expect("valid JSON arguments"),
        )
    }

    #[test]
    fn literal_grep_pattern_null_stays_string_while_nullable_fields_become_null() {
        let tools = vec![ToolDefinition {
            name: "grep".into(),
            parameters: Some(serde_json::json!({
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"anyOf": [{"type": "string"}, {"type": "null"}]}
                }
            })),
            strict: Some(true),
        }];
        let input = concat!(
            "]<]minimax[>[<tool_call>",
            "]<]minimax[>[<invoke name=\"grep\">",
            "]<]minimax[>[<pattern>null]<]minimax[>[</pattern>",
            "]<]minimax[>[<path>null]<]minimax[>[</path>",
            "]<]minimax[>[</invoke>",
            "]<]minimax[>[</tool_call>"
        );
        let (calls, _) =
            try_tool_call_parse_minimax_m3(input, &MiniMaxM3ParserConfig::default(), Some(&tools))
                .unwrap();
        assert_eq!(calls.len(), 1);
        let (_, args) = call_name_and_args(&calls[0]);
        assert_eq!(args, serde_json::json!({"pattern": "null", "path": null}));
    }

    #[test]
    fn detect_tool_call_start_minimax_m3_rejects_short_suffix_false_positives() {
        let config = MiniMaxM3ParserConfig::default();

        assert!(!detect_tool_call_start_minimax_m3(
            "See reference [1]",
            &config
        ));
        assert!(!detect_tool_call_start_minimax_m3(
            "ordinary text ending in ]",
            &config
        ));
        assert!(!detect_tool_call_start_minimax_m3(
            "ordinary text ending in ]<",
            &config
        ));
        assert!(detect_tool_call_start_minimax_m3(
            "split opener ]<]",
            &config
        ));
        assert!(detect_tool_call_start_minimax_m3(
            "full opener ]<]minimax[>[<tool_call>",
            &config
        ));
        assert!(detect_tool_call_start_minimax_m3(
            "bare invoke ]<]minimax[>[<invoke",
            &config
        ));
        assert!(detect_tool_call_start_minimax_m3(
            "split bare invoke ]<]minimax[>[<inv",
            &config
        ));
    }

    #[test]
    fn recovers_complete_bare_invoke_without_outer_tool_call() {
        let config = recovery_config();
        let input = r#"prefix ]<]minimax[>[<invoke name="get_weather">
]<]minimax[>[<location>NYC]<]minimax[>[</location>
]<]minimax[>[</invoke>
]<]minimax[>[</invoke>"#;

        let (calls, normal_text) = try_tool_call_parse_minimax_m3(input, &config, None).unwrap();

        assert_eq!(normal_text.as_deref(), Some("prefix"));
        assert_eq!(calls.len(), 1);
        let (name, args) = call_name_and_args(&calls[0]);
        assert_eq!(name, "get_weather");
        assert_eq!(args["location"], "NYC");
    }

    #[test]
    fn non_recovery_path_strips_bare_invoke_without_claiming_call() {
        let config = MiniMaxM3ParserConfig::default();
        let input = r#"prefix ]<]minimax[>[<invoke name="get_weather">
]<]minimax[>[<location>NYC]<]minimax[>[</location>
]<]minimax[>[</invoke>"#;

        let (calls, normal_text) = try_tool_call_parse_minimax_m3(input, &config, None).unwrap();

        assert!(calls.is_empty());
        assert_eq!(normal_text.as_deref(), Some("prefix"));
    }

    #[test]
    fn strips_incomplete_bare_invoke_marker_tail() {
        let config = recovery_config();
        let input = r#"prefix ]<]minimax[>[<invoke name="get_weather">
]<]minimax[>[<location>NY"#;

        let (calls, normal_text) = try_tool_call_parse_minimax_m3(input, &config, None).unwrap();

        assert!(calls.is_empty());
        assert_eq!(normal_text.as_deref(), Some("prefix"));
    }

    #[test]
    fn parses_nested_arguments_with_custom_namespace_token() {
        let config = MiniMaxM3ParserConfig {
            namespace_token: "NS|".to_string(),
            ..recovery_config()
        };
        let input = r#"NS|<tool_call>
NS|<invoke name="create_order">
NS|<shipping>NS|<city>SingaporeNS|</city>NS|<zip>18956NS|</zip>NS|</shipping>
NS|</invoke>
NS|</tool_call>"#;
        let tools = vec![ToolDefinition {
            name: "create_order".to_string(),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {
                    "shipping": {
                        "type": "object",
                        "properties": {
                            "city": { "type": "string" },
                            "zip": { "type": "integer" }
                        }
                    }
                }
            })),
            strict: None,
        }];

        let (calls, normal_text) =
            try_tool_call_parse_minimax_m3(input, &config, Some(&tools)).unwrap();

        assert_eq!(normal_text.as_deref(), Some(""));
        assert_eq!(calls.len(), 1);
        let (name, args) = call_name_and_args(&calls[0]);
        assert_eq!(name, "create_order");
        assert_eq!(args["shipping"]["city"], "Singapore");
        assert_eq!(args["shipping"]["zip"], 18956);
    }

    #[test]
    fn declared_array_type_wins_over_a_misplaced_enum() {
        // v1 already ignores the enum here; this guards it against drifting to v2's old intersection.
        let tok = "]<]minimax[>[";
        let tools = vec![ToolDefinition {
            name: "read".into(),
            parameters: Some(serde_json::json!({"type": "object", "properties": {
                "metrics": {
                    "type": "array", "items": {"type": "string"},
                    "enum": ["temperature", "humidity", "co2"]
                }
            }})),
            strict: None,
        }];
        let input = format!(
            "{tok}<tool_call>{tok}<invoke name=\"read\">{tok}<metrics>\
             {tok}<item>temperature{tok}</item>{tok}<item>humidity{tok}</item>{tok}</metrics>\
             {tok}</invoke>{tok}</tool_call>"
        );
        let (calls, _) =
            try_tool_call_parse_minimax_m3(&input, &MiniMaxM3ParserConfig::default(), Some(&tools))
                .unwrap();
        assert_eq!(calls.len(), 1);
        let (_, args) = call_name_and_args(&calls[0]);
        assert_eq!(
            args,
            serde_json::json!({"metrics": ["temperature", "humidity"]})
        );
    }

    #[test]
    fn pretty_printed_nested_array_has_no_spurious_whitespace_item() {
        let tok = "]<]minimax[>[";
        let tools = vec![ToolDefinition {
            name: "view".into(),
            parameters: Some(serde_json::json!({"type": "object", "properties": {
                "view_range": {"type": "array", "items": {"type": "integer"}}
            }})),
            strict: None,
        }];
        let input = format!(
            "{tok}<tool_call>\n{tok}<invoke name=\"view\">{tok}<view_range>\n\
             {tok}<item>1{tok}</item>\n{tok}<item>50{tok}</item>\n{tok}</view_range>\
             {tok}</invoke>\n{tok}</tool_call>"
        );
        let (calls, _) =
            try_tool_call_parse_minimax_m3(&input, &MiniMaxM3ParserConfig::default(), Some(&tools))
                .unwrap();
        assert_eq!(calls.len(), 1);
        let (_, args) = call_name_and_args(&calls[0]);
        assert_eq!(args, serde_json::json!({"view_range": [1, 50]}));
    }

    #[test]
    fn pretty_printed_nested_object_has_no_spurious_whitespace_text() {
        let tok = "]<]minimax[>[";
        let schema = serde_json::json!({"type": "object", "properties": {
            "depth": {"type": "integer"},
            "filter": {"type": "object", "properties": {"name": {"type": "string"}}}
        }});
        let raw = format!(
            "\n  {tok}<depth>2{tok}</depth>\n  {tok}<filter>\n    \
             {tok}<name>src{tok}</name>\n  {tok}</filter>\n"
        );
        assert_eq!(
            parse_nested_minimax_xml(
                &raw,
                Some(&schema),
                &schema,
                &MiniMaxM3ParserConfig::default()
            ),
            serde_json::json!({"depth": 2, "filter": {"name": "src"}})
        );
    }

    #[test]
    fn pretty_printed_nested_string_leaves_keep_whitespace() {
        let tok = "]<]minimax[>[";
        let schema = serde_json::json!({"type": "object", "properties": {
            "name": {"type": "string"},
            "sep": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "string"}}
        }});
        // Whitespace-only leaves are values: the template emits `<sep>  </sep>` verbatim.
        let raw = format!(
            "\n{tok}<name>  src  {tok}</name>\n{tok}<sep>  {tok}</sep>\n{tok}<tags>\n\
             {tok}<item> a b {tok}</item>\n{tok}<item>\tc\n{tok}</item>\n\
             {tok}<item>\n{tok}</item>\n{tok}</tags>\n"
        );
        assert_eq!(
            parse_nested_minimax_xml(
                &raw,
                Some(&schema),
                &schema,
                &MiniMaxM3ParserConfig::default()
            ),
            serde_json::json!({"name": "  src  ", "sep": "  ", "tags": [" a b ", "\tc\n", "\n"]})
        );
        // A truncated value that ends after a start tag keeps that whitespace as the leaf.
        let config = MiniMaxM3ParserConfig::default();
        let raw = format!("{tok}<sep>  ");
        assert_eq!(
            parse_nested_minimax_xml(&raw, Some(&schema), &schema, &config),
            serde_json::json!({"sep": "  "})
        );
    }

    #[test]
    fn null_coercion_respects_full_schema_constraints() {
        for (label, schema, expected) in [
            (
                "7-4",
                serde_json::json!({"type": ["string", "null"]}),
                serde_json::json!(null),
            ),
            (
                "7-4.anyof",
                serde_json::json!({"anyOf": [{"type": "string"}, {"type": "null"}]}),
                serde_json::json!(null),
            ),
            (
                "7-4.oneof",
                serde_json::json!({"oneOf": [{"type": "string"}, {"type": "null"}]}),
                serde_json::json!(null),
            ),
            (
                "7-4.nullable",
                serde_json::json!({"type": "string", "nullable": true}),
                serde_json::json!(null),
            ),
            (
                "7-4.const",
                serde_json::json!({"anyOf": [{"const": null}, {"type": "string"}]}),
                serde_json::json!(null),
            ),
            (
                "7-5",
                serde_json::json!({"type": "string"}),
                serde_json::json!("null"),
            ),
            (
                "7-5.union",
                serde_json::json!({"anyOf": [{"type": "string"}, {"type": "integer"}]}),
                serde_json::json!("null"),
            ),
            (
                "7-5.sibling_anyof",
                serde_json::json!({"type": "string", "anyOf": [{"type": "string"}, {"type": "null"}]}),
                serde_json::json!("null"),
            ),
            (
                "7-5.sibling_oneof",
                serde_json::json!({"type": ["string", "null"], "oneOf": [{"type": "string"}, {"type": "integer"}]}),
                serde_json::json!("null"),
            ),
            (
                "7-5.untyped_branch",
                serde_json::json!({"type": "string", "anyOf": [{"minLength": 1}, {"type": "null"}]}),
                serde_json::json!("null"),
            ),
            (
                "7-5.const",
                serde_json::json!({"anyOf": [{"const": "null"}, {"type": "integer"}]}),
                serde_json::json!("null"),
            ),
            (
                "7-5.enum",
                serde_json::json!({"type": "string", "enum": ["null", null]}),
                serde_json::json!("null"),
            ),
            (
                "allof_string",
                serde_json::json!({"allOf": [{"type": ["string", "null"]}, {"type": "string"}]}),
                serde_json::json!("null"),
            ),
            (
                "const_string",
                serde_json::json!({"const": "null"}),
                serde_json::json!("null"),
            ),
            (
                "enum_string",
                serde_json::json!({"enum": ["null"]}),
                serde_json::json!("null"),
            ),
            (
                "const_null",
                serde_json::json!({"const": null}),
                serde_json::json!(null),
            ),
            (
                "enum_null",
                serde_json::json!({"enum": [null]}),
                serde_json::json!(null),
            ),
            (
                "const_intersection",
                serde_json::json!({"type": ["string", "null"], "const": "null"}),
                serde_json::json!("null"),
            ),
            (
                "oneof_overlap",
                serde_json::json!({"oneOf": [{"type": "null"}, {}]}),
                serde_json::json!("null"),
            ),
            (
                "not_null",
                serde_json::json!({"type": ["string", "null"], "not": {"type": "null"}}),
                serde_json::json!("null"),
            ),
        ] {
            let tools = vec![ToolDefinition {
                name: "get_weather".into(),
                parameters: Some(serde_json::json!({"type":"object","properties":{"city":schema}})),
                strict: None,
            }];
            let wire = "]<]minimax[>[<tool_call>]<]minimax[>[<invoke name=\"get_weather\">]<]minimax[>[<city>null]<]minimax[>[</city>]<]minimax[>[</invoke>]<]minimax[>[</tool_call>";
            let (calls, _) = try_tool_call_parse_minimax_m3(
                wire,
                &MiniMaxM3ParserConfig::default(),
                Some(&tools),
            )
            .unwrap();
            assert_eq!(calls.len(), 1, "{label}");
            let args: serde_json::Value =
                serde_json::from_str(&calls[0].function.arguments).unwrap();
            assert_eq!(args["city"], expected, "{label}");
        }
    }

    #[test]
    fn nested_union_child_values_preserve_scalar_and_object_shapes() {
        let tok = "]<]minimax[>[";
        let config = MiniMaxM3ParserConfig::default();
        for union in ["anyOf", "oneOf"] {
            let schema = serde_json::json!({union: [
                {"type": "object", "properties": {
                    "mode": {"anyOf": [{"type": "string"}, {"type": "object"}]},
                    "after": {"type": ["object", "null"]},
                    "config": {"type": "object", "properties": {"enabled": {"type": "boolean"}}}
                }},
                {"type": "null"}
            ]});
            let raw = format!(
                "{tok}<mode>one{tok}</mode>{tok}<after>null{tok}</after>\
                 {tok}<config>{tok}<enabled>true{tok}</enabled>{tok}</config>"
            );
            assert_eq!(
                parse_nested_minimax_xml(&raw, Some(&schema), &schema, &config),
                serde_json::json!({"mode": "one", "after": null, "config": {"enabled": true}}),
                "{union}"
            );
        }
    }

    #[test]
    fn nested_union_object_types_and_ambiguity() {
        let tok = "]<]minimax[>[";
        let config = MiniMaxM3ParserConfig::default();
        // MOD2-167: nullable pagination and the object branch of the stress schema.
        for union in ["anyOf", "oneOf"] {
            let schema = serde_json::json!({union: [
                {"type":"object","properties":{"page":{"type":"integer","minimum":1},"per_page":{"type":"integer","minimum":1,"maximum":100}}},
                {"type":"null"}
            ]});
            let raw = format!("{tok}<page>2{tok}</page>{tok}<per_page>25{tok}</per_page>");
            assert_eq!(
                parse_nested_minimax_xml(&raw, Some(&schema), &schema, &config),
                serde_json::json!({"page":2,"per_page":25})
            );
            let object = serde_json::json!({"type":"object","properties":{"enabled":{"type":"boolean"},"mode":{"type":"string","enum":["one","two","three","four"]}},"required":["enabled"]});
            let schema = serde_json::json!({union:[{"type":"string"},{"type":"array","items":{"type":"string"},"maxItems":20},object]});
            let raw = format!("{tok}<enabled>true{tok}</enabled>{tok}<mode>one{tok}</mode>");
            assert_eq!(
                parse_nested_minimax_xml(&raw, Some(&schema), &schema, &config),
                serde_json::json!({"enabled":true,"mode":"one"})
            );
            // Literal-only and composed non-object branches cannot make the object ambiguous.
            for alternative in [
                serde_json::json!({"enum": [null]}),
                serde_json::json!({"const": null}),
                serde_json::json!({"enum": [null, "text", 2, []]}),
                serde_json::json!({"type": ["object", "null"], "const": null}),
                serde_json::json!({"allOf": [{"enum": [null]}, {}]}),
                serde_json::json!({"anyOf": [{"const": null}, {"type": "string"}]}),
                serde_json::json!(false),
            ] {
                let schema = serde_json::json!({union: [
                    {"type":"object","properties":{"page":{"type":"integer"}}}, alternative
                ]});
                let raw = format!("{tok}<page>2{tok}</page>");
                assert_eq!(
                    parse_nested_minimax_xml(&raw, Some(&schema), &schema, &config),
                    serde_json::json!({"page":2}),
                    "{union}: {alternative}"
                );
            }
            for alternative in [
                serde_json::json!({"type":"object"}),
                serde_json::json!({"enum":[null, {"value":"2"}]}),
                serde_json::json!({"const":{"value":"2"}}),
                serde_json::json!(true),
                serde_json::json!({}),
                serde_json::json!({"type":"object","properties":{"value":{"type":"string"}}}),
            ] {
                let schema = serde_json::json!({union:[{"type":"object","properties":{"value":{"type":"integer"}}}, alternative]});
                let raw = format!("{tok}<value>2{tok}</value>");
                assert_eq!(
                    parse_nested_minimax_xml(&raw, Some(&schema), &schema, &config),
                    serde_json::json!({"value":"2"})
                );
            }
        }
    }

    fn parse_with_parameters(parameters: Value, raw: &str) -> Value {
        let tools = vec![ToolDefinition {
            name: "f".into(),
            parameters: Some(parameters),
            strict: None,
        }];
        let parsed = parse_parameters("f", raw, &MiniMaxM3ParserConfig::default(), Some(&tools))
            .unwrap()
            .expect("well-formed invoke");
        Value::Object(parsed)
    }

    #[test]
    fn top_level_composed_parameters_keep_declared_types() {
        let tok = "]<]minimax[>[";
        let raw = format!(
            "{tok}<number>42{tok}</number>{tok}<ratio>0.5{tok}</ratio>\
             {tok}<flag>true{tok}</flag>{tok}<ids>[1, 2]{tok}</ids>\
             {tok}<name>42{tok}</name>{tok}<extra>7{tok}</extra>"
        );
        for union in ["oneOf", "anyOf", "allOf"] {
            let parameters = serde_json::json!({"type": "object", union: [
                {"properties": {
                    "number": {"type": "integer"},
                    "ratio": {"type": "number"},
                    "flag": {"type": "boolean"},
                    "ids": {"type": "array", "items": {"type": "integer"}}
                }, "required": ["number"]},
                {"properties": {"name": {"type": "string"}}, "required": ["name"]}
            ]});
            assert_eq!(
                parse_with_parameters(parameters, &raw),
                serde_json::json!({
                    "number": 42, "ratio": 0.5, "flag": true, "ids": [1, 2],
                    "name": "42", "extra": "7"
                }),
                "{union}"
            );
        }
    }

    #[test]
    fn top_level_one_of_branches_type_scalars_and_item_arrays() {
        let tok = "]<]minimax[>[";
        let parameters = serde_json::json!({"type": "object", "oneOf": [
            {"properties": {"number": {"type": "number"}}, "additionalProperties": false},
            {"properties": {"stringList": {"type": "array", "items": {"type": "string"}}},
             "additionalProperties": false},
            {"properties": {"numberList": {"type": "array", "items": {"type": "number"}}},
             "additionalProperties": false}
        ]});
        for (raw, expected) in [
            (
                format!("{tok}<number>42{tok}</number>"),
                serde_json::json!({"number": 42}),
            ),
            (
                format!(
                    "{tok}<stringList>{tok}<item>12{tok}</item>{tok}<item>34{tok}</item>{tok}</stringList>"
                ),
                serde_json::json!({"stringList": ["12", "34"]}),
            ),
            (
                format!(
                    "{tok}<numberList>{tok}<item>12{tok}</item>{tok}<item>34{tok}</item>{tok}</numberList>"
                ),
                serde_json::json!({"numberList": [12, 34]}),
            ),
        ] {
            assert_eq!(
                parse_with_parameters(parameters.clone(), &raw),
                expected,
                "{raw}"
            );
        }
    }

    #[test]
    fn top_level_composed_parameters_follow_nesting_and_refs() {
        let tok = "]<]minimax[>[";
        let parameters = serde_json::json!({
            "$defs": {"Count": {"properties": {"count": {"type": "integer"}}}},
            "properties": {"label": {"type": "string"}},
            "allOf": [{"anyOf": [
                {"$ref": "#/$defs/Count"},
                {"properties": {"limits": {"type": "object", "properties": {
                    "max": {"type": "integer"}
                }}}}
            ]}]
        });
        let raw = format!(
            "{tok}<label>7{tok}</label>{tok}<count>3{tok}</count>\
             {tok}<limits>{tok}<max>10{tok}</max>{tok}</limits>"
        );
        assert_eq!(
            parse_with_parameters(parameters, &raw),
            serde_json::json!({"label": "7", "count": 3, "limits": {"max": 10}})
        );
    }

    #[test]
    fn top_level_parameters_declared_by_several_variants_use_their_union() {
        let tok = "]<]minimax[>[";
        for (declarations, raw, expected) in [
            (
                [
                    serde_json::json!({"type": "integer"}),
                    serde_json::json!({"type": "boolean"}),
                ],
                "2",
                serde_json::json!(2),
            ),
            (
                [
                    serde_json::json!({"type": "integer"}),
                    serde_json::json!({"type": "string"}),
                ],
                "2",
                serde_json::json!("2"),
            ),
            (
                [
                    serde_json::json!({"type": "integer"}),
                    serde_json::json!({"type": "null"}),
                ],
                "null",
                serde_json::json!(null),
            ),
            (
                [
                    serde_json::json!({"type": "integer"}),
                    serde_json::json!({"type": "string"}),
                ],
                "null",
                serde_json::json!("null"),
            ),
        ] {
            let [first, second] = declarations;
            let parameters = serde_json::json!({"oneOf": [
                {"properties": {"value": first}},
                {"properties": {"value": second}}
            ]});
            let raw_value = format!("{tok}<value>{raw}{tok}</value>");
            assert_eq!(
                parse_with_parameters(parameters.clone(), &raw_value),
                serde_json::json!({"value": expected}),
                "{parameters}: {raw}"
            );
        }
    }

    #[test]
    fn root_and_all_of_parameters_take_precedence_over_variants() {
        let tok = "]<]minimax[>[";
        let variants = serde_json::json!([
            {"properties": {"value": {"type": "string"}}},
            {"properties": {"other": {"type": "string"}}}
        ]);
        let declaration = serde_json::json!({"properties": {"value": {"type": "integer"}}});
        let raw = format!("{tok}<value>2{tok}</value>");
        for parameters in [
            serde_json::json!({
                "properties": {"value": {"type": "integer"}},
                "oneOf": variants
            }),
            serde_json::json!({"allOf": [declaration], "anyOf": variants}),
        ] {
            assert_eq!(
                parse_with_parameters(parameters.clone(), &raw),
                serde_json::json!({"value": 2}),
                "{parameters}"
            );
        }
    }

    #[test]
    fn variants_omitting_a_parameter_keep_the_declared_type() {
        let tok = "]<]minimax[>[";
        let raw = format!("{tok}<kind>b{tok}</kind>{tok}<value>2{tok}</value>");
        for omitting in [
            serde_json::json!({"properties": {"kind": {"const": "b"}}}),
            serde_json::json!({
                "properties": {"kind": {"const": "b"}},
                "additionalProperties": true
            }),
            serde_json::json!({
                "properties": {"kind": {"const": "b"}},
                "additionalProperties": false
            }),
        ] {
            let parameters = serde_json::json!({"type": "object", "oneOf": [
                {"properties": {"kind": {"const": "a"}, "value": {"type": "integer"}}},
                omitting
            ]});
            assert_eq!(
                parse_with_parameters(parameters.clone(), &raw),
                serde_json::json!({"kind": "b", "value": 2}),
                "{parameters}"
            );
        }
    }

    #[test]
    fn variants_declaring_a_parameter_twice_keep_the_untyped_fallback() {
        let tok = "]<]minimax[>[";
        let parameters = serde_json::json!({"oneOf": [
            {"allOf": [
                {"properties": {"value": {"type": ["integer", "null"]}}},
                {"properties": {"value": {"type": "integer"}}}
            ]},
            {"properties": {"value": {"type": "string"}}}
        ]});
        let nested_conjunction = serde_json::json!({"oneOf": [
            {"allOf": [
                {"anyOf": [{"properties": {"value": {"type": ["integer", "null"]}}}]},
                {"properties": {"value": {"type": "integer"}}}
            ]},
            {"properties": {"value": {"type": "string"}}}
        ]});
        for (parameters, raw, expected) in [
            (&parameters, "null", "null"),
            (&parameters, "2", "2"),
            (&nested_conjunction, "null", "null"),
        ] {
            assert_eq!(
                parse_with_parameters(
                    parameters.clone(),
                    &format!("{tok}<value>{raw}{tok}</value>")
                ),
                serde_json::json!({"value": expected}),
                "{raw}"
            );
        }

        let nested = serde_json::json!({"oneOf": [
            {"anyOf": [
                {"properties": {"value": {"type": "integer"}}},
                {"properties": {"value": {"type": "boolean"}}}
            ]},
            {"properties": {"other": {"type": "string"}}}
        ]});
        assert_eq!(
            parse_with_parameters(nested, &format!("{tok}<value>2{tok}</value>")),
            serde_json::json!({"value": 2})
        );
    }

    #[test]
    fn plain_parameter_maps_without_properties_stay_supported() {
        let tok = "]<]minimax[>[";
        let parameters = serde_json::json!({"count": {"type": "integer"}});
        let raw = format!("{tok}<count>3{tok}</count>{tok}<other>4{tok}</other>");
        assert_eq!(
            parse_with_parameters(parameters, &raw),
            serde_json::json!({"count": 3, "other": "4"})
        );
    }

    #[test]
    fn local_ref_object_argument_accepts_json_text() {
        let parameters = serde_json::json!({
            "$defs": {"Payload": {"type": "object"}},
            "properties": {"data": {"$ref": "#/$defs/Payload"}}
        });
        let tools = vec![ToolDefinition {
            name: "capture".into(),
            parameters: Some(parameters),
            strict: Some(true),
        }];
        let raw = "]<]minimax[>[<data>{\"input\":\"Alex\"}]<]minimax[>[</data>";
        let actual = parse_parameters(
            "capture",
            raw,
            &MiniMaxM3ParserConfig::default(),
            Some(&tools),
        )
        .unwrap()
        .expect("well-formed invoke");
        assert_eq!(
            Value::Object(actual),
            serde_json::json!({"data":{"input":"Alex"}})
        );
    }

    #[test]
    fn parameter_refs_handle_chains_escaped_names_and_unknown_targets() {
        let root = serde_json::json!({"$defs":{
            "alias":{"$ref":"#/$defs/a~1b~0c"},
            "a/b~c":{"type":"object"},
            "cycle":{"$ref":"#/$defs/cycle"},
            "cycle_a":{"$ref":"#/$defs/cycle_b"},
            "cycle_b":{"$ref":"#/$defs/cycle_a"},
            "broken":{"$ref":"#/$defs/missing"},
            "bad%":{"type":"integer"},
            "bad%0":{"type":"integer"},
            "bad%GG":{"type":"integer"}
        }});
        let chain = serde_json::json!({"$ref":"#/$defs/alias","description":"value"});
        assert_eq!(
            SchemaWalker::new(&root).resolve_ref(&chain).unwrap(),
            &serde_json::json!({"type":"object"})
        );
        for schema in [
            serde_json::json!({"$ref":"#/$defs/missing"}),
            serde_json::json!({"$ref":"https://example.test/schema"}),
            serde_json::json!({"$ref":"#/$defs/cycle"}),
            serde_json::json!({"$ref":"#/$defs/cycle_a"}),
            serde_json::json!({"$ref":"#/$defs/broken"}),
            serde_json::json!({"$ref":"#/$defs/bad%"}),
            serde_json::json!({"$ref":"#/$defs/bad%0"}),
            serde_json::json!({"$ref":"#/$defs/bad%GG"}),
            serde_json::json!({"$ref":"#/$defs/%FF"}),
            serde_json::json!({"$ref":"#/$defs/alias","type":"string"}),
        ] {
            assert_eq!(
                SchemaWalker::new(&root).resolve_ref(&schema).unwrap(),
                &schema
            );
        }
    }
    #[test]
    fn nested_parameter_refs_preserve_types() {
        let parameters = serde_json::json!({
            "$defs": {
                "Count": {"type": "integer"},
                "Enabled": {"type": "boolean"},
                "Counts": {"type": "array", "items": {"$ref": "#/$defs/Count"}},
                "Options": {"type": "object", "properties": {
                    "count": {"$ref": "#/$defs/Count"},
                    "enabled": {"$ref": "#/$defs/Enabled"},
                    "counts": {"$ref": "#/$defs/Counts"}
                }}
            },
            "properties": {"options": {"$ref": "#/$defs/Options"}}
        });
        let tools = vec![ToolDefinition {
            name: "capture".into(),
            parameters: Some(parameters),
            strict: None,
        }];
        let tok = "]<]minimax[>[";
        let raw = format!(
            "{tok}<options>{tok}<count>2{tok}</count>{tok}<enabled>true{tok}</enabled>\
             {tok}<counts>{tok}<item>3{tok}</item>{tok}</counts>{tok}</options>"
        );
        let actual = parse_parameters(
            "capture",
            &raw,
            &MiniMaxM3ParserConfig::default(),
            Some(&tools),
        )
        .unwrap()
        .expect("well-formed invoke");
        assert_eq!(
            Value::Object(actual),
            serde_json::json!({
                "options": {"count": 2, "enabled": true, "counts": [3]}
            })
        );
    }

    #[test]
    fn parameter_refs_decode_uri_fragments_once() {
        let root = serde_json::json!({"$defs": {
            "postal code": {"type": "integer"},
            "a/b~c": {"type": "boolean"},
            "café": {"type": "string"},
            "percent%20name": {"type": "array"}
        }});
        for (reference, expected) in [
            ("#/$defs/postal%20code", "integer"),
            ("#/$defs/a%7E1b%7e0c", "boolean"),
            ("#/$defs/caf%C3%A9", "string"),
            ("#/$defs/percent%2520name", "array"),
        ] {
            let schema = serde_json::json!({"$ref": reference});
            assert_eq!(
                SchemaWalker::new(&root).resolve_ref(&schema).unwrap(),
                &serde_json::json!({"type": expected}),
                "{reference}"
            );
        }
    }
    #[test]
    fn parameter_refs_follow_array_additional_property_and_union_schemas() {
        let definitions = serde_json::json!({
            "Count": {"type": "integer"},
            "Numbers": {"type": "array", "items": {"$ref": "#/$defs/Count"}},
            "Page": {"type": "object", "properties": {"count": {"$ref": "#/$defs/Count"}}},
            "Nothing": {"const": null}
        });
        let tok = "]<]minimax[>[";
        let count = format!("{tok}<count>2{tok}</count>");
        for (schema, body, expected) in [
            (
                serde_json::json!({"type": "object", "additionalProperties": {"$ref": "#/$defs/Count"}}),
                count.clone(),
                serde_json::json!({"count": 2}),
            ),
            (
                serde_json::json!({"type": "array", "items": {"$ref": "#/$defs/Page"}}),
                format!("{tok}<item>{count}{tok}</item>"),
                serde_json::json!([{"count": 2}]),
            ),
            (
                serde_json::json!({"anyOf": [{"$ref": "#/$defs/Page"}, {"$ref": "#/$defs/Nothing"}]}),
                count.clone(),
                serde_json::json!({"count": 2}),
            ),
            (
                serde_json::json!({"oneOf": [{"$ref": "#/$defs/Page"}, {"$ref": "#/$defs/Nothing"}]}),
                count.clone(),
                serde_json::json!({"count": 2}),
            ),
            (
                serde_json::json!({"anyOf": [{"$ref": "#/$defs/Page"}, {"type": "object"}]}),
                count,
                serde_json::json!({"count": "2"}),
            ),
            (
                serde_json::json!({"anyOf": [{"$ref": "#/$defs/Numbers"}, {"type": "null"}]}),
                format!("{tok}<item>2{tok}</item>"),
                serde_json::json!([2]),
            ),
            (
                serde_json::json!({"oneOf": [{"$ref": "#/$defs/Count"}, {"type": "null"}]}),
                "2".into(),
                serde_json::json!(2),
            ),
            (
                serde_json::json!({"$ref": "#/$defs/Count", "type": "string"}),
                "2".into(),
                serde_json::json!("2"),
            ),
        ] {
            let tools = vec![ToolDefinition {
                name: "capture".into(),
                parameters: Some(
                    serde_json::json!({"$defs": definitions, "properties": {"value": schema}}),
                ),
                strict: None,
            }];
            let raw = format!("{tok}<value>{body}{tok}</value>");
            let actual = parse_parameters(
                "capture",
                &raw,
                &MiniMaxM3ParserConfig::default(),
                Some(&tools),
            )
            .unwrap()
            .expect("well-formed invoke");
            assert_eq!(actual["value"], expected, "{schema}");
        }
    }

    #[test]
    fn parameter_refs_allow_finite_recursive_values_and_stop_composition_cycles() {
        let tok = "]<]minimax[>[";
        let parameters = serde_json::json!({
            "$defs": {
                "Node": {"type": "object", "properties": {
                    "count": {"type": "integer"},
                    "child": {"anyOf": [{"$ref": "#/$defs/Node"}, {"type": "null"}]}
                }},
                "Loop": {"anyOf": [{"$ref": "#/$defs/Loop"}]}
            },
            "properties": {"tree": {"$ref": "#/$defs/Node"}, "loop": {"$ref": "#/$defs/Loop"}}
        });
        let tools = vec![ToolDefinition {
            name: "capture".into(),
            parameters: Some(parameters),
            strict: None,
        }];
        let raw = format!(
            "{tok}<tree>{tok}<count>1{tok}</count>{tok}<child>{tok}<count>2{tok}</count>\
             {tok}<child>{tok}<count>3{tok}</count>{tok}</child>{tok}</child>{tok}</tree>\
             {tok}<loop>{tok}<count>4{tok}</count>{tok}</loop>"
        );
        let actual = parse_parameters(
            "capture",
            &raw,
            &MiniMaxM3ParserConfig::default(),
            Some(&tools),
        )
        .unwrap()
        .expect("well-formed invoke");
        assert_eq!(
            Value::Object(actual),
            serde_json::json!({
                "tree": {"count": 1, "child": {"count": 2, "child": {"count": 3}}},
                "loop": {"count": "4"}
            })
        );
        // A composed cycle may also occur while coercing a scalar, without any XML descent.
        for keyword in ["allOf", "anyOf", "oneOf", "not"] {
            let recursive = serde_json::json!({"$ref": "#/$defs/Loop"});
            let cycle = if keyword == "not" {
                recursive
            } else {
                serde_json::json!([recursive])
            };
            let root = serde_json::json!({"$defs": {"Loop": {keyword: cycle}}});
            let schema = serde_json::json!({"$ref": "#/$defs/Loop"});
            assert_eq!(
                convert_scalar_value("2", Some(&schema), &root),
                serde_json::json!("2")
            );
            let _ = convert_scalar_value("null", Some(&schema), &root);
        }
    }
    #[test]
    fn parameter_ref_expansion_is_bounded_and_preserves_uncertain_types() {
        let mut definitions = Map::new();
        definitions.insert("n0".into(), serde_json::json!({"type": "integer"}));
        for index in 1..=20 {
            let reference = serde_json::json!({"$ref": format!("#/$defs/n{}", index - 1)});
            definitions.insert(
                format!("n{index}"),
                serde_json::json!({"anyOf": [reference, reference]}),
            );
        }
        let root = serde_json::json!({"$defs": definitions});
        let schema = serde_json::json!({"$ref": "#/$defs/n20"});
        let mut walker = SchemaWalker::new(&root);
        assert!(!walker.has_type(Some(&schema), "string"));
        assert!(walker.exhausted);
        assert_eq!(walker.remaining_work, 0);
        // An inconclusive string lookup must not permit a later integer coercion.
        assert!(!walker.has_type(Some(&schema), "integer"));
        assert!(walker.may_describe_object(&schema));
        assert!(walker.object_child(&schema, "count").is_none());
        assert_eq!(
            convert_scalar_value("2", Some(&schema), &root),
            serde_json::json!("2")
        );
        assert_eq!(
            convert_scalar_value("null", Some(&schema), &root),
            serde_json::json!("null")
        );
    }

    #[test]
    fn parameter_ref_depth_and_chain_work_are_bounded() {
        for (composed, length) in [(true, MAX_SCHEMA_DEPTH + 1), (false, MAX_SCHEMA_WORK + 1)] {
            let mut definitions = Map::new();
            definitions.insert("n0".into(), serde_json::json!({"type": "integer"}));
            for index in 1..=length {
                let reference = serde_json::json!({"$ref": format!("#/$defs/n{}", index - 1)});
                let next = if composed {
                    serde_json::json!({"anyOf": [reference]})
                } else {
                    reference
                };
                definitions.insert(format!("n{index}"), next);
            }
            let root = serde_json::json!({"$defs": definitions});
            let schema = serde_json::json!({"$ref": format!("#/$defs/n{length}")});
            let mut walker = SchemaWalker::new(&root);
            assert!(!walker.has_type(Some(&schema), "integer"));
            assert!(walker.exhausted, "composed: {composed}");
            assert!(walker.path.is_empty());
            assert_eq!(
                convert_scalar_value("2", Some(&schema), &root),
                serde_json::json!("2")
            );
        }
    }
}
