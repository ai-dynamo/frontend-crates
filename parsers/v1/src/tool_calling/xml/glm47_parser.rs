// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// GLM-4.7 Tool Call Parser
// Format: <tool_call>function_name<arg_key>param1</arg_key><arg_value>value1</arg_value></tool_call>
// Reference: https://huggingface.co/zai-org/GLM-4.7/blob/main/chat_template.jinja

use regex::Regex;
use serde_json::Value;
use std::collections::HashMap;
use tracing::warn;
use uuid::Uuid;

use super::super::ToolDefinition;
use super::super::config::Glm47ParserConfig;
use super::OrderedArguments;
use super::parsed_value::{
    ParsedValue, normalize_decimal_spelling, parsed_json_literal, raw_number_literal,
};
use super::parser::coerce_integral_number;
use super::response::{CalledFunction, ToolCallResponse, ToolCallType};
pub(crate) use crate::tool_calling::arguments::schema::scope::{
    has_unsupported_schema_ref_scope, resolve_local_schema_ref,
};
use crate::tool_calling::arguments::schema::types::{SchemaType, categorize_type};
use crate::tool_calling::arguments::schema::{
    NativeText, SchemaFacts, schema_has_type, schema_permits_null,
};

/// Render a tool_call block snippet for logs. Bounded so a huge truncated
/// argument body doesn't blow up the log line; control chars are escaped
/// because raw newlines/tabs make the warning unreadable in grep/jq.
fn truncate_for_log(s: &str) -> String {
    const MAX: usize = 200;
    let mut out = String::with_capacity(MAX.min(s.len()) + 16);
    let mut bytes = 0usize;
    for ch in s.chars() {
        if bytes >= MAX {
            out.push('…');
            break;
        }
        match ch {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
        bytes += ch.len_utf8();
    }
    out
}

/// Check if a chunk contains the start of a GLM-4.7 tool call.
/// Format: <tool_call>function_name<arg_key>...</arg_key><arg_value>...</arg_value></tool_call>
pub fn detect_tool_call_start_glm47(chunk: &str, config: &Glm47ParserConfig) -> bool {
    let start_token = &config.tool_call_start;
    let arg_key_start = &config.arg_key_start;

    // Check if we have the complete start token
    if chunk.contains(start_token.as_str()) || chunk.contains(arg_key_start.as_str()) {
        return true;
    }

    // Check for partial match at the end of the chunk (for streaming)
    for i in 1..start_token.len() {
        if chunk.ends_with(&start_token[..i]) {
            return true;
        }
    }

    false
}

/// Find the end position of all consecutive GLM-4.7 tool calls.
/// When a model emits multiple parallel tool calls in one chunk
/// (e.g. `<tool_call>A</tool_call><tool_call>B</tool_call>`), this
/// function advances past every consecutive start→end pair so the
/// entire group is captured as a single jailed region.  Returns the
/// position after the last `</tool_call>` found, or the length of the
/// chunk when no end token is present.
pub fn find_tool_call_end_position_glm47(chunk: &str, config: &Glm47ParserConfig) -> usize {
    let start_token = &config.tool_call_start;
    let end_token = &config.tool_call_end;

    if !chunk.contains(start_token.as_str()) && chunk.contains(config.arg_key_start.as_str()) {
        return find_bare_glm47_tool_call_end_position(chunk, config).unwrap_or(chunk.len());
    }

    let Some(first_end) = chunk.find(end_token.as_str()) else {
        return chunk.len();
    };

    let mut cursor = first_end + end_token.len();

    loop {
        let rest = &chunk[cursor..];
        let trimmed = rest.trim_start();
        if !trimmed.starts_with(start_token.as_str()) {
            break;
        }
        let trim_offset = rest.len() - trimmed.len();
        let search_from = cursor + trim_offset + start_token.len();
        if let Some(end_pos) = chunk[search_from..].find(end_token.as_str()) {
            cursor = search_from + end_pos + end_token.len();
        } else {
            break;
        }
    }

    cursor
}

fn find_bare_glm47_tool_call_end_position(text: &str, config: &Glm47ParserConfig) -> Option<usize> {
    let marker_idx = first_orphan_glm47_marker_index(text, config)?;
    let before_marker = text[..marker_idx].trim_end();
    let function_name_start = before_marker
        .char_indices()
        .rev()
        .find(|(_, ch)| ch.is_whitespace())
        .map(|(idx, ch)| idx + ch.len_utf8())
        .unwrap_or(0);

    let candidate_name = before_marker[function_name_start..].trim();
    if candidate_name.is_empty()
        || !candidate_name
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.'))
    {
        return None;
    }

    let mut cursor = function_name_start;
    let mut last_complete_end = None;
    while cursor < text.len() {
        let rest = &text[cursor..];
        let trim_offset = rest.len() - rest.trim_start().len();
        let call_start = cursor + trim_offset;
        let tail = &text[call_start..];
        let Some(end_pos) = tail.find(config.tool_call_end.as_str()) else {
            break;
        };

        let call_end = call_start + end_pos + config.tool_call_end.len();
        cursor = consume_glm47_close_markers(text, call_end, config);
        last_complete_end = Some(cursor);

        if first_orphan_glm47_marker_index(&text[cursor..], config).is_none() {
            break;
        }
    }

    last_complete_end
}

/// Try to parse GLM-4.7 formatted tool calls from a message.
/// Format: <tool_call>function_name<arg_key>param1</arg_key><arg_value>value1</arg_value></tool_call>
/// Returns (parsed_tool_calls, normal_text_content)
pub fn try_tool_call_parse_glm47(
    message: &str,
    config: &Glm47ParserConfig,
    tools: Option<&[ToolDefinition]>,
) -> anyhow::Result<(Vec<ToolCallResponse>, Option<String>)> {
    let (normal_text, tool_calls) = extract_tool_calls(message, config, tools)?;

    let normal_content = if normal_text.is_empty() {
        Some("".to_string())
    } else {
        Some(normal_text)
    };

    Ok((tool_calls, normal_content))
}

/// Extract tool calls and normal text from message.
fn extract_tool_calls(
    text: &str,
    config: &Glm47ParserConfig,
    tools: Option<&[ToolDefinition]>,
) -> anyhow::Result<(String, Vec<ToolCallResponse>)> {
    let mut normal_parts = Vec::new();
    let mut calls = Vec::new();
    let mut cursor = 0;

    let start_token = &config.tool_call_start;
    let end_token = &config.tool_call_end;

    if !text.contains(start_token.as_str())
        && let Some(marker_idx) = first_orphan_glm47_marker_index(text, config)
    {
        if let Some((prefix, mut parsed_calls)) =
            recover_bare_glm47_calls(text, marker_idx, config, tools)?
        {
            let recovered_calls = parsed_calls.len();
            warn!(
                why = "bare_body_recovery",
                recovered_calls,
                recovered_bytes = text.len() - prefix.len(),
                kept_prefix_bytes = prefix.len(),
                "GLM-4.7 parser recovered complete bare call body/bodies without <tool_call> start"
            );
            calls.append(&mut parsed_calls);
            return Ok((prefix, calls));
        }
        warn!(
            why = "GLM-4.7 tool-call marker found without <tool_call> start; dropping orphan marker tail so wire tags do not leak into normal_text",
            dropped_block = %truncate_for_log(&text[marker_idx..]),
            "GLM-4.7 parser dropping orphan tool-call marker tail"
        );
        return Ok((orphan_glm47_prefix(text, marker_idx), calls));
    }

    while cursor < text.len() {
        // Find next tool call start
        if let Some(start_pos) = text[cursor..].find(start_token.as_str()) {
            let abs_start = cursor + start_pos;
            let gap = &text[cursor..abs_start];
            if let Some((prefix, mut parsed_calls)) =
                recover_bare_glm47_calls_in_span(gap, config, tools)?
            {
                if calls.is_empty() {
                    normal_parts.push(prefix);
                }
                calls.append(&mut parsed_calls);
            } else if calls.is_empty() {
                if let Some(marker_idx) = first_orphan_glm47_marker_index(gap, config) {
                    normal_parts.push(orphan_glm47_prefix(gap, marker_idx));
                } else {
                    normal_parts.push(gap.to_string());
                }
            }

            // Only surface normal text that precedes the first parsed call.
            // Text after any </tool_call> is not response content; matches the
            // convention ported into the generic XML parser by PR #9350 and
            // vLLM's glm47_moe_tool_parser.

            // Find the corresponding end token
            if let Some(end_pos) = text[abs_start..].find(end_token.as_str()) {
                let abs_end = abs_start + end_pos + end_token.len();
                let block = &text[abs_start..abs_end];

                // Parse this tool call block. Unparseable blocks (malformed
                // <tool_call>...</tool_call> markup the parser can't extract)
                // are dropped — emitting the raw markup as normal_text leaks
                // wire tags downstream. vLLM and SGLang both drop on this
                // path; aligning Dynamo to that contract.
                match parse_tool_call_block(block, config, tools) {
                    Ok(parsed_call) => calls.push(parsed_call),
                    Err(e) => {
                        warn!(
                            reason = %e,
                            why = "block has open + close fence but content failed to parse \
                                   as a GLM-4.7 tool call (e.g. empty function name, \
                                   missing <arg_key>, malformed args); dropping to avoid \
                                   leaking wire tags through normal_text",
                            dropped_block = %truncate_for_log(block),
                            "GLM-4.7 parser dropping unparseable tool_call block"
                        );
                    }
                }

                cursor = abs_end;
            } else {
                // Recovery: outer </tool_call> absent (max_tokens / EOS
                // truncation). Gated on `allow_eof_recovery` so streaming
                // early-exit doesn't fire mid-stream. Also requires an
                // `<arg_key>` opener in the trailing slice as the structural
                // signal that a real tool call was emitted.
                let block = &text[abs_start..];
                let arg_key_start = &config.arg_key_start;
                if config.allow_eof_recovery && block.contains(arg_key_start.as_str()) {
                    match parse_tool_call_block(block, config, tools) {
                        Ok(parsed_call) => {
                            calls.push(parsed_call);
                            cursor = text.len();
                            continue;
                        }
                        Err(e) => {
                            warn!(
                                reason = %e,
                                why = "EOF recovery enabled and <arg_key> opener present, \
                                       but parse_tool_call_block failed on the truncated \
                                       tail; dropping to avoid leaking wire tags through \
                                       normal_text",
                                dropped_block = %truncate_for_log(block),
                                "GLM-4.7 parser dropping truncated tool_call block (recovery attempt failed)"
                            );
                        }
                    }
                } else {
                    // Either recovery disabled (production default for GLM-4.7)
                    // or no <arg_key> in the tail (so this is plausibly not a
                    // real tool call at all, just a stray <tool_call> token).
                    let reason = if !config.allow_eof_recovery {
                        "allow_eof_recovery=false (production default for GLM-4.7 to match \
                         vLLM/SGLang on truncated tool calls)"
                    } else {
                        "no <arg_key> in the tail after the <tool_call> start fence, so the \
                         block does not look like a structurally-real GLM-4.7 tool call"
                    };
                    warn!(
                        why = %reason,
                        dropped_block = %truncate_for_log(block),
                        "GLM-4.7 parser dropping truncated tool_call block (no end fence)"
                    );
                }
                // Drop the truncated/unrecoverable tail. Emitting the raw
                // <tool_call>...<arg_key>...<arg_value>... prefix as
                // normal_text would leak wire tags into message.content; vLLM
                // strips the same way on truncation.
                break;
            }
        } else {
            // No more tool calls
            let gap = &text[cursor..];
            if let Some((prefix, mut parsed_calls)) =
                recover_bare_glm47_calls_in_span(gap, config, tools)?
            {
                if calls.is_empty() {
                    normal_parts.push(prefix);
                }
                calls.append(&mut parsed_calls);
            } else if calls.is_empty() {
                if let Some(marker_idx) = first_orphan_glm47_marker_index(gap, config) {
                    normal_parts.push(orphan_glm47_prefix(gap, marker_idx));
                } else {
                    normal_parts.push(gap.to_string());
                }
            }
            break;
        }
    }

    let normal_text = normal_parts.join("");
    let normal_text = if calls.is_empty() {
        normal_text.trim().to_string()
    } else {
        normal_text
    };
    Ok((normal_text, calls))
}

fn recover_bare_glm47_calls_in_span(
    span: &str,
    config: &Glm47ParserConfig,
    tools: Option<&[ToolDefinition]>,
) -> anyhow::Result<Option<(String, Vec<ToolCallResponse>)>> {
    let Some(marker_idx) = first_orphan_glm47_marker_index(span, config) else {
        return Ok(None);
    };
    let recovered = recover_bare_glm47_calls(span, marker_idx, config, tools)?;
    if let Some((prefix, parsed_calls)) = recovered {
        let recovered_calls = parsed_calls.len();
        warn!(
            why = "bare_body_gap_recovery",
            recovered_calls,
            recovered_bytes = span.len() - prefix.len(),
            kept_prefix_bytes = prefix.len(),
            "GLM-4.7 parser recovered complete bare call body/bodies before a later <tool_call>"
        );
        return Ok(Some((prefix, parsed_calls)));
    }
    Ok(None)
}

fn first_orphan_glm47_marker_index(text: &str, config: &Glm47ParserConfig) -> Option<usize> {
    [
        config.tool_call_end.as_str(),
        config.arg_key_start.as_str(),
        config.arg_key_end.as_str(),
        config.arg_value_start.as_str(),
        config.arg_value_end.as_str(),
    ]
    .into_iter()
    .filter_map(|marker| text.find(marker))
    .min()
}

fn orphan_glm47_prefix(text: &str, marker_idx: usize) -> String {
    let prefix = text[..marker_idx].trim_end();
    let token_start = prefix
        .char_indices()
        .rev()
        .find(|(_, ch)| ch.is_whitespace())
        .map(|(idx, ch)| idx + ch.len_utf8())
        .unwrap_or(0);
    let tail = &prefix[token_start..];
    if !tail.is_empty()
        && tail
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.'))
    {
        prefix[..token_start].trim().to_string()
    } else {
        prefix.trim().to_string()
    }
}

fn recover_bare_glm47_calls(
    text: &str,
    marker_idx: usize,
    config: &Glm47ParserConfig,
    tools: Option<&[ToolDefinition]>,
) -> anyhow::Result<Option<(String, Vec<ToolCallResponse>)>> {
    if !text[marker_idx..].contains(config.tool_call_end.as_str()) {
        return Ok(None);
    }

    let before_marker = text[..marker_idx].trim_end();
    let function_name_start = before_marker
        .char_indices()
        .rev()
        .find(|(_, ch)| ch.is_whitespace())
        .map(|(idx, ch)| idx + ch.len_utf8())
        .unwrap_or(0);

    let candidate_name = before_marker[function_name_start..].trim();
    if candidate_name.is_empty()
        || !candidate_name
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.'))
    {
        return Ok(None);
    }

    let prefix = text[..function_name_start].to_string();
    let mut cursor = function_name_start;
    let mut calls = Vec::new();

    while cursor < text.len() {
        let rest = &text[cursor..];
        let trim_offset = rest.len() - rest.trim_start().len();
        cursor += trim_offset;

        let tail = &text[cursor..];
        let Some(end_pos) = tail.find(config.tool_call_end.as_str()) else {
            break;
        };
        let call_end = cursor + end_pos + config.tool_call_end.len();
        let wrapped = format!("{}{}", config.tool_call_start, &text[cursor..call_end]);
        calls.push(parse_tool_call_block(&wrapped, config, tools)?);
        cursor = call_end;

        if is_glm47_close_marker_spam(&text[cursor..], config) {
            warn!(
                why = "orphan_close_marker_spam",
                dropped_block = %truncate_for_log(&text[cursor..]),
                "GLM-4.7 parser dropping orphan close-marker spam after recovered bare call"
            );
            break;
        }

        if first_orphan_glm47_marker_index(&text[cursor..], config).is_none() {
            break;
        }
    }

    if calls.is_empty() {
        return Ok(None);
    }
    Ok(Some((prefix, calls)))
}

fn is_glm47_close_marker_spam(text: &str, config: &Glm47ParserConfig) -> bool {
    let mut rest = text.trim_start();
    let mut saw_close = false;
    while let Some(after_close) = rest.strip_prefix(config.tool_call_end.as_str()) {
        saw_close = true;
        rest = after_close.trim_start();
    }
    saw_close && rest.is_empty()
}

fn consume_glm47_close_markers(text: &str, mut cursor: usize, config: &Glm47ParserConfig) -> usize {
    loop {
        let rest = &text[cursor..];
        let trim_offset = rest.len() - rest.trim_start().len();
        let close_start = cursor + trim_offset;
        if !text[close_start..].starts_with(config.tool_call_end.as_str()) {
            return cursor;
        }
        cursor = close_start + config.tool_call_end.len();
    }
}

/// Coerce a raw string value using the tool's parameter schema.
/// Falls back to string if no schema is available or the type is unrecognized.
fn coerce_value(raw: &str, schema_type: Option<&str>) -> ParsedValue {
    let trimmed = raw.trim();

    // A `string` parameter is delivered verbatim: the model's text may
    // legitimately look like JSON (an object, array, or quoted text), and
    // parsing it would change its type behind the schema's back.
    if matches!(schema_type, Some("string")) {
        return Value::String(raw.to_string()).into();
    }

    // If the value already looks like JSON (object, array, or quoted string), parse it directly
    if (trimmed.starts_with('{') || trimmed.starts_with('[') || trimmed.starts_with('"'))
        && let Some(value) = parsed_json_literal(trimmed)
    {
        return value;
    }

    // Use schema type hints for coercion when available
    match schema_type {
        Some("integer") | Some("int") => {
            if let Some(value) = coerce_integral_number(trimmed) {
                return value;
            }
        }
        Some("number" | "float" | "double")
            if matches!(
                trimmed.as_bytes().first(),
                Some(b'+' | b'-' | b'.' | b'0'..=b'9')
            ) =>
        {
            if let Some(value) = coerce_integral_number(trimmed) {
                return value;
            }
            if let Some(value) =
                raw_number_literal(trimmed).or_else(|| normalize_decimal_spelling(trimmed))
            {
                return value;
            }
        }
        Some("boolean") | Some("bool") => match trimmed.to_lowercase().as_str() {
            "true" | "1" | "yes" => return Value::Bool(true).into(),
            "false" | "0" | "no" => return Value::Bool(false).into(),
            _ => {}
        },
        Some("array") => {
            // Try JSON parse first, then fall back to comma-separated splitting
            if let Ok(v) = serde_json::from_str::<Value>(trimmed)
                && v.is_array()
            {
                return v.into();
            }
            let items: Vec<Value> = trimmed
                .split(',')
                .map(|s| Value::String(s.trim().to_string()))
                .collect();
            return Value::Array(items).into();
        }
        Some("null") if trimmed == "null" || trimmed == "None" || trimmed.is_empty() => {
            return Value::Null.into();
        }
        _ => {}
    }

    Value::String(raw.to_string()).into()
}

/// Look up the JSON Schema type for a parameter by name from a tool's parameter schema.
fn get_param_schema_type<'a>(
    tools: Option<&'a [ToolDefinition]>,
    function_name: &str,
    param_name: &str,
    raw: &str,
) -> Option<&'a str> {
    let tool = tools?.iter().find(|t| t.name == function_name)?;
    let schema = tool.parameters.as_ref()?;
    let props = schema.get("properties")?;
    let param = props.get(param_name)?;
    // A bare null needs its own proof, including for otherwise untyped properties.
    if raw.trim() == "null" {
        return Some(if schema_permits_null(param, schema) {
            "null"
        } else {
            "string"
        });
    }
    match SchemaFacts::new(schema).native_text_type(param, raw) {
        Some(NativeText::Json(kind)) => return Some(kind),
        Some(NativeText::String) => return Some("string"),
        None => {}
    }
    let has_type = |kind| {
        let integral = categorize_type(kind) == Some(SchemaType::Number)
            && coerce_integral_number(raw.trim()).is_some();
        schema_has_type(schema, param, kind, raw, integral)
    };
    if let Some(declared) = param.get("type").and_then(Value::as_str) {
        let category = categorize_type(declared);
        // A string alias such as `str` or `enum` is typed as `string`.
        let schema_type = if category == Some(SchemaType::String) {
            "string"
        } else {
            declared
        };
        if category.is_none() || has_type(schema_type) {
            return Some(schema_type);
        }
    }
    // Select a scalar hint from a union using the JSON value, not branch order.
    let trimmed = raw.trim();
    if !matches!(
        trimmed.as_bytes().first(),
        Some(b'n' | b't' | b'f' | b'-' | b'0'..=b'9')
    ) {
        return None;
    }
    // Preserve the integer coercer's arbitrary-length path before Value's numeric limit.
    let candidates: &[&str] = if coerce_integral_number(trimmed).is_some() {
        &["integer", "number"]
    } else {
        match parsed_json_literal(trimmed)? {
            ParsedValue::Json(Value::Null) => &["null"],
            ParsedValue::Json(Value::Bool(_)) => &["boolean"],
            ParsedValue::RawNumber(_) => &["number"],
            _ => &[],
        }
    };
    candidates
        .iter()
        .copied()
        .find(|candidate| has_type(candidate))
}

/// Parse a single GLM-4.7 tool call block
/// Format: <tool_call>function_name<arg_key>key1</arg_key><arg_value>value1</arg_value>...</tool_call>
fn parse_tool_call_block(
    block: &str,
    config: &Glm47ParserConfig,
    tools: Option<&[ToolDefinition]>,
) -> anyhow::Result<ToolCallResponse> {
    // Remove the outer <tool_call> tags
    let start_token = &config.tool_call_start;
    let end_token = &config.tool_call_end;

    // Strip the outer start token. The end token is optional so we can
    // recover from max_tokens / EOS truncation that drops `</tool_call>`.
    let after_start = block
        .strip_prefix(start_token.as_str())
        .ok_or_else(|| anyhow::anyhow!("Invalid tool call block format"))?;
    let content = after_start
        .strip_suffix(end_token.as_str())
        .unwrap_or(after_start);

    let arg_key_start = &config.arg_key_start;
    let header_end = content
        .find(arg_key_start.as_str())
        .unwrap_or(content.len());
    // A second opener before any argument supersedes an unfinished header.
    let content = content[..header_end]
        .rfind(start_token.as_str())
        .map_or(content, |at| &content[at + start_token.len()..]);
    let args_start = content
        .find(arg_key_start.as_str())
        .unwrap_or(content.len());
    let function_name = content[..args_start].trim().to_string();

    if function_name.is_empty() {
        anyhow::bail!("Empty function name in tool call");
    }

    // Parse key-value pairs, keeping the order the model emitted them in.
    let mut arguments: Vec<(String, ParsedValue)> = Vec::new();
    let mut argument_indices: HashMap<&str, usize> = HashMap::new();
    let args_section = &content[args_start..];

    // Build regex patterns
    let arg_key_start_escaped = regex::escape(&config.arg_key_start);
    let arg_key_end_escaped = regex::escape(&config.arg_key_end);
    let arg_value_start_escaped = regex::escape(&config.arg_value_start);
    let arg_value_end_escaped = regex::escape(&config.arg_value_end);

    // Pattern to match: <arg_key>key</arg_key><arg_value>value</arg_value>
    // (?s) enables dotall mode so (.*?) matches across newlines — required
    // because models often emit multi-line content in arg values.
    let pattern = format!(
        r"(?s){}([^<]+){}\s*{}(.*?){}",
        arg_key_start_escaped, arg_key_end_escaped, arg_value_start_escaped, arg_value_end_escaped
    );

    let regex = Regex::new(&pattern)?;

    for cap in regex.captures_iter(args_section) {
        let key = cap.get(1).map(|m| m.as_str().trim()).unwrap_or("");
        let raw_value = cap.get(2).map(|m| m.as_str()).unwrap_or("");

        if !key.is_empty() {
            // Look up the expected type from the tool's parameter schema
            let schema_type = get_param_schema_type(tools, &function_name, key, raw_value);
            let json_value = coerce_value(raw_value, schema_type);

            match argument_indices.get(key).copied() {
                Some(index) => arguments[index].1 = json_value,
                None => {
                    argument_indices.insert(key, arguments.len());
                    arguments.push((key.to_string(), json_value));
                }
            }
        }
    }

    // Preserve unknown calls; executors must authorize names against request-scoped tools.
    if let Some(tools_list) = tools
        && !tools_list.iter().any(|t| t.name == function_name)
    {
        warn!(
            function = %function_name,
            why = "tool_not_in_request_tool_list",
            "GLM-4.7 tool call references a function not in the request's tools list; passing it through"
        );
    }

    Ok(ToolCallResponse {
        id: Uuid::new_v4().to_string(),
        tp: ToolCallType::Function,
        function: CalledFunction {
            name: function_name,
            arguments: serde_json::to_string(&OrderedArguments(&arguments))?,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_openers_recover_only_within_the_function_header() {
        let config = Glm47ParserConfig::default();
        let value = "café <tool_call> is argument data";
        for prefix in ["", "\" marker before <tool_call>"] {
            let block = format!(
                "<tool_call>{prefix} 外部.lookup-v2 <arg_key>cmd</arg_key><arg_value>{value}</arg_value></tool_call>"
            );
            let call = parse_tool_call_block(&block, &config, Some(&[])).unwrap();
            assert_eq!(call.function.name, "外部.lookup-v2");
            assert_eq!(
                serde_json::from_str::<Value>(&call.function.arguments).unwrap(),
                serde_json::json!({"cmd": value})
            );
        }
    }

    fn get_test_config() -> Glm47ParserConfig {
        Glm47ParserConfig::default()
    }

    fn parse_schema_value(parameter: Value, raw: &str) -> Value {
        let tools = vec![ToolDefinition {
            name: "probe".into(),
            parameters: Some(serde_json::json!({
                "type": "object", "properties": {"value": parameter}
            })),
            strict: None,
        }];
        let wire = format!(
            "<tool_call>probe<arg_key>value</arg_key><arg_value>{raw}</arg_value></tool_call>"
        );
        let (calls, _) =
            try_tool_call_parse_glm47(&wire, &get_test_config(), Some(&tools)).unwrap();
        assert_eq!(calls.len(), 1);
        let arguments: Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        arguments["value"].clone()
    }

    #[test]
    fn string_constant_unions_select_matching_values() {
        for keyword in ["anyOf", "oneOf"] {
            for reverse in [false, true] {
                for (kind, raw, expected) in [
                    ("integer", "42", serde_json::json!(42)),
                    ("integer", "-7", serde_json::json!(-7)),
                    ("number", "3.5", serde_json::json!(3.5)),
                    ("boolean", "true", serde_json::json!(true)),
                    ("object", "{\"x\":1}", serde_json::json!({"x": 1})),
                    ("array", "[1,2]", serde_json::json!([1, 2])),
                    ("null", "null", serde_json::json!(null)),
                ] {
                    let mut branches = vec![
                        serde_json::json!({"const": "auto"}),
                        serde_json::json!({"type": kind}),
                    ];
                    if reverse {
                        branches.reverse();
                    }
                    let parameter = serde_json::json!({keyword: branches});
                    assert_eq!(
                        parse_schema_value(parameter.clone(), raw),
                        expected,
                        "{keyword}, reverse={reverse}, kind={kind}, raw={raw}"
                    );
                    assert_eq!(
                        parse_schema_value(parameter, "auto"),
                        serde_json::json!("auto"),
                        "{keyword}, reverse={reverse}, kind={kind}, string branch"
                    );
                }
            }
        }
    }

    #[test]
    fn string_constants_preserve_literal_text() {
        for raw in [
            "auto",
            "\"hello\"",
            "{\"x\":1}",
            "[1,2]",
            "42",
            "\n42\t",
            "null",
        ] {
            for parameter in [
                serde_json::json!({"const": raw}),
                serde_json::json!({"anyOf": [{"const": raw}, {"type": "integer"}]}),
                serde_json::json!({"allOf": [{"const": raw}, {"minLength": 1}]}),
            ] {
                // Text that is a JSON integer takes the admitted integer branch.
                let expected = if parameter.get("anyOf").is_some() && raw.trim() == "42" {
                    serde_json::json!(42)
                } else {
                    serde_json::json!(raw)
                };
                assert_eq!(
                    parse_schema_value(parameter.clone(), raw),
                    expected,
                    "schema={parameter}, raw={raw:?}"
                );
            }
        }
    }

    #[test]
    fn string_constant_hints_follow_refs_and_intersect_constraints() {
        let schema = serde_json::json!({
            "$defs": {
                "Literal": {"const": "\"hello\""},
                "Alias": {"$ref": "#/$defs/Literal"},
                "a/b~c": {"const": "\"hello\""},
                "Integer": {"type": "integer"},
                "Choice": {"anyOf": [{"const": "auto"}, {"type": "integer"}]}
            }
        });
        for (parameter, raw, expected) in [
            (
                serde_json::json!({"$ref": "#/$defs/Alias"}),
                "\"hello\"",
                true,
            ),
            (
                serde_json::json!({"$ref": "#/$defs/a~1b~0c"}),
                "\"hello\"",
                true,
            ),
            (
                serde_json::json!({"$ref": "#/$defs/Alias", "type": "integer"}),
                "\"hello\"",
                false,
            ),
            (
                serde_json::json!({"$ref": "#/$defs/Integer", "const": "42"}),
                "42",
                false,
            ),
            (
                serde_json::json!({"type": "integer", "const": "42"}),
                "42",
                false,
            ),
            (
                serde_json::json!({"allOf": [{"const": "42"}, {"type": "integer"}]}),
                "42",
                false,
            ),
            (
                serde_json::json!({"allOf": [{"$ref": "#/$defs/Literal"}, {"type": "string"}]}),
                "\"hello\"",
                true,
            ),
            (
                serde_json::json!({"allOf": [{"$ref": "#/$defs/Choice"}, {"minimum": 0}]}),
                "42",
                false,
            ),
            (serde_json::json!({"$ref": "#/$defs/Choice"}), "auto", true),
            (serde_json::json!({"$ref": "#/$defs/Choice"}), "42", false),
            // Preserve the raw text when the schema types no other reading.
            (serde_json::json!({"const": "42"}), "42", true),
            (serde_json::json!({"const": "42"}), " 42 ", true),
        ] {
            assert_eq!(
                SchemaFacts::new(&schema).native_text_type(&parameter, raw)
                    == Some(NativeText::String),
                expected,
                "schema={parameter}, raw={raw:?}"
            );
        }
    }

    #[test]
    fn ambiguous_text_prefers_admitted_json_values() {
        for (parameter, raw, expected) in [
            (
                serde_json::json!({"anyOf": [{"type": "string"}, {"type": "integer"}]}),
                "42",
                serde_json::json!(42),
            ),
            (
                serde_json::json!({"anyOf": [{"const": "42"}, {"type": "integer"}]}),
                "42",
                serde_json::json!(42),
            ),
            (
                serde_json::json!({"anyOf": [{"const": "{\"x\":1}"}, {"type": "object"}]}),
                "{\"x\":1}",
                serde_json::json!({"x": 1}),
            ),
            // Not JSON integers, so the string branch keeps the exact text.
            (
                serde_json::json!({"type": ["string", "integer"]}),
                "007",
                serde_json::json!("007"),
            ),
            (
                serde_json::json!({"type": ["string", "integer"]}),
                "1e3",
                serde_json::json!("1e3"),
            ),
            // The value must satisfy the literals, not only their types.
            (
                serde_json::json!({"anyOf": [{"enum": [1, 2]}, {"type": "string"}]}),
                "3",
                serde_json::json!("3"),
            ),
            (
                serde_json::json!({"anyOf": [{"type": "string", "enum": ["auto"]}, {"type": "integer"}]}),
                "42",
                serde_json::json!(42),
            ),
            (
                serde_json::json!({"enum": [1, "a"]}),
                "1",
                serde_json::json!(1),
            ),
            // Integer literals compare exactly, not through f64.
            (
                serde_json::json!({"anyOf": [{"const": 9007199254740993_u64}, {"type": "string"}]}),
                "9007199254740992",
                serde_json::json!("9007199254740992"),
            ),
            (
                serde_json::json!({"anyOf": [{"const": "null"}, {"type": "null"}]}),
                "null",
                serde_json::json!(null),
            ),
            (
                serde_json::json!({"const": "null"}),
                "null",
                serde_json::json!("null"),
            ),
            (
                serde_json::json!({"type": ["string", "null"], "const": "null"}),
                "null",
                serde_json::json!("null"),
            ),
            (
                serde_json::json!({"type": "string", "enum": ["\"hello\""]}),
                "\"hello\"",
                serde_json::json!("\"hello\""),
            ),
            // Fall back to text when a constraint rejects the JSON value.
            (
                serde_json::json!({"oneOf": [{"type": ["string", "integer"]}, {"type": "integer"}]}),
                "42",
                serde_json::json!("42"),
            ),
            (
                serde_json::json!({"type": ["string", "integer"], "not": {"const": 42}}),
                "42",
                serde_json::json!("42"),
            ),
            (
                serde_json::json!({"anyOf": [{"const": 9007199254740992.0}, {"type": "string"}]}),
                "9007199254740993",
                serde_json::json!("9007199254740993"),
            ),
            (
                serde_json::json!({"type": ["string", "integer"], "minimum": 100}),
                "42",
                serde_json::json!("42"),
            ),
        ] {
            assert_eq!(
                parse_schema_value(parameter.clone(), raw),
                expected,
                "schema={parameter}, raw={raw:?}"
            );
        }
    }

    #[test]
    fn json_wins_only_when_its_fit_is_proven() {
        use serde_json::json;

        let integer = json!({"type": ["string", "integer"]});
        for (parameter, raw, expected) in [
            (
                json!({"oneOf": [integer, {"const": 42}]}),
                "42",
                json!("42"),
            ),
            (
                json!({"oneOf": [{"const": "auto"}, {"type": "integer"}]}),
                "42",
                json!(42),
            ),
            (
                json!({"type": ["string", "integer"], "not": {"enum": [42]}}),
                "42",
                json!("42"),
            ),
            (
                json!({"type": ["string", "integer"], "not": {"const": 7}}),
                "42",
                json!(42),
            ),
            (
                json!({"type": ["string", "integer"], "minimum": 0}),
                "42",
                json!(42),
            ),
            (
                json!({"type": ["string", "integer"], "minimum": 0}),
                "-5",
                json!("-5"),
            ),
            (
                json!({"type": ["string", "integer"], "minimum": 42, "exclusiveMinimum": true}),
                "42",
                json!("42"),
            ),
            (
                json!({"type": ["string", "integer"], "exclusiveMaximum": 42.5}),
                "42",
                json!(42),
            ),
            (
                json!({"type": ["string", "integer"], "multipleOf": 7}),
                "42",
                json!(42),
            ),
            (
                json!({"type": ["string", "number"], "multipleOf": 0.1}),
                "42",
                json!("42"),
            ),
            (
                json!({"type": ["string", "integer"], "maximum": 9007199254740992.0}),
                "9007199254740993",
                json!("9007199254740993"),
            ),
            (
                json!({"anyOf": [{"const": {"n": 9007199254740992.0}}, {"type": "string"}]}),
                r#"{"n":9007199254740993}"#,
                json!(r#"{"n":9007199254740993}"#),
            ),
            (
                json!({"type": ["string", "integer"], "$ref": "#/$defs/Missing"}),
                "42",
                json!("42"),
            ),
            (
                json!({"type": ["string", "object"], "properties": {"x": {"type": "integer"}}}),
                r#"{"x":1}"#,
                json!(r#"{"x":1}"#),
            ),
        ] {
            assert_eq!(
                parse_schema_value(parameter.clone(), raw),
                expected,
                "{parameter} {raw:?}"
            );
        }
    }

    #[test]
    fn an_unfinished_walk_leaves_json_unproven() {
        use serde_json::json;

        let mut negated = json!({"const": 42});
        // The enum stops the type-only walk before it reaches the depth limit.
        for _ in 0..65 {
            negated = json!({"enum": [42, "42"], "not": negated});
        }
        let parameter = json!({"type": ["string", "integer"], "not": negated});
        assert_eq!(parse_schema_value(parameter, "42"), json!("42"));
    }

    #[test]
    fn inline_unions_preserve_string_hints_within_node_budget() {
        let mut parameter = serde_json::json!({"type": "string"});
        for keyword in ["anyOf", "oneOf", "allOf"].into_iter().cycle().take(16) {
            parameter = serde_json::json!({keyword: [parameter]});
        }
        let tools = vec![ToolDefinition {
            name: "set_label".into(),
            parameters: Some(null_ref_parameters(parameter)),
            strict: None,
        }];
        let wire = "<tool_call>set_label<arg_key>label</arg_key><arg_value>{\"x\":1}</arg_value></tool_call>";
        let (calls, _) = try_tool_call_parse_glm47(wire, &get_test_config(), Some(&tools)).unwrap();
        let arguments: Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(arguments["label"], serde_json::json!("{\"x\":1}"));
    }

    #[test]
    fn type_hints_bound_reference_depth() {
        for (references, expected) in [(16, serde_json::json!(42)), (17, serde_json::json!("42"))] {
            let mut definitions = serde_json::Map::new();
            for index in 0..references {
                definitions.insert(
                    format!("step_{index}"),
                    if index + 1 == references {
                        serde_json::json!({"type": "integer"})
                    } else {
                        serde_json::json!({"$ref": format!("#/$defs/step_{}", index + 1)})
                    },
                );
            }
            let tools = vec![ToolDefinition {
                name: "set_label".into(),
                parameters: Some(serde_json::json!({
                    "type": "object", "properties": {"label": {"$ref": "#/$defs/step_0"}},
                    "$defs": definitions
                })),
                strict: None,
            }];
            let wire =
                "<tool_call>set_label<arg_key>label</arg_key><arg_value>42</arg_value></tool_call>";
            let (calls, _) =
                try_tool_call_parse_glm47(wire, &get_test_config(), Some(&tools)).unwrap();
            let arguments: Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
            assert_eq!(arguments["label"], expected, "{references} references");
        }
    }

    #[test]
    fn string_type_aliases_keep_native_text() {
        for alias in [
            serde_json::json!({"type": "str"}),
            serde_json::json!({"type": "text"}),
            serde_json::json!({"type": "String"}),
            serde_json::json!({"type": "enum", "enum": ["plain", "x"]}),
        ] {
            for raw in [r#"{"a":1}"#, "[1,2]", r#""quoted""#] {
                assert_eq!(
                    parse_schema_value(alias.clone(), raw),
                    serde_json::json!(raw),
                    "{alias} {raw}"
                );
            }
        }
        for raw in ["007", "1e3"] {
            assert_eq!(
                parse_schema_value(serde_json::json!({"type": ["str", "int"]}), raw),
                serde_json::json!(raw)
            );
        }
    }

    #[test]
    fn wide_unions_type_within_one_walk_budget() {
        let mut branches: Vec<Value> = (0..600)
            .map(|index| serde_json::json!({"const": format!("c{index}")}))
            .collect();
        branches.push(serde_json::json!({"type": "integer"}));
        let parameter = serde_json::json!({"anyOf": branches});
        assert_eq!(
            parse_schema_value(parameter.clone(), "42"),
            serde_json::json!(42)
        );
        assert_eq!(parse_schema_value(parameter, "c7"), serde_json::json!("c7"));
    }

    #[test]
    fn branching_references_exhaust_the_work_budget() {
        // Each level doubles the work without increasing reference depth proportionally.
        let mut definitions = serde_json::Map::new();
        for level in 0..24 {
            let next = serde_json::json!({"$ref": format!("#/$defs/L{}", level + 1)});
            definitions.insert(
                format!("L{level}"),
                serde_json::json!({"anyOf": [next.clone(), next]}),
            );
        }
        definitions.insert("L24".into(), serde_json::json!({"type": "integer"}));
        let schema = serde_json::json!({
            "$defs": definitions,
            "properties": {"value": {"$ref": "#/$defs/L0"}}
        });
        // The integer leaf would admit 42, so None shows the walk ran out of budget.
        assert_eq!(
            SchemaFacts::new(&schema).native_text_type(&schema["properties"]["value"], "42"),
            None
        );

        let tools = vec![ToolDefinition {
            name: "probe".into(),
            parameters: Some(schema),
            strict: None,
        }];
        let wire = "<tool_call>probe<arg_key>value</arg_key><arg_value>42</arg_value></tool_call>";
        let (calls, _) = try_tool_call_parse_glm47(wire, &get_test_config(), Some(&tools)).unwrap();
        let arguments: Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(arguments["value"], serde_json::json!("42"));
    }

    #[test]
    fn referenced_types_intersect_siblings_and_bound_cycles() {
        let schema = serde_json::json!({
            "$defs": {
                "Scalar": {"type": ["string", "integer"]},
                "postal code": {"type": "integer"},
                "café+": {"type": "integer"},
                "a/b~c": {"type": "integer"},
                "Text": {"type": "string"},
                "Nullable": {"type": ["string", "null"]},
                "Numbers": {"type": ["integer", "number"]},
                "NumbersReverse": {"type": ["number", "integer"]},
                "NumberOrBoolean": {"anyOf": [{"type": "number"}, {"type": "boolean"}]},
                "Alias": {"$ref": "#/$defs/postal%20code"},
                "Scoped": {
                    "$id": "https://example.com/scoped",
                    "$defs": {"postal code": {"type": "string"}},
                    "$ref": "#/$defs/postal%20code"
                },
                "NumericScope": {
                    "$id": "numeric",
                    "$defs": {"Scalar": {"type": "integer"}},
                    "anyOf": [{"type": "string"}, {"$ref": "#/$defs/Scalar"}]
                },
                "Dynamic": {"$dynamicRef": "#/$defs/postal%20code"},
                "Recursive": {"$recursiveRef": "#"},
                "Loop": {"$ref": "#/$defs/Loop"}
            },
            "properties": {
                "narrow": {"$ref": "#/$defs/Scalar", "type": "integer"},
                "encoded": {"$ref": "#/$defs/postal%20code"},
                "utf8": {"$ref": "#/$defs/caf%c3%a9+"},
                "invalid_utf8": {"$ref": "#/$defs/%FF"},
                "incomplete": {"$ref": "#/$defs/%2"},
                "invalid_hex": {"$ref": "#/$defs/%GG"},
                "escaped": {"$ref": "#/$defs/a%7E1b%7E0c"},
                "cycle": {"$ref": "#/$defs/Loop"},
                "typed_cycle": {"$ref": "#/$defs/Loop", "type": "integer"},
                "payload": {"$ref": "#/$defs/Text"},
                "nullable": {"$ref": "#/$defs/Nullable"},
                "literal_null": {"$ref": "#/$defs/Text"},
                "integer_first": {"$ref": "#/$defs/Numbers"},
                "number_first": {"$ref": "#/$defs/NumbersReverse"},
                "bool_union": {"$ref": "#/$defs/NumberOrBoolean"},
                "allof_narrow": {"$ref": "#/$defs/Scalar", "allOf": [{"type": "integer"}]},
                "chain": {"$ref": "#/$defs/Alias"},
                "scoped": {"$ref": "#/$defs/Scoped"},
                "scoped_by_pointer": {"$ref": "#/$defs/NumericScope"},
                "scoped_by_id": {"$ref": "numeric#/$defs/Scalar"},
                "dynamic": {"$ref": "#/$defs/Dynamic"},
                "recursive": {"$ref": "#/$defs/Recursive"}
            }
        });
        for (field, raw, expected) in [
            ("narrow", "42", serde_json::json!(42)),
            ("encoded", "42", serde_json::json!(42)),
            ("utf8", "42", serde_json::json!(42)),
            ("invalid_utf8", "42", serde_json::json!("42")),
            ("incomplete", "42", serde_json::json!("42")),
            ("invalid_hex", "42", serde_json::json!("42")),
            ("escaped", "42", serde_json::json!(42)),
            ("cycle", "42", serde_json::json!("42")),
            ("typed_cycle", "42", serde_json::json!(42)),
            ("payload", "{\"x\":1}", serde_json::json!("{\"x\":1}")),
            ("nullable", "null", serde_json::json!(null)),
            ("literal_null", "null", serde_json::json!("null")),
            ("integer_first", "3.5", serde_json::json!(3.5)),
            ("number_first", "42", serde_json::json!(42)),
            ("bool_union", "true", serde_json::json!(true)),
            ("allof_narrow", "42", serde_json::json!(42)),
            ("chain", "42", serde_json::json!(42)),
            ("scoped", "42", serde_json::json!("42")),
            ("scoped_by_pointer", "42", serde_json::json!(42)),
            ("scoped_by_id", "42", serde_json::json!(42)),
            ("dynamic", "42", serde_json::json!("42")),
            ("recursive", "42", serde_json::json!("42")),
        ] {
            let tools = vec![ToolDefinition {
                name: "capture_payload".into(),
                strict: None,
                parameters: Some(schema.clone()),
            }];
            let input = format!(
                "<tool_call>capture_payload<arg_key>{field}</arg_key><arg_value>{raw}</arg_value></tool_call>"
            );
            let (calls, _) =
                try_tool_call_parse_glm47(&input, &get_test_config(), Some(&tools)).unwrap();
            let args: Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
            assert_eq!(args[field], expected, "{field}");
        }
    }

    fn parse_null_with_parameters(parameters: Value) -> Value {
        let tools = vec![ToolDefinition {
            name: "set_label".into(),
            parameters: Some(parameters),
            strict: None,
        }];
        let wire =
            "<tool_call>set_label<arg_key>label</arg_key><arg_value>null</arg_value></tool_call>";
        let (calls, _) = try_tool_call_parse_glm47(wire, &get_test_config(), Some(&tools)).unwrap();
        assert_eq!(calls.len(), 1);
        let arguments: Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        arguments["label"].clone()
    }

    fn null_ref_parameters(parameter: Value) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {"label": parameter, "other": {"type": "string"}},
            "$defs": {
                "String": {"type": "string"},
                "Nullable": {"type": ["string", "null"]},
                "Alias": {"$ref": "#/$defs/Nullable"},
                "True": true,
                "False": false,
                "CycleA": {"$ref": "#/$defs/CycleB"},
                "CycleB": {"$ref": "#/$defs/CycleA"},
                "Slash/Tilde~": {"type": "string"},
                "café name": {"type": "string"},
                "Bad~2": {"type": ["string", "null"]},
                "NotSchema": null,
                "Scoped": {
                    "$id": "nested",
                    "$defs": {"Label": {"type": ["string", "null"]}}
                }
            },
            "definitions": {"String": {"type": "string"}}
        })
    }

    #[test]
    fn null_coercion_resolves_local_refs() {
        for (label, parameter, permits_null) in [
            (
                "string",
                serde_json::json!({"$ref": "#/$defs/String"}),
                false,
            ),
            (
                "nullable",
                serde_json::json!({"$ref": "#/$defs/Nullable"}),
                true,
            ),
            ("chain", serde_json::json!({"$ref": "#/$defs/Alias"}), true),
            (
                "definitions",
                serde_json::json!({"$ref": "#/definitions/String"}),
                false,
            ),
            (
                "property",
                serde_json::json!({"$ref": "#/properties/other"}),
                false,
            ),
            ("root", serde_json::json!({"$ref": "#"}), false),
            ("true", serde_json::json!({"$ref": "#/$defs/True"}), true),
            ("false", serde_json::json!({"$ref": "#/$defs/False"}), false),
            (
                "escaped",
                serde_json::json!({"$ref": "#/$defs/Slash~1Tilde~0"}),
                false,
            ),
            (
                "percent_encoded",
                serde_json::json!({"$ref": "#/$defs/caf%C3%A9%20name"}),
                false,
            ),
            (
                "encoded_escapes",
                serde_json::json!({"$ref": "#/$defs/Slash%7E1Tilde%7E0"}),
                false,
            ),
            (
                "sibling_type",
                serde_json::json!({"$ref": "#/$defs/Nullable", "type": "string"}),
                false,
            ),
            (
                "sibling_enum",
                serde_json::json!({"$ref": "#/$defs/Nullable", "enum": ["null"]}),
                false,
            ),
            (
                "sibling_const",
                serde_json::json!({"$ref": "#/$defs/Nullable", "const": "null"}),
                false,
            ),
            (
                "sibling_not",
                serde_json::json!({"$ref": "#/$defs/Nullable", "not": {"type": "null"}}),
                false,
            ),
            (
                "allof",
                serde_json::json!({"allOf": [{"$ref": "#/$defs/Nullable"}, {"$ref": "#/$defs/String"}]}),
                false,
            ),
            (
                "anyof",
                serde_json::json!({"anyOf": [{"$ref": "#/$defs/String"}, {"type": "null"}]}),
                true,
            ),
            (
                "oneof",
                serde_json::json!({"oneOf": [{"$ref": "#/$defs/String"}, {"$ref": "#/$defs/Nullable"}]}),
                true,
            ),
            (
                "not_string",
                serde_json::json!({"not": {"$ref": "#/$defs/String"}}),
                true,
            ),
            (
                "repeated_ref_anyof",
                serde_json::json!({"anyOf": [{"$ref": "#/$defs/Nullable"}, {"$ref": "#/$defs/Nullable"}]}),
                true,
            ),
            (
                "repeated_ref_oneof",
                serde_json::json!({"oneOf": [{"$ref": "#/$defs/Nullable"}, {"$ref": "#/$defs/Nullable"}]}),
                false,
            ),
        ] {
            let expected = if permits_null {
                Value::Null
            } else {
                serde_json::json!("null")
            };
            assert_eq!(
                parse_null_with_parameters(null_ref_parameters(parameter)),
                expected,
                "{label}"
            );
        }
        let mut root_with_id = null_ref_parameters(serde_json::json!({"$ref": "#/$defs/Nullable"}));
        root_with_id["$id"] = serde_json::json!("https://example.com/parameters");
        assert_eq!(parse_null_with_parameters(root_with_id), Value::Null);
    }

    #[test]
    fn null_coercion_schema_map_names_are_not_scopes() {
        for keyword in ["$id", "$dynamicRef", "$recursiveRef"] {
            for definition in [
                serde_json::json!({"type": "string"}),
                serde_json::json!(true),
            ] {
                let mut parameters =
                    null_ref_parameters(serde_json::json!({"$ref": "#/$defs/Nullable"}));
                parameters["$defs"][keyword] = definition;
                assert_eq!(
                    parse_null_with_parameters(parameters),
                    Value::Null,
                    "{keyword}"
                );
            }
        }
    }

    #[test]
    fn null_coercion_preserves_unknown_refs() {
        for reference in [
            "#/$defs/Missing",
            "https://example.com/schema",
            "#anchor",
            "#/$defs/Bad~2",
            "#/$defs/Nullable%",
            "#/$defs/Nullable%GG",
            "#/$defs/%FF",
            "#/$defs/NotSchema",
            "#/$defs/CycleA",
            "#/properties/label",
            "#/$defs/Scoped/$defs/Label",
        ] {
            for parameter in [
                serde_json::json!({"$ref": reference}),
                serde_json::json!({"not": {"$ref": reference}}),
                serde_json::json!({"oneOf": [{"type": "null"}, {"$ref": reference}]}),
            ] {
                assert_eq!(
                    parse_null_with_parameters(null_ref_parameters(parameter.clone())),
                    serde_json::json!("null"),
                    "{parameter}"
                );
            }
        }
        for parameter in [
            serde_json::json!({"$ref": 42}),
            serde_json::json!({"$id": "nested", "$ref": "#/$defs/Nullable"}),
            serde_json::json!({"$dynamicRef": "#/$defs/Nullable"}),
            serde_json::json!({"$recursiveRef": "#"}),
        ] {
            assert_eq!(
                parse_null_with_parameters(null_ref_parameters(parameter.clone())),
                serde_json::json!("null"),
                "{parameter}"
            );
        }
    }

    #[test]
    fn null_coercion_evaluates_scoped_schemas() {
        // A nested `$id` rebases only its references; its own keywords still apply.
        for (parameter, expected) in [
            (
                serde_json::json!({"$id": "nested", "type": ["string", "null"]}),
                Value::Null,
            ),
            (
                serde_json::json!({"$id": "nested", "type": "integer", "nullable": true}),
                Value::Null,
            ),
            (
                serde_json::json!({"$id": "nested", "enum": ["a", null]}),
                Value::Null,
            ),
            (
                serde_json::json!({"$id": "nested", "type": "string"}),
                serde_json::json!("null"),
            ),
            (
                serde_json::json!({"$id": "nested", "anyOf": [{"$ref": "#/$defs/Nullable"}]}),
                serde_json::json!("null"),
            ),
        ] {
            assert_eq!(
                parse_null_with_parameters(null_ref_parameters(parameter.clone())),
                expected,
                "{parameter}"
            );
        }
    }

    #[test]
    fn null_coercion_combines_unknown_ref_branches() {
        for (parameter, permits_null) in [
            (
                serde_json::json!({"anyOf": [{"type": "null"}, {"$ref": "#/$defs/Missing"}]}),
                true,
            ),
            (
                serde_json::json!({"allOf": [{"type": "null"}, {"$ref": "#/$defs/Missing"}]}),
                false,
            ),
            (
                serde_json::json!({"oneOf": [{"type": "null"}, {"$ref": "#/$defs/Missing"}]}),
                false,
            ),
            (
                serde_json::json!({"not": {"allOf": [{"type": "string"}, {"$ref": "#/$defs/Missing"}]}}),
                true,
            ),
            (
                serde_json::json!({"not": {"anyOf": [{"type": "string"}, {"$ref": "#/$defs/Missing"}]}}),
                false,
            ),
            (
                serde_json::json!({"not": {"oneOf": [{"type": "null"}, {"type": "null"}, {"$ref": "#/$defs/Missing"}]}}),
                true,
            ),
        ] {
            let expected = if permits_null {
                Value::Null
            } else {
                serde_json::json!("null")
            };
            assert_eq!(
                parse_null_with_parameters(null_ref_parameters(parameter.clone())),
                expected,
                "{parameter}"
            );
        }
    }

    #[test]
    fn null_coercion_bounds_reference_expansion() {
        for (references, expected) in [(16, Value::Null), (17, serde_json::json!("null"))] {
            let mut definitions = serde_json::Map::new();
            for index in 0..references {
                definitions.insert(
                    format!("step_{index}"),
                    if index + 1 == references {
                        serde_json::json!({"type": "null"})
                    } else {
                        serde_json::json!({"$ref": format!("#/$defs/step_{}", index + 1)})
                    },
                );
            }
            let parameters = serde_json::json!({
                "type": "object", "properties": {"label": {"$ref": "#/$defs/step_0"}},
                "$defs": definitions
            });
            assert_eq!(
                parse_null_with_parameters(parameters),
                expected,
                "{references} references"
            );
        }
        let parameter =
            serde_json::json!({"allOf": vec![serde_json::json!({"type": "null"}); 4096]});
        assert_eq!(
            parse_null_with_parameters(null_ref_parameters(parameter)),
            serde_json::json!("null")
        );
    }

    #[test]
    fn nullable_string_union_preserves_json_null() {
        let tools = vec![ToolDefinition {
            name: "set_labels".to_string(),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {
                    "label": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "note": {"type": ["string", "null"]},
                    "literal": {"type": "string"}
                }
            })),
            strict: None,
        }];
        let message = concat!(
            "<tool_call>set_labels",
            "<arg_key>label</arg_key><arg_value>null</arg_value>",
            "<arg_key>note</arg_key><arg_value>null</arg_value>",
            "<arg_key>literal</arg_key><arg_value>null</arg_value>",
            "</tool_call>"
        );
        let (calls, _) =
            try_tool_call_parse_glm47(message, &get_test_config(), Some(&tools)).unwrap();
        assert_eq!(calls.len(), 1);
        let args: Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(
            args,
            serde_json::json!({"label": null, "note": null, "literal": "null"})
        );
    }

    #[test]
    fn test_parse_newline_between_arg_tags() {
        let config = get_test_config();
        let message = "<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n</tool_call>\n<tool_call>get_time\n<arg_key>city</arg_key>\n<arg_value>London</arg_value>\n</tool_call>";

        let (calls, _) = try_tool_call_parse_glm47(message, &config, None).unwrap();

        assert_eq!(calls.len(), 2);
        for (call, (name, city)) in calls
            .iter()
            .zip([("get_weather", "Paris"), ("get_time", "London")])
        {
            assert_eq!(call.function.name, name);
            let args: HashMap<String, Value> =
                serde_json::from_str(&call.function.arguments).unwrap();
            assert_eq!(args.get("city").unwrap().as_str().unwrap(), city);
        }
    }

    #[test] // helper
    fn test_detect_tool_call_start() {
        let config = get_test_config();

        // Complete start token
        assert!(detect_tool_call_start_glm47(
            "<tool_call>get_weather",
            &config
        ));

        // Partial start token (streaming)
        assert!(detect_tool_call_start_glm47("Some text <tool", &config));
        assert!(detect_tool_call_start_glm47("Some text <tool_c", &config));

        // No tool call
        assert!(!detect_tool_call_start_glm47("Just normal text", &config));
    }

    // DEPRECATED(parser-fixture-duplicate): Duplicate of YAML fixture coverage: TOOLCALLING.batch.1 in tests/parity/toolcalling/fixtures/glm47/TOOLCALLING.batch.yaml.
    #[test] // TOOLCALLING.batch.1
    fn test_parse_simple_tool_call() {
        let config = get_test_config();
        let message = "<tool_call>get_weather<arg_key>location</arg_key><arg_value>San Francisco</arg_value></tool_call>";

        let (calls, normal_text) = try_tool_call_parse_glm47(message, &config, None).unwrap();

        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");

        let args: HashMap<String, Value> =
            serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(
            args.get("location").unwrap().as_str().unwrap(),
            "San Francisco"
        );
        assert_eq!(normal_text, Some("".to_string()));
    }

    // DEPRECATED(parser-fixture-duplicate): Duplicate of YAML fixture coverage: TOOLCALLING.batch.1, TOOLCALLING.batch.7.d in tests/parity/toolcalling/fixtures/glm47/TOOLCALLING.batch.7.yaml, tests/parity/toolcalling/fixtures/glm47/TOOLCALLING.batch.yaml.
    #[test] // TOOLCALLING.batch.1, TOOLCALLING.batch.7
    fn test_parse_tool_call_with_multiple_args() {
        let config = get_test_config();
        let message = "<tool_call>book_flight<arg_key>from</arg_key><arg_value>NYC</arg_value><arg_key>to</arg_key><arg_value>LAX</arg_value><arg_key>date</arg_key><arg_value>2026-03-15</arg_value></tool_call>";

        let (calls, _) = try_tool_call_parse_glm47(message, &config, None).unwrap();

        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "book_flight");

        let args: HashMap<String, Value> =
            serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(args.get("from").unwrap().as_str().unwrap(), "NYC");
        assert_eq!(args.get("to").unwrap().as_str().unwrap(), "LAX");
        assert_eq!(args.get("date").unwrap().as_str().unwrap(), "2026-03-15");
    }

    // DEPRECATED(parser-fixture-duplicate): Duplicate of YAML fixture coverage: TOOLCALLING.batch.7.d in tests/parity/toolcalling/fixtures/glm47/TOOLCALLING.batch.7.yaml.
    #[test] // TOOLCALLING.batch.7
    fn test_parse_tool_call_with_json_value() {
        let config = get_test_config();
        let message = r#"<tool_call>search<arg_key>filters</arg_key><arg_value>{"category": "books", "price_max": 50}</arg_value></tool_call>"#;

        let (calls, _) = try_tool_call_parse_glm47(message, &config, None).unwrap();

        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "search");

        let args: HashMap<String, Value> =
            serde_json::from_str(&calls[0].function.arguments).unwrap();
        let filters = args.get("filters").unwrap();
        assert!(filters.is_object());
    }

    // DEPRECATED(parser-fixture-duplicate): Duplicate of YAML fixture coverage: TOOLCALLING.batch.2.b in tests/parity/toolcalling/fixtures/glm47/TOOLCALLING.batch.2.yaml.
    #[test] // TOOLCALLING.batch.2
    fn test_parse_multiple_tool_calls() {
        let config = get_test_config();
        let message = "<tool_call>get_weather<arg_key>location</arg_key><arg_value>NYC</arg_value></tool_call><tool_call>get_time<arg_key>timezone</arg_key><arg_value>EST</arg_value></tool_call>";

        let (calls, _) = try_tool_call_parse_glm47(message, &config, None).unwrap();

        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[1].function.name, "get_time");
    }

    // DEPRECATED(parser-fixture-duplicate): Duplicate of YAML fixture coverage: TOOLCALLING.batch.8.a in tests/parity/toolcalling/fixtures/glm47/TOOLCALLING.batch.8.yaml.
    #[test] // TOOLCALLING.batch.8
    fn test_parse_with_normal_text() {
        let config = get_test_config();
        let message = "I'll check the weather for you. <tool_call>get_weather<arg_key>location</arg_key><arg_value>Paris</arg_value></tool_call>";

        let (calls, normal_text) = try_tool_call_parse_glm47(message, &config, None).unwrap();

        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(
            normal_text,
            Some("I'll check the weather for you. ".to_string())
        );
    }

    // DEPRECATED(parser-fixture-duplicate): Duplicate of YAML fixture coverage: TOOLCALLING.batch.6.a in tests/parity/toolcalling/fixtures/glm47/TOOLCALLING.batch.6.yaml.
    #[test] // TOOLCALLING.batch.6
    fn test_parse_tool_call_no_args() {
        let config = get_test_config();
        let message = "<tool_call>get_current_time</tool_call>";

        let (calls, _) = try_tool_call_parse_glm47(message, &config, None).unwrap();

        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_current_time");

        let args: HashMap<String, Value> =
            serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert!(args.is_empty());
    }

    #[test] // helper
    fn test_find_tool_call_end_position() {
        let config = get_test_config();
        let chunk =
            "<tool_call>func<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>more text";

        let end_pos = find_tool_call_end_position_glm47(chunk, &config);
        assert_eq!(
            &chunk[..end_pos],
            "<tool_call>func<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>"
        );
    }

    #[test] // helper — parallel calls: end position must advance past ALL blocks
    fn test_find_tool_call_end_position_parallel() {
        let config = get_test_config();
        let chunk = "<tool_call>get_weather<arg_key>location</arg_key><arg_value>SF</arg_value></tool_call><tool_call>get_weather<arg_key>location</arg_key><arg_value>NYC</arg_value></tool_call>trailing";

        let end_pos = find_tool_call_end_position_glm47(chunk, &config);
        assert_eq!(
            &chunk[..end_pos],
            "<tool_call>get_weather<arg_key>location</arg_key><arg_value>SF</arg_value></tool_call><tool_call>get_weather<arg_key>location</arg_key><arg_value>NYC</arg_value></tool_call>",
            "Must advance past ALL consecutive tool call blocks"
        );
    }

    #[test] // helper — parallel calls with whitespace between blocks
    fn test_find_tool_call_end_position_parallel_with_whitespace() {
        let config = get_test_config();
        let chunk = "<tool_call>a<arg_key>k</arg_key><arg_value>1</arg_value></tool_call>\n<tool_call>b<arg_key>k</arg_key><arg_value>2</arg_value></tool_call>";

        let end_pos = find_tool_call_end_position_glm47(chunk, &config);
        assert_eq!(
            end_pos,
            chunk.len(),
            "Must handle whitespace/newlines between consecutive blocks"
        );
    }

    #[test] // helper — parallel calls: second block incomplete (streaming)
    fn test_find_tool_call_end_position_parallel_second_incomplete() {
        let config = get_test_config();
        let chunk = "<tool_call>a<arg_key>k</arg_key><arg_value>1</arg_value></tool_call><tool_call>b<arg_key>k</arg_key><arg_value>2</arg_value>";

        let end_pos = find_tool_call_end_position_glm47(chunk, &config);
        assert_eq!(
            &chunk[..end_pos],
            "<tool_call>a<arg_key>k</arg_key><arg_value>1</arg_value></tool_call>",
            "Must stop at first complete block when second is incomplete"
        );
    }

    // DEPRECATED(parser-fixture-duplicate): Duplicate of YAML fixture coverage: TOOLCALLING.batch.2.c, TOOLCALLING.batch.8.a in tests/parity/toolcalling/fixtures/glm47/TOOLCALLING.batch.2.yaml, tests/parity/toolcalling/fixtures/glm47/TOOLCALLING.batch.8.yaml.
    #[test] // TOOLCALLING.batch.2 + TOOLCALLING.batch.8 — bug report repro: text + parallel calls
    fn test_parse_text_then_parallel_calls() {
        let config = get_test_config();
        let message = "I'll check the weather for both cities at the same time!<tool_call>get_weather<arg_key>location</arg_key><arg_value>San Francisco</arg_value></tool_call><tool_call>get_weather<arg_key>location</arg_key><arg_value>New York</arg_value></tool_call>";

        let (calls, normal_text) = try_tool_call_parse_glm47(message, &config, None).unwrap();

        assert_eq!(calls.len(), 2, "Both parallel calls must be extracted");
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[1].function.name, "get_weather");

        let args0: HashMap<String, Value> =
            serde_json::from_str(&calls[0].function.arguments).unwrap();
        let args1: HashMap<String, Value> =
            serde_json::from_str(&calls[1].function.arguments).unwrap();
        assert_eq!(
            args0.get("location").unwrap().as_str().unwrap(),
            "San Francisco"
        );
        assert_eq!(args1.get("location").unwrap().as_str().unwrap(), "New York");

        let text = normal_text.unwrap();
        assert_eq!(
            text,
            "I'll check the weather for both cities at the same time!"
        );
    }

    #[test]
    fn test_parse_two_bare_calls_without_start_markers_recovers_independently() {
        let config = get_test_config();
        let message = "I will check both. get_weather<arg_key>location</arg_key><arg_value>NYC</arg_value></tool_call>get_time<arg_key>timezone</arg_key><arg_value>EST</arg_value></tool_call>";

        let (calls, normal_text) = try_tool_call_parse_glm47(message, &config, None).unwrap();

        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[1].function.name, "get_time");
        let args0: HashMap<String, Value> =
            serde_json::from_str(&calls[0].function.arguments).unwrap();
        let args1: HashMap<String, Value> =
            serde_json::from_str(&calls[1].function.arguments).unwrap();
        assert_eq!(args0["location"], "NYC");
        assert_eq!(args1["timezone"], "EST");
        assert_eq!(normal_text.unwrap(), "I will check both. ");
    }

    // DEPRECATED(parser-fixture-duplicate): Duplicate of YAML fixture coverage: TOOLCALLING.batch.7.b in tests/parity/toolcalling/fixtures/glm47/TOOLCALLING.batch.7.yaml.
    #[test] // TOOLCALLING.batch.7, TOOLCALLING.fmt.2
    fn test_parse_multiline_arg_value() {
        let config = get_test_config();
        let message = "<tool_call>write_file<arg_key>path</arg_key><arg_value>/tmp/hello.py</arg_value><arg_key>content</arg_key><arg_value>#!/usr/bin/env python3\nprint(\"Hello, World!\")\n</arg_value></tool_call>";

        let (calls, _) = try_tool_call_parse_glm47(message, &config, None).unwrap();

        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "write_file");

        let args: HashMap<String, Value> =
            serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(args.get("path").unwrap().as_str().unwrap(), "/tmp/hello.py");
        assert!(
            args.contains_key("content"),
            "content argument must be parsed even when it contains newlines"
        );
        let content = args.get("content").unwrap().as_str().unwrap();
        assert!(content.contains("print(\"Hello, World!\")"));
    }

    // DEPRECATED(parser-fixture-duplicate): Duplicate of YAML fixture coverage: TOOLCALLING.batch.4.d in tests/parity/toolcalling/fixtures/glm47/TOOLCALLING.batch.4.yaml.
    #[test] // TOOLCALLING.batch.4
    fn test_malformed_tool_call() {
        let config = get_test_config();

        // Missing end tag
        let message = "<tool_call>get_weather";
        let result = try_tool_call_parse_glm47(message, &config, None);
        assert!(result.is_ok()); // Should handle gracefully, no calls extracted

        let (calls, _) = result.unwrap();
        assert_eq!(calls.len(), 0);
    }

    // Recovery for missing outer </tool_call> (max_tokens / EOS truncation):
    // when the inner arg pairs are well-formed, treat EOF as the end token
    // and extract the call. The arg_key opener gates recovery so plain text
    // that happens to start with `<tool_call>` is still preserved verbatim.
    // DEPRECATED(parser-fixture-duplicate): Duplicate of YAML fixture coverage: TOOLCALLING.batch.5.a in tests/parity/toolcalling/fixtures/glm47/TOOLCALLING.batch.5.yaml.
    #[test] // TOOLCALLING.batch.5
    fn test_parse_no_end_tag_complete_args_recovers() {
        let config = Glm47ParserConfig {
            allow_eof_recovery: true,
            ..get_test_config()
        };
        // Args complete, only outer </tool_call> missing.
        let message = "<tool_call>get_weather<arg_key>location</arg_key><arg_value>NYC</arg_value>";

        let (calls, _) = try_tool_call_parse_glm47(message, &config, None).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        let args: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(args["location"], "NYC");
    }

    // DEPRECATED(parser-fixture-duplicate): Duplicate of YAML fixture coverage: TOOLCALLING.batch.2.b, TOOLCALLING.batch.5.a in tests/parity/toolcalling/fixtures/glm47/TOOLCALLING.batch.2.yaml, tests/parity/toolcalling/fixtures/glm47/TOOLCALLING.batch.5.yaml.
    #[test] // TOOLCALLING.batch.5
    fn test_parse_no_end_tag_multiple_calls_recovers() {
        let config = Glm47ParserConfig {
            allow_eof_recovery: true,
            ..get_test_config()
        };
        // Two complete inner calls, missing only the trailing </tool_call> on the second.
        let message = "<tool_call>get_weather<arg_key>city</arg_key><arg_value>NYC</arg_value></tool_call><tool_call>get_time<arg_key>tz</arg_key><arg_value>EST</arg_value>";

        let (calls, _) = try_tool_call_parse_glm47(message, &config, None).unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[1].function.name, "get_time");
    }

    // Fixture coverage: glm47/TOOLCALLING.batch.yaml (TOOLCALLING.batch.13).
    #[test]
    fn test_unknown_function_block_returned_as_call_no_tag_leak() {
        let config = get_test_config();
        let tools = vec![ToolDefinition {
            name: "get_weather".to_string(),
            parameters: None,
            strict: None,
        }];

        let message = "Here is the result: <tool_call>unknown_func<arg_key>x</arg_key><arg_value>1</arg_value></tool_call> done";
        let (calls, normal_text) =
            try_tool_call_parse_glm47(message, &config, Some(&tools)).unwrap();

        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "unknown_func");
        let args: Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(args, serde_json::json!({"x": "1"}));
        let text = normal_text.unwrap();
        assert!(
            !text.contains("<tool_call>") && !text.contains("<arg_key>"),
            "Wire-format tags must not leak into normal_text, got: {text}"
        );
        assert!(
            text.contains("Here is the result:"),
            "Leading prose must survive, got: {text}"
        );
    }

    #[tokio::test]
    async fn test_public_dispatch_preserves_mixed_unknown_and_known_calls() {
        let tools = vec![ToolDefinition {
            name: "known_func".to_string(),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {"x": {"type": "integer"}}
            })),
            strict: None,
        }];
        let message = "<tool_call>unknown_func<arg_key>x</arg_key><arg_value>1</arg_value></tool_call><tool_call>known_func<arg_key>x</arg_key><arg_value>2</arg_value></tool_call>";
        let (calls, normal_text) =
            crate::tool_calling::parsers::detect_and_parse_tool_call_with_recovery(
                message,
                Some("glm47"),
                Some(&tools),
            )
            .await
            .unwrap();

        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "unknown_func");
        assert_eq!(calls[1].function.name, "known_func");
        let unknown_args: Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        let known_args: Value = serde_json::from_str(&calls[1].function.arguments).unwrap();
        assert_eq!(unknown_args, serde_json::json!({"x": "1"}));
        assert_eq!(known_args, serde_json::json!({"x": 2}));
        assert!(normal_text.unwrap_or_default().trim().is_empty());
    }

    #[test] // helper
    fn test_xml_entities_kept_verbatim() {
        let config = get_test_config();
        let message = r#"<tool_call>write_file<arg_key>content</arg_key><arg_value>x &lt; y &amp;&amp; y &gt; z</arg_value></tool_call>"#;

        let (calls, _) = try_tool_call_parse_glm47(message, &config, None).unwrap();

        assert_eq!(calls.len(), 1);
        let args: HashMap<String, Value> =
            serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(
            args.get("content").unwrap().as_str().unwrap(),
            "x &lt; y &amp;&amp; y &gt; z"
        );
    }

    #[test] // helper
    fn test_type_coercion_with_schema() {
        let config = get_test_config();
        let tools = vec![ToolDefinition {
            name: "set_temperature".to_string(),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {
                    "degrees": {"type": "number"},
                    "enabled": {"type": "boolean"},
                    "count": {"type": "integer"},
                    "huge_integer": {"type": "integer"},
                    "large_count": {"type": "number"},
                    "huge_count": {"type": "number"},
                    "label": {"type": "string"}
                }
            })),
            strict: None,
        }];

        let message = "<tool_call>set_temperature<arg_key>degrees</arg_key><arg_value>72.5</arg_value><arg_key>enabled</arg_key><arg_value>true</arg_value><arg_key>count</arg_key><arg_value>3</arg_value><arg_key>huge_integer</arg_key><arg_value>9223372036854775808</arg_value><arg_key>large_count</arg_key><arg_value>9007199254740993</arg_value><arg_key>huge_count</arg_key><arg_value>100000000000000000000</arg_value><arg_key>label</arg_key><arg_value>warm</arg_value></tool_call>";

        let (calls, _) = try_tool_call_parse_glm47(message, &config, Some(&tools)).unwrap();
        assert_eq!(calls.len(), 1);

        let args: HashMap<String, Value> =
            serde_json::from_str(&calls[0].function.arguments).unwrap();

        // number coercion
        assert_eq!(args.get("degrees").unwrap().as_f64().unwrap(), 72.5);
        // boolean coercion
        assert!(args.get("enabled").unwrap().as_bool().unwrap());
        // integer coercion
        assert_eq!(args.get("count").unwrap().as_i64().unwrap(), 3);
        // integer-like numbers should not be rounded through f64
        assert_eq!(
            args.get("large_count").unwrap().as_i64().unwrap(),
            9007199254740993
        );
        let raw_args: HashMap<String, Box<serde_json::value::RawValue>> =
            serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(raw_args["huge_integer"].get(), "9223372036854775808");
        assert_eq!(raw_args["huge_count"].get(), "100000000000000000000");
        // string stays string
        assert_eq!(args.get("label").unwrap().as_str().unwrap(), "warm");
    }

    #[test]
    fn test_arguments_serialized_in_source_order() {
        let config = get_test_config();
        let message = concat!(
            "<tool_call>create_ticket",
            "<arg_key>title</arg_key><arg_value>Rotate keys</arg_value>",
            "<arg_key>description</arg_key><arg_value>Keys are 90 days old</arg_value>",
            "<arg_key>priority</arg_key><arg_value>medium</arg_value>",
            "<arg_key>labels</arg_key><arg_value>[\"security\", \"ops\"]</arg_value>",
            "<arg_key>title</arg_key><arg_value>Rotate S3 keys</arg_value>",
            "</tool_call>"
        );

        let (calls, _) = try_tool_call_parse_glm47(message, &config, None).unwrap();
        assert_eq!(calls.len(), 1);
        let keys: Vec<&str> = regex::Regex::new(r#""([a-z_]+)":"#)
            .unwrap()
            .captures_iter(&calls[0].function.arguments)
            .map(|c| c.get(1).unwrap().as_str())
            .collect();
        assert_eq!(keys, ["title", "description", "priority", "labels"]);
        let args: HashMap<String, Value> =
            serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(args["title"], Value::String("Rotate S3 keys".to_string()));
        assert_eq!(args["labels"], serde_json::json!(["security", "ops"]));
    }

    #[test]
    fn test_many_arguments_preserve_order_and_replace_duplicates() {
        const COUNT: usize = 4096;
        let replacements = [COUNT - 1, COUNT / 2, 0];
        let mut message = String::from("<tool_call>bulk_update");
        for i in (0..COUNT).rev() {
            message.push_str(&format!(
                "<arg_key>arg_{i}</arg_key><arg_value>initial</arg_value>"
            ));
        }
        for i in replacements {
            message.push_str(&format!(
                "<arg_key>arg_{i}</arg_key><arg_value>updated</arg_value>"
            ));
        }
        message.push_str("</tool_call>");

        let (calls, _) = try_tool_call_parse_glm47(&message, &get_test_config(), None).unwrap();
        assert_eq!(calls.len(), 1);
        let expected = (0..COUNT)
            .rev()
            .map(|i| {
                let value = if replacements.contains(&i) {
                    "updated"
                } else {
                    "initial"
                };
                format!(r#""arg_{i}":"{value}""#)
            })
            .collect::<Vec<_>>()
            .join(",");
        assert_eq!(calls[0].function.arguments, format!("{{{expected}}}"));
    }

    #[test]
    fn json_looking_text_stays_verbatim_unless_its_json_type_is_admitted() {
        // A schema that also admits an object or array takes that JSON value.
        for (param_schema, admits_object, admits_array) in [
            (serde_json::json!({"type": "string"}), false, false),
            (serde_json::json!({"type": ["string"]}), false, false),
            (
                serde_json::json!({"type": ["string", "null"]}),
                false,
                false,
            ),
            (
                serde_json::json!({"type": ["null", "string"]}),
                false,
                false,
            ),
            (
                serde_json::json!({"type": ["object", "array", "string"]}),
                true,
                true,
            ),
            (
                serde_json::json!({"anyOf": [{"type": "string"}, {"type": "null"}]}),
                false,
                false,
            ),
            (
                serde_json::json!({"oneOf": [{"type": "null"}, {"type": "string"}]}),
                false,
                false,
            ),
            (
                serde_json::json!({"allOf": [{"type": "string"}]}),
                false,
                false,
            ),
            (
                serde_json::json!({"allOf": [{"minLength": 1}, {"type": "string"}]}),
                false,
                false,
            ),
            (
                serde_json::json!({"allOf": [
                    {"anyOf": [
                        {"type": "null"},
                        {"oneOf": [{"type": "array"}, {"type": "string"}]}
                    ]},
                    {"minLength": 1}
                ]}),
                false,
                true,
            ),
            (
                serde_json::json!({"oneOf": [
                    {"type": "null"}, {"allOf": [{"type": "string"}, {"minLength": 1}]}
                ]}),
                false,
                false,
            ),
            (
                serde_json::json!({"anyOf": [
                    {"type": "object"},
                    {"oneOf": [{"type": "array"}, {"type": ["null", "string"]}]}
                ]}),
                true,
                true,
            ),
        ] {
            let config = get_test_config();
            let tools = vec![ToolDefinition {
                name: "save_note".to_string(),
                parameters: Some(serde_json::json!({
                    "type": "object",
                    "properties": {
                        "object_text": param_schema,
                        "array_text": param_schema,
                        "quoted_text": param_schema,
                        "payload": {"type": "object"},
                        "composed_payload": {"allOf": [
                            {"type": "object"},
                            {"properties": {"key": {"type": "string"}}}
                        ]},
                        "untyped": {}
                    }
                })),
                strict: None,
            }];

            let message = concat!(
                "<tool_call>save_note",
                "<arg_key>object_text</arg_key><arg_value>{\"key\": \"value\"}</arg_value>",
                "<arg_key>array_text</arg_key><arg_value>[1, 2, 3]</arg_value>",
                "<arg_key>quoted_text</arg_key><arg_value>\"quoted\"</arg_value>",
                "<arg_key>payload</arg_key><arg_value>{\"key\": \"value\"}</arg_value>",
                "<arg_key>composed_payload</arg_key><arg_value>{\"key\": \"value\"}</arg_value>",
                "<arg_key>untyped</arg_key><arg_value>[1, 2, 3]</arg_value>",
                "</tool_call>"
            );

            let (calls, _) = try_tool_call_parse_glm47(message, &config, Some(&tools)).unwrap();
            assert_eq!(calls.len(), 1);
            let args: HashMap<String, Value> =
                serde_json::from_str(&calls[0].function.arguments).unwrap();

            let object_text = if admits_object {
                serde_json::json!({"key": "value"})
            } else {
                serde_json::json!("{\"key\": \"value\"}")
            };
            let array_text = if admits_array {
                serde_json::json!([1, 2, 3])
            } else {
                serde_json::json!("[1, 2, 3]")
            };
            assert_eq!(args["object_text"], object_text, "{param_schema}");
            assert_eq!(args["array_text"], array_text, "{param_schema}");
            assert_eq!(args["quoted_text"], Value::String("\"quoted\"".to_string()));
            assert_eq!(args["payload"], serde_json::json!({"key": "value"}));
            assert_eq!(
                args["composed_payload"],
                serde_json::json!({"key": "value"})
            );
            assert_eq!(args["untyped"], serde_json::json!([1, 2, 3]));
        }
    }

    #[test] // helper
    fn test_type_coercion_array_comma_separated() {
        let config = get_test_config();
        let tools = vec![ToolDefinition {
            name: "tag_item".to_string(),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {
                    "tags": {"type": "array"}
                }
            })),
            strict: None,
        }];

        // Model emits comma-separated values without JSON brackets
        let message = "<tool_call>tag_item<arg_key>tags</arg_key><arg_value>rust, python, go</arg_value></tool_call>";
        let (calls, _) = try_tool_call_parse_glm47(message, &config, Some(&tools)).unwrap();

        let args: HashMap<String, Value> =
            serde_json::from_str(&calls[0].function.arguments).unwrap();
        let tags = args.get("tags").unwrap().as_array().unwrap();
        assert_eq!(tags.len(), 3);
        assert_eq!(tags[0].as_str().unwrap(), "rust");
        assert_eq!(tags[1].as_str().unwrap(), "python");
        assert_eq!(tags[2].as_str().unwrap(), "go");
    }

    #[test] // helper
    fn test_type_coercion_array_json() {
        let config = get_test_config();
        let tools = vec![ToolDefinition {
            name: "tag_item".to_string(),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {
                    "ids": {"type": "array"}
                }
            })),
            strict: None,
        }];

        // Model emits proper JSON array
        let message = r#"<tool_call>tag_item<arg_key>ids</arg_key><arg_value>[1, 2, 3]</arg_value></tool_call>"#;
        let (calls, _) = try_tool_call_parse_glm47(message, &config, Some(&tools)).unwrap();

        let args: HashMap<String, Value> =
            serde_json::from_str(&calls[0].function.arguments).unwrap();
        let ids = args.get("ids").unwrap().as_array().unwrap();
        assert_eq!(ids.len(), 3);
        assert_eq!(ids[0].as_i64().unwrap(), 1);
    }

    #[test] // helper
    fn test_type_coercion_falls_back_to_string() {
        let config = get_test_config();
        let tools = vec![ToolDefinition {
            name: "test_func".to_string(),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {
                    "count": {"type": "integer"}
                }
            })),
            strict: None,
        }];

        // "not_a_number" can't be parsed as integer — should fall back to string
        let message = "<tool_call>test_func<arg_key>count</arg_key><arg_value>not_a_number</arg_value></tool_call>";
        let (calls, _) = try_tool_call_parse_glm47(message, &config, Some(&tools)).unwrap();

        let args: HashMap<String, Value> =
            serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert!(
            args.get("count").unwrap().is_string(),
            "Should fall back to string when coercion fails"
        );
    }

    /// TOOLCALLING.batch.9 — empty / null content variants. Truly-empty (zero bytes)
    /// and whitespace-only inputs must yield no tool calls; normal_text
    /// collapses to the empty string.
    // DEPRECATED(parser-fixture-duplicate): Duplicate of YAML fixture coverage: TOOLCALLING.batch.9 in tests/parity/toolcalling/fixtures/glm47/TOOLCALLING.batch.yaml.
    #[test] // TOOLCALLING.batch.9
    fn test_parse_glm47_empty_and_whitespace_inputs() {
        let config = get_test_config();
        for input in &["", " ", "\n", "\t\n  \t"] {
            let (calls, normal) = try_tool_call_parse_glm47(input, &config, None).unwrap();
            assert!(
                calls.is_empty(),
                "Empty/whitespace input must yield no calls (input={:?})",
                input
            );
            assert_eq!(
                normal.as_deref(),
                Some(""),
                "Empty/whitespace input collapses to empty normal_text (input={:?})",
                input
            );
        }
    }

    /// TOOLCALLING.batch.10 — duplicate calls (same function name twice in one section).
    /// Universal gap noted in the test taxonomy; pin parser-level behavior —
    /// both calls returned with distinct ids.
    // DEPRECATED(parser-fixture-duplicate): Duplicate of YAML fixture coverage: TOOLCALLING.batch.10 in tests/parity/toolcalling/fixtures/glm47/TOOLCALLING.batch.yaml.
    #[test] // TOOLCALLING.batch.10
    fn test_parse_glm47_duplicate_calls_same_name() {
        let config = get_test_config();
        let input = "<tool_call>get_weather<arg_key>location</arg_key><arg_value>NYC</arg_value></tool_call><tool_call>get_weather<arg_key>location</arg_key><arg_value>LA</arg_value></tool_call>";
        let (calls, _) = try_tool_call_parse_glm47(input, &config, None).unwrap();
        assert_eq!(calls.len(), 2, "Both duplicate-name calls must be returned");
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[1].function.name, "get_weather");
        assert_ne!(
            calls[0].id, calls[1].id,
            "Duplicate calls must have distinct ids"
        );
        let args0: HashMap<String, Value> =
            serde_json::from_str(&calls[0].function.arguments).unwrap();
        let args1: HashMap<String, Value> =
            serde_json::from_str(&calls[1].function.arguments).unwrap();
        assert_eq!(args0.get("location").unwrap().as_str().unwrap(), "NYC");
        assert_eq!(args1.get("location").unwrap().as_str().unwrap(), "LA");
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
            let wire = "<tool_call>get_weather<arg_key>city</arg_key><arg_value>null</arg_value></tool_call>";
            let (calls, _) =
                try_tool_call_parse_glm47(wire, &get_test_config(), Some(&tools)).unwrap();
            assert_eq!(calls.len(), 1, "{label}");
            let args: serde_json::Value =
                serde_json::from_str(&calls[0].function.arguments).unwrap();
            assert_eq!(args["city"], expected, "{label}");
        }
    }
}

#[cfg(test)]
mod enum_const_type_hint {
    use super::*;
    fn run(parameter: Value, raw: &str) -> Value {
        let tools = vec![ToolDefinition {
            name: "probe".into(),
            parameters: Some(
                serde_json::json!({"type":"object","properties":{"value": parameter}}),
            ),
            strict: None,
        }];
        let wire = format!(
            "<tool_call>probe<arg_key>value</arg_key><arg_value>{raw}</arg_value></tool_call>"
        );
        let (calls, _) =
            try_tool_call_parse_glm47(&wire, &Glm47ParserConfig::default(), Some(&tools)).unwrap();
        let arguments: Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        arguments["value"].clone()
    }
    #[test]
    fn enum_and_const_without_type_are_typed_from_their_members() {
        assert_eq!(
            run(serde_json::json!({"enum":[1,2,4,8]}), "2"),
            serde_json::json!(2)
        );
        assert_eq!(
            run(serde_json::json!({"const":3}), "3"),
            serde_json::json!(3)
        );
        assert_eq!(
            run(serde_json::json!({"enum":[1.5,2.5,3.5]}), "2.5"),
            serde_json::json!(2.5)
        );
        assert_eq!(
            run(serde_json::json!({"enum":[true,false]}), "true"),
            serde_json::json!(true)
        );
        assert_eq!(
            run(
                serde_json::json!({"anyOf":[{"enum":[1,2,4]},{"type":"null"}]}),
                "4"
            ),
            serde_json::json!(4)
        );
        assert_eq!(
            run(serde_json::json!({"enum":["{\"x\":1}"]}), "{\"x\":1}"),
            serde_json::json!("{\"x\":1}")
        );
        assert_eq!(
            run(serde_json::json!({"enum":[1,"a"]}), "1"),
            serde_json::json!(1)
        );
    }

    #[test]
    fn string_enums_do_not_override_other_union_branches() {
        assert_eq!(
            run(
                serde_json::json!({"anyOf":[{"enum":["auto"]},{"type":"integer"}]}),
                "42"
            ),
            serde_json::json!(42)
        );
    }
}
