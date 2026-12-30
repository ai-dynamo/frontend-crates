// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Reference implementation:
// https://github.com/sgl-project/sglang/blob/44da737770e4bcd9bfa27751f0a0751c9b5c06e1/python/sglang/srt/function_call/qwen3_coder_detector.py

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use regex::Regex;
use serde_json::Value;
use uuid::Uuid;

use super::super::ToolDefinition;
use super::super::config::XmlParserConfig;
use super::response::{CalledFunction, ToolCallResponse, ToolCallType};
use crate::tool_calling::arguments::schema::scope::RefScope;
#[cfg(test)]
use crate::tool_calling::arguments::schema::types::exact_schema_types;
use crate::tool_calling::arguments::schema::types::{
    LiteralTypes, SchemaType, categorize_type, collect_allowed_types_in_scope, value_category,
};
use crate::tool_calling::arguments::{
    ParsedObject, ParsedValue, coerce_integral_number, normalize_decimal_spelling,
    parsed_json_literal, raw_number_literal,
};

/// Build a `<start>name>(body)<end>` regex pattern. When `strict` is false,
/// missing `<end>` falls back to end-of-block so truncated input still parses
/// best-effort. Strict mode requires both fences and returns no match without
/// the close tag.
fn build_block_pattern(start: &str, end: &str, strict: bool) -> String {
    let start = regex::escape(start);
    let end = regex::escape(end);
    if strict {
        format!(r"(?s){}([^>]+)>(.*?){}", start, end)
    } else {
        format!(r"(?s){}([^>]+)>(.*?)(?:{}|$)", start, end)
    }
}

#[derive(Default)]
enum MinimaxRegion {
    #[default]
    Body,
    Header,
    Value,
}

/// Locate a MiniMax delimiter outside parameter payloads. Parameter values are
/// literal text up to `</parameter>`, including XML-looking invoke/wrapper tags.
#[derive(Default)]
pub(crate) struct MinimaxDelimiter {
    cursor: usize,
    region: MinimaxRegion,
}

impl MinimaxDelimiter {
    pub(crate) fn find(&mut self, text: &str, delimiter: &str) -> Option<usize> {
        const PARAMETER_START: &str = "<parameter name=";
        const PARAMETER_END: &str = "</parameter>";

        while self.cursor < text.len() {
            let rest = &text[self.cursor..];
            if matches!(self.region, MinimaxRegion::Header) {
                let Some(end) = rest.find('>') else {
                    self.cursor = text.len();
                    return None;
                };
                self.cursor += end + 1;
                self.region = MinimaxRegion::Value;
                continue;
            }
            let Some(at) = rest.find('<') else {
                self.cursor = text.len();
                return None;
            };
            self.cursor += at;
            let tail = &rest[at..];
            match self.region {
                MinimaxRegion::Body if tail.starts_with(delimiter) => {
                    return Some(self.cursor);
                }
                MinimaxRegion::Body if tail.starts_with(PARAMETER_START) => {
                    self.cursor += PARAMETER_START.len();
                    self.region = MinimaxRegion::Header;
                }
                MinimaxRegion::Body
                    if delimiter.starts_with(tail) || PARAMETER_START.starts_with(tail) =>
                {
                    return None;
                }
                MinimaxRegion::Value if tail.starts_with(PARAMETER_END) => {
                    self.cursor += PARAMETER_END.len();
                    self.region = MinimaxRegion::Body;
                }
                MinimaxRegion::Value if PARAMETER_END.starts_with(tail) => return None,
                _ => self.cursor += 1,
            }
        }
        None
    }
}

fn minimax_delimiter(text: &str, delimiter: &str) -> Option<usize> {
    MinimaxDelimiter::default().find(text, delimiter)
}

/// Wrapper classification starts outside an invoke; prose parameters cannot own a wrapper.
pub(crate) fn minimax_wrapper_start(text: &str) -> Option<usize> {
    let mut cursor = 0;
    let mut in_invoke = false;
    while cursor < text.len() {
        let tail = &text[cursor..];
        if tail.starts_with("<minimax:tool_call>") {
            return Some(cursor);
        }
        if in_invoke && tail.starts_with("<parameter name=") {
            let value = tail.find('>')? + 1;
            cursor += value + tail[value..].find("</parameter>")? + "</parameter>".len();
            continue;
        }
        if tail.starts_with("<invoke name=") {
            in_invoke = true;
        }
        if tail.starts_with("</invoke>") {
            in_invoke = false;
        }
        cursor += tail.chars().next()?.len_utf8();
    }
    None
}

fn xml_delimiter(text: &str, delimiter: &str, config: &XmlParserConfig) -> Option<usize> {
    if config.tool_call_start_token == "<minimax:tool_call>" {
        if delimiter == config.tool_call_start_token {
            return minimax_wrapper_start(text);
        }
        minimax_delimiter(text, delimiter)
    } else {
        text.find(delimiter)
    }
}

/// Strip surrounding quotes from a string if present
fn strip_quotes(s: &str) -> &str {
    let trimmed = s.trim();
    // Require at least two bytes: a lone `"` or `'` satisfies both starts_with and
    // ends_with on the SAME char, and `trimmed[1..len-1]` = `trimmed[1..0]` panics.
    if trimmed.len() >= 2
        && ((trimmed.starts_with('"') && trimmed.ends_with('"'))
            || (trimmed.starts_with('\'') && trimmed.ends_with('\'')))
    {
        &trimmed[1..trimmed.len() - 1]
    } else {
        trimmed
    }
}

/// Try to parse Qwen3Coder formatted tool calls from a message.
/// Format: `<tool_call><function=name><parameter=key>value</parameter></function></tool_call>`
/// Returns (parsed_tool_calls, normal_text_content)
pub fn try_tool_call_parse_xml(
    message: &str,
    config: &XmlParserConfig,
    tools: Option<&[ToolDefinition]>,
) -> anyhow::Result<(Vec<ToolCallResponse>, Option<String>)> {
    // Qwen3-Coder-style passthrough: if the function-start token is absent
    // anywhere in the input, the reference parser returns the raw input as
    // content with no tool calls. Gated so it only fires for parsers that opt
    // in (e.g. qwen3_coder, nemotron_nano).
    if config.passthrough_when_no_function
        && !message.contains(config.function_start_token.as_str())
        && !message.contains(config.tool_call_start_token.as_str())
    {
        return Ok((vec![], Some(message.to_string())));
    }

    // Back-off: outer wrapper missing but function/invoke tags are present —
    // parse the whole input as a single tool-call block. Qwen3-Coder uses this
    // in its reference parser. MiniMax uses the same path to recover complete
    // inner invokes when the outer wrapper opener is missing.
    //
    // Streaming recovery needs the orphan outer close marker as well as the
    // inner close marker. Otherwise a split `</tool_call>` / MiniMax close can
    // arrive after the jail has already released.
    if config.is_bare_function_mode(message)
        && (message.contains(config.function_end_token.as_str()) || config.allow_eof_recovery)
        && (message.contains(config.tool_call_end_token.as_str()) || config.allow_eof_recovery)
    {
        let calls = parse_tool_call_block(message, config, tools).unwrap_or_default();
        if !calls.is_empty() {
            // Preserve narration BEFORE the first `<function=...>` tag AND any
            // text AFTER the recovered closing marker so streaming output isn't
            // dropped on the back-off path.
            let marker_idx = message
                .find(config.function_start_token.as_str())
                .unwrap_or(0);
            let text = bare_recovery_surrounding_text(message, marker_idx, config);
            return Ok((calls, Some(text)));
        }
    }

    if config.strict_match
        && !message.contains(config.tool_call_start_token.as_str())
        && let Some(prefix) = prefix_before_orphan_xml_marker(message, config)
    {
        return Ok((vec![], Some(prefix)));
    }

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
    config: &XmlParserConfig,
    tools: Option<&[ToolDefinition]>,
) -> anyhow::Result<(String, Vec<ToolCallResponse>)> {
    let mut normal_text = String::new();
    let mut calls = Vec::new();
    let mut cursor = 0;

    let start_token = &config.tool_call_start_token;
    let end_token = &config.tool_call_end_token;

    while cursor < text.len() {
        // Find next tool call start.
        if let Some(start_pos) = xml_delimiter(&text[cursor..], start_token, config) {
            let abs_start = cursor + start_pos;
            let gap = &text[cursor..abs_start];
            if let Some((prefix, mut recovered_calls)) =
                recover_bare_xml_calls_in_span(gap, config, tools)?
            {
                normal_text.push_str(&prefix);
                calls.append(&mut recovered_calls);
            } else {
                normal_text.push_str(gap);
            }

            // Preserve ALL natural-language text — prefix, text between calls,
            // and text after the last call — and strip only the tool-call
            // markup (start marker through end marker). The gap before this
            // start token is appended above unconditionally; the block markup
            // itself is skipped when the cursor advances past `abs_end`.

            // Find the corresponding end token.
            if let Some(end_pos) = xml_delimiter(&text[abs_start..], end_token, config) {
                let abs_end = abs_start + end_pos + end_token.len();
                let block = &text[abs_start..abs_end];

                // Parse this tool call block.
                if let Ok(mut parsed_calls) = parse_tool_call_block(block, config, tools) {
                    calls.append(&mut parsed_calls);
                }

                cursor = abs_end;
            } else {
                // Recovery: outer end token absent (max_tokens / EOS truncation).
                // Gated on `allow_eof_recovery` so streaming early-exit doesn't
                // fire mid-stream. Strict XML families still require paired
                // inner invoke/parameter fences before a call is recovered.
                // Recovery also requires the trailing slice to contain a
                // function-start opener — structural signal that a real tool
                // call was emitted, so plain text starting with `<tool_call>`
                // is preserved verbatim.
                let block = &text[abs_start..];
                let function_start = &config.function_start_token;
                let looks_like_tool_call = block.contains(function_start.as_str())
                    || block.contains(config.parameter_start_token.as_str());
                if config.allow_eof_recovery
                    && looks_like_tool_call
                    && let Ok(mut parsed_calls) = parse_tool_call_block(block, config, tools)
                    && !parsed_calls.is_empty()
                {
                    calls.append(&mut parsed_calls);
                    break;
                }
                // No end marker and either no tool-call structure or
                // unrecoverable: a `<start_token>` with no closing markup is
                // natural text, not strippable markup, so preserve it verbatim.
                // Malformed/unrecoverable tool-call blocks keep the
                // drop-without-leak behavior (nothing appended).
                if !looks_like_tool_call {
                    normal_text.push_str(&text[abs_start..]);
                }
                break;
            }
        } else {
            // No more tool calls — preserve the trailing text after the last
            // parsed call verbatim (RULE: only tool-call markup is stripped).
            let gap = &text[cursor..];
            if let Some((prefix, mut recovered_calls)) =
                recover_bare_xml_calls_in_span(gap, config, tools)?
            {
                normal_text.push_str(&prefix);
                calls.append(&mut recovered_calls);
            } else {
                normal_text.push_str(gap);
            }
            break;
        }
    }

    let normal_text = if calls.is_empty() {
        normal_text.trim().to_string()
    } else {
        normal_text
    };
    Ok((normal_text, calls))
}

fn prefix_before_orphan_xml_marker(text: &str, config: &XmlParserConfig) -> Option<String> {
    [
        config.tool_call_end_token.as_str(),
        config.function_start_token.as_str(),
        config.function_end_token.as_str(),
        config.parameter_start_token.as_str(),
        config.parameter_end_token.as_str(),
    ]
    .into_iter()
    .filter_map(|marker| text.find(marker))
    .min()
    .map(|idx| text[..idx].trim().to_string())
}

fn recover_bare_xml_calls_in_span(
    span: &str,
    config: &XmlParserConfig,
    tools: Option<&[ToolDefinition]>,
) -> anyhow::Result<Option<(String, Vec<ToolCallResponse>)>> {
    if !config.backoff_when_no_wrapper {
        return Ok(None);
    }

    let Some(marker_idx) = span.find(config.function_start_token.as_str()) else {
        return Ok(None);
    };

    let tail = &span[marker_idx..];
    let has_inner_close = tail.contains(config.function_end_token.as_str());
    let has_outer_close = tail.contains(config.tool_call_end_token.as_str());
    if (!has_inner_close || !has_outer_close) && !config.allow_eof_recovery {
        return Ok(None);
    }

    let calls = parse_tool_call_block(tail, config, tools)?;
    if calls.is_empty() {
        return Ok(None);
    }

    tracing::warn!(
        why = "bare_function_gap_recovery",
        recovered_calls = calls.len(),
        recovered_bytes = tail.len(),
        kept_prefix_bytes = marker_idx,
        "XML recovery: recovered complete bare function block(s) before a later outer wrapper"
    );
    // Keep BOTH the prefix before the marker AND any narration after the
    // recovered close — otherwise trailing text in the gap is dropped.
    let text = bare_recovery_surrounding_text(span, marker_idx, config);
    Ok(Some((text, calls)))
}

/// Natural-language text preserved around a recovered bare-function block: the
/// prefix before the function-start marker at `marker_idx`, plus any narration
/// after the last recovered close marker (`</function>` or `</tool_call>`).
/// Both bare-call recovery paths would otherwise treat everything from the first
/// function marker onward as consumed and drop trailing text.
fn bare_recovery_surrounding_text(
    span: &str,
    marker_idx: usize,
    config: &XmlParserConfig,
) -> String {
    let prefix = &span[..marker_idx];
    let consumed_end = [
        config.function_end_token.as_str(),
        config.tool_call_end_token.as_str(),
    ]
    .into_iter()
    .filter_map(|tok| span.rfind(tok).map(|i| i + tok.len()))
    .max();
    let trailing = consumed_end.map(|end| &span[end..]).unwrap_or("");
    format!("{prefix}{trailing}")
}

/// Parse a single tool call block
/// Format: `<tool_call><function=name><parameter=key>value</parameter>...</function></tool_call>`
///
fn parse_tool_call_block(
    block: &str,
    config: &XmlParserConfig,
    tools: Option<&[ToolDefinition]>,
) -> anyhow::Result<Vec<ToolCallResponse>> {
    static M2_PARAMETERS: OnceLock<Regex> = OnceLock::new();
    let compile = || {
        Regex::new(&build_block_pattern(
            &config.parameter_start_token,
            &config.parameter_end_token,
            config.strict_match,
        ))
    };
    let custom;
    let parameter_regex = if config.strict_match
        && config.parameter_start_token == "<parameter name="
        && config.parameter_end_token == "</parameter>"
    {
        M2_PARAMETERS.get_or_init(|| compile().expect("valid MiniMax parameter pattern"))
    } else {
        custom = compile()?;
        &custom
    };

    let mut results = Vec::new();

    // MiniMax parameter payloads may contain function delimiters as literal
    // text. Other XML dialects retain their existing recovery grammar.
    let minimax = config.tool_call_start_token == "<minimax:tool_call>";
    let mut functions = Vec::new();
    if minimax {
        let mut cursor = 0;
        while let Some(start) = block[cursor..].find(config.function_start_token.as_str()) {
            let header = cursor + start + config.function_start_token.len();
            let Some(header_end) = block[header..].find('>') else {
                break;
            };
            let body = header + header_end + 1;
            let Some(end) = minimax_delimiter(&block[body..], &config.function_end_token) else {
                break;
            };
            functions.push((&block[header..body - 1], &block[body..body + end], true));
            cursor = body + end + config.function_end_token.len();
        }
    } else {
        let function_regex = Regex::new(&build_block_pattern(
            &config.function_start_token,
            &config.function_end_token,
            config.strict_match,
        ))?;
        for capture in function_regex.captures_iter(block) {
            functions.push((
                capture.get(1).map(|m| m.as_str()).unwrap_or(""),
                capture.get(2).map(|m| m.as_str()).unwrap_or(""),
                capture
                    .get(0)
                    .is_some_and(|m| m.as_str().contains(config.function_end_token.as_str())),
            ));
        }
    }
    for (function_name_raw, function_body, function_terminated) in functions {
        let function_name = strip_quotes(function_name_raw);

        if function_name.is_empty() {
            continue;
        }

        // Truncation guard: when a function block is recovered without its
        // `</function>` close (EOF / max_tokens cut) and its trailing
        // `<parameter=...>` value runs to raw end-of-input with no following
        // close marker, the value was cut off mid-stream. The lenient recovery
        // regex would capture the partial value via its `$` fallback, but an
        // unterminated value can't be trusted (e.g. "New York" may be a truncated
        // "New York City"), so drop the whole call rather than emit a guessed
        // argument. A value bounded by *any* close marker — `</parameter>`,
        // `</function>` (function terminated), or `</tool_call>` — is complete and
        // still recovered.
        if !function_terminated
            && let Some(open_idx) = function_body.rfind(config.parameter_start_token.as_str())
        {
            let after_value = &function_body[open_idx..];
            let value_bounded = after_value.contains(config.parameter_end_token.as_str())
                || after_value.contains(config.tool_call_end_token.as_str());
            if !value_bounded {
                continue;
            }
        }

        // Get parameter config for this function
        let param_config = get_arguments_config(function_name, tools);

        // Parse parameters from the function body.
        let mut parameters = ParsedObject::new();

        for param_cap in parameter_regex.captures_iter(function_body) {
            let param_name_raw = param_cap.get(1).map(|m| m.as_str().trim()).unwrap_or("");
            let param_name = strip_quotes(param_name_raw);
            let param_value = param_cap.get(2).map(|m| m.as_str()).unwrap_or("");

            if !param_name.is_empty() {
                let parsed_value =
                    convert_param_value(param_value, param_name, &param_config, function_name);
                // Keep the existing schema/null coercion, but string results
                // are not XML-decoded. Trimming matches MiniMax's documented
                // reference parser (`docs/tool_calling_guide.md`).
                let parsed_value =
                    if minimax && matches!(parsed_value, ParsedValue::Json(Value::String(_))) {
                        Value::String(param_value.trim().to_string()).into()
                    } else {
                        parsed_value
                    };
                parameters.insert(param_name.to_string(), parsed_value);
            }
        }

        // Create tool call response.
        let arguments_json = serde_json::to_string(&parameters)?;

        let tool_call = ToolCallResponse {
            id: format!("call-{}", Uuid::new_v4()),
            tp: ToolCallType::Function,
            function: CalledFunction {
                name: function_name.to_string(),
                arguments: arguments_json,
            },
        };

        results.push(tool_call);
    }

    Ok(results)
}

/// Type one Qwen invoke whose boundaries the shared scanner already owns.
/// Parameter values are literal text with one optional framing newline at each
/// end, as in Qwen's reference parser. Do not rediscover the function closer
/// with a regex: the same bytes can occur inside a parameter value.
pub fn parse_qwen_invoke(
    invoke: &str,
    tools: &[ToolDefinition],
) -> anyhow::Result<Option<ToolCallResponse>> {
    let Some(rest) = invoke.strip_prefix("<function=") else {
        return Ok(None);
    };
    let Some((name, body)) = rest.split_once('>') else {
        return Ok(None);
    };
    let name = strip_quotes(name.trim());
    if name.is_empty() {
        return Ok(None);
    }
    let Some(body) = body.strip_suffix("</function>") else {
        return Ok(None);
    };
    static PARAMETERS_RE: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| {
        Regex::new(&build_block_pattern("<parameter=", "</parameter>", false))
            .expect("static Qwen parameter pattern compiles")
    });
    let config = get_arguments_config(name, Some(tools));
    let mut parameters: HashMap<String, ParsedValue> = HashMap::new();
    for parameter in PARAMETERS_RE.captures_iter(body) {
        let key = strip_quotes(parameter.get(1).unwrap().as_str().trim());
        if key.is_empty() {
            continue;
        }
        let raw = parameter.get(2).unwrap().as_str();
        let raw = raw.strip_prefix('\n').unwrap_or(raw);
        let raw = raw.strip_suffix('\n').unwrap_or(raw);
        parameters.insert(
            key.into(),
            convert_prepared_param_value(raw.to_owned(), key, &config, name, &[]),
        );
    }
    Ok(Some(ToolCallResponse {
        id: format!("call-{}", Uuid::new_v4()),
        tp: ToolCallType::Function,
        function: CalledFunction {
            name: name.into(),
            arguments: serde_json::to_string(&parameters)?,
        },
    }))
}

/// Type one call whose name and raw `(key, value)` arguments a family scanner
/// already split. Values are literal text, typed by the tool schema exactly as
/// Qwen parameter values are, except that a boolean-typed value spelled as one of
/// `extra_true` (case-insensitive) is also `true`. Returns the arguments as a JSON
/// object string; later duplicates of a key replace earlier ones.
pub fn type_raw_arguments(
    name: &str,
    arguments: &[(&str, &str)],
    tools: &[ToolDefinition],
    extra_true: &[&str],
) -> anyhow::Result<String> {
    let config = get_arguments_config(name, Some(tools));
    let mut parameters: HashMap<String, ParsedValue> = HashMap::new();
    for (key, raw) in arguments {
        parameters.insert(
            (*key).into(),
            convert_prepared_param_value((*raw).to_owned(), key, &config, name, extra_true),
        );
    }
    Ok(serde_json::to_string(&parameters)?)
}

/// The coercion rules for one tool whose parameter declarations can come from
/// several locations in its schema.
pub(crate) struct QwenToolTypes {
    name: String,
    parameters: HashMap<String, SchemaCoercion>,
}

impl QwenToolTypes {
    pub(crate) fn new<'a>(
        name: &str,
        scope: &RefScope<'a>,
        declarations: impl IntoIterator<Item = (&'a String, Vec<&'a Value>)>,
    ) -> Self {
        let parameters = declarations
            .into_iter()
            .map(|(key, schemas)| {
                let param = match schemas.as_slice() {
                    [schema] => SchemaCoercion::new(schema, scope, &mut 4096),
                    _ => {
                        let union = scope.compose("anyOf", &schemas);
                        SchemaCoercion::new(&union, scope, &mut 4096)
                    }
                };
                (key.clone(), param)
            })
            .collect();
        Self {
            name: name.to_owned(),
            parameters,
        }
    }
}

/// Type already-delimited Qwen-format parameter values, in source order, as a JSON
/// object. For grammar owners that bound values themselves (a closing tag can be
/// value data) and so cannot hand `parse_qwen_invoke` a re-delimitable invoke.
pub(crate) fn type_qwen_arguments(
    name: &str,
    parameters: &[(String, String)],
    tools: &[QwenToolTypes],
) -> anyhow::Result<String> {
    let untyped = HashMap::new();
    let config = tools.iter().find(|tool| tool.name == name).map_or_else(
        || {
            tracing::warn!("Tool '{}' is not defined in the tools list.", name);
            &untyped
        },
        |tool| &tool.parameters,
    );
    let mut json = String::from("{");
    for (i, (key, raw)) in parameters.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        json.push_str(&serde_json::to_string(key)?);
        json.push(':');
        json.push_str(
            &convert_prepared_param_value(raw.clone(), key, config, name, &[]).json_text()?,
        );
    }
    json.push('}');
    Ok(json)
}

/// Whether [`type_qwen_arguments`] types every value of this parameter as its raw
/// text (a JSON string), so a prefix of the value can stream before it ends.
pub(crate) fn qwen_value_is_raw_string(name: &str, key: &str, tools: &[QwenToolTypes]) -> bool {
    tools
        .iter()
        .find(|tool| tool.name == name)
        .and_then(|tool| tool.parameters.get(key))
        .is_some_and(|schema| {
            // Match final coercion of direct strings, including the null special case.
            schema.direct_type.as_deref() == Some("string")
                && schema.allowed_types.contains(&SchemaType::String)
                && !schema.allowed_types.contains(&SchemaType::Null)
        })
}

/// Extract argument configuration for a function from the tool definitions.
/// Returns bounded coercion hints for each parameter without expanding references.
fn get_arguments_config(
    func_name: &str,
    tools: Option<&[ToolDefinition]>,
) -> HashMap<String, SchemaCoercion> {
    let Some(tools) = tools else {
        return HashMap::new();
    };

    for tool in tools {
        if tool.name == func_name {
            if let Some(params) = &tool.parameters
                && let Some(properties) = params.get("properties").unwrap_or(params).as_object()
            {
                let scope = RefScope::new(params);
                return properties
                    .iter()
                    .map(|(k, v)| (k.clone(), SchemaCoercion::new(v, &scope, &mut 4096)))
                    .collect();
            }
            return HashMap::new();
        }
    }

    tracing::warn!("Tool '{}' is not defined in the tools list.", func_name);
    HashMap::new()
}

#[derive(Debug, Clone)]
struct SchemaCoercion {
    direct_type: Option<String>,
    allowed_types: HashSet<SchemaType>,
    has_type_constraints: bool,
}

impl SchemaCoercion {
    fn new(schema: &Value, scope: &RefScope<'_>, remaining: &mut usize) -> Self {
        let direct_type = schema
            .get("type")
            .and_then(Value::as_str)
            .map(str::to_lowercase);
        let (allowed_types, has_type_constraints) =
            collect_allowed_types_in_scope(scope, schema, LiteralTypes::DeclaredFirst, remaining);
        Self {
            direct_type,
            allowed_types,
            has_type_constraints,
        }
    }

    #[cfg(test)]
    fn local(schema: &Value) -> Self {
        Self::new(schema, &RefScope::new(schema), &mut 4096)
    }
}

/// Convert parameter value based on its type in the schema.
/// This matches the behavior of the Python implementation.
/// Converts a string parameter value from XML into a typed JSON Value.
///
/// # Examples
///
/// **String types:**
/// ```text
/// Input:  param_value="hello world", param_type="string"
/// Output: Value::String("hello world")
/// ```
///
/// ```text
/// Input:  param_value="42", param_type="string"
/// Output: Value::String("42")
/// ```
///
/// **Integer types:**
/// ```text
/// Input:  param_value="42", param_type="integer"
/// Output: Value::Number(42)
///
/// Input:  param_value="not_a_number", param_type="int"
/// Output: Value::String("not_a_number")  // Falls back to string with warning
/// ```
///
/// **Float/Number types:**
/// ```text
/// Input:  param_value="3.14", param_type="number"
/// Output: Value::Number(3.14)
///
/// Input:  param_value="42.0", param_type="float"
/// Output: Value::Number(42)  // Whole numbers stored as integers
/// ```
///
/// **Boolean types:**
/// ```text
/// Input:  param_value="true", param_type="boolean"
/// Output: Value::Bool(true)
///
/// Input:  param_value="yes", param_type="bool"
/// Output: Value::Bool(false)  // Falls back to false with warning
/// ```
///
/// **Complex types (objects/arrays):**
/// ```text
/// Input:  param_value='{"key": "value"}', param_type="object"
/// Output: Value::Object({"key": "value"})
///
/// Input:  param_value="[1, 2, 3]", param_type="array"
/// Output: Value::Array([1, 2, 3])
///
/// Input:  param_value="{'key': 'value'}", param_type="dict"
/// Output: Value::Object({"key": "value"})  // Uses ast.literal_eval-style parsing
/// ```
///
/// **Special cases:**
/// ```text
/// Input:  param_value="&lt;tag&gt;", param_type="string"
/// Output: Value::String("<tag>")  // HTML entities are unescaped
///
/// Input:  param_value="123", param_type=<undefined/not in schema>
/// Output: Value::String("123")  // Unknown params returned as strings
/// ```
///
/// # Arguments
///
/// * `param_value` - The raw string value from XML parameter
/// * `param_name` - The parameter name (used for schema lookup and error messages)
/// * `param_config` - Schema defining expected types for each parameter
/// * `func_name` - The function/tool name (used for error messages)
///
/// # Type Aliases
///
/// The function recognizes various type name aliases:
/// - Strings: "string", "str", "text", "varchar", "char", "enum"
/// - Integers: "int", "integer", "int32", "int64", "uint", "long", "short", "unsigned"
/// - Numbers: "number", "num", "float", "float32", "float64", "double"
/// - Booleans: "boolean", "bool", "binary"
/// - Objects: "object", "dict", "dictionary"
/// - Arrays: "array", "arr", "list"
fn convert_param_value(
    param_value: &str,
    param_name: &str,
    param_config: &HashMap<String, SchemaCoercion>,
    func_name: &str,
) -> ParsedValue {
    convert_prepared_param_value(
        html_unescape(param_value.trim()),
        param_name,
        param_config,
        func_name,
        &[],
    )
}

fn convert_prepared_param_value(
    param_value: String,
    param_name: &str,
    param_config: &HashMap<String, SchemaCoercion>,
    func_name: &str,
    extra_true: &[&str],
) -> ParsedValue {
    if param_value.trim().eq_ignore_ascii_case("null") {
        if param_config.get(param_name).is_some_and(|schema| {
            schema.allowed_types.contains(&SchemaType::String)
                && !schema.allowed_types.contains(&SchemaType::Null)
        }) {
            return Value::String(param_value).into();
        }
        return Value::Null.into();
    }

    // Check if parameter is in config
    if !param_config.contains_key(param_name) {
        tracing::debug!(
            "Parsed parameter '{}' is not defined in the tool parameters for tool '{}', directly returning the string value.",
            param_name,
            func_name
        );
        return Value::String(param_value).into();
    }

    // Get the type from schema.
    let param_schema = param_config.get(param_name);
    let direct_type = param_schema
        .and_then(|schema| schema.direct_type.clone())
        .filter(|name| {
            categorize_type(name).is_some_and(|category| {
                param_schema.is_some_and(|schema| {
                    schema.allowed_types.contains(&category)
                        // `Number` without `Integer` admits only non-integral
                        // numbers; the direct `number` branch would coerce `42`.
                        && (category != SchemaType::Number
                            || schema.allowed_types.contains(&SchemaType::Integer))
                })
            })
        })
        // Keep explicit custom types on the legacy literal-eval path when
        // there are no recognized constraints to resolve instead.
        .or_else(|| {
            param_schema
                .filter(|schema| !schema.has_type_constraints)
                .and_then(|schema| schema.direct_type.as_ref())
                .filter(|name| categorize_type(name).is_none())
                .cloned()
        })
        // References and allOf can leave a single effective boolean type without
        // a direct local `type`. Preserve the legacy malformed-boolean fallback
        // (`yes` -> false) for that constrained case.
        .or_else(|| {
            param_schema.and_then(|schema| {
                (schema.allowed_types.len() == 1
                    && schema.allowed_types.contains(&SchemaType::Boolean))
                .then(|| "boolean".to_string())
            })
        });

    let param_type = match direct_type {
        Some(t) => t,
        None => {
            // No scalar `type` string. The schema may still constrain the value
            // via a union: `anyOf`/`oneOf`, a `type: [..]` array, or OpenAPI
            // `nullable`. Resolve the allowed alternatives and coerce ONLY to a
            // type the union permits — a bare `42` for `anyOf:[string,null]`
            // must stay the string "42", not become the JSON number 42. When no
            // union is present, fall back to the documented string behavior.
            if let Some(schema) = param_schema {
                let allowed = &schema.allowed_types;
                if !allowed.is_empty() {
                    return coerce_union_value(&param_value, allowed);
                }
            }
            "string".to_string()
        }
    };

    // The follow `match` block follows this rough pattern for each block:
    // 1. Match `param_type` against predefined string representations of each type,
    // 2. Parse the string value and convert it to the appropriate Rust JSON Value type.
    // Each branch handles a category of type aliases (e.g., "int"/"integer"/"int32" all map to i64).
    // If parsing fails, we log a warning and fall back to returning the value as a string.
    match param_type.as_str() {
        "string" | "str" | "text" | "varchar" | "char" | "enum" => {
            Value::String(param_value).into()
        }

        // Integer types: Parse as i64, fall back to string on error.
        // Matches: "int", "integer", "int32", "uint", "unsigned", "long", "short", etc.
        t if t.starts_with("int")
            || t.starts_with("uint")
            || t.starts_with("long")
            || t.starts_with("short")
            || t.starts_with("unsigned") =>
        {
            // Preserve integral decimal and exponent tokens without expanding large exponents.
            match coerce_integral_number(param_value.trim()) {
                Some(coerced) => coerced,
                None => {
                    tracing::warn!(
                        "Parsed value '{}' of parameter '{}' is not an integer in tool '{}', degenerating to string.",
                        param_value,
                        param_name,
                        func_name
                    );
                    Value::String(param_value).into()
                }
            }
        }

        // Preserve valid JSON number text without a floating-point roundtrip.
        t if t.starts_with("num") || t.starts_with("float") => {
            coerce_number_value(param_value.trim())
                .unwrap_or_else(|| Value::String(param_value).into())
        }

        // Boolean types: Only "true" or "false" (case-insensitive) are valid,
        // plus the caller's `extra_true` spellings. Any other value defaults to
        // false with a warning.
        "boolean" | "bool" | "binary" => {
            let lower_val = param_value.trim().to_lowercase();
            if extra_true.iter().any(|alias| lower_val == *alias) {
                return Value::Bool(true).into();
            }
            if lower_val != "true" && lower_val != "false" {
                tracing::warn!(
                    "Parsed value '{}' of parameter '{}' is not a boolean (`true` or `false`) in tool '{}', degenerating to false.",
                    param_value,
                    param_name,
                    func_name
                );
            }
            Value::Bool(lower_val == "true").into()
        }

        // Complex types (objects/arrays): Try JSON parsing, then fall back to Python-style
        // `ast.literal_eval` (or our own barebones version of it for the purposes of this
        // parser).
        // Matches: "object", "array", "arr", "dict", "dictionary", "list", etc.
        // This handles both JSON syntax ({"a": 1}) and Python syntax ({'a': 1}).
        t if t == "object"
            || t == "array"
            || t == "arr"
            || t.starts_with("dict")
            || t.starts_with("list") =>
        {
            let expected = if t == "object" || t.starts_with("dict") {
                SchemaType::Object
            } else {
                SchemaType::Array
            };
            if let Some(value) = raw_json_container(&param_value, Some(expected)) {
                return value;
            }

            // Try JSON parsing first (standard JSON with double quotes).
            if let Ok(json_val) = serde_json::from_str::<Value>(&param_value) {
                return json_val.into();
            }

            tracing::warn!(
                "Parsed value '{}' of parameter '{}' cannot be parsed with json.loads in tool '{}', will try other methods to parse it.",
                param_value,
                param_name,
                func_name
            );

            // Try `ast.literal_eval` equivalent (handles Python-style single quotes, etc.).
            if let Ok(json_val) = try_literal_eval(&param_value) {
                return json_val;
            }

            tracing::warn!(
                "Parsed value '{}' of parameter '{}' cannot be converted via Python `ast.literal_eval()` in tool '{}', degenerating to string.",
                param_value,
                param_name,
                func_name
            );
            Value::String(param_value).into()
        }

        // Unknown/custom types: Attempt best-effort parsing via `literal_eval`.
        // This allows for flexible type names while still trying to parse structured data
        _ => {
            if let Some(value) = raw_json_container(&param_value, None) {
                return value;
            }
            // Unknown type, try `literal_eval`.
            if let Ok(json_val) = try_literal_eval(&param_value) {
                return json_val;
            }

            tracing::warn!(
                "Parsed value '{}' of parameter '{}' cannot be converted via Python `ast.literal_eval()` in tool '{}', degenerating to string.",
                param_value,
                param_name,
                func_name
            );
            Value::String(param_value).into()
        }
    }
}

/// Whether numeric text denotes an integral value (`42`, `21.0`, `1e3`), which
/// a schema that admits only non-integral numbers must not coerce.
fn is_integral_number_text(value: &str) -> bool {
    integral_number_text(value) == Some(true)
}

/// Whether the text is shaped like a decimal number literal at all.
fn is_number_text(value: &str) -> bool {
    integral_number_text(value).is_some()
}

/// Decide integrality on the literal text, never through `f64`: `Some(true)`
/// when every digit right of the (exponent-shifted) decimal point is zero,
/// `Some(false)` for a non-integral number, `None` when the text is not a
/// decimal literal (`[+-]digits[.digits][e[+-]digits]`). `1.0000000000000001`
/// and `9007199254740992.5` are non-integral even though they round to whole
/// `f64`s; `1e-400` is non-integral even though it underflows to `0.0`.
fn integral_number_text(value: &str) -> Option<bool> {
    let unsigned = value.strip_prefix(['+', '-']).unwrap_or(value);
    let (mantissa, exponent) = match unsigned.split_once(['e', 'E']) {
        Some((mantissa, exponent)) => {
            let digits = exponent.strip_prefix(['+', '-']).unwrap_or(exponent);
            if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
                return None;
            }
            // An exponent too large to parse saturates: it only moves the point
            // further in the same direction.
            let magnitude = digits.parse::<i64>().unwrap_or(i64::MAX);
            (
                mantissa,
                if exponent.starts_with('-') {
                    -magnitude
                } else {
                    magnitude
                },
            )
        }
        None => (unsigned, 0),
    };
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    if (whole.is_empty() && fraction.is_empty())
        || !whole
            .bytes()
            .chain(fraction.bytes())
            .all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    // Digits at or beyond the shifted point must all be zero.
    let digits = format!("{whole}{fraction}");
    let point = i64::try_from(whole.len()).ok()?.saturating_add(exponent);
    let fractional_from = usize::try_from(point.max(0)).unwrap_or(usize::MAX);
    Some(
        digits
            .bytes()
            .skip(fractional_from.min(digits.len()))
            .all(|byte| byte == b'0'),
    )
}

fn value_matches(v: &ParsedValue, allowed: &HashSet<SchemaType>) -> bool {
    let cat = match v {
        ParsedValue::Json(value) => value_category(value),
        ParsedValue::RawNumber(raw) => {
            if coerce_integral_number(raw.get()).is_some() {
                SchemaType::Integer
            } else {
                SchemaType::Number
            }
        }
        ParsedValue::RawJson(raw) => match raw.get().as_bytes().first() {
            Some(b'{') => SchemaType::Object,
            Some(b'[') => SchemaType::Array,
            _ => return false,
        },
        ParsedValue::Array(_) => SchemaType::Array,
        ParsedValue::Object(_) => SchemaType::Object,
    };
    // `Number` alone means a non-integral number; an integral value needs `Integer`.
    allowed.contains(&cat)
}

fn coerce_number_value(value: &str) -> Option<ParsedValue> {
    if let Some(integer) = coerce_integral_number(value) {
        return Some(integer);
    }
    if value.starts_with(|ch: char| ch == '-' || ch.is_ascii_digit())
        && let Some(number) = raw_number_literal(value)
    {
        return Some(number);
    }
    // Preserve accepted Python-like spellings by normalizing digits, never by
    // converting through f64.
    normalize_decimal_spelling(value)
}

/// Coerce a raw XML value to one of the types a union schema allows. Tries
/// structured (object/array) parsing only when the union permits it, then
/// integer, number, and boolean, and finally falls back to a string. A value
/// that matches none of the allowed types degenerates to a string (documented
/// behavior) rather than being force-parsed into a disallowed JSON type.
fn coerce_union_value(value: &str, allowed: &HashSet<SchemaType>) -> ParsedValue {
    // `null` is already handled by the caller before schema lookup.
    if allowed.contains(&SchemaType::Object) || allowed.contains(&SchemaType::Array) {
        if let Some(value) = raw_json_container(value, None)
            && value_matches_category(&value, allowed)
        {
            return value;
        }
        // Number-shaped text is decided by the exact numeric branches below,
        // never by a storage category.
        if !is_number_text(value.trim())
            && let Ok(json_val) = try_literal_eval(value)
            && value_matches(&json_val, allowed)
        {
            return json_val;
        }
    }

    if allowed.contains(&SchemaType::Integer)
        && let Some(coerced) = coerce_integral_number(value.trim())
    {
        return coerced;
    }

    if allowed.contains(&SchemaType::Number)
        && (allowed.contains(&SchemaType::Integer) || !is_integral_number_text(value.trim()))
        && let Some(number) = coerce_number_value(value.trim())
    {
        return number;
    }

    if allowed.contains(&SchemaType::Boolean) {
        let lower = value.trim().to_lowercase();
        if lower == "true" || lower == "false" {
            return Value::Bool(lower == "true").into();
        }
    }

    Value::String(value.to_string()).into()
}

fn raw_json_container(value: &str, expected: Option<SchemaType>) -> Option<ParsedValue> {
    let trimmed = value.trim();
    let category = match trimmed.as_bytes().first()? {
        b'{' => SchemaType::Object,
        b'[' => SchemaType::Array,
        _ => return None,
    };
    if expected.is_some_and(|expected| expected != category) {
        return None;
    }
    parsed_json_literal(trimmed)
}

fn value_matches_category(value: &ParsedValue, allowed: &HashSet<SchemaType>) -> bool {
    match value {
        ParsedValue::RawJson(raw) => match raw.get().as_bytes().first() {
            Some(b'{') => allowed.contains(&SchemaType::Object),
            Some(b'[') => allowed.contains(&SchemaType::Array),
            _ => false,
        },
        ParsedValue::Object(_) => allowed.contains(&SchemaType::Object),
        ParsedValue::Array(_) => allowed.contains(&SchemaType::Array),
        _ => false,
    }
}

/// Try to parse a value similar to Python's ast.literal_eval.
/// This is a simplified version that handles common cases.
fn try_literal_eval(s: &str) -> Result<ParsedValue, ()> {
    // First try standard JSON
    if let Some(val) = parsed_json_literal(s) {
        return Ok(val);
    }

    // Try to handle Python-style literals (single quotes, True/False/None).
    // Tokenize so the keyword rewrites only touch code OUTSIDE quoted strings —
    // a global `replace` would corrupt real data (`{'message': 'True story'}`
    // must NOT become `{"message": "true story"}`).
    let normalized = normalize_python_literal(s);

    parsed_json_literal(&normalized).ok_or(())
}

/// Convert a Python-style literal into a JSON-ish string: swap single-quote
/// string delimiters for double quotes and rewrite the bareword constants
/// `True`/`False`/`None` -> `true`/`false`/`null`, but ONLY outside quoted
/// strings. String contents (including any literal `True`/`None` words, embedded
/// quotes, and backslash escapes) are preserved verbatim so real argument data
/// isn't mangled.
fn normalize_python_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    // The quote char that opened the current string, if we're inside one.
    let mut string_delim: Option<char> = None;
    // Accumulates a run of identifier chars so we can match whole keywords only.
    let mut ident = String::new();

    // Flush a pending bareword, rewriting the Python constants.
    fn flush_ident(ident: &mut String, out: &mut String) {
        match ident.as_str() {
            "True" => out.push_str("true"),
            "False" => out.push_str("false"),
            "None" => out.push_str("null"),
            other => out.push_str(other),
        }
        ident.clear();
    }

    while let Some(c) = chars.next() {
        if let Some(delim) = string_delim {
            // Inside a string: copy verbatim, tracking escapes and the close.
            if c == '\\' {
                out.push(c);
                if let Some(escaped) = chars.next() {
                    out.push(escaped);
                }
            } else if c == delim {
                // Close the string; JSON always uses double quotes.
                out.push('"');
                string_delim = None;
            } else if c == '"' {
                // A literal double quote inside a single-quoted string must be
                // escaped once we re-delimit with double quotes.
                out.push_str("\\\"");
            } else {
                out.push(c);
            }
            continue;
        }

        if c.is_alphanumeric() || c == '_' {
            ident.push(c);
            continue;
        }
        if !ident.is_empty() {
            flush_ident(&mut ident, &mut out);
        }

        if c == '\'' || c == '"' {
            // Open a string; emit a double quote as the JSON delimiter.
            out.push('"');
            string_delim = Some(c);
        } else {
            if c == ']' || c == '}' {
                // Python allows one trailing comma (`[1, 2,]`, `{'a': 1,}`); `[,]` stays invalid.
                let body = out.trim_end();
                if let Some(head) = body.strip_suffix(',')
                    && !head.trim_end().ends_with(['[', '{', ','])
                {
                    out.truncate(head.len());
                }
            }
            out.push(c);
        }
    }
    if !ident.is_empty() {
        flush_ident(&mut ident, &mut out);
    }
    out
}

/// Simple HTML unescape for common entities.
fn html_unescape(s: &str) -> String {
    s.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
        .replace("&quot;", "\"")
        .replace("&#x27;", "'")
        .replace("&#39;", "'")
}

#[cfg(test)]
mod strip_quotes_tests {
    use super::strip_quotes;

    #[test]
    fn single_quote_char_does_not_panic() {
        // Regression: a lone quote matched both ends and sliced [1..0] -> panic.
        assert_eq!(strip_quotes("'"), "'");
        assert_eq!(strip_quotes("\""), "\"");
    }

    #[test]
    fn strips_matched_pairs_only() {
        assert_eq!(strip_quotes("\"hi\""), "hi");
        assert_eq!(strip_quotes("'hi'"), "hi");
        assert_eq!(strip_quotes("\"\""), "");
        assert_eq!(strip_quotes("bare"), "bare");
        assert_eq!(strip_quotes("\"mismatch'"), "\"mismatch'");
    }
}

#[cfg(test)]
mod coderabbit_fix_tests {
    use super::*;
    use serde_json::json;

    fn one_param(name: &str, schema: Value) -> HashMap<String, SchemaCoercion> {
        let mut m = HashMap::new();
        m.insert(name.to_string(), SchemaCoercion::local(&schema));
        m
    }

    fn ser(pv: &ParsedValue) -> String {
        serde_json::to_string(pv).unwrap()
    }

    // Finding 1: integer-schema values outside i64 range stay JSON numbers.
    #[test]
    fn large_integer_schema_value_stays_a_number() {
        let cfg = one_param("x", json!({"type": "integer"}));
        // 21 digits — well past i64::MAX. Old code degenerated this to a string.
        let pv = convert_param_value("123456789012345678901", "x", &cfg, "f");
        assert_eq!(ser(&pv), "123456789012345678901");
        assert_ne!(ser(&pv), "\"123456789012345678901\"");

        // In-range integers and non-numeric fallback still behave.
        assert_eq!(ser(&convert_param_value("42", "x", &cfg, "f")), "42");
        assert_eq!(ser(&convert_param_value("abc", "x", &cfg, "f")), "\"abc\"");
    }

    // Finding 2: Python keyword rewrites must not touch quoted string contents.
    #[test]
    fn python_keywords_inside_strings_are_preserved() {
        let v = try_literal_eval("{'message': 'True story'}").unwrap();
        assert_eq!(v, json!({"message": "True story"}));

        // Bare constants OUTSIDE strings still convert.
        let v = try_literal_eval("[True, False, None]").unwrap();
        assert_eq!(v, json!([true, false, null]));

        // Full path through convert_param_value with an object schema.
        let cfg = one_param("x", json!({"type": "object"}));
        let pv = convert_param_value("{'message': 'True story'}", "x", &cfg, "f");
        assert_eq!(ser(&pv), r#"{"message":"True story"}"#);
        // The previously-wrong "true story" must NOT appear.
        assert!(!ser(&pv).contains("true story"));
    }

    #[test]
    fn python_literal_trailing_commas() {
        let v = try_literal_eval("{'year': 2026, 'tags': ['gpu', 'mem',],}").unwrap();
        assert_eq!(v, json!({"year": 2026, "tags": ["gpu", "mem"]}));
        assert_eq!(try_literal_eval("[1 , ]").unwrap(), json!([1]));
        assert_eq!(try_literal_eval("['a,]']").unwrap(), json!(["a,]"]));
        for bad in ["[,]", "[1,,]", "{,}"] {
            assert!(try_literal_eval(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn python_literal_rejects_excessive_nesting() {
        for (open, close) in [("[", "]"), ("{'item':", "}"), ("[{'item':", "}]")] {
            let input = format!("{}None{}", open.repeat(3000), close.repeat(3000));
            assert!(try_literal_eval(&input).is_err());
        }
    }

    #[test]
    fn python_literal_nested_numbers_preserve_exact_tokens() {
        let cfg = one_param("x", json!({"type": "object"}));
        let pv = convert_param_value(
            "{'amount':9007199254740992.5,'tiny':1e-400,'values':[9007199254740992.5,1e-400]}",
            "x",
            &cfg,
            "f",
        );
        assert_eq!(
            ser(&pv),
            r#"{"amount":9007199254740992.5,"tiny":1e-400,"values":[9007199254740992.5,1e-400]}"#
        );
    }

    // Finding 3: union schemas coerce only to an allowed alternative.
    #[test]
    fn union_schema_coerces_to_allowed_type_only() {
        let cfg = one_param(
            "x",
            json!({"type": ["number", "null"], "anyOf": [{"type": "integer"}]}),
        );
        assert_eq!(ser(&convert_param_value("42", "x", &cfg, "f")), "42");
        assert_eq!(
            ser(&convert_param_value("1.25", "x", &cfg, "f")),
            "\"1.25\""
        );

        // anyOf [string, null] + "42": stays a string (was the JSON number 42).
        let cfg = one_param(
            "x",
            json!({"anyOf": [{"type": "string"}, {"type": "null"}]}),
        );
        let pv = convert_param_value("42", "x", &cfg, "f");
        assert_eq!(ser(&pv), "\"42\"");
        assert_ne!(ser(&pv), "42");

        // anyOf [integer, null] + "42": becomes a number.
        let cfg = one_param(
            "x",
            json!({"anyOf": [{"type": "integer"}, {"type": "null"}]}),
        );
        assert_eq!(ser(&convert_param_value("42", "x", &cfg, "f")), "42");

        // oneOf [object, null] + object literal: still JSON-parsed.
        let cfg = one_param(
            "x",
            json!({"oneOf": [{"type": "object"}, {"type": "null"}]}),
        );
        assert_eq!(
            ser(&convert_param_value("{\"a\": 1}", "x", &cfg, "f")),
            r#"{"a":1}"#
        );

        // type: ["number", "null"] + "3.14": becomes a float.
        let cfg = one_param("x", json!({"type": ["number", "null"]}));
        assert_eq!(ser(&convert_param_value("3.14", "x", &cfg, "f")), "3.14");

        // No alternative matches "42" -> documented string fallback.
        let cfg = one_param(
            "x",
            json!({"anyOf": [{"type": "boolean"}, {"type": "null"}]}),
        );
        assert_eq!(ser(&convert_param_value("42", "x", &cfg, "f")), "\"42\"");
    }

    #[test]
    fn ref_siblings_intersect_without_copying_the_target_schema() {
        let parameters = json!({
            "type": "object",
            "$defs": {"Text": {"type": ["string", "null"]}},
            "properties": {
                "x": {"$ref": "#/$defs/Text", "type": "string", "nullable": true}
            }
        });
        let tool = ToolDefinition {
            name: "f".into(),
            parameters: Some(parameters.clone()),
        };
        let config = get_arguments_config("f", Some(&[tool]));
        assert_eq!(ser(&convert_param_value("null", "x", &config, "f")), "null");
        assert_eq!(ser(&convert_param_value("42", "x", &config, "f")), "\"42\"");
    }

    #[test]
    fn direct_type_remains_authoritative_with_unconstrained_all_of() {
        let config = one_param(
            "x",
            json!({
                "type": "boolean", "allOf": [{"description": "flag"}]
            }),
        );
        assert_eq!(ser(&convert_param_value("yes", "x", &config, "f")), "false");
    }

    #[test]
    fn all_of_type_intersection_rejects_a_fractional_number_hint() {
        let config = one_param(
            "x",
            json!({"type": "number", "allOf": [{"type": "integer"}]}),
        );
        assert_eq!(ser(&convert_param_value("1", "x", &config, "f")), "1");
        assert_eq!(
            ser(&convert_param_value("1.25", "x", &config, "f")),
            "\"1.25\""
        );
    }

    fn bare_config() -> XmlParserConfig {
        XmlParserConfig {
            backoff_when_no_wrapper: true,
            allow_eof_recovery: true,
            ..XmlParserConfig::default()
        }
    }

    fn str_tool(name: &str) -> ToolDefinition {
        ToolDefinition {
            name: name.to_string(),
            parameters: Some(json!({
                "type": "object",
                "properties": {"k": {"type": "string"}},
            })),
        }
    }

    // Finding 4, path A: back-off recovery keeps trailing narration.
    #[test]
    fn backoff_recovery_preserves_trailing_text() {
        let tools = vec![str_tool("get_weather")];
        // No outer <tool_call> wrapper -> is_bare_function_mode fires (path A).
        let message = "Before<function=get_weather><parameter=k>v</parameter></function>After";
        let (calls, content) =
            try_tool_call_parse_xml(message, &bare_config(), Some(&tools)).unwrap();
        assert_eq!(calls.len(), 1);
        // Old code returned only the prefix "Before" and dropped "After".
        assert_eq!(content.as_deref(), Some("BeforeAfter"));
    }

    // Finding 4, path B: gap recovery before a later wrapper keeps trailing text.
    #[test]
    fn gap_recovery_preserves_trailing_text() {
        let tools = vec![str_tool("a"), str_tool("b")];
        // A bare function in the gap, then a real <tool_call> block. The " mid "
        // narration after the recovered </function> must survive.
        let message = "Intro<function=a><parameter=k>v</parameter></function> mid \
            <tool_call><function=b><parameter=k>v</parameter></function></tool_call>";
        let (calls, content) =
            try_tool_call_parse_xml(message, &bare_config(), Some(&tools)).unwrap();
        assert_eq!(calls.len(), 2);
        let content = content.unwrap();
        assert!(content.contains("Intro"), "prefix kept: {content:?}");
        assert!(content.contains("mid"), "trailing kept: {content:?}");
    }
}

#[cfg(test)]
mod integral_number_tests {
    use super::coerce_integral_number;

    #[test]
    fn large_integral_numbers_keep_their_exact_spelling_without_expansion() {
        for raw in ["123456789012345678901234567890.0", "1e100000"] {
            let value = coerce_integral_number(raw).expect("integral JSON number");
            assert_eq!(serde_json::to_string(&value).unwrap(), raw);
        }
        for raw in ["42.0000000000000001", "1e-400", "true", "\"42\""] {
            assert!(coerce_integral_number(raw).is_none(), "{raw}");
        }
    }
}

#[cfg(test)]
mod schema_composition_tests {
    use super::*;
    use crate::tool_calling::arguments::schema::scope::RefScope;
    use serde_json::json;

    fn one_param(name: &str, schema: Value) -> HashMap<String, SchemaCoercion> {
        let mut m = HashMap::new();
        m.insert(name.to_string(), SchemaCoercion::local(&schema));
        m
    }

    fn document_config(parameters: Value) -> HashMap<String, SchemaCoercion> {
        let tool = ToolDefinition {
            name: "f".into(),
            parameters: Some(parameters),
        };
        get_arguments_config("f", Some(&[tool]))
    }

    #[test]
    fn declared_types_override_only_contradicting_enum_types() {
        for schema in [
            json!({"type":"integer","enum":["auto"]}),
            json!({"$ref":"#/$defs/count"}),
            json!({"allOf":[{"$ref":"#/$defs/count"}]}),
            json!({"anyOf":[{"$ref":"#/$defs/count"},{"type":"null"}]}),
        ] {
            let config = document_config(
                json!({"type":"object", "$defs":{"count":{"type":"integer","enum":["auto"]}}, "properties":{"x":schema}}),
            );
            assert_eq!(
                serde_json::to_string(&convert_param_value("5", "x", &config, "f")).unwrap(),
                "5"
            );
        }
        for (schema, raw, expected) in [
            (
                json!({"type":"array","enum":["temperature"],"items":{"type":"string"}}),
                "[\"temperature\",\"humidity\"]",
                "[\"temperature\",\"humidity\"]",
            ),
            (json!({"type":"string","enum":["5"]}), "5", "\"5\""),
            (
                json!({"type":["string","null"],"enum":["5",null]}),
                "5",
                "\"5\"",
            ),
            (json!({"type":"integer","enum":[5]}), "5", "5"),
        ] {
            assert_eq!(
                serde_json::to_string(&convert_param_value(raw, "x", &one_param("x", schema), "f"))
                    .unwrap(),
                expected
            );
        }
    }

    fn ser(pv: &ParsedValue) -> String {
        serde_json::to_string(pv).unwrap()
    }

    #[test]
    fn ref_to_object_definition_parses_json_object() {
        let cfg = document_config(json!({
            "type": "object",
            "$defs": {"Category": {"type": "object", "properties": {
                "label": {"type": "string"}, "children": {"type": "array"}}}},
            "properties": {"category": {"$ref": "#/$defs/Category"}}
        }));
        assert_eq!(
            ser(&convert_param_value(
                r#"{"label": "Garden Tools", "children": []}"#,
                "category",
                &cfg,
                "f"
            )),
            r#"{"label":"Garden Tools","children":[]}"#
        );
    }

    #[test]
    fn ref_to_string_definition_keeps_numeric_text() {
        let cfg = document_config(json!({
            "type": "object",
            "$defs": {"Code": {"type": "string"}},
            "properties": {"code": {"$ref": "#/$defs/Code"}}
        }));
        assert_eq!(
            ser(&convert_param_value("123", "code", &cfg, "f")),
            "\"123\""
        );
    }

    #[test]
    fn ref_through_definitions_section_coerces_integer() {
        let cfg = document_config(json!({
            "type": "object",
            "definitions": {"Count": {"type": "integer"}},
            "properties": {"count": {"$ref": "#/definitions/Count"}}
        }));
        assert_eq!(ser(&convert_param_value("7", "count", &cfg, "f")), "7");
    }

    #[test]
    fn not_string_coerces_numeric_text() {
        let cfg = one_param("count", json!({"not": {"type": "string"}}));
        assert_eq!(
            ser(&convert_param_value("-2500", "count", &cfg, "f")),
            "-2500"
        );
        assert_eq!(
            ser(&convert_param_value("hello", "count", &cfg, "f")),
            "\"hello\""
        );
    }

    #[test]
    fn not_integer_keeps_integral_text_as_string() {
        let cfg = one_param("x", json!({"not": {"type": "integer"}}));
        assert_eq!(ser(&convert_param_value("42", "x", &cfg, "f")), "\"42\"");
    }

    #[test]
    fn integer_condition_keeps_the_fractional_else_branch() {
        let cfg = one_param(
            "amount",
            json!({"type": "number", "if": {"type": "integer"}, "then": {"minimum": 1}, "else": {"type": "number"}}),
        );
        assert_eq!(
            ser(&convert_param_value("21.5", "amount", &cfg, "f")),
            "21.5"
        );
        assert_eq!(ser(&convert_param_value("3", "amount", &cfg, "f")), "3");
        // Excluding integers keeps non-integral numbers and rejects integral text.
        let cfg = one_param("x", json!({"type": "number", "not": {"type": "integer"}}));
        assert_eq!(ser(&convert_param_value("2.5", "x", &cfg, "f")), "2.5");
        assert_eq!(ser(&convert_param_value("42", "x", &cfg, "f")), "\"42\"");
        assert_eq!(
            ser(&convert_param_value("21.0", "x", &cfg, "f")),
            "\"21.0\""
        );
    }

    #[test]
    fn overlapping_one_of_is_not_an_exact_type_set() {
        let overlapping = json!({"oneOf": [{"type": "integer"}, {"type": "number"}]});
        let cfg = one_param("x", json!({"type": "integer", "not": overlapping}));
        assert_eq!(ser(&convert_param_value("42", "x", &cfg, "f")), "42");
        let cfg = one_param(
            "x",
            json!({"if": overlapping, "then": {"type": "string"}, "else": {"type": "integer"}}),
        );
        assert_eq!(ser(&convert_param_value("42", "x", &cfg, "f")), "42");
        assert_eq!(ser(&convert_param_value("abc", "x", &cfg, "f")), "\"abc\"");
        // Disjoint alternatives stay exact and are complemented.
        let cfg = one_param(
            "x",
            json!({"not": {"oneOf": [{"type": "string"}, {"type": "boolean"}]}}),
        );
        assert_eq!(ser(&convert_param_value("42", "x", &cfg, "f")), "42");
    }

    #[test]
    fn integrality_is_decided_on_the_literal_text() {
        // `then: string` leaves only non-integral numbers in the else branch.
        let cfg = one_param(
            "x",
            json!({"type": "number", "if": {"type": "integer"}, "then": {"type": "string"}, "else": {"type": "number"}}),
        );
        for literal in ["1.0000000000000001", "9007199254740992.5", "1e-400", "2.5"] {
            assert_eq!(
                ser(&convert_param_value(literal, "x", &cfg, "f")),
                literal,
                "{literal}"
            );
        }
        for literal in ["42", "42.0", "1e3"] {
            assert_eq!(
                ser(&convert_param_value(literal, "x", &cfg, "f")),
                format!("\"{literal}\""),
                "{literal}"
            );
        }
        // The literal-eval admission under `not integer` uses the same decision.
        let cfg = one_param("x", json!({"not": {"type": "integer"}}));
        assert_eq!(
            ser(&convert_param_value("42.0", "x", &cfg, "f")),
            "\"42.0\""
        );
        assert_eq!(ser(&convert_param_value("1e3", "x", &cfg, "f")), "\"1e3\"");
        assert_eq!(ser(&convert_param_value("2.5", "x", &cfg, "f")), "2.5");
        assert_eq!(
            ser(&convert_param_value("1e-400", "x", &cfg, "f")),
            "1e-400"
        );
    }

    #[test]
    fn integral_decimal_and_exponent_spellings_stay_numbers() {
        // Union alternatives without `number`: the integer alternative admits
        // every whole-number spelling, normalized to the integer (v1 and v2 agree).
        let expected = [
            ("42.0", "42"),
            ("1e3", "1000"),
            ("1.5e1", "15"),
            ("-0.0", "0"),
            ("9007199254740993.0", "9007199254740993"),
        ];
        for schema in [
            json!({"anyOf": [{"type": "integer"}, {"type": "null"}]}),
            json!({"oneOf": [{"type": "integer"}, {"type": "null"}]}),
            json!({"type": "integer"}),
            json!({"type": "number"}),
        ] {
            let cfg = one_param("x", schema.clone());
            for (literal, number) in expected {
                assert_eq!(
                    ser(&convert_param_value(literal, "x", &cfg, "f")),
                    number,
                    "{literal} under {schema}"
                );
            }
            assert_eq!(ser(&convert_param_value("abc", "x", &cfg, "f")), "\"abc\"");
        }
        // Only an explicit integer exclusion keeps whole-number spellings as text.
        let cfg = one_param("x", json!({"not": {"type": "integer"}}));
        assert_eq!(
            ser(&convert_param_value("42.0", "x", &cfg, "f")),
            "\"42.0\""
        );
    }

    #[test]
    fn quoted_text_is_not_a_number_under_numeric_unions() {
        // A JSON-quoted literal is text: it must keep its quotes wherever the
        // schema admits no string (v1 and v2 agree), and parse as the JSON
        // string only where a string alternative exists.
        for schema in [
            json!({"not": {"type": "string"}}),
            json!({"$ref": "#/$defs/Number"}),
            json!({"anyOf": [{"type": "integer"}, {"type": "null"}]}),
            json!({"type": "number"}),
        ] {
            let cfg = document_config(json!({
                "type": "object",
                "$defs": {"Number": {"type": "number"}},
                "properties": {"x": schema}
            }));
            assert_eq!(
                ser(&convert_param_value("\"42\"", "x", &cfg, "f")),
                "\"\\\"42\\\"\"",
                "{schema}"
            );
        }
        let cfg = one_param(
            "x",
            json!({"anyOf": [{"type": "string"}, {"type": "object"}]}),
        );
        assert_eq!(
            ser(&convert_param_value("\"42\"", "x", &cfg, "f")),
            "\"42\""
        );
    }

    #[test]
    fn integral_number_text_shapes() {
        assert_eq!(integral_number_text("42"), Some(true));
        assert_eq!(integral_number_text("-42.000"), Some(true));
        assert_eq!(integral_number_text("1e3"), Some(true));
        assert_eq!(integral_number_text("1.5e1"), Some(true));
        assert_eq!(integral_number_text("0.0e-5"), Some(true));
        assert_eq!(integral_number_text("1e99999999999999999999"), Some(true));
        assert_eq!(integral_number_text("1.5"), Some(false));
        assert_eq!(integral_number_text("1.0000000000000001"), Some(false));
        assert_eq!(integral_number_text("9007199254740992.5"), Some(false));
        assert_eq!(integral_number_text("1e-400"), Some(false));
        assert_eq!(integral_number_text("15e-1"), Some(false));
        assert_eq!(integral_number_text("abc"), None);
        assert_eq!(integral_number_text("1e"), None);
        assert_eq!(integral_number_text("."), None);
        assert_eq!(integral_number_text(""), None);
    }

    /// Six levels of `$defs`, eight references per level, acyclic: the naive
    /// expansion is 8^6 visits. Memoized references make the walk linear in the
    /// number of definitions, and the visit budget bounds it regardless.
    fn repeated_reference_dag() -> Value {
        let mut defs = serde_json::Map::new();
        for level in 0..6 {
            for index in 0..8 {
                let name = format!("l{level}_{index}");
                let node = if level == 5 {
                    json!({"type": "integer"})
                } else {
                    let refs: Vec<Value> = (0..8)
                        .map(|next| json!({"$ref": format!("#/$defs/l{}_{next}", level + 1)}))
                        .collect();
                    json!({"allOf": refs})
                };
                defs.insert(name, node);
            }
        }
        json!({
            "type": "object",
            "$defs": Value::Object(defs),
            "properties": {"x": {"type": "integer", "not": {"$ref": "#/$defs/l0_0"}}}
        })
    }

    #[test]
    fn exact_walk_memoizes_references_and_respects_the_budget() {
        let root = repeated_reference_dag();
        let negated = json!({"$ref": "#/$defs/l0_0"});
        let mut remaining = 4096usize;
        let scope = RefScope::new(&root);
        let types = exact_schema_types(
            &scope,
            &negated,
            0,
            &mut remaining,
            &mut HashSet::new(),
            &mut HashMap::new(),
            true,
        );
        assert_eq!(types, Some(HashSet::from([SchemaType::Integer])));
        // 48 definitions plus their 8 reference wrappers each: far below 8^6.
        assert!(4096 - remaining <= 512, "visits: {}", 4096 - remaining);

        let mut remaining = 32usize;
        let exhausted = exact_schema_types(
            &scope,
            &negated,
            0,
            &mut remaining,
            &mut HashSet::new(),
            &mut HashMap::new(),
            true,
        );
        assert_eq!(exhausted, None, "an exhausted budget is no constraint");

        // End to end, the negation still resolves and `42` is excluded as an integer.
        let cfg = document_config(root);
        assert_eq!(ser(&convert_param_value("42", "x", &cfg, "f")), "\"42\"");
        assert_eq!(ser(&convert_param_value("2.5", "x", &cfg, "f")), "\"2.5\"");
    }

    #[test]
    fn not_with_a_value_constraint_keeps_the_outer_type() {
        let cfg = one_param("x", json!({"type": "integer", "not": {"const": 0}}));
        assert_eq!(ser(&convert_param_value("42", "x", &cfg, "f")), "42");
        let cfg = one_param("x", json!({"not": {"const": 0}}));
        assert_eq!(ser(&convert_param_value("42", "x", &cfg, "f")), "\"42\"");
        let cfg = one_param(
            "x",
            json!({"type": "integer", "not": {"type": "integer", "minimum": 100}}),
        );
        assert_eq!(ser(&convert_param_value("42", "x", &cfg, "f")), "42");
    }

    #[test]
    fn if_with_a_value_condition_unions_the_branch_types() {
        let cfg = one_param(
            "x",
            json!({"if": {"const": 0}, "then": {"type": "string"}, "else": {"type": "integer"}}),
        );
        assert_eq!(ser(&convert_param_value("42", "x", &cfg, "f")), "42");
        assert_eq!(ser(&convert_param_value("abc", "x", &cfg, "f")), "\"abc\"");
        let cfg = one_param(
            "x",
            json!({"if": {"type": "integer", "minimum": 0}, "then": {"type": "integer"}, "else": {"type": "string"}}),
        );
        assert_eq!(ser(&convert_param_value("-5", "x", &cfg, "f")), "-5");
    }

    #[test]
    fn not_without_a_type_adds_no_constraint() {
        let cfg = one_param("x", json!({"type": "integer", "not": {"minimum": 100}}));
        assert_eq!(ser(&convert_param_value("42", "x", &cfg, "f")), "42");
    }

    #[test]
    fn if_then_else_number_branches_coerce_number() {
        let cfg = one_param(
            "amount",
            json!({"if": {"minimum": 0}, "then": {"type": "number", "minimum": 0}, "else": {"type": "number"}}),
        );
        assert_eq!(
            ser(&convert_param_value("21.5", "amount", &cfg, "f")),
            "21.5"
        );
    }

    #[test]
    fn if_integer_then_constraint_else_string_coerces_integer() {
        let cfg = one_param(
            "x",
            json!({"if": {"type": "integer"}, "then": {"minimum": 1}, "else": {"type": "string"}}),
        );
        assert_eq!(ser(&convert_param_value("37", "x", &cfg, "f")), "37");
        assert_eq!(ser(&convert_param_value("abc", "x", &cfg, "f")), "\"abc\"");
    }

    #[test]
    fn if_with_only_then_leaves_the_value_unconstrained() {
        let cfg = one_param(
            "x",
            json!({"if": {"type": "integer"}, "then": {"minimum": 1}}),
        );
        assert_eq!(ser(&convert_param_value("37", "x", &cfg, "f")), "\"37\"");
    }

    #[test]
    fn type_array_integer_or_null_coerces_both() {
        let cfg = one_param("x", json!({"type": ["integer", "null"]}));
        assert_eq!(ser(&convert_param_value("37", "x", &cfg, "f")), "37");
        assert_eq!(ser(&convert_param_value("null", "x", &cfg, "f")), "null");
    }

    #[test]
    fn all_of_boolean_coerces_bool() {
        let cfg = one_param(
            "flag",
            json!({"allOf": [{"type": "boolean"}, {"description": "x"}]}),
        );
        assert_eq!(
            ser(&convert_param_value("false", "flag", &cfg, "f")),
            "false"
        );
    }
}
