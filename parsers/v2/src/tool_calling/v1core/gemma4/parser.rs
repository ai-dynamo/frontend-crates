// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Reference implementation:
// https://github.com/vllm-project/vllm/blob/main/vllm/tool_parsers/gemma4_tool_parser.py
//
// Gemma 4 tool-call grammar (custom, non-JSON):
//
//     <|tool_call>call:func_name{key:<|"|>value<|"|>,num:42}<tool_call|>
//
// `<|"|>`-delimited strings, bare unquoted keys, nested objects/arrays,
// multiple calls concatenated without separators.

use serde_json::Value;
use std::collections::HashMap;
use uuid::Uuid;

use crate::tool_calling::arguments::{
    ParsedObject, ParsedValue, normalize_decimal_spelling, raw_number_literal,
};

use super::super::ToolDefinition;
use super::super::response::{CalledFunction, ToolCallResponse, ToolCallType};

pub(crate) const TOOL_CALL_START: &str = "<|tool_call>";
pub(crate) const TOOL_CALL_END: &str = "<tool_call|>";
pub(crate) const STRING_DELIM: &str = "<|\"|>";
pub(crate) const CALL_PREFIX: &str = "call:";
fn parse_gemma_call_parts(
    name: &str,
    args_raw: &str,
    tools: Option<&[ToolDefinition]>,
) -> anyhow::Result<ToolCallResponse> {
    let name = name.to_string();
    let tool = tools.and_then(|defs| defs.iter().find(|t| t.name == name));
    if tools.is_some() && tool.is_none() {
        tracing::warn!(
            "Tool '{}' is not defined in the tools list (Gemma 4 parser).",
            name
        );
    }

    let schema = tool.and_then(|t| t.parameters.as_ref());
    let mut order = Vec::new();
    let args_value = match parse_args_object(args_raw, schema, &mut order) {
        Ok(v) => v,
        Err(e) => {
            tracing::warn!(
                "Failed to parse Gemma 4 args for '{}': {}. Falling back to empty object.",
                name,
                e
            );
            ParsedValue::Object(ParsedObject::new())
        }
    };
    let arguments =
        crate::tool_calling::scan::reorder_arguments(&serde_json::to_string(&args_value)?, &order);

    Ok(ToolCallResponse {
        id: format!("call-{}", Uuid::new_v4()),
        tp: ToolCallType::Function,
        function: CalledFunction { name, arguments },
    })
}

fn find_balanced_args_end(input: &str, open_brace: usize) -> Option<usize> {
    debug_assert_eq!(input.as_bytes().get(open_brace), Some(&b'{'));
    let mut cursor = open_brace;
    let mut depth = 0usize;
    let mut in_string = false;

    while cursor < input.len() {
        let rest = &input[cursor..];
        if rest.starts_with(STRING_DELIM) {
            in_string = !in_string;
            cursor += STRING_DELIM.len();
            continue;
        }

        let ch = rest.chars().next()?;
        if !in_string {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth = depth.checked_sub(1)?;
                    if depth == 0 {
                        return Some(cursor);
                    }
                }
                _ => {}
            }
        }
        cursor += ch.len_utf8();
    }

    None
}

fn parse_recoverable_call_at(
    input: &str,
    allow_missing_start: bool,
    allow_missing_end: bool,
) -> Option<(&str, &str, usize)> {
    let after_start_offset = if let Some(rest) = input.strip_prefix(TOOL_CALL_START) {
        input.len() - rest.len()
    } else if allow_missing_start && input.starts_with(CALL_PREFIX) {
        0
    } else {
        return None;
    };

    let after_start = &input[after_start_offset..];
    let after_prefix = after_start.strip_prefix(CALL_PREFIX)?;
    let name_len = after_prefix.find('{').filter(|idx| *idx > 0)?;
    let name = &after_prefix[..name_len];
    if !name.chars().all(is_call_name_char) {
        return None;
    }

    let open_brace = after_start_offset + CALL_PREFIX.len() + name_len;
    let close_brace = find_balanced_args_end(input, open_brace)?;
    let args_start = open_brace + 1;
    let args_raw = &input[args_start..close_brace];
    let after_args = &input[close_brace + 1..];

    if after_args.starts_with(TOOL_CALL_END) {
        return Some((name, args_raw, close_brace + 1 + TOOL_CALL_END.len()));
    }

    if allow_missing_end && after_args.trim().is_empty() {
        return Some((name, args_raw, close_brace + 1));
    }

    None
}

pub(crate) fn is_call_name_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.')
}

pub fn is_call_prefix_boundary(input: &str, idx: usize) -> bool {
    idx == 0
        || input[..idx]
            .chars()
            .next_back()
            .is_none_or(|ch| !is_call_name_char(ch))
}

/// Type one call whose boundaries have already been resolved by the caller.
pub fn parse_one_tool_call_gemma4(
    invoke: &str,
    tools: Option<&[ToolDefinition]>,
) -> anyhow::Result<Option<ToolCallResponse>> {
    let allow_missing_start = !invoke.starts_with(TOOL_CALL_START);
    let Some((name, args_raw, _)) = parse_recoverable_call_at(invoke, allow_missing_start, true)
    else {
        return Ok(None);
    };
    parse_gemma_call_parts(name, args_raw, tools).map(Some)
}

/// Whether a candidate has complete Gemma call boundaries, independent of whether
/// its argument body parses. The emitter owns malformed-argument fallback behavior.
pub(crate) fn has_recoverable_tool_call_boundaries_gemma4(invoke: &str) -> bool {
    parse_recoverable_call_at(invoke, true, true).is_some()
}

// ---------------------------------------------------------------------------
// Recursive-descent parser for the Gemma 4 argument grammar
// ---------------------------------------------------------------------------
//
// Grammar (informal):
//
//   args     = (entry ("," entry)*)?
//   entry    = key ":" value
//   key      = bare-identifier (no quoting in Gemma 4 emit)
//   value    = string | number | bool | null | object | array
//   string   = "<|\"|>" .* "<|\"|>"
//   number   = -? [0-9]+ ( "." [0-9]+ )?
//   bool     = "true" | "false"
//   null     = "null" | "none" | "nil"
//   object   = "{" args "}"
//   array    = "[" (value ("," value)*)? "]"
//
// We parse straight into `serde_json::Value` so the rest of the pipeline sees
// the same shape every other parser produces.

struct Cursor<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(src: &'a str) -> Self {
        Self { src, pos: 0 }
    }

    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn eof(&self) -> bool {
        self.pos >= self.src.len()
    }

    fn skip_whitespace(&mut self) {
        self.pos += self.rest().len() - self.rest().trim_start().len();
    }

    fn peek_byte(&self) -> Option<u8> {
        self.src.as_bytes().get(self.pos).copied()
    }

    fn consume_byte(&mut self, b: u8) -> bool {
        if self.peek_byte() == Some(b) {
            self.pos += 1;
            true
        } else {
            false
        }
    }
}

fn parse_args_object(
    input: &str,
    schema: Option<&Value>,
    order: &mut Vec<String>,
) -> anyhow::Result<ParsedValue> {
    let mut cur = Cursor::new(input);
    let val = parse_object_body(&mut cur, schema, Some(order))?;
    cur.skip_whitespace();
    if !cur.eof() {
        anyhow::bail!(
            "trailing characters after Gemma 4 args object at offset {}: {:?}",
            cur.pos,
            cur.rest()
        );
    }
    Ok(val)
}

fn parse_object_body(
    cur: &mut Cursor,
    schema: Option<&Value>,
    mut order: Option<&mut Vec<String>>,
) -> anyhow::Result<ParsedValue> {
    let mut map = ParsedObject::new();
    let props = schema.and_then(|s| s.get("properties"));
    let extra = schema.and_then(|s| s.get("additionalProperties"));
    // In open maps, defer ambiguous padding until we know whether the
    // unpadded key also occurs. Never merge two distinct map entries.
    let mut spellings = HashMap::new();
    let mut entries = Vec::new();
    let rest = cur.rest().trim_start();
    if rest.is_empty() || rest.starts_with('}') {
        cur.skip_whitespace();
        return Ok(ParsedValue::Object(map));
    }
    loop {
        let (raw, key, end) = argument_key(cur.rest(), schema)
            .ok_or_else(|| anyhow::anyhow!("expected bare key at offset {}", cur.pos))?;
        cur.pos += end;
        let declared = props.and_then(|p| p.get(key));
        cur.skip_whitespace();
        if !cur.consume_byte(b':') {
            anyhow::bail!("expected ':' after key '{}' at offset {}", key, cur.pos);
        }
        cur.skip_whitespace();
        // `key:` with no value emits `{"key": ""}` (matches upstream).
        let value = match cur.peek_byte() {
            None | Some(b',') | Some(b'}') => ParsedValue::from(Value::String(String::new())),
            _ => parse_value(cur, declared.or(extra))?,
        };
        let open = declared.is_none() && extra.is_some_and(|v| v.is_object() || v == true);
        if open {
            let first = spellings.entry(key).or_insert(Some(raw));
            if *first != Some(raw) {
                *first = None;
            }
        }
        entries.push((raw, key, value));
        cur.skip_whitespace();
        if !cur.consume_byte(b',') {
            break;
        }
    }
    for (raw, key, value) in entries {
        let key = if spellings.get(key) == Some(&None) {
            raw
        } else {
            key
        };
        if let Some(keys) = order.as_mut() {
            keys.push(key.to_owned());
        }
        map.insert(key.to_owned(), value);
    }
    Ok(ParsedValue::Object(map))
}

// A declared key may be empty or span lines, but cannot contain framing tokens.
// Prefer literal declared spellings over optional formatting whitespace.
pub(crate) fn argument_key<'a>(
    input: &'a str,
    schema: Option<&Value>,
) -> Option<(&'a str, &'a str, usize)> {
    let props = schema.and_then(|s| s.get("properties"));
    let offset = input.find(':')?;
    let literal = &input[..offset];
    if contains_framing_token(literal) {
        return None;
    }
    if props.is_some_and(|p| p.get(literal).is_some()) {
        return Some((literal, literal, offset));
    }
    // Otherwise treat leading newlines as indentation and keep recovery
    // for malformed bare keys on the same line.
    let raw = literal.rsplit(['\n', '\r']).next()?;
    let body = literal.trim_start();
    if body.contains(['\n', '\r']) {
        return None;
    }
    let key = if !raw.is_empty() && props.is_some_and(|p| p.get(raw).is_some()) {
        raw
    } else if !body.is_empty() && props.is_some_and(|p| p.get(body).is_some()) {
        body
    } else {
        raw.trim()
    };
    (!key.is_empty()).then_some((raw, key, offset))
}

pub(crate) fn argument_key_end(input: &str) -> Option<usize> {
    let end = input.find([':', '\n', '\r'])?;
    let key = &input[..end];
    (input.as_bytes()[end] == b':' && !key.trim().is_empty() && !contains_framing_token(key))
        .then_some(end)
}

fn contains_framing_token(key: &str) -> bool {
    [
        TOOL_CALL_START,
        TOOL_CALL_END,
        STRING_DELIM,
        "<|channel>",
        "<channel|>",
    ]
    .iter()
    .any(|marker| key.contains(marker))
}

/// Consume `keyword` ASCII-case-insensitively, only when the next byte is not
/// a word character (so `nullable` doesn't match `null` + leftover `able`).
fn try_consume_keyword(cur: &mut Cursor, keyword: &str) -> bool {
    let bytes = cur.src.as_bytes();
    let kw = keyword.as_bytes();
    let end = cur.pos + kw.len();
    if end > bytes.len() {
        return false;
    }
    if !bytes[cur.pos..end].eq_ignore_ascii_case(kw) {
        return false;
    }
    if let Some(&next) = bytes.get(end)
        && (next.is_ascii_alphanumeric() || next == b'_')
    {
        return false;
    }
    cur.pos = end;
    true
}

fn parse_value(cur: &mut Cursor, schema: Option<&Value>) -> anyhow::Result<ParsedValue> {
    cur.skip_whitespace();

    // Delimited string `<|"|>...<|"|>`. If the closing delimiter is missing
    // (model truncation), take everything after the opener as the value.
    if cur.rest().starts_with(STRING_DELIM) {
        cur.pos += STRING_DELIM.len();
        let body_start = cur.pos;
        match cur.src[body_start..].find(STRING_DELIM) {
            Some(end_rel) => {
                let body_end = body_start + end_rel;
                let s = cur.src[body_start..body_end].to_string();
                cur.pos = body_end + STRING_DELIM.len();
                return Ok(ParsedValue::from(Value::String(s)));
            }
            None => {
                let s = cur.src[body_start..].to_string();
                cur.pos = cur.src.len();
                return Ok(ParsedValue::from(Value::String(s)));
            }
        }
    }

    // Object
    if cur.consume_byte(b'{') {
        let v = parse_object_body(cur, schema, None)?;
        cur.skip_whitespace();
        if !cur.consume_byte(b'}') {
            anyhow::bail!("expected '}}' to close object at offset {}", cur.pos);
        }
        return Ok(v);
    }

    // Array
    if cur.consume_byte(b'[') {
        return parse_array(cur, schema);
    }

    // Booleans + null aliases (case-insensitive).
    if try_consume_keyword(cur, "true") {
        return Ok(ParsedValue::from(Value::Bool(true)));
    }
    if try_consume_keyword(cur, "false") {
        return Ok(ParsedValue::from(Value::Bool(false)));
    }
    if try_consume_keyword(cur, "null")
        || try_consume_keyword(cur, "none")
        || try_consume_keyword(cur, "nil")
    {
        return Ok(ParsedValue::from(Value::Null));
    }

    // Number
    parse_number(cur)
}

fn parse_array(cur: &mut Cursor, schema: Option<&Value>) -> anyhow::Result<ParsedValue> {
    let mut items = Vec::new();
    cur.skip_whitespace();
    if cur.consume_byte(b']') {
        return Ok(ParsedValue::Array(items));
    }
    loop {
        cur.skip_whitespace();
        items.push(parse_value(cur, schema.and_then(|s| s.get("items")))?);
        cur.skip_whitespace();
        if cur.consume_byte(b']') {
            return Ok(ParsedValue::Array(items));
        }
        if !cur.consume_byte(b',') {
            anyhow::bail!("expected ',' or ']' in array at offset {}", cur.pos);
        }
    }
}

fn parse_number(cur: &mut Cursor) -> anyhow::Result<ParsedValue> {
    let start = cur.pos;
    let bytes = cur.src.as_bytes();
    if cur.peek_byte() == Some(b'-') {
        cur.pos += 1;
    }
    let int_start = cur.pos;
    while cur.pos < bytes.len() && bytes[cur.pos].is_ascii_digit() {
        cur.pos += 1;
    }
    if cur.pos == int_start {
        anyhow::bail!(
            "expected value at offset {} but got: {:?}",
            start,
            &cur.src[start..]
        );
    }
    if cur.peek_byte() == Some(b'.') {
        cur.pos += 1;
        while cur.pos < bytes.len() && bytes[cur.pos].is_ascii_digit() {
            cur.pos += 1;
        }
    }
    if matches!(cur.peek_byte(), Some(b'e' | b'E')) {
        let exponent = cur.pos + 1;
        let digits = if matches!(bytes.get(exponent), Some(b'+' | b'-')) {
            exponent + 1
        } else {
            exponent
        };
        if bytes.get(digits).is_some_and(u8::is_ascii_digit) {
            cur.pos = digits + 1;
            while cur.pos < bytes.len() && bytes[cur.pos].is_ascii_digit() {
                cur.pos += 1;
            }
        }
    }
    let lex = &cur.src[start..cur.pos];
    raw_number_literal(lex)
        .or_else(|| normalize_decimal_spelling(lex))
        .ok_or_else(|| anyhow::anyhow!("invalid number at offset {start}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn padded_keys_preserve_distinct_values_in_either_order() {
        let schema = serde_json::json!({"additionalProperties": {"type":"integer"}});
        for input in ["Zone:1,Zone :2", "Zone :2,Zone:1", "Zone :2,Zone:1,Zone :2"] {
            let parsed = parse_args_object(input, Some(&schema), &mut vec![]).unwrap();
            assert_eq!(
                serde_json::to_value(parsed).unwrap(),
                serde_json::json!({"Zone":1, "Zone ":2})
            );
        }
        let parsed = parse_args_object(" Zone :1,  City : 2", Some(&schema), &mut vec![]).unwrap();
        assert_eq!(
            serde_json::to_value(parsed).unwrap(),
            serde_json::json!({"Zone":1, "City":2})
        );
    }

    #[test]
    fn declared_keys_keep_whitespace_inside_arrays() {
        let schema = serde_json::json!({"properties":{"groups":{"items":{"properties":{
            " label":{}, "  ":{}, "label ":{}, "count":{}
        }}}}});
        let parsed = parse_args_object(
            "groups:[{ label:1,  :2,label :3, count :4}]",
            Some(&schema),
            &mut vec![],
        )
        .unwrap();
        assert_eq!(
            serde_json::to_value(parsed).unwrap(),
            serde_json::json!({"groups":[{" label":1,"  ":2,"label ":3,"count":4}]})
        );
    }

    #[test]
    fn argument_keys_cannot_consume_framing_tokens() {
        for marker in [
            TOOL_CALL_START,
            TOOL_CALL_END,
            STRING_DELIM,
            "<|channel>",
            "<channel|>",
        ] {
            assert!(parse_args_object(&format!("bad{marker}key:true"), None, &mut vec![]).is_err());
        }
    }

    #[test]
    fn a_body_missing_its_close_marker_is_still_typeable() {
        let body = "call:get_weather{city:<|\"|>Paris<|\"|>}";
        assert_eq!(
            parse_one_tool_call_gemma4(body, None)
                .unwrap()
                .expect("recovered")
                .function
                .arguments,
            r#"{"city":"Paris"}"#
        );
    }

    #[test]
    fn a_mismatched_xml_close_is_not_typeable_as_a_call() {
        let input = "call:get_weather{city:<|\"|>Paris<|\"|>}</tool_call>";
        assert!(parse_one_tool_call_gemma4(input, None).unwrap().is_none());
    }

    #[test]
    fn narration_does_not_hide_a_later_mismatched_close() {
        let input = "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>} trailing </tool_call>";
        assert!(parse_one_tool_call_gemma4(input, None).unwrap().is_none());
    }

    #[test]
    fn bare_complete_call_remains_typeable() {
        let input = "call:get_weather{city:<|\"|>Paris<|\"|>}";
        assert!(parse_one_tool_call_gemma4(input, None).unwrap().is_some());
    }

    #[test]
    fn prose_containing_the_word_call_is_not_a_leading_call() {
        assert!(
            parse_one_tool_call_gemma4("call: you tomorrow", None)
                .unwrap()
                .is_none()
        );
    }
}
