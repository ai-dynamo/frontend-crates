// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Kimi K3 XTML tool-call parser.
//!
//! The authoritative grammar is Moonshot's `encoding_k3.py` at model revision
//! `a527b42cb673d79569f3ffe0b3a0a655df98a739`:
//! <https://huggingface.co/moonshotai/Kimi-K3/blob/a527b42cb673d79569f3ffe0b3a0a655df98a739/encoding_k3.py>
//!
//! ```text
//! <|open|>response<|sep|>answer<|close|>response<|sep|>
//! <|open|>tools<|sep|>
//!   <|open|>call tool="get_weather" index="1"<|sep|>
//!     <|open|>argument key="city" type="string"<|sep|>Paris<|close|>argument<|sep|>
//!   <|close|>call<|sep|>
//! <|close|>tools<|sep|>
//! <|close|>message<|sep|><|end_of_msg|>
//! ```

use std::borrow::Cow;

use serde_json::Value;
use uuid::Uuid;

use super::super::ToolDefinition;
use super::super::config::{KimiK3ParserConfig, TerminalMarkerPolicy};
use super::super::json::compact_json_lexically;
use super::super::response::{CalledFunction, ToolCallResponse, ToolCallType};

pub(crate) const SEP: &str = "<|sep|>";

pub(crate) const RESPONSE_OPEN: &str = "<|open|>response<|sep|>";
pub(crate) const RESPONSE_CLOSE: &str = "<|close|>response<|sep|>";
pub(crate) const TOOLS_OPEN: &str = "<|open|>tools<|sep|>";
pub(crate) const TOOLS_CLOSE: &str = "<|close|>tools<|sep|>";
pub(crate) const CALL_OPEN_PREFIX: &str = "<|open|>call";
pub(crate) const CALL_CLOSE: &str = "<|close|>call<|sep|>";
pub(crate) const ARGUMENT_OPEN_PREFIX: &str = "<|open|>argument";
pub(crate) const ARGUMENT_CLOSE: &str = "<|close|>argument<|sep|>";
pub(crate) const JSON_OPEN_PREFIX: &str = "<|open|>json";
pub(crate) const JSON_CLOSE: &str = "<|close|>json<|sep|>";
pub(crate) const MESSAGE_OPEN_PREFIX: &str = "<|open|>message";
pub(crate) const MESSAGE_CLOSE: &str = "<|close|>message<|sep|>";
pub(crate) const THINK_CLOSE: &str = "<|close|>think<|sep|>";
pub(crate) const END_OF_MSG: &str = "<|end_of_msg|>";

// A cut-short close is reserved; an orphan suffix is ambiguous in ordinary prose.
// Recover the latter only directly after a parsed call, before any further prose.
pub(crate) const TERMINAL_MARKER_POLICY: TerminalMarkerPolicy = TerminalMarkerPolicy {
    truncated_end_markers: &[(MESSAGE_CLOSE, "<|close|>")],
    orphan_end_suffixes: &["message<|sep|>"],
    orphan_suffix_after_tool_call_only: true,
};

/// Every reserved Kimi K3 structural boundary that can safely terminate an
/// implicit reasoning channel. Keeping this list K3-specific lets the
/// reasoning-to-XTML handoff recover at an inner channel boundary without
/// broad stripping of arbitrary `<|...|>` user text.
pub(crate) const JAIL_BOUNDARIES: [&str; 14] = [
    RESPONSE_OPEN,
    RESPONSE_CLOSE,
    TOOLS_OPEN,
    CALL_OPEN_PREFIX,
    ARGUMENT_OPEN_PREFIX,
    JSON_OPEN_PREFIX,
    MESSAGE_OPEN_PREFIX,
    ARGUMENT_CLOSE,
    JSON_CLOSE,
    CALL_CLOSE,
    TOOLS_CLOSE,
    MESSAGE_CLOSE,
    END_OF_MSG,
    // Defense in depth: the reasoning parser normally consumes this token.
    // If an upstream split ever leaves an orphan exact close in normal text,
    // jail it rather than exposing parser-owned markup.
    THINK_CLOSE,
];

/// Common detokenizer spelling when spacing between adjacent special tokens is
/// enabled. vLLM normally disables that option for K3, but accepting this
/// exact wire variant keeps the parser safe if another engine leaves it on.
///
/// These entries correspond to the response/tools/call/argument/json/message
/// boundaries in [`JAIL_BOUNDARIES`]. `END_OF_MSG` is a single token, while
/// the reasoning close is deliberately accepted only in its exact canonical
/// form for narrow defense in depth.
pub(crate) const SPACED_RESPONSE_OPEN: &str = "<|open|> response <|sep|>";
pub(crate) const SPACED_RESPONSE_CLOSE: &str = "<|close|> response <|sep|>";
const SPACED_TOOLS_OPEN: &str = "<|open|> tools <|sep|>";
const SPACED_CALL_OPEN_PREFIX: &str = "<|open|> call";
const SPACED_ARGUMENT_OPEN_PREFIX: &str = "<|open|> argument";
const SPACED_JSON_OPEN_PREFIX: &str = "<|open|> json";
const SPACED_MESSAGE_OPEN_PREFIX: &str = "<|open|> message";
const SPACED_ARGUMENT_CLOSE: &str = "<|close|> argument <|sep|>";
const SPACED_JSON_CLOSE: &str = "<|close|> json <|sep|>";
const SPACED_CALL_CLOSE: &str = "<|close|> call <|sep|>";
pub(crate) const SPACED_TOOLS_CLOSE: &str = "<|close|> tools <|sep|>";
pub(crate) const SPACED_MESSAGE_CLOSE: &str = "<|close|> message <|sep|>";

pub(crate) const SPACED_JAIL_BOUNDARIES: [&str; 12] = [
    SPACED_RESPONSE_OPEN,
    SPACED_RESPONSE_CLOSE,
    SPACED_TOOLS_OPEN,
    SPACED_CALL_OPEN_PREFIX,
    SPACED_ARGUMENT_OPEN_PREFIX,
    SPACED_JSON_OPEN_PREFIX,
    SPACED_MESSAGE_OPEN_PREFIX,
    SPACED_ARGUMENT_CLOSE,
    SPACED_JSON_CLOSE,
    SPACED_CALL_CLOSE,
    SPACED_TOOLS_CLOSE,
    SPACED_MESSAGE_CLOSE,
];

const SPACED_MARKER_ALIASES: [(&str, &str); 12] = [
    (SPACED_RESPONSE_OPEN, RESPONSE_OPEN),
    (SPACED_RESPONSE_CLOSE, RESPONSE_CLOSE),
    (SPACED_TOOLS_OPEN, TOOLS_OPEN),
    (SPACED_CALL_OPEN_PREFIX, CALL_OPEN_PREFIX),
    (SPACED_ARGUMENT_OPEN_PREFIX, ARGUMENT_OPEN_PREFIX),
    (SPACED_JSON_OPEN_PREFIX, JSON_OPEN_PREFIX),
    (SPACED_MESSAGE_OPEN_PREFIX, MESSAGE_OPEN_PREFIX),
    (SPACED_ARGUMENT_CLOSE, ARGUMENT_CLOSE),
    (SPACED_JSON_CLOSE, JSON_CLOSE),
    (SPACED_CALL_CLOSE, CALL_CLOSE),
    (SPACED_TOOLS_CLOSE, TOOLS_CLOSE),
    (SPACED_MESSAGE_CLOSE, MESSAGE_CLOSE),
];

/// Detect complete or partial Kimi K3 structural markers at a chunk boundary.
pub fn detect_tool_call_start_kimi_k3(chunk: &str, config: &KimiK3ParserConfig) -> bool {
    config.start_tokens().iter().any(|marker| {
        chunk.contains(marker)
            || (1..marker.len())
                .any(|len| marker.is_char_boundary(len) && chunk.ends_with(&marker[..len]))
    })
}

/// Return the end of the first complete jailed XTML span.
///
/// Response/message markers are consumed independently so the v1 jail can
/// continue streaming response body text. A tools section remains jailed until
/// its outer close marker, while a recoverable bare call ends at `call` close.
pub fn find_tool_call_end_position_kimi_k3(
    chunk: &str,
    _config: &KimiK3ParserConfig,
) -> Option<usize> {
    let (start, wire_marker, marker) = first_wire_marker(chunk)?;
    let after_start = &chunk[start..];

    // An interval-batched backend delta can contain a complete nested XTML
    // message. Prefer the outermost visible terminator so all framing is
    // parsed and suppressed as one span rather than released as trailing text.
    if let Some(end) = find_wire_marker_end(after_start, END_OF_MSG) {
        return Some(start + end);
    }
    if let Some(end) = find_wire_marker_end(after_start, MESSAGE_CLOSE) {
        return Some(start + end);
    }

    let relative_end = match marker {
        RESPONSE_OPEN | RESPONSE_CLOSE | ARGUMENT_CLOSE | JSON_CLOSE | TOOLS_CLOSE | CALL_CLOSE
        | MESSAGE_CLOSE | THINK_CLOSE | END_OF_MSG => Some(wire_marker.len()),
        TOOLS_OPEN => {
            let end = find_wire_marker_end(after_start, TOOLS_CLOSE)?;
            let span = normalize_spaced_markers(&after_start[..end]);
            // The first tools closer may belong to a restart or to a literal
            // example in the outer argument. Wait for the message boundary.
            response_tools_restarts(&span)
                .next()
                .is_none()
                .then_some(end)
        }
        CALL_OPEN_PREFIX => find_wire_marker_end(after_start, CALL_CLOSE),
        ARGUMENT_OPEN_PREFIX => find_wire_marker_end(after_start, ARGUMENT_CLOSE),
        JSON_OPEN_PREFIX => find_wire_marker_end(after_start, JSON_CLOSE),
        MESSAGE_OPEN_PREFIX => find_wire_marker_end(after_start, MESSAGE_CLOSE),
        _ => None,
    }?;

    Some(start + relative_end)
}

/// Parse a complete Kimi K3 output (or one span accumulated by the v1 jail).
pub fn try_tool_call_parse_kimi_k3(
    message: &str,
    config: &KimiK3ParserConfig,
    _tools: Option<&[ToolDefinition]>,
) -> anyhow::Result<(Vec<ToolCallResponse>, Option<String>)> {
    let normalized = normalize_spaced_markers(message);
    let sanitized = strip_orphan_think_close(normalized.as_ref());
    let message = sanitized.as_ref();
    let normal_text = extract_response_text(message);
    let calls = extract_calls(message, config);
    Ok((calls, Some(normal_text)))
}

fn strip_orphan_think_close(message: &str) -> Cow<'_, str> {
    if !message.contains(THINK_CLOSE) {
        return Cow::Borrowed(message);
    }
    Cow::Owned(message.replace(THINK_CLOSE, ""))
}

fn normalize_spaced_markers(message: &str) -> Cow<'_, str> {
    // Keep the canonical production path allocation-free and avoid probing
    // every alias unless the engine-added spacing signature is present.
    if !message.contains("<|open|> ") && !message.contains("<|close|> ") {
        return Cow::Borrowed(message);
    }

    let mut normalized = message.to_string();
    for (spaced, canonical) in SPACED_MARKER_ALIASES {
        normalized = normalized.replace(spaced, canonical);
    }
    Cow::Owned(normalized)
}

/// Find the first canonical or spaced K3 marker and return its byte position,
/// wire spelling, and canonical form.
fn first_wire_marker(chunk: &str) -> Option<(usize, &'static str, &'static str)> {
    JAIL_BOUNDARIES
        .into_iter()
        .map(|marker| (marker, marker))
        .chain(SPACED_MARKER_ALIASES)
        .filter_map(|(wire, canonical)| {
            chunk.find(wire).map(|position| (position, wire, canonical))
        })
        .min_by_key(|(position, _, _)| *position)
}

/// Split reasoning where a known K3 response or tool marker begins.
///
/// For example, `"thinking<|open|>response..."` becomes
/// `("thinking", "<|open|>response...")`. Unknown markers such as
/// `<|example|>` are left unchanged.
pub(crate) fn split_reasoning_handoff(message: &str) -> Option<(&str, &str)> {
    // Reasoning prose overwhelmingly contains no K3 control-token prefix.
    // Keep that hot path to one cheap scan; the full reserved-marker table is
    // consulted only for the exceptional handoff-recovery case.
    if !message.contains("<|") {
        return None;
    }
    let (position, _, _) = first_wire_marker(message)?;
    Some(message.split_at(position))
}

/// A call opener at the start of a reasoning handoff is a structural boundary
/// unless a completed call follows it in the same accumulated handoff.
pub(crate) fn is_unclosed_reasoning_call_handoff(message: &str) -> bool {
    let logical_end =
        earliest_position(message, &[MESSAGE_CLOSE, END_OF_MSG]).unwrap_or(message.len());
    let logical = &message[..logical_end];
    logical.starts_with(CALL_OPEN_PREFIX)
        && !logical.contains(CALL_CLOSE)
        && !logical.contains(TOOLS_OPEN)
}

/// Find a canonical K3 marker or its spaced spelling and return the byte
/// position immediately after it.
fn find_wire_marker_end(text: &str, canonical: &str) -> Option<usize> {
    std::iter::once(canonical)
        .chain(
            SPACED_MARKER_ALIASES
                .iter()
                .filter_map(|(wire, target)| (*target == canonical).then_some(*wire)),
        )
        .filter_map(|wire| text.find(wire).map(|position| position + wire.len()))
        .min()
}

fn earliest_position(text: &str, markers: &[&str]) -> Option<usize> {
    markers.iter().filter_map(|marker| text.find(marker)).min()
}

/// Extract the model's response channel or pass plain unwrapped text through.
/// Text after the response close is XTML epilogue, not user content.
fn extract_response_text(message: &str) -> String {
    let logical_end =
        earliest_position(message, &[MESSAGE_CLOSE, END_OF_MSG]).unwrap_or(message.len());
    let logical = &message[..logical_end];

    if let Some(open) = logical.find(RESPONSE_OPEN) {
        let body_start = open + RESPONSE_OPEN.len();
        let body = &logical[body_start..];
        let body_end = earliest_position(body, &[RESPONSE_CLOSE, TOOLS_OPEN]).unwrap_or(body.len());
        return body[..body_end].to_string();
    }

    // The generation prompt consumes response-open when thinking is disabled.
    if let Some(close) = logical.find(RESPONSE_CLOSE) {
        let text = &logical[..close];
        let end = text.match_indices(CALL_OPEN_PREFIX).find_map(|(at, _)| {
            let tools_open = text[..at].trim_end().rfind(TOOLS_OPEN);
            if let Some((_, header_len)) = parse_call_header(&text[at..]) {
                let body = text[at + header_len..].trim_start();
                if body.contains(CALL_CLOSE) {
                    return None;
                }
                return Some(tools_open.unwrap_or(at));
            }
            tools_open
        });
        return strip_leading_message_open(&text[..end.unwrap_or(close)]).to_string();
    }

    if JAIL_BOUNDARIES
        .into_iter()
        .any(|marker| marker != CALL_OPEN_PREFIX && logical.contains(marker))
    {
        let call_open = logical.find(CALL_OPEN_PREFIX);
        if let Some(tools) = logical.find(TOOLS_OPEN)
            && call_open.is_none_or(|call| tools < call)
        {
            return strip_leading_message_open(&logical[..tools]).to_string();
        }
        return call_open
            .map(|at| strip_leading_message_open(&logical[..at]).to_string())
            .unwrap_or_default();
    }

    let bare_call = logical
        .match_indices(CALL_OPEN_PREFIX)
        .find_map(|(at, _)| parse_call_header(&logical[at..]).map(|_| at));
    if let Some(tools) = logical.find(TOOLS_OPEN).into_iter().chain(bare_call).min() {
        return strip_leading_message_open(&logical[..tools]).to_string();
    }

    strip_leading_message_open(logical).to_string()
}

/// Preserve text after a framed response when it is part of an argument in a
/// Kimi K3 call the parser rejected. The jail owns this recovery because batch
/// parsing keeps the response close as its user-visible boundary.
pub(crate) fn preserve_unparsed_argument_suffix(
    message: &str,
    normal_text: Option<String>,
) -> Option<String> {
    let mut normal_text = normal_text?;
    let logical_end =
        earliest_position(message, &[MESSAGE_CLOSE, END_OF_MSG]).unwrap_or(message.len());
    let logical = &message[..logical_end];
    let Some(open) = logical.find(RESPONSE_OPEN) else {
        return Some(normal_text);
    };
    let body = &logical[open + RESPONSE_OPEN.len()..];
    let Some(response_close) = body.find(RESPONSE_CLOSE) else {
        return Some(normal_text);
    };
    let Some(call_start) =
        logical[..open]
            .rmatch_indices(CALL_OPEN_PREFIX)
            .find_map(|(call_start, _)| {
                let (attrs, _) = parse_call_header(&logical[call_start..])?;
                (attr_value(&attrs, "tool").is_some() && attr_value(&attrs, "index").is_some())
                    .then_some(call_start)
            })
    else {
        return Some(normal_text);
    };
    let Some(argument_start) = logical[..open].rfind(ARGUMENT_OPEN_PREFIX) else {
        return Some(normal_text);
    };
    if argument_start <= call_start || !logical[argument_start..open].contains(ARGUMENT_CLOSE) {
        return Some(normal_text);
    }
    let suffix = &body[response_close + RESPONSE_CLOSE.len()..];
    let Some(argument_close) = suffix.find(ARGUMENT_CLOSE) else {
        return Some(normal_text);
    };
    normal_text.push_str(&suffix[..argument_close]);
    Some(normal_text)
}

fn strip_leading_message_open(text: &str) -> &str {
    let Some(rest) = text.strip_prefix(MESSAGE_OPEN_PREFIX) else {
        return text;
    };
    let Some(end) = rest.find(SEP) else {
        return text;
    };
    &rest[end + SEP.len()..]
}

fn extract_calls(message: &str, config: &KimiK3ParserConfig) -> Vec<ToolCallResponse> {
    let logical_end =
        earliest_position(message, &[MESSAGE_CLOSE, END_OF_MSG]).unwrap_or(message.len());
    let logical = &message[..logical_end];
    let mut calls = Vec::new();

    if let Some(tools_start) = logical.find(TOOLS_OPEN) {
        let body_start = tools_start + TOOLS_OPEN.len();
        let region = &logical[body_start..];
        let response_closed = logical.rfind(TOOLS_OPEN).is_some_and(|last_tools| {
            logical[last_tools + TOOLS_OPEN.len()..].contains(RESPONSE_CLOSE)
        });
        if let Some(close) = region.find(TOOLS_CLOSE) {
            let body = &region[..close];
            if region[close + TOOLS_CLOSE.len()..].trim().is_empty()
                && let Some((before, retry, first_retry, consumed)) = response_tools_restarts(body)
                    .find_map(|(before, retry)| {
                        let last_call = before.rfind(CALL_OPEN_PREFIX)?;
                        if parse_call_at(&before[last_call..], false).is_some() {
                            return None;
                        }
                        let (first_retry, consumed) = parse_call_at(retry, false)?;
                        Some((before, retry, first_retry?, consumed))
                    })
            {
                parse_calls_region(before, false, &mut calls);
                calls.push(first_retry);
                parse_calls_region(&retry[consumed..], false, &mut calls);
                return calls;
            }
            parse_calls_region(body, false, &mut calls);
        } else if response_closed {
            // A closed response is a safe boundary for retaining complete
            // calls, while an abandoned call without its own close is dropped.
            let calls_before_recovery = calls.len();
            parse_calls_region(&logical[body_start..], false, &mut calls);
            tracing::warn!(
                why = "kimi_k3_recovered_missing_tools_close",
                recovered_calls = calls.len() - calls_before_recovery,
                buffered_bytes = logical.len() - tools_start,
                "recovering complete Kimi K3 calls from a response-closed tools section"
            );
        } else if config.allow_eof_recovery {
            parse_calls_region(&logical[body_start..], true, &mut calls);
        } else {
            tracing::warn!(
                why = "kimi_k3_incomplete_tools",
                skipped_bytes = logical.len() - tools_start,
                "dropping an unclosed Kimi K3 tools section"
            );
        }
        return calls;
    }

    // A complete bare call is delimiter-terminated and therefore recoverable
    // even if the outer tools wrapper is absent.
    parse_calls_region(logical, config.allow_eof_recovery, &mut calls);
    calls
}

fn parse_calls_region(
    region: &str,
    allow_missing_call_close: bool,
    calls: &mut Vec<ToolCallResponse>,
) {
    let mut cursor = 0usize;
    while let Some(relative) = region[cursor..].find(CALL_OPEN_PREFIX) {
        let start = cursor + relative;
        match parse_call_at(&region[start..], allow_missing_call_close) {
            Some((call, consumed)) => {
                if let Some(call) = call {
                    calls.push(call);
                }
                cursor = start + consumed.max(CALL_OPEN_PREFIX.len());
            }
            None => {
                tracing::warn!(
                    why = "kimi_k3_incomplete_call",
                    buffered_bytes = region.len().saturating_sub(start),
                    "dropping incomplete or malformed Kimi K3 call"
                );
                cursor = start + CALL_OPEN_PREFIX.len();
            }
        }
    }
}

/// Returns `(decoded call, consumed bytes)`. A syntactically complete call with
/// no tool name is consumed but intentionally produces no API call.
fn parse_call_at(
    input: &str,
    allow_missing_call_close: bool,
) -> Option<(Option<ToolCallResponse>, usize)> {
    let (attrs, body_start) = parse_call_header(input)?;

    let (body_end, consumed, missing_close) =
        if let Some(close) = input[body_start..].find(CALL_CLOSE) {
            let body_end = body_start + close;
            (body_end, body_end + CALL_CLOSE.len(), false)
        } else if allow_missing_call_close {
            let outer_end = earliest_position(
                &input[body_start..],
                &[TOOLS_CLOSE, MESSAGE_CLOSE, END_OF_MSG],
            )
            .map(|position| body_start + position)
            .unwrap_or(input.len());
            (outer_end, outer_end, true)
        } else {
            return None;
        };

    let body = &input[body_start..body_end];
    if missing_close {
        let trimmed = body.trim_end();
        let delimiter_terminated =
            trimmed.ends_with(ARGUMENT_CLOSE) || trimmed.ends_with(JSON_CLOSE);
        if !delimiter_terminated {
            return None;
        }
        tracing::warn!(
            why = "kimi_k3_recovered_missing_call_close",
            body_bytes = body.len(),
            "recovering delimiter-terminated Kimi K3 call without outer call close"
        );
    }

    let arguments = parse_call_body(body)?;
    let name = attr_value(&attrs, "tool").unwrap_or_default();
    if name.is_empty() {
        tracing::warn!(
            why = "kimi_k3_missing_tool_name",
            call_bytes = consumed,
            "dropping Kimi K3 call without a tool name"
        );
        return Some((None, consumed));
    }

    // XTML indices restart on every response and are not conversation-wide IDs.
    let id = format!("call-{}", Uuid::new_v4());
    Some((
        Some(ToolCallResponse {
            id,
            tp: ToolCallType::Function,
            function: CalledFunction {
                name: name.to_string(),
                arguments,
            },
        }),
        consumed,
    ))
}

fn parse_call_header(input: &str) -> Option<(Vec<(String, String)>, usize)> {
    let after_prefix = input.strip_prefix(CALL_OPEN_PREFIX)?;
    let (attrs, _) = after_prefix.split_once(SEP)?;
    Some((
        parse_attrs(attrs)?,
        CALL_OPEN_PREFIX.len() + attrs.len() + SEP.len(),
    ))
}

fn response_tools_restarts(text: &str) -> impl Iterator<Item = (&str, &str)> {
    text.match_indices(RESPONSE_CLOSE)
        .filter_map(|(at, marker)| {
            let retry = text[at + marker.len()..]
                .trim_start()
                .strip_prefix(TOOLS_OPEN)?
                .trim_start();
            retry
                .starts_with(CALL_OPEN_PREFIX)
                .then_some((&text[..at], retry))
        })
}

fn parse_call_body(body: &str) -> Option<String> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return Some("{}".to_string());
    }

    if let Some(after_open) = trimmed.strip_prefix(JSON_OPEN_PREFIX) {
        let tag_end = after_open.find(SEP)?;
        let value_start = JSON_OPEN_PREFIX.len() + tag_end + SEP.len();
        let close = trimmed[value_start..].find(JSON_CLOSE)?;
        let value_end = value_start + close;
        if !trimmed[value_end + JSON_CLOSE.len()..].trim().is_empty() {
            return None;
        }
        // Raw-json form is intentionally byte-preserving and unvalidated.
        return Some(trimmed[value_start..value_end].to_string());
    }

    let mut ordered: Vec<(String, String)> = Vec::new();
    let mut cursor = 0usize;
    while cursor < trimmed.len() {
        let rest = &trimmed[cursor..];
        let whitespace = rest.len() - rest.trim_start().len();
        cursor += whitespace;
        if cursor == trimmed.len() {
            break;
        }

        let rest = &trimmed[cursor..];
        let after_open = rest.strip_prefix(ARGUMENT_OPEN_PREFIX)?;
        let tag_end = after_open.find(SEP)?;
        let attrs = parse_attrs(&after_open[..tag_end])?;
        let value_start = cursor + ARGUMENT_OPEN_PREFIX.len() + tag_end + SEP.len();
        let close = trimmed[value_start..].find(ARGUMENT_CLOSE)?;
        let value_end = value_start + close;
        let raw = &trimmed[value_start..value_end];

        let key = attr_value(&attrs, "key").unwrap_or_default().to_string();
        let arg_type = attr_value(&attrs, "type").unwrap_or("string");
        let encoded_value = encode_argument_value(arg_type, raw);
        if let Some((_, existing)) = ordered.iter_mut().find(|(existing, _)| *existing == key) {
            *existing = encoded_value;
        } else {
            ordered.push((key, encoded_value));
        }
        cursor = value_end + ARGUMENT_CLOSE.len();
    }

    let mut output = String::from("{");
    for (position, (key, value)) in ordered.iter().enumerate() {
        if position > 0 {
            output.push(',');
        }
        output.push_str(&serde_json::to_string(key).ok()?);
        output.push(':');
        output.push_str(value);
    }
    output.push('}');
    Some(output)
}

fn encode_argument_value(arg_type: &str, raw: &str) -> String {
    if arg_type == "string" {
        return serde_json::to_string(raw).expect("serializing a Rust string cannot fail");
    }

    if serde_json::from_str::<Value>(raw).is_ok() {
        compact_json_lexically(raw)
    } else {
        serde_json::to_string(raw).expect("serializing a Rust string cannot fail")
    }
}

fn parse_attrs(input: &str) -> Option<Vec<(String, String)>> {
    let mut attrs = Vec::new();
    let mut cursor = 0usize;
    while cursor < input.len() {
        let rest = &input[cursor..];
        let trimmed = rest.trim_start();
        cursor += rest.len() - trimmed.len();
        if cursor == input.len() {
            break;
        }

        let rest = &input[cursor..];
        let key_len = rest
            .char_indices()
            .take_while(|(_, ch)| ch.is_alphanumeric() || *ch == '_')
            .map(|(position, ch)| position + ch.len_utf8())
            .last()?;
        let key = &rest[..key_len];
        let value_input = rest[key_len..].strip_prefix("=\"")?;
        let value_end = value_input.find('"')?;
        let value = unescape_attr(&value_input[..value_end]);
        attrs.push((key.to_string(), value));
        cursor += key_len + 2 + value_end + 1;
    }
    Some(attrs)
}

fn unescape_attr(value: &str) -> String {
    value.replace("&quot;", "\"").replace("&amp;", "&")
}

fn attr_value<'a>(attrs: &'a [(String, String)], key: &str) -> Option<&'a str> {
    attrs
        .iter()
        .find(|(name, _)| name == key)
        .map(|(_, value)| value.as_str())
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use super::*;

    fn arg(key: &str, arg_type: Option<&str>, value: &str) -> String {
        let type_attr = arg_type
            .map(|arg_type| format!(" type=\"{arg_type}\""))
            .unwrap_or_default();
        format!("<|open|>argument key=\"{key}\"{type_attr}<|sep|>{value}{ARGUMENT_CLOSE}")
    }

    fn call(attrs: &str, body: &str) -> String {
        format!("{CALL_OPEN_PREFIX} {attrs}{SEP}{body}{CALL_CLOSE}")
    }

    fn tools(body: &str) -> String {
        format!("{TOOLS_OPEN}{body}{TOOLS_CLOSE}")
    }

    fn parse(input: &str) -> (Vec<ToolCallResponse>, String) {
        let (calls, normal) =
            try_tool_call_parse_kimi_k3(input, &KimiK3ParserConfig::default(), None).unwrap();
        (calls, normal.unwrap())
    }

    #[test]
    fn regression_literal_call_opener_is_prose() {
        let input = "To show syntax, print `<|open|>call` as written.";
        let (calls, text) = parse(input);
        assert!(calls.is_empty());
        assert_eq!(text, input);
    }

    #[test]
    fn regression_literal_call_opener_with_other_marker_keeps_prefix() {
        let input =
            format!("To show syntax, print `{CALL_OPEN_PREFIX}` and `{CALL_CLOSE}` as written.");
        let (calls, text) = parse(&input);
        assert!(calls.is_empty());
        assert_eq!(text, "To show syntax, print `");
    }

    #[test]
    fn parses_response_and_all_typed_arguments() {
        let body = [
            arg("city", Some("string"), "Paris"),
            arg("days", Some("number"), "1.0"),
            arg("rain", Some("boolean"), "true"),
            arg("none", Some("null"), "null"),
            arg("filters", Some("object"), r#"{"b": 1, "a": 2}"#),
            arg("hours", Some("array"), "[8, 20]"),
        ]
        .concat();
        let input = format!(
            "{RESPONSE_OPEN}I'll check.{RESPONSE_CLOSE}{}{MESSAGE_CLOSE}{END_OF_MSG}",
            tools(&call("tool=\"get_weather\" index=\"1\"", &body))
        );

        let (calls, normal) = parse(&input);

        assert_eq!(normal, "I'll check.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(
            calls[0].function.arguments,
            r#"{"city":"Paris","days":1.0,"rain":true,"none":null,"filters":{"b":1,"a":2},"hours":[8,20]}"#
        );
    }

    #[test]
    fn raw_json_arguments_are_byte_preserving() {
        let raw = r#"{"b": 1,  "a": [2 , 3]}"#;
        let json = format!("{JSON_OPEN_PREFIX} type=\"object\"{SEP}{raw}{JSON_CLOSE}");
        let (calls, _) = parse(&tools(&call("tool=\"run\" index=\"2\"", &json)));

        assert_eq!(calls[0].function.arguments, raw);
    }

    #[test]
    fn prompt_consumed_response_open_preserves_literal_tools_marker() {
        let sample = tools(&call(
            "tool=\"example\" index=\"1\"",
            &arg("name", Some("string"), "sample"),
        ));
        for marker in [TOOLS_OPEN, &sample] {
            let text = format!("Mention the literal `{marker}` marker");
            let input = format!("{text}{RESPONSE_CLOSE}{MESSAGE_CLOSE}");
            assert_eq!(extract_response_text(&input), text);
        }
    }

    #[test]
    fn prompt_consumed_response_open_preserves_content_and_strips_markers() {
        let input = format!("answer{RESPONSE_CLOSE}{MESSAGE_CLOSE}{END_OF_MSG}");
        let (calls, normal) = parse(&input);

        assert!(calls.is_empty());
        assert_eq!(normal, "answer");

        for marker in [RESPONSE_OPEN, RESPONSE_CLOSE, MESSAGE_CLOSE, END_OF_MSG] {
            let (_, marker_normal) = parse(marker);
            assert_eq!(marker_normal, "", "marker {marker}");
        }
    }

    #[test]
    fn orphan_exact_think_close_is_stripped_without_dropping_content() {
        let input = format!("{THINK_CLOSE}answer");
        let (calls, normal) = parse(&input);

        assert!(calls.is_empty());
        assert_eq!(normal, "answer");
    }

    #[test]
    fn multiple_calls_ids_and_missing_name() {
        let input = tools(
            &[
                call("tool=\"first\" index=\"3\"", ""),
                call("index=\"4\"", &arg("x", Some("number"), "1")),
                call("tool=\"second\" index=\"raw\"", ""),
                call("tool=\"third\"", ""),
            ]
            .concat(),
        );

        let (calls, _) = parse(&input);

        assert_eq!(calls.len(), 3);
        assert_eq!(calls[0].function.name, "first");
        assert_eq!(calls[1].function.name, "second");
        assert_eq!(calls[2].function.name, "third");
        let ids: std::collections::HashSet<_> = calls.iter().map(|call| &call.id).collect();
        assert_eq!(ids.len(), calls.len());
    }

    #[test]
    fn repeated_tool_and_index_get_unique_ids_across_turns() {
        let input = tools(&call(
            "tool=\"Bash\" index=\"1\"",
            &arg("command", Some("string"), "echo ok"),
        ));
        let (first, _) = parse(&input);
        let (second, _) = parse(&input);

        assert_eq!(first.len(), 1);
        assert_eq!(second.len(), 1);
        assert_eq!(first[0].function.name, second[0].function.name);
        assert_eq!(first[0].function.arguments, second[0].function.arguments);
        assert_ne!(first[0].id, second[0].id);
        for call in first.iter().chain(&second) {
            let id = call.id.strip_prefix("call-").unwrap();
            assert_eq!(Uuid::parse_str(id).unwrap().get_version_num(), 4);
        }
    }

    #[test]
    fn repeated_indices_within_response_get_unique_ids() {
        for attrs in [
            "tool=\"Bash\" index=\"1\"",
            "tool=\"Bash\" index=\"raw\"",
            "tool=\"Bash\"",
        ] {
            let input = tools(&[call(attrs, ""), call(attrs, "")].concat());
            let (calls, _) = parse(&input);
            assert_eq!(calls.len(), 2);
            assert_ne!(calls[0].id, calls[1].id, "{attrs}");
        }
    }

    #[test]
    fn attributes_unescape_in_inverse_order() {
        let input = tools(&call("tool=\"a&amp;quot;b&amp;c\" index=\"1\"", ""));
        let (calls, _) = parse(&input);

        // `&quot;` is replaced before `&amp;`, so an encoded literal
        // `&quot;` remains text rather than becoming a quote recursively.
        assert_eq!(calls[0].function.name, "a&quot;b&c");

        let input = tools(&call("tool=\"a&quot;b&amp;c\" index=\"1\"", ""));
        let (calls, _) = parse(&input);
        assert_eq!(calls[0].function.name, "a\"b&c");
    }

    #[test]
    fn missing_type_defaults_to_string_and_malformed_typed_value_falls_back() {
        let body = [
            arg("plain", None, "raw text"),
            arg("bad", Some("number"), "not-a-number"),
        ]
        .concat();
        let (calls, _) = parse(&tools(&call("tool=\"f\" index=\"1\"", &body)));
        let args: Value = serde_json::from_str(&calls[0].function.arguments).unwrap();

        assert_eq!(args["plain"], "raw text");
        assert_eq!(args["bad"], "not-a-number");
    }

    #[test]
    fn complete_calls_survive_a_truncated_later_call() {
        let first = call("tool=\"first\" index=\"1\"", "");
        let second = format!(
            "{CALL_OPEN_PREFIX} tool=\"second\" index=\"2\"{SEP}<|open|>argument key=\"x\" type=\"string\"{SEP}ambiguous"
        );
        let input = format!("{TOOLS_OPEN}{first}{second}{TOOLS_CLOSE}");

        let (calls, normal) = parse(&input);

        assert_eq!(normal, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "first");
    }

    #[test]
    fn prompt_consumed_response_close_bounds_header_only_tool_markup() {
        let complete_header = format!(
            "Visible text{TOOLS_OPEN}{CALL_OPEN_PREFIX} tool=\"bash\" index=\"1\"{SEP}{RESPONSE_CLOSE}{MESSAGE_CLOSE}"
        );
        let malformed_header = format!(
            "Visible text{TOOLS_OPEN}{CALL_OPEN_PREFIX} tool=\"bash\" index={RESPONSE_CLOSE}{MESSAGE_CLOSE}"
        );

        for input in [complete_header, malformed_header] {
            let (calls, normal) = parse(&input);
            assert!(calls.is_empty());
            assert_eq!(normal, "Visible text");
        }
    }

    #[test]
    fn completed_call_survives_an_abandoned_call_before_response_close() {
        let completed = call(
            "tool=\"bash\" index=\"1\"",
            &arg("command", Some("string"), "ls"),
        );
        let abandoned = format!(
            "{CALL_OPEN_PREFIX} tool=\"bash\" index=\"2\"{SEP}{ARGUMENT_OPEN_PREFIX} key=\"command\" type=\"string\"{SEP}unfinished"
        );
        let input = format!(
            "Visible text{TOOLS_OPEN}{completed}{abandoned}{RESPONSE_CLOSE}{TOOLS_CLOSE}{MESSAGE_CLOSE}"
        );

        let (calls, normal) = parse(&input);

        assert_eq!(normal, "Visible text");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "bash");
        assert_eq!(calls[0].function.arguments, r#"{"command":"ls"}"#);
    }

    #[test]
    fn completed_call_survives_abandoned_call_when_stream_ends_at_response_close() {
        let input = concat!(
            "Visible text<|open|>tools<|sep|>",
            "<|open|>call tool=\"bash\" index=\"1\"<|sep|>",
            "<|open|>argument key=\"command\" type=\"string\"<|sep|>ls",
            "<|close|>argument<|sep|><|close|>call<|sep|>",
            "<|open|>call tool=\"bash\" index=\"2\"<|sep|>",
            "<|open|>argument key=\"command\" type=\"string\"<|sep|>echo first",
            "<|close|>response<|sep|>"
        );

        let (calls, normal) = parse(input);

        assert_eq!(normal, "Visible text");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "bash");
        assert_eq!(calls[0].function.arguments, r#"{"command":"ls"}"#);
    }

    #[test]
    fn response_close_before_unclosed_tools_does_not_recover_trailing_calls() {
        let input = format!(
            "{RESPONSE_CLOSE}{TOOLS_OPEN}{}",
            call(
                "tool=\"bash\" index=\"1\"",
                &arg("command", Some("string"), "echo epilogue"),
            )
        );

        let (calls, normal) = parse(&input);

        assert!(calls.is_empty());
        assert_eq!(normal, "");
    }

    #[test]
    fn completed_call_survives_abandoned_call_before_retry_tools_section() {
        let abandoned = concat!(
            "Visible text<|open|>tools<|sep|>",
            "<|open|>call tool=\"bash\" index=\"1\"<|sep|>",
            "<|open|>argument key=\"command\" type=\"string\"<|sep|>ls",
            "<|close|>argument<|sep|><|close|>call<|sep|>",
            "<|open|>call tool=\"bash\" index=\"2\"<|sep|>",
            "<|open|>argument key=\"command\" type=\"string\"<|sep|>echo first",
            "<|close|>response<|sep|>"
        );
        let retry = call(
            "tool=\"bash\" index=\"3\"",
            &arg("command", Some("string"), "echo retry"),
        );
        let input = format!("{abandoned}{TOOLS_OPEN}{retry}{TOOLS_CLOSE}{MESSAGE_CLOSE}");

        let (calls, normal) = parse(&input);

        assert_eq!(normal, "Visible text");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "bash");
        assert_eq!(calls[0].function.arguments, r#"{"command":"ls"}"#);
        assert_eq!(calls[1].function.name, "bash");
        assert_eq!(calls[1].function.arguments, r#"{"command":"echo retry"}"#);
    }

    #[test]
    fn finalize_recovers_only_delimiter_terminated_calls() {
        let complete_body = arg("x", Some("number"), "1");
        let complete_without_outer_closes =
            format!("{TOOLS_OPEN}{CALL_OPEN_PREFIX} tool=\"calc\" index=\"1\"{SEP}{complete_body}");
        let incomplete_value = format!(
            "{TOOLS_OPEN}{CALL_OPEN_PREFIX} tool=\"calc\" index=\"1\"{SEP}<|open|>argument key=\"x\" type=\"string\"{SEP}Par"
        );

        let (before_finalize, _) = parse(&complete_without_outer_closes);
        assert!(before_finalize.is_empty());

        let recovery = KimiK3ParserConfig {
            allow_eof_recovery: true,
        };
        let (recovered, _) =
            try_tool_call_parse_kimi_k3(&complete_without_outer_closes, &recovery, None).unwrap();
        let (dropped, _) = try_tool_call_parse_kimi_k3(&incomplete_value, &recovery, None).unwrap();

        assert_eq!(recovered.len(), 1);
        assert_eq!(recovered[0].function.arguments, r#"{"x":1}"#);
        assert!(dropped.is_empty());
    }

    #[test]
    fn unknown_tool_is_still_emitted() {
        let defined = [ToolDefinition {
            name: "known".to_string(),
            parameters: None,
            strict: None,
        }];
        let input = tools(&call("tool=\"unknown\" index=\"1\"", ""));
        let (calls, _) =
            try_tool_call_parse_kimi_k3(&input, &KimiK3ParserConfig::default(), Some(&defined))
                .unwrap();

        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "unknown");
    }

    #[test]
    fn detects_partial_markers_and_finds_contextual_end() {
        let config = KimiK3ParserConfig::default();
        assert!(detect_tool_call_start_kimi_k3("answer<|ope", &config));
        assert!(!detect_tool_call_start_kimi_k3("ordinary answer", &config));

        let response = format!("{RESPONSE_OPEN}answer{RESPONSE_CLOSE}");
        assert_eq!(
            find_tool_call_end_position_kimi_k3(&response, &config),
            Some(RESPONSE_OPEN.len())
        );

        let tools = tools(&call("tool=\"f\" index=\"1\"", ""));
        assert_eq!(
            find_tool_call_end_position_kimi_k3(&tools, &config),
            Some(tools.len())
        );
        assert_eq!(
            find_tool_call_end_position_kimi_k3(TOOLS_OPEN, &config),
            None
        );
    }
}
