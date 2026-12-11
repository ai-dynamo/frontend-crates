// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unified parser for Solar Open2: a `<|think:start|>` reasoning channel plus
//! key/value tool calls, in one state machine.
//!
//! ```text
//! reasoning:  <|think:start|> … <|think:end|>
//! tool call:  <|tool_call:start|>NAME
//!             <|tool_arg:start|>KEY<|tool_arg:value|>VALUE<|tool_arg:end|>
//!             …<|tool_call:end|>
//! everything else: visible content
//! ```
//!
//! Each call is its own envelope; parallel calls are separated by a newline.
//! Argument values are literal text, typed by the tool schema like Qwen3
//! parameter values. The chat template usually ends the prompt with
//! `<|think:start|>`, so serving starts the parser in `Reasoning`.

use crate::tool_calling::scan::{
    GuidedInvokePrefix, GuidedInvokePrefixContext, InvokeBoundary, InvokeBoundaryFactory,
    InvokeEmitter, ReasoningSpec, WrappedBlockScanner, WrappedBlockSpec, marker_prefix_suffix_len,
    reorder_arguments,
};
use crate::tool_calling::traits::{Tool, ToolCallDelta};
use crate::tool_calling::v1core::{ToolDefinition, type_raw_arguments};
use crate::unified::{GuidedRouted, ScannerUnified, UnifiedParser};

pub(super) const REASONING_START: &str = "<|think:start|>";
pub(super) const REASONING_END: &str = "<|think:end|>";
pub(super) const CALL_START: &str = "<|tool_call:start|>";
const CALL_END: &str = "<|tool_call:end|>";
const ARG_START: &str = "<|tool_arg:start|>";
const ARG_VALUE: &str = "<|tool_arg:value|>";
const ARG_END: &str = "<|tool_arg:end|>";
/// Boolean spellings the supplier parser also reads as `true`. Its `0`/`no` are
/// already `false` under the shared converter.
const BOOLEAN_TRUE_ALIASES: &[&str] = &["yes", "1"];

/// Where [`SolarProgress`] is inside one call.
#[derive(Default, Clone, Copy, PartialEq, Eq)]
enum Within {
    /// The name line or between arguments.
    #[default]
    Call,
    /// After `<|tool_arg:start|>`, reading a key.
    Key,
    /// After a key's `<|tool_arg:value|>`, reading a value.
    Value,
}

/// Finds the end of one call. Bytes between `<|tool_arg:value|>` and
/// `<|tool_arg:end|>` are argument data, so call markers there do not end it.
#[derive(Default)]
struct SolarProgress {
    cursor: usize,
    within: Within,
    /// Accept only argument triples, whitespace and the closer after the name
    /// line; anything else sets `not_a_call`.
    strict: bool,
    not_a_call: bool,
}

impl SolarProgress {
    /// The end of the call starting at byte zero, just past `<|tool_call:end|>`,
    /// or where a new call opens before this one closed. Scans each new byte once
    /// and never past the call's end.
    fn end(&mut self, candidate: &str) -> Option<usize> {
        if self.cursor == 0 && candidate.starts_with(CALL_START) {
            self.cursor = CALL_START.len();
        }
        loop {
            let tail = &candidate[self.cursor..];
            if self.within == Within::Value {
                let Some(end) = tail.find(ARG_END) else {
                    self.cursor = candidate.len() - marker_prefix_suffix_len(tail, [ARG_END]);
                    return None;
                };
                self.cursor += end + ARG_END.len();
                self.within = Within::Call;
                continue;
            }
            // Outside a value every marker starts with `<|`; classify each in turn.
            let found = tail.find("<|");
            if self.strict && self.within == Within::Call {
                let between = &tail[..found.unwrap_or(tail.len())];
                if !between.trim_end_matches('<').trim().is_empty() {
                    self.not_a_call = true;
                    return None;
                }
            }
            let Some(at) = found else {
                self.cursor = candidate.len() - usize::from(tail.ends_with('<'));
                return None;
            };
            let marker = &tail[at..];
            if self.strict && !self.strict_allows(marker) {
                self.not_a_call = true;
                return None;
            }
            if marker.starts_with(CALL_END) {
                return Some(self.cursor + at + CALL_END.len());
            }
            // A new call before this one closed: end the open call there so the
            // scanner drops it and the next call parses on its own.
            if marker.starts_with(CALL_START) {
                return Some(self.cursor + at);
            }
            let step = if marker.starts_with(ARG_START) {
                self.within = Within::Key;
                ARG_START.len()
            } else if marker.starts_with(ARG_VALUE) {
                // Only a key opens a value. A stray separator elsewhere is
                // malformed markup that `split_call` rejects.
                if self.within == Within::Key {
                    self.within = Within::Value;
                }
                ARG_VALUE.len()
            } else if marker.starts_with(ARG_END) {
                // A key that ends without a separator: malformed, back between
                // arguments so the next argument's separator is not taken for it.
                self.within = Within::Call;
                ARG_END.len()
            } else if [CALL_END, CALL_START, ARG_START, ARG_VALUE, ARG_END]
                .iter()
                .any(|full| full.starts_with(marker))
            {
                // A marker still arriving.
                self.cursor += at;
                return None;
            } else {
                // Any other marker inside a key makes that key malformed.
                if self.within == Within::Key {
                    self.within = Within::Call;
                }
                "<|".len()
            };
            self.cursor += at + step;
        }
    }

    /// Whether `marker` can continue a well-formed call: the next argument or
    /// the closer between arguments, the separator after a key, or a marker
    /// still arriving.
    fn strict_allows(&self, marker: &str) -> bool {
        let allowed: &[&str] = match self.within {
            Within::Key => &[ARG_VALUE],
            _ => &[ARG_START, CALL_END, CALL_START],
        };
        allowed
            .iter()
            .any(|full| marker.starts_with(full) || full.starts_with(marker))
    }
}

fn is_name_char(ch: char) -> bool {
    ch.is_alphanumeric() || matches!(ch, '_' | '-' | '.')
}

/// Whether `body` (the bytes after `<|tool_call:start|>`) starts with a call's
/// name line: a name, optionally padded with spaces or tabs, then `\n`. `None`
/// while the line has not ended and could still become one.
fn name_line(body: &str) -> Option<bool> {
    let (line, ended) = match body.split_once('\n') {
        Some((line, _)) => (line, true),
        None => (body, false),
    };
    let padded = |ch: char| matches!(ch, ' ' | '\t');
    let name = line.trim_start_matches(padded);
    let name_len = name.find(|ch| !is_name_char(ch)).unwrap_or(name.len());
    if !name[name_len..].chars().all(padded) {
        return Some(false);
    }
    if ended { Some(name_len > 0) } else { None }
}

/// Solar's call grammar: the native scan, plus the guided-decoding view of the
/// same envelope (shaped like GLM 4.7's, whose name also follows the opener).
#[derive(Default)]
struct SolarBoundary {
    native: SolarProgress,
    guided: SolarProgress,
}

fn boundary() -> Box<dyn InvokeBoundary> {
    Box::<SolarBoundary>::default()
}

impl InvokeBoundary for SolarBoundary {
    fn block_is_invoke(&self) -> bool {
        true
    }

    fn owns_guided_prefix(&self) -> bool {
        true
    }

    fn guided_invoke_at(&self, text: &str) -> Option<(usize, usize)> {
        text.find(CALL_START).map(|at| (at, CALL_START.len()))
    }

    fn is_guided_invoke_marker(&self, marker: &str) -> bool {
        marker == CALL_START
    }

    /// Under guided decoding the payload is bare JSON. An envelope around JSON is
    /// that payload. A native call is stripped whole through its closer, inside
    /// reasoning as well as outside, so markers in its argument values (a literal
    /// `<|think:end|>`) are data rather than a reasoning boundary. Inside reasoning
    /// an opener without a `NAME\n` header is narration, and only it is stripped.
    fn guided_prefix_append(
        &mut self,
        candidate: &str,
        _append: &str,
        context: GuidedInvokePrefixContext,
    ) -> Option<GuidedInvokePrefix> {
        let body = candidate.strip_prefix(CALL_START)?;
        if body.trim_start().starts_with(['{', '[']) {
            return Some(GuidedInvokePrefix::Match(CALL_START.len()));
        }
        // A stray header `<|tool_call:start|>NAME` directly followed by the JSON
        // payload: the header is markup and the payload still dispatches.
        let name_len = body
            .find(|ch: char| !is_name_char(ch))
            .unwrap_or(body.len());
        match body[name_len..].chars().next() {
            Some('{' | '[') if name_len > 0 => {
                let header = CALL_START.len() + name_len;
                return Some(if context.outside_reasoning {
                    GuidedInvokePrefix::Match(header)
                } else {
                    GuidedInvokePrefix::Strip(header)
                });
            }
            None => return Some(GuidedInvokePrefix::Pending),
            _ => {}
        }
        // Inside reasoning only a real call header, a name line as `split_call`
        // reads it, is a native call; a narrated bare opener is stray markup.
        // It owns the bytes after its name line only while they are argument
        // triples: a `<|think:end|>` or prose between arguments cannot be argument
        // data, so the opener is narration and the thought goes on past it.
        if !context.outside_reasoning {
            match name_line(body) {
                None => return Some(GuidedInvokePrefix::Pending),
                Some(false) => return Some(GuidedInvokePrefix::Strip(CALL_START.len())),
                Some(true) => {}
            }
            if !self.guided.strict {
                let name_end = body.find('\n').map_or(body.len(), |at| at + 1);
                self.guided.cursor = CALL_START.len() + name_end;
                self.guided.strict = true;
            }
        }
        let end = self.guided.end(candidate);
        if self.guided.not_a_call {
            self.guided = SolarProgress::default();
            return Some(GuidedInvokePrefix::Strip(CALL_START.len()));
        }
        end.map(GuidedInvokePrefix::Strip)
            .or(Some(GuidedInvokePrefix::Pending))
    }

    fn end_append(
        &mut self,
        candidate: &str,
        _append: &str,
        _flush: bool,
        _tool_index: usize,
    ) -> Option<usize> {
        self.native.end(candidate)
    }

    fn opens(&self, _text: &str, _at: usize) -> bool {
        true
    }

    fn owns_prose_invoke(&self, text: &str, at: usize) -> bool {
        let Some(body) = text[at..].strip_prefix(CALL_START) else {
            return false;
        };
        let name = body.split(['\n', '<']).next().unwrap_or(body).trim();
        !name.is_empty() && name.chars().all(is_name_char)
    }

    fn holdback(&self, text: &str) -> usize {
        marker_prefix_suffix_len(text, [CALL_START, CALL_END])
    }

    fn resync(&mut self, _text: &str, _flush: bool, _tool_index: usize) -> Option<usize> {
        None
    }

    fn reset(&mut self) {
        *self = Self::default();
    }
}

/// One call split into its name and raw arguments, in source order.
///
/// The template always ends the name line with a newline, and the supplier parser
/// requires it. A body without one, such as a call JSON-escaped into prose, a name
/// holding a marker, or an argument without `<|tool_arg:value|>`, is malformed and
/// dropped.
fn split_call(body: &str) -> Option<(&str, Vec<(&str, &str)>)> {
    let (name, mut rest) = body.split_once('\n')?;
    let name = name.trim();
    if name.is_empty() || name.contains("<|") {
        return None;
    }
    let mut arguments = Vec::new();
    loop {
        let trimmed = rest.trim_start();
        if trimmed.is_empty() {
            return Some((name, arguments));
        }
        let after_start = trimmed.strip_prefix(ARG_START)?;
        let (key, after_key) = after_start.split_once(ARG_VALUE)?;
        // A key holding a marker crossed a missing separator into the next argument.
        if key.contains("<|") {
            return None;
        }
        let (value, after_value) = after_key.split_once(ARG_END)?;
        arguments.push((key, value));
        rest = after_value;
    }
}

/// Types complete calls. Arguments are emitted once the call closes.
struct SolarEmitter {
    tools: Vec<ToolDefinition>,
}

impl InvokeEmitter for SolarEmitter {
    fn parse_invoke(
        &mut self,
        invoke: &str,
        tool_index: usize,
    ) -> anyhow::Result<Option<ToolCallDelta>> {
        let invoke = invoke.strip_prefix(CALL_START).unwrap_or(invoke);
        let Some(body) = invoke.strip_suffix(CALL_END) else {
            tracing::warn!(
                why = "solar_open2_unclosed_call",
                tool_index,
                skipped_bytes = invoke.len(),
                "Dropped a Solar Open2 tool call without <|tool_call:end|>"
            );
            return Ok(None);
        };
        let Some((name, raw)) = split_call(body) else {
            tracing::warn!(
                why = "solar_open2_invalid_call",
                tool_index,
                skipped_bytes = body.len(),
                "Dropped a malformed Solar Open2 tool call"
            );
            return Ok(None);
        };
        let typed = type_raw_arguments(name, &raw, &self.tools, BOOLEAN_TRUE_ALIASES)?;
        let order: Vec<String> = raw.iter().map(|(key, _)| (*key).to_string()).collect();
        Ok(Some(ToolCallDelta {
            tool_index,
            name: Some(name.to_string()),
            arguments: reorder_arguments(&typed, &order),
            complete: true,
        }))
    }
}

fn solar_open2_scanner(tools: &[Tool]) -> WrappedBlockScanner<SolarEmitter> {
    WrappedBlockScanner::new(
        WrappedBlockSpec {
            family: "solar_open2",
            block_starts: vec![CALL_START.into()],
            block_ends: vec![CALL_END.into()],
            invoke_start: CALL_START.into(),
            invoke_end: CALL_END.into(),
            orphan_markers: vec![CALL_END.into()],
            holdback_markers: vec![CALL_START.into(), CALL_END.into()],
            invoke_boundary_factory: Some(InvokeBoundaryFactory::custom(boundary)),
            // Solar's think and tool markers are ordinary tokens in the
            // tokenizer, so default detokenization keeps them.
            preserve_special_tokens: false,
            ..Default::default()
        },
        SolarEmitter {
            tools: tools.iter().map(ToolDefinition::from).collect(),
        },
    )
}

/// Build Solar Open2's single reasoning/text/tool state machine.
pub(crate) fn solar_open2_unified(tools: &[Tool]) -> Box<dyn UnifiedParser> {
    Box::new(GuidedRouted::new(ScannerUnified::new(
        solar_open2_scanner(tools).with_reasoning(ReasoningSpec {
            start: REASONING_START,
            end: REASONING_END,
            ..Default::default()
        }),
    )))
}
