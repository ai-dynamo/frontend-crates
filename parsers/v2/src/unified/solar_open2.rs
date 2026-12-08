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
    InvokeBoundary, InvokeBoundaryFactory, InvokeEmitter, ReasoningSpec, WrappedBlockScanner,
    WrappedBlockSpec, marker_prefix_suffix_len, reorder_arguments,
};
use crate::tool_calling::traits::{Tool, ToolCallDelta};
use crate::tool_calling::v1core::{ToolDefinition, type_raw_arguments};
use crate::unified::{GuidedRouted, ScannerUnified, UnifiedParser};

const REASONING_START: &str = "<|think:start|>";
const REASONING_END: &str = "<|think:end|>";
const CALL_START: &str = "<|tool_call:start|>";
const CALL_END: &str = "<|tool_call:end|>";
const ARG_START: &str = "<|tool_arg:start|>";
const ARG_VALUE: &str = "<|tool_arg:value|>";
const ARG_END: &str = "<|tool_arg:end|>";

/// Finds the end of one call. Bytes between `<|tool_arg:value|>` and
/// `<|tool_arg:end|>` are argument data, so call markers there do not end it.
#[derive(Default)]
struct SolarBoundary {
    cursor: usize,
    in_value: bool,
    value_start: usize,
    value_spans: Vec<(usize, usize)>,
}

fn boundary() -> Box<dyn InvokeBoundary> {
    Box::<SolarBoundary>::default()
}

impl InvokeBoundary for SolarBoundary {
    fn block_is_invoke(&self) -> bool {
        true
    }

    fn end_append(
        &mut self,
        candidate: &str,
        _append: &str,
        _flush: bool,
        _tool_index: usize,
    ) -> Option<usize> {
        if self.cursor == 0 && candidate.starts_with(CALL_START) {
            self.cursor = CALL_START.len();
        }
        loop {
            let tail = &candidate[self.cursor..];
            if self.in_value {
                let Some(end) = tail.find(ARG_END) else {
                    self.cursor = candidate.len() - marker_prefix_suffix_len(tail, [ARG_END]);
                    return None;
                };
                self.value_spans.push((self.value_start, self.cursor + end));
                self.cursor += end + ARG_END.len();
                self.in_value = false;
                continue;
            }
            let value = tail.find(ARG_VALUE);
            let close = tail.find(CALL_END);
            let reopen = tail.find(CALL_START);
            let first = [value, close, reopen].into_iter().flatten().min();
            match first {
                Some(at) if Some(at) == close => {
                    return Some(self.cursor + at + CALL_END.len());
                }
                // A new call before this one closed: end the open call there so
                // the scanner drops it and the next call parses on its own.
                Some(at) if Some(at) == reopen => return Some(self.cursor + at),
                Some(at) => {
                    self.cursor += at + ARG_VALUE.len();
                    self.in_value = true;
                    self.value_start = self.cursor;
                }
                None => {
                    self.cursor = candidate.len()
                        - marker_prefix_suffix_len(tail, [ARG_VALUE, CALL_END, CALL_START]);
                    return None;
                }
            }
        }
    }

    fn opens(&self, _text: &str, _at: usize) -> bool {
        false
    }

    fn holdback(&self, text: &str) -> usize {
        marker_prefix_suffix_len(text, [CALL_START, CALL_END])
    }

    fn resync(&mut self, _text: &str, _flush: bool, _tool_index: usize) -> Option<usize> {
        None
    }

    fn unclassified_tail(&self, candidate: &str) -> usize {
        candidate.len().saturating_sub(self.cursor)
    }

    fn owns_value_byte(&self, _candidate: &str, at: usize) -> bool {
        (self.in_value && at >= self.value_start)
            || self
                .value_spans
                .iter()
                .any(|(start, end)| (*start..*end).contains(&at))
    }

    fn reset(&mut self) {
        *self = Self::default();
    }
}

/// One call split into its name and raw arguments, in source order.
///
/// The template always ends the name line with a newline, and the supplier parser
/// requires it. A body without one, such as a call JSON-escaped into prose, or a
/// name holding a marker, is malformed and dropped.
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
        let typed = type_raw_arguments(name, &raw, &self.tools)?;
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
