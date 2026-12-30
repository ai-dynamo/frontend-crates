// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Mistral v11+/v13/v15 tool calls on the shared scanner.
//!
//! A call is `[TOOL_CALLS]NAME[ARGS]{json}`, or the fallback `[TOOL_CALLS]NAME{json}`
//! whose `{` belongs to the arguments. v11 may insert `[CALL_ID]ID` after the name.
//! Parallel calls repeat `[TOOL_CALLS]`; nothing ever closes a call or the block.
//!
//! Under Drop, a call ends just past its JSON value. Trailing text is dropped
//! as in upstream vLLM (vllm-project/vllm#48975). Reject waits for the next
//! `[TOOL_CALLS]` or EOF so it can validate the entire argument slot.
//! Only tool identifiers are recognized as names, excluding pre-v11
//! `[TOOL_CALLS] [{...}]` arrays and prose after a bare opener.

use crate::tool_calling::scan::{
    InvokeBoundary, InvokeBoundaryFactory, InvokeEmitter, JsonStringState, WrappedBlockScanner,
    WrappedBlockSpec,
};
use crate::tool_calling::traits::ToolCallDelta;
use crate::unified::{MalformedToolCallPolicy, ToolCallPolicy};

pub(crate) const TOOL_CALLS: &str = "[TOOL_CALLS]";
pub(crate) const ARGS: &str = "[ARGS]";
const CALL_ID: &str = "[CALL_ID]";

/// Length of a tool-call id. mistral-common's validator requires 9 alphanumerics.
const TOOL_CALL_ID_LEN: usize = 9;

fn spec() -> WrappedBlockSpec {
    WrappedBlockSpec {
        family: "mistral",
        block_starts: vec![TOOL_CALLS.to_string()],
        // No closer: the boundary ends each call, and EOF ends the block.
        block_ends: Vec::new(),
        invoke_start: TOOL_CALLS.to_string(),
        invoke_end: String::new(),
        orphan_markers: vec![ARGS.to_string(), CALL_ID.to_string()],
        holdback_markers: [TOOL_CALLS, ARGS, CALL_ID]
            .into_iter()
            .map(str::to_string)
            .collect(),
        invoke_boundary_factory: Some(InvokeBoundaryFactory::NativeOnly(mistral_boundary)),
        preserve_special_tokens: true,
        ..Default::default()
    }
}

/// An empty name stays a call so a malformed generation surfaces; anything that
/// is not an identifier is not a call.
fn is_tool_name(name: &str) -> bool {
    name.chars()
        .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.'))
}

/// Where a call scan stands. A first call starts at its name, because the
/// scanner consumed the block opener; a later call starts at the previous
/// call's leftover text.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Text left after the previous call or a rejected name, up to the next
    /// `[TOOL_CALLS]`.
    Lead,
    Name,
    CallId,
    /// After `[ARGS]`, before the first non-whitespace byte of the body.
    Args,
    /// A JSON object or array body.
    Json,
    /// Scan to the next call or EOF, including any text after a JSON value.
    Raw,
}

enum Step {
    /// The call ends at this offset.
    Ended(usize),
    /// A marker may be split at the end of the text.
    Pending,
    /// The text ran out before the call ended.
    Exhausted,
}

#[derive(Clone, Copy)]
enum QuotedCallMarker {
    InString(usize),
    AfterQuote(usize),
    Recovery(usize),
}

/// One resumable scan of a call. The boundary drives it over the growing
/// buffer; the emitter replays it over the delimited call to type it.
#[derive(Default)]
struct CallScan {
    phase: Option<Phase>,
    at: usize,
    name_start: usize,
    name_end: Option<usize>,
    call_id_start: Option<usize>,
    call_id_end: Option<usize>,
    body_start: Option<usize>,
    closers: Vec<char>,
    string: JsonStringState,
    /// A quoted marker can recover a call only after an invalid string closer.
    marker_in_string: Option<QuotedCallMarker>,
    /// Names rejected so far, so the boundary can report each one once.
    rejected: usize,
}

impl CallScan {
    fn step(
        &mut self,
        text: &str,
        flush: bool,
        after_call: bool,
        malformed: MalformedToolCallPolicy,
    ) -> Step {
        let initial = if after_call { Phase::Lead } else { Phase::Name };
        let mut phase = *self.phase.get_or_insert(initial);
        let pending = |rest: &str, markers: &[&str]| {
            !flush && markers.iter().any(|marker| marker.starts_with(rest))
        };
        let step = loop {
            let rest = &text[self.at..];
            let Some(ch) = rest.chars().next() else {
                break Step::Exhausted;
            };
            match phase {
                Phase::Lead => {
                    if rest.starts_with(TOOL_CALLS) {
                        self.at += TOOL_CALLS.len();
                        self.name_start = self.at;
                        phase = Phase::Name;
                        continue;
                    }
                    if pending(rest, &[TOOL_CALLS]) {
                        break Step::Pending;
                    }
                }
                Phase::Name => {
                    let separator = [TOOL_CALLS, ARGS, CALL_ID]
                        .into_iter()
                        .find(|marker| rest.starts_with(marker))
                        .or((ch == '{').then_some("{"));
                    if let Some(separator) = separator {
                        let name = text[self.name_start..self.at].trim();
                        // A repeated opener before any name is one opener.
                        if separator == TOOL_CALLS && name.is_empty() {
                            self.at += TOOL_CALLS.len();
                            self.name_start = self.at;
                            continue;
                        }
                        if !is_tool_name(name) {
                            self.rejected += 1;
                            phase = Phase::Lead;
                            continue;
                        }
                        self.name_end = Some(self.at);
                        match separator {
                            TOOL_CALLS => break Step::Ended(self.at),
                            ARGS => {
                                self.at += ARGS.len();
                                self.body_start = Some(self.at);
                                phase = Phase::Args;
                            }
                            CALL_ID => {
                                self.at += CALL_ID.len();
                                self.call_id_start = Some(self.at);
                                phase = Phase::CallId;
                            }
                            _ => {
                                self.body_start = Some(self.at);
                                phase = Phase::Json;
                            }
                        }
                        continue;
                    }
                    if pending(rest, &[TOOL_CALLS, ARGS, CALL_ID]) {
                        break Step::Pending;
                    }
                }
                Phase::CallId => {
                    if rest.starts_with(TOOL_CALLS) {
                        self.call_id_end = Some(self.at);
                        break Step::Ended(self.at);
                    }
                    if rest.starts_with(ARGS) {
                        self.call_id_end = Some(self.at);
                        self.at += ARGS.len();
                        self.body_start = Some(self.at);
                        phase = Phase::Args;
                        continue;
                    }
                    if ch == '{' {
                        self.call_id_end = Some(self.at);
                        self.body_start = Some(self.at);
                        phase = Phase::Json;
                        continue;
                    }
                    if pending(rest, &[TOOL_CALLS, ARGS]) {
                        break Step::Pending;
                    }
                }
                Phase::Args => {
                    if rest.starts_with(TOOL_CALLS) {
                        break Step::Ended(self.at);
                    }
                    // A repeated separator does not open a JSON array.
                    if rest.starts_with(ARGS) {
                        self.at += ARGS.len();
                        self.body_start = Some(self.at);
                        continue;
                    }
                    if rest.starts_with(CALL_ID) {
                        self.at += CALL_ID.len();
                        self.call_id_start = Some(self.at);
                        self.body_start = None;
                        phase = Phase::CallId;
                        continue;
                    }
                    if pending(rest, &[TOOL_CALLS, ARGS, CALL_ID]) {
                        break Step::Pending;
                    }
                    if matches!(ch, '{' | '[') {
                        phase = Phase::Json;
                        continue;
                    }
                    if !ch.is_whitespace() {
                        phase = Phase::Raw;
                        continue;
                    }
                }
                Phase::Raw => {
                    if rest.starts_with(TOOL_CALLS) {
                        break Step::Ended(self.at);
                    }
                    if pending(rest, &[TOOL_CALLS]) {
                        break Step::Pending;
                    }
                }
                Phase::Json => {
                    // A marker inside a JSON string is argument data (`I7`), though
                    // it is remembered for the EOF fallback. Outside one, the next
                    // call starts and this malformed body ends.
                    if rest.starts_with(TOOL_CALLS) {
                        if !self.string.is_inside() {
                            break Step::Ended(self.at);
                        }
                        self.marker_in_string
                            .get_or_insert(QuotedCallMarker::InString(self.at));
                    } else if pending(rest, &[TOOL_CALLS]) {
                        break Step::Pending;
                    }
                    if !self.string.is_inside()
                        && !ch.is_whitespace()
                        && let Some(QuotedCallMarker::AfterQuote(at)) = self.marker_in_string
                    {
                        // A normal delimiter proves that the marker was string data.
                        // Other text means a later call swallowed the missing quote.
                        self.marker_in_string = if matches!(ch, ',' | ':' | '}' | ']') {
                            None
                        } else {
                            Some(QuotedCallMarker::Recovery(at))
                        };
                    }
                    let was_in_string = self.string.is_inside();
                    self.at += ch.len_utf8();
                    let string_byte = self.string.advance(ch);
                    if was_in_string
                        && !self.string.is_inside()
                        && let Some(QuotedCallMarker::InString(at)) = self.marker_in_string
                    {
                        self.marker_in_string = Some(QuotedCallMarker::AfterQuote(at));
                    }
                    if string_byte {
                        continue;
                    }
                    match ch {
                        '{' => self.closers.push('}'),
                        '[' => self.closers.push(']'),
                        '}' | ']' => {
                            if self.closers.pop() != Some(ch) {
                                phase = Phase::Raw;
                            } else if self.closers.is_empty() {
                                if malformed == MalformedToolCallPolicy::Drop {
                                    break Step::Ended(self.at);
                                }
                                phase = Phase::Raw;
                            }
                        }
                        _ => {}
                    }
                    continue;
                }
            }
            self.at += ch.len_utf8();
        };
        self.phase = Some(phase);
        step
    }

    /// Where a call that is still open at EOF ends, if it is a call at all.
    fn eof_end(&mut self, text: &str) -> Option<usize> {
        match self.phase? {
            // Only the previous call's leftover text.
            Phase::Lead => None,
            // An open string alone can be ordinary token truncation. Recover only
            // when text after a closer proved the string was already malformed.
            Phase::Json => match self.marker_in_string {
                Some(QuotedCallMarker::Recovery(at)) if self.string.is_inside() => Some(at),
                _ => None,
            },
            Phase::Name => {
                let name = text[self.name_start..].trim();
                if !is_tool_name(name) {
                    if let Some(at) = name.find('[')
                        && !name[..at].trim().is_empty()
                        && is_tool_name(name[..at].trim())
                        && [ARGS, CALL_ID, TOOL_CALLS]
                            .iter()
                            .any(|marker| marker.starts_with(&name[at..]))
                    {
                        return None;
                    }
                    self.rejected += 1;
                    self.phase = Some(Phase::Lead);
                    return None;
                }
                (!name.is_empty()).then_some(text.len())
            }
            Phase::CallId | Phase::Args | Phase::Raw => Some(text.len()),
        }
    }

    /// The trimmed name, call id, and body of a scanned call that ends at
    /// `text.len()`.
    fn parts<'a>(&self, text: &'a str) -> (&'a str, &'a str, &'a str) {
        if self.phase == Some(Phase::Lead) {
            return ("", "", "");
        }
        let name = &text[self.name_start..self.name_end.unwrap_or(text.len())];
        let call_id = self.call_id_start.map_or("", |start| {
            &text[start..self.call_id_end.unwrap_or(text.len())]
        });
        let body = self.body_start.map_or("", |start| &text[start..]);
        (name.trim(), call_id.trim(), body.trim())
    }
}

#[derive(Default)]
struct MistralBoundary {
    scan: CallScan,
    reported: usize,
    malformed: MalformedToolCallPolicy,
}

impl MistralBoundary {
    fn report_rejected_names(&mut self) {
        if self.scan.rejected > self.reported {
            tracing::warn!(
                why = "mistral_unrecognized_call",
                rejected = self.scan.rejected - self.reported,
                "stream dropped a call whose name is not a tool identifier"
            );
            self.reported = self.scan.rejected;
        }
    }
}

impl InvokeBoundary for MistralBoundary {
    fn configure(&mut self, policy: ToolCallPolicy) {
        self.malformed = policy.malformed;
    }

    fn block_is_invoke(&self) -> bool {
        true
    }

    /// Only leftover text after a completed call or rejected name closes at EOF;
    /// an unfinished header or JSON body still belongs to an incomplete call.
    fn block_ends_at_eof(&self) -> bool {
        self.scan.phase == Some(Phase::Lead)
    }

    fn end_append(
        &mut self,
        candidate: &str,
        _append: &str,
        flush: bool,
        tool_index: usize,
    ) -> Option<usize> {
        // A nonzero index means a call already ended in this block: the block
        // cannot close before EOF, so it is the stream's only one.
        let end = match self
            .scan
            .step(candidate, flush, tool_index > 0, self.malformed)
        {
            Step::Ended(end) => Some(end),
            Step::Exhausted if flush => self.scan.eof_end(candidate),
            Step::Pending | Step::Exhausted => None,
        };
        self.report_rejected_names();
        end
    }

    fn opens(&self, _text: &str, _at: usize) -> bool {
        true
    }

    fn holdback(&self, _text: &str) -> usize {
        0
    }

    fn resync(&mut self, _text: &str, _flush: bool, _tool_index: usize) -> Option<usize> {
        None
    }

    fn reset(&mut self) {
        self.scan = CallScan::default();
        self.reported = 0;
    }
}

fn mistral_boundary() -> Box<dyn InvokeBoundary> {
    Box::new(MistralBoundary::default())
}

/// The first complete JSON value of a body, without the text after it, as
/// upstream vLLM keeps it (`raw_decode` in `_extract_args_json`). A value need
/// not be an object. `None` when the body does not start with one.
fn first_json_value(body: &str) -> Option<&str> {
    let mut values = serde_json::Deserializer::from_str(body).into_iter::<serde::de::IgnoredAny>();
    values.next()?.ok()?;
    Some(&body[..values.byte_offset()])
}

/// Types one delimited call and keeps its id: the v11 `[CALL_ID]` when it is
/// valid, otherwise a minted one.
#[derive(Default)]
pub(crate) struct MistralEmitter {
    malformed: MalformedToolCallPolicy,
    ids: Vec<Option<String>>,
}

impl InvokeEmitter for MistralEmitter {
    fn configure(&mut self, policy: ToolCallPolicy) {
        self.malformed = policy.malformed;
    }

    fn parse_invoke(
        &mut self,
        invoke: &str,
        tool_index: usize,
    ) -> anyhow::Result<Option<ToolCallDelta>> {
        let mut scan = CallScan::default();
        scan.step(invoke, true, tool_index > 0, self.malformed);
        let (name, call_id, body) = scan.parts(invoke);
        if name.is_empty() && body.is_empty() {
            return Ok(None);
        }
        let body = match self.malformed {
            MalformedToolCallPolicy::Reject => {
                serde_json::from_str::<serde::de::IgnoredAny>(body)?;
                body
            }
            MalformedToolCallPolicy::Drop => first_json_value(body).unwrap_or(body),
        };
        let id = if call_id.len() == TOOL_CALL_ID_LEN
            && call_id.chars().all(|ch| ch.is_ascii_alphanumeric())
        {
            call_id.to_string()
        } else {
            let mut minted = uuid::Uuid::new_v4().simple().to_string();
            minted.truncate(TOOL_CALL_ID_LEN);
            minted
        };
        if self.ids.len() <= tool_index {
            self.ids.resize(tool_index + 1, None);
        }
        self.ids[tool_index] = Some(id);
        Ok(Some(ToolCallDelta {
            tool_index,
            name: Some(name.to_string()),
            arguments: if body.is_empty() { "{}" } else { body }.to_string(),
            complete: true,
        }))
    }

    fn tool_call_id(&self, tool_index: usize) -> Option<&str> {
        self.ids.get(tool_index)?.as_deref()
    }

    fn reset(&mut self) {
        self.ids.clear();
    }
}

pub(crate) fn mistral_scanner() -> WrappedBlockScanner<MistralEmitter> {
    WrappedBlockScanner::new(spec(), MistralEmitter::default())
        .with_special_token_markers()
        .with_trimmed_reasoning_tail()
}
