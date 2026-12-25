// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::events::{
    InvalidGuidedPayload, InvalidGuidedPayloadKind, InvalidGuidedPayloadPolicy, MessagePhase,
    UnifiedParserEvent, UnifiedParserStartingState,
};
use super::guided_channel::{
    GuidedChannelState, GuidedReasoning, GuidedReasoningFilter, GuidedTurnScope,
};
use super::guided_cursor::GuidedJsonCursor;
use super::output::{Kind, UnifiedParserOutput};
use super::token_input::{restore_guided_literals, shield_guided_literals};
use crate::tool_calling::arguments::{
    ParsedValue, parsed_json_literal, parsed_json_object, parsed_json_prefix_end,
};
use crate::tool_calling::json_prefix::JsonPrefixState;
use crate::tool_calling::scan::{
    GuidedInvokePrefix, GuidedInvokePrefixContext, InvokeBoundary, InvokeBoundaryFactory,
    JsonBodyState, ProseControl, ProseControlState, ProseGrammarSpan, marker_prefix_suffix_len,
    prose_invoke_span as scan_prose_invoke_span, push_run,
};
use crate::tool_calling::traits::{Result, ToolCallDelta};
use serde::Deserialize;
use std::collections::VecDeque;
use std::ops::Range;

/// Where a guided-decoding stream currently is, relative to the reasoning span.
///
/// Guided decoding constrains only the TOOL output to JSON; the model still
/// opens and closes its reasoning channel with native markers, so those have to
/// be stripped before the remainder can be parsed as JSON.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum GuidedMode {
    #[default]
    OutsideReasoning,
    Reasoning,
    /// Visible output has started; every later byte is JSON payload. Marker-like
    /// text inside an argument value must stay literal from here on (`I7`).
    VisibleOnly,
}

/// One guided tool call as the backend emits it. `parameters` and `arguments`
/// are accepted interchangeably because backends disagree on the key.
#[derive(Debug, serde::Deserialize)]
pub(super) struct GuidedToolCall {
    pub(super) name: String,
    #[serde(default, deserialize_with = "deserialize_present_raw")]
    pub(super) parameters: Option<Box<serde_json::value::RawValue>>,
    #[serde(default, deserialize_with = "deserialize_present_raw")]
    pub(super) arguments: Option<Box<serde_json::value::RawValue>>,
}

/// Preserve a present JSON value as raw bytes, including `null`.
///
/// Serde's normal `Option<T>` field handling maps both a missing field and an
/// explicit `null` to `None`. Guided calls need the distinction: missing means
/// a parameterless call, while present `null` is a malformed argument value.
pub(super) fn deserialize_present_raw<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<Box<serde_json::value::RawValue>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Box::<serde_json::value::RawValue>::deserialize(deserializer).map(Some)
}

/// Request-scoped state for a guided-decoding stream.
///
/// Grammar-independent: the only thing it needs from the family is how to
/// recognise the reasoning channel, as a [`GuidedReasoning`]. Guided decoding is a
/// BACKEND feature — any family can be served with it — so this lives on the
/// shared unified parser rather than in one family's module.
pub(crate) struct GuidedGrammar {
    pub(crate) control_markers: Vec<String>,
    pub(crate) invoke_start: String,
    pub(crate) invoke_start_alternates: Vec<String>,
    pub(crate) invoke_end: String,
    pub(crate) native_body_start: Option<(String, bool)>,
    pub(crate) invoke_boundary_factory: Option<InvokeBoundaryFactory>,
    pub(crate) guided_prefix_policy: Option<GuidedPrefixPolicy>,
    pub(crate) guided_prefix_factory: Option<GuidedPrefixFactory>,
}

impl GuidedGrammar {
    pub(super) fn invoke_starts(&self) -> impl Iterator<Item = &str> {
        std::iter::once(self.invoke_start.as_str())
            .chain(self.invoke_start_alternates.iter().map(String::as_str))
    }

    pub(super) fn find_invoke_start<'a>(&'a self, input: &str) -> Option<(usize, &'a str)> {
        self.invoke_starts()
            .filter_map(|start| input.find(start).map(|at| (at, start)))
            .min_by_key(|(at, _)| *at)
    }

    pub(super) fn starts_with_invoke_start(&self, input: &str) -> bool {
        self.invoke_starts().any(|start| input.starts_with(start))
    }

    pub(super) fn invoke_start_for<'a>(&'a self, input: &str) -> &'a str {
        self.invoke_starts()
            .find(|start| input.contains(start))
            .unwrap_or(&self.invoke_start)
    }

    pub(super) fn has_prefix_invoke_start(&self) -> bool {
        self.invoke_starts().any(is_prefix_form)
    }

    pub(super) fn has_markup_invoke_start(&self) -> bool {
        self.invoke_starts().any(|start| start.starts_with('<'))
    }
}

pub(super) fn guided_prose_invoke_span(
    grammar: &GuidedGrammar,
    text: &str,
    at: usize,
    flush: bool,
) -> ProseGrammarSpan {
    let suffix = &text[at..];
    if !flush
        && grammar
            .invoke_starts()
            .any(|start| start.starts_with(suffix))
    {
        return ProseGrammarSpan::Pending;
    }
    let Some(start) = grammar
        .invoke_starts()
        .find(|start| suffix.starts_with(start))
    else {
        return ProseGrammarSpan::NotOwned;
    };
    scan_prose_invoke_span(
        text,
        at,
        flush,
        start,
        &grammar.invoke_end,
        grammar.invoke_boundary_factory.clone(),
    )
}

/// Family-owned recognition of syntax immediately before a guided JSON payload.
/// Native invocation scanning stays independent because this policy only affects
/// guided output framing.
pub(crate) type GuidedPrefixPolicy = fn(GuidedPrefixContext<'_>) -> GuidedPrefix;

pub(crate) trait GuidedPrefixScanner: Send {
    fn append(
        &mut self,
        candidate: &str,
        append: &str,
        context: GuidedPrefixContext<'_>,
    ) -> GuidedPrefix;

    fn reset(&mut self) {}
}

pub(crate) type GuidedPrefixFactory = fn() -> Box<dyn GuidedPrefixScanner>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GuidedPrefix {
    NoMatch,
    Pending,
    Match,
    Strip(usize),
}

/// Context supplied to a family policy without exposing guided parser state.
#[derive(Clone, Copy)]
pub(crate) struct GuidedPrefixContext<'a> {
    pub(crate) text: &'a str,
    pub(crate) at: usize,
    pub(crate) outside_reasoning: bool,
    pub(crate) payload_is_empty: bool,
    pub(crate) preceded_by_response_text: bool,
    pub(crate) followed_by_competing_marker: bool,
}

pub(super) struct GuidedState {
    pub(super) native_tool_fallback: Option<&'static str>,
    pub(super) native_handoff: bool,
    pub(super) prose: ProseControlState,
    pub(super) preserve_phases: bool,
    // Only explicit message terminators close this; EOF may mean truncation.
    pub(super) open_message: bool,
    /// Any control markup was stripped this turn. Used only to tell a turn that
    /// produced nothing because it was ALL markup from a model that genuinely said
    /// nothing — the first is worth a log line, the second is not.
    pub(super) stripped_markup: bool,
    pub(super) reasoning: GuidedReasoning,
    /// Family-owned cleanup for narrated reserved syntax inside guided reasoning.
    pub(super) reasoning_filter: Option<Box<dyn GuidedReasoningFilter>>,
    /// A visible-content header has routed the turn, so NO guided payload can follow.
    ///
    /// This is the visible-content mode. `GuidedMode::VisibleOnly` is not it — despite
    /// the name that variant is the PAYLOAD accumulator — and treating a `to=user`
    /// transition as an ordinary reasoning closer dropped the turn back into that
    /// accumulator. A JSON-shaped ANSWER was then read as a call and dispatched: the
    /// model chose text and the client executed a tool, which is failing OPEN on a side
    /// effect and the worst outcome this parser can produce.
    ///
    /// A transition and a closer are different state transitions. A closer ends a span;
    /// a transition ROUTES the turn, and routing to content is one-way for the rest of
    /// the turn — through push, finish and reset alike.
    pub(super) content_routed: bool,
    pub(super) content_json: JsonBodyState,
    /// Whether anything has ROUTED this turn yet — a header consumed, visible text
    /// emitted, or a payload dispatched. Half of [`GuidedTurnScope`]; the other half
    /// is the open channel, which `mode` already carries.
    pub(super) turn_routed: bool,
    /// EVERY control marker of the family's tool grammar, from the scanner's own
    /// declaration. One set, used for both lookup and chunk-boundary holdback, in
    /// both the inside-a-thought and outside-a-thought scopes. Assembling it
    /// per-site from openers and orphans is how those four uses drifted apart.
    pub(super) grammar: GuidedGrammar,
    /// Guided decoding owns a separate request-local boundary from native parsing.
    pub(super) invoke_boundary: Option<Box<dyn InvokeBoundary>>,
    pub(super) guided_prefix: Option<Box<dyn GuidedPrefixScanner>>,
    /// Append cursors for the native-envelope and prefix views of the current
    /// retained candidate. The bytes already belong to `input`; retaining only
    /// their length avoids copying or comparing the growing prefix on every push.
    pub(super) invoke_candidate: GuidedAppendCursor,
    pub(super) invoke_prefix_candidate: GuidedAppendCursor,
    pub(super) guided_prefix_candidate: GuidedAppendCursor,
    pub(super) native_header: GuidedNativeHeader,
    pub(super) named_tool: Option<String>,
    pub(super) invalid_payload: InvalidGuidedPayloadPolicy,
    /// Response starting_state disables reasoning markers, but tool control markers
    /// still need scanning until the JSON value actually starts.
    pub(super) reasoning_enabled: bool,
    pub(super) single_reasoning_span: bool,
    pub(super) mode: GuidedMode,
    /// Some backends re-emit the reasoning opener even though the prompt already
    /// opened the channel. Consume exactly one such echo instead of leaking it.
    pub(super) accept_redundant_reasoning_start: bool,
    /// The one guided JSON payload has been emitted. Later bytes are ordinary
    /// visible/reasoning output and control markup, never a second payload.
    pub(super) payload_emitted: bool,
    /// Visible post-payload text has started. Structural whitespace immediately
    /// after JSON may be discarded, but whitespace after visible text is content.
    pub(super) post_payload_text_started: bool,
    /// The single owner of JSON lexical state for the streaming path.
    ///
    /// Built in the shape `tool_choice` selected: envelopes for a required choice,
    /// bare arguments for a named one. Idle unless
    /// [`InvalidGuidedPayloadPolicy::StreamBestEffort`] is in force —
    /// the other two contracts buffer to completion, so under them this never
    /// advances and the completion path below is unchanged.
    pub(super) cursor: GuidedJsonCursor,
    /// Forward-only scanner for response-prefilled prose before a guided payload.
    pub(super) response_prefill_probe: ResponsePrefillProbe,
    /// Reject keeps classified literal prose out of the JSON probe without
    /// publishing it until a later guided payload validates.
    pub(super) response_prefill_prose: String,
    /// Whitespace after already-emitted response prose remains visible; leading
    /// whitespace before any prose is structural framing for the guided payload.
    pub(super) response_prefill_text_emitted: bool,
    /// A stripped response wrapper may be followed by framing whitespace in a
    /// later chunk. Keep that whitespace structural until visible prose resumes.
    pub(super) response_prefill_after_marker: bool,
    pub(super) input: String,
    reasoning_tokens: Option<ReasoningTokenText>,
    pub(super) input_previous: Option<char>,
    pub(super) json: String,
}

/// Stream offsets of reasoning markers supplied as individual model tokens.
#[derive(Default)]
struct ReasoningTokenText {
    end: usize,
    tokenized: VecDeque<Range<usize>>,
    markers: VecDeque<usize>,
}

impl ReasoningTokenText {
    fn permits(&self, input_len: usize, at: usize) -> bool {
        // The reasoning scan reads the unconsumed suffix of the generated text.
        let Some(start) = self.end.checked_sub(input_len) else {
            return false;
        };
        let at = start + at;
        self.markers.binary_search(&at).is_ok()
            || !self.tokenized.iter().any(|range| range.contains(&at))
    }
}

#[derive(Default)]
pub(super) struct GuidedAppendCursor {
    pub(super) len: usize,
    pub(super) start: Option<usize>,
}

/// Prefix recovery cannot decide ownership until a native header terminates or
/// a payload/competing marker proves it cannot terminate. All family hooks and
/// channel states use this decision before discarding any part of an invocation.
#[derive(Default)]
#[cfg_attr(test, derive(Clone, Debug, PartialEq, Eq))]
pub(super) struct GuidedNativeHeader {
    pub(super) scanned: usize,
    pub(super) start: Option<usize>,
    pub(super) native: Option<bool>,
    pub(super) body_channel_checked: bool,
    pub(super) holdback_len: usize,
    pub(super) body_scanned: usize,
    pub(super) body_content: Option<bool>,
    pub(super) body_is_markup: bool,
    pub(super) body_end: Option<usize>,
    pub(super) body_competitors: Vec<String>,
    pub(super) body_pending: bool,
    pub(super) trailing_whitespace_pending: bool,
    pub(super) body_json_aware: bool,
    pub(super) body_json_string: bool,
    pub(super) body_json_escape: bool,
}

impl GuidedNativeHeader {
    pub(super) fn append(
        &mut self,
        candidate: &str,
        prefix: &str,
        start: usize,
        body_start: Option<&str>,
    ) -> Option<bool> {
        if (!is_prefix_form(prefix) && body_start.is_none()) || !candidate.starts_with(prefix) {
            return Some(false);
        }
        if self.start != Some(start) {
            *self = Self {
                start: Some(start),
                ..Self::default()
            };
        }
        if candidate.len() < self.scanned {
            *self = Self::default();
        }
        if self.native.is_some() {
            return self.native;
        }
        self.scanned = self.scanned.max(prefix.len());
        if let Some(body_start) = body_start {
            if let Some(relative) = candidate[self.scanned..].find(body_start) {
                self.scanned += relative + body_start.len();
                self.native = Some(true);
            } else {
                let retained = body_start.len().saturating_sub(1);
                let safe_end =
                    candidate.floor_char_boundary(candidate.len().saturating_sub(retained));
                if safe_end > self.scanned {
                    count_guided_prefix_bytes(safe_end - self.scanned);
                    self.scanned = safe_end;
                }
            }
            return self.native;
        }
        for ch in candidate[self.scanned..].chars() {
            self.scanned += ch.len_utf8();
            count_guided_prefix_bytes(ch.len_utf8());
            match ch {
                '>' => self.native = Some(true),
                '<' | '{' | '[' => self.native = Some(false),
                _ => continue,
            }
            break;
        }
        self.native
    }

    pub(super) fn begin_body(&mut self, competing: &[&str], json_body: bool) {
        if self.body_scanned == 0 {
            self.body_scanned = self.scanned;
            self.body_competitors = competing
                .iter()
                .map(|marker| (*marker).to_string())
                .collect();
            self.body_json_aware = json_body;
            self.body_content = json_body.then_some(true);
        }
    }

    pub(super) fn waits_for_following_content(
        &mut self,
        candidate: &str,
        end: usize,
        flush: bool,
    ) -> bool {
        if !flush && candidate[end..].trim().is_empty() {
            // Reasoning recovery needs to know whether JSON follows this
            // envelope. Keep its completed boundary while that is undecided.
            self.trailing_whitespace_pending = true;
            self.holdback_len = candidate.len();
            true
        } else {
            false
        }
    }

    pub(super) fn body_end(
        &mut self,
        candidate: &str,
        invoke_end: &str,
        flush: bool,
    ) -> Option<usize> {
        if let Some(end) = self.body_end {
            return Some(end);
        }
        // A JSON value immediately after the header is a guided wrapper, not a
        // native parameter body. Braces after native content starts are data.
        if self.body_json_aware {
            let max_marker_len = self
                .body_competitors
                .iter()
                .map(String::len)
                .chain(std::iter::once(invoke_end.len()))
                .max()
                .unwrap_or(1);
            let scan_end = if flush {
                candidate.len()
            } else {
                candidate.floor_char_boundary(candidate.len().saturating_sub(max_marker_len - 1))
            };
            if scan_end < self.body_scanned {
                self.body_pending = true;
                return None;
            }
            let mut cursor = self.body_scanned;
            while cursor < scan_end {
                let tail = &candidate[cursor..];
                if !self.body_json_string {
                    if tail.starts_with(invoke_end) {
                        self.body_end = Some(cursor + invoke_end.len());
                        break;
                    }
                    if !self.body_is_markup
                        && self
                            .body_competitors
                            .iter()
                            .any(|marker| tail.starts_with(marker.as_str()))
                    {
                        self.body_end = Some(cursor);
                        break;
                    }
                }
                let ch = tail.chars().next().expect("cursor is before scan end");
                count_guided_prefix_bytes(ch.len_utf8());
                if self.body_json_escape {
                    self.body_json_escape = false;
                } else if self.body_json_string && ch == '\\' {
                    self.body_json_escape = true;
                } else if ch == '"' {
                    self.body_json_string = !self.body_json_string;
                }
                cursor += ch.len_utf8();
            }
            self.body_scanned = if self.body_end.is_some() {
                cursor
            } else {
                scan_end
            };
            self.body_pending = self.body_end.is_none();
            return self.body_end;
        }
        if self.body_content.is_none() {
            for ch in candidate[self.body_scanned..].chars() {
                count_guided_prefix_bytes(ch.len_utf8());
                if !ch.is_whitespace() {
                    self.body_content = Some(!matches!(ch, '{' | '['));
                    self.body_is_markup = ch == '<';
                    break;
                }
                self.body_scanned += ch.len_utf8();
            }
        }
        if self.body_content == Some(false) {
            self.body_end = Some(self.scanned);
        } else {
            let tail = &candidate[self.body_scanned..];
            if !self.body_channel_checked {
                // A channel marker before native content competes for the
                // header. Tagged native content owns channel-looking bytes
                // inside its parameter values; untagged narration does not.
                for marker in &self.body_competitors {
                    count_guided_prefix_bytes(tail.len().min(marker.len()));
                    if tail.starts_with(marker) {
                        self.body_end = Some(self.scanned);
                        self.body_pending = false;
                        return self.body_end;
                    }
                    if !flush && marker.starts_with(tail) {
                        self.body_pending = true;
                        return None;
                    }
                }
                self.body_channel_checked = self.body_content.is_some();
            }
            let mut bound = tail.len();
            if !self.body_is_markup {
                for marker in &self.body_competitors {
                    count_guided_prefix_bytes(tail.len());
                    if let Some(at) = tail.find(marker) {
                        bound = bound.min(at);
                    }
                }
            }
            count_guided_prefix_bytes(bound);
            if let Some(at) = tail[..bound].find(invoke_end) {
                self.body_end = Some(self.body_scanned + at + invoke_end.len());
            } else if bound < tail.len() || flush {
                self.body_end = Some(self.scanned);
            } else {
                let lookbehind = self
                    .body_competitors
                    .iter()
                    .filter(|_| !self.body_is_markup)
                    .map(String::len)
                    .chain(std::iter::once(invoke_end.len()))
                    .max()
                    .unwrap_or(1)
                    .saturating_sub(1);
                self.body_scanned = self
                    .body_scanned
                    .max(candidate.floor_char_boundary(candidate.len().saturating_sub(lookbehind)));
            }
        }
        self.body_pending = self.body_end.is_none();
        self.body_end
    }
}

impl GuidedAppendCursor {
    pub(super) fn append<'a>(&mut self, candidate: &'a str, start: usize) -> Option<&'a str> {
        if self.len == 0 {
            self.start = Some(start);
        }
        if candidate.len() < self.len
            || !candidate.is_char_boundary(self.len)
            || self.start != Some(start)
        {
            return None;
        }
        let append = &candidate[self.len..];
        self.len = candidate.len();
        Some(append)
    }

    pub(super) fn replace<'a>(&mut self, candidate: &'a str, start: usize) -> &'a str {
        self.len = candidate.len();
        self.start = Some(start);
        count_guided_append_replacement();
        candidate
    }

    pub(super) fn reset(&mut self) {
        self.len = 0;
        self.start = None;
    }

    pub(super) fn discard_prefix(&mut self, prefix_len: usize) {
        if let Some(start) = self.start {
            if start >= prefix_len {
                self.start = Some(start - prefix_len);
            } else {
                self.reset();
            }
        }
    }
}

#[cfg(test)]
std::thread_local! {
    static GUIDED_APPEND_REPLACEMENTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static GUIDED_PREFIX_EXAMINED_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) fn count_guided_append_replacement() {
    #[cfg(test)]
    GUIDED_APPEND_REPLACEMENTS.with(|replacements| replacements.set(replacements.get() + 1));
}

#[cfg(test)]
pub(crate) fn reset_guided_append_work() {
    GUIDED_APPEND_REPLACEMENTS.with(|replacements| replacements.set(0));
}

pub(crate) fn count_guided_prefix_bytes(bytes: usize) {
    #[cfg(test)]
    GUIDED_PREFIX_EXAMINED_BYTES.with(|examined| examined.set(examined.get() + bytes));
    #[cfg(not(test))]
    let _ = bytes;
}

#[cfg(test)]
pub(crate) fn reset_guided_prefix_examined_bytes() {
    GUIDED_PREFIX_EXAMINED_BYTES.with(|examined| examined.set(0));
}

#[cfg(test)]
pub(crate) fn guided_prefix_examined_bytes() -> usize {
    GUIDED_PREFIX_EXAMINED_BYTES.with(std::cell::Cell::get)
}

#[cfg(test)]
pub(crate) fn guided_append_work() -> usize {
    GUIDED_APPEND_REPLACEMENTS.with(std::cell::Cell::get)
}

pub(super) enum ResponsePayloadSearch {
    Payload(Range<usize>),
    ProsePrefix(usize),
    Pending,
}

/// Tracks complete JSON values in response-prefilled prose without reparsing the
/// accumulated response on every streamed chunk.
#[derive(Debug, Default)]
pub(super) struct ResponsePrefillProbe {
    pub(super) scan_at: usize,
    pub(super) candidates: Vec<(usize, char)>,
    pub(super) cursor_candidate_start: Option<usize>,
    // A candidate's valid prefix must reach the payload cursor before resync
    // discards it; otherwise commitment depends on the chunk boundary.
    pub(super) valid_prefix_end: usize,
    pub(super) invalid_prefix_yielded: bool,
    pub(super) discard_after_yield: bool,
    pub(super) candidate_after_yield: Option<(usize, char)>,
    pub(super) json: JsonPrefixState,
    pub(super) scan_steps: usize,
}

impl ResponsePrefillProbe {
    pub(super) fn reset(&mut self) {
        *self = Self::default();
    }

    /// Returns each lexically complete root object or array in forward order.
    pub(super) fn next_complete_value(&mut self, input: &str) -> Option<Range<usize>> {
        self.next_value(input, false)
    }

    pub(super) fn next_value(
        &mut self,
        input: &str,
        yield_invalid_prefix: bool,
    ) -> Option<Range<usize>> {
        if std::mem::take(&mut self.discard_after_yield) {
            self.candidates.clear();
            self.json = JsonPrefixState::default();
            if let Some((at, opener)) = self.candidate_after_yield.take() {
                self.candidates.push((at, opener));
                self.json = JsonPrefixState::new(opener);
                self.valid_prefix_end = self.scan_at;
                self.invalid_prefix_yielded = false;
            }
        }
        while self.scan_at < input.len() {
            if !self.json.invalid {
                self.valid_prefix_end = self.scan_at;
            }
            let (relative, ch) = input[self.scan_at..].char_indices().next()?;
            debug_assert_eq!(relative, 0);
            let at = self.scan_at;
            self.scan_at += ch.len_utf8();
            self.scan_steps += 1;

            if self.candidates.is_empty() {
                if matches!(ch, '{' | '[') {
                    self.candidates.push((at, ch));
                    self.json = JsonPrefixState::new(ch);
                    self.valid_prefix_end = self.scan_at;
                    self.invalid_prefix_yielded = false;
                }
                continue;
            }

            match ch {
                '{' | '[' => {
                    let in_string = self.json.in_string();
                    // A prose opener is allowed to contain a later real payload. If the
                    // prefix state becomes malformed while consuming the opener,
                    // resynchronize here instead of letting its unmatched bracket swallow
                    // the payload. This also handles an opener after an already-invalid
                    // literal, key/colon transition, or escape while preserving openers in
                    // valid JSON strings and nested values.
                    // The state is advanced once per byte; unlike reparsing a slice with
                    // serde_json, this decision remains linear for deeply nested input.
                    self.json.consume(ch);
                    if self.json.invalid {
                        if yield_invalid_prefix && !self.invalid_prefix_yielded {
                            self.invalid_prefix_yielded = true;
                            self.discard_after_yield = true;
                            self.candidate_after_yield = Some((at, ch));
                            return None;
                        }
                        self.candidates.clear();
                        self.json = JsonPrefixState::new(ch);
                        self.candidates.push((at, ch));
                        self.valid_prefix_end = self.scan_at;
                        self.invalid_prefix_yielded = false;
                    } else if !in_string {
                        self.candidates.push((at, ch));
                    }
                }
                '}' | ']' => {
                    let in_string = self.json.in_string();
                    self.json.consume(ch);
                    if in_string {
                        continue;
                    }
                    let Some((start, opener)) = self.candidates.last().copied() else {
                        continue;
                    };
                    if (opener == '{' && ch != '}') || (opener == '[' && ch != ']') {
                        if yield_invalid_prefix && !self.invalid_prefix_yielded {
                            self.invalid_prefix_yielded = true;
                            self.discard_after_yield = true;
                            return None;
                        }
                        // A mismatched closer makes the current candidate unusable. The
                        // closer itself is prose; a later opener can start a new value.
                        self.candidates.clear();
                        self.json = JsonPrefixState::default();
                        continue;
                    }
                    self.candidates.pop();
                    if self.candidates.is_empty() {
                        return Some(start..self.scan_at);
                    }
                }
                _ => self.json.consume(ch),
            }
            if yield_invalid_prefix && self.json.invalid && !self.invalid_prefix_yielded {
                self.invalid_prefix_yielded = true;
                return None;
            }
        }
        if !self.json.invalid {
            self.valid_prefix_end = self.scan_at;
        }
        None
    }

    /// Bytes before this offset are safe visible prose; an active candidate and its
    /// nested values must remain available for the next chunk.
    pub(super) fn safe_prefix_len(&self, input: &str) -> usize {
        self.candidates
            .first()
            .map_or(input.len(), |(start, _)| *start)
    }

    /// Drop an emitted prefix while keeping lexical state relative to the retained tail.
    pub(super) fn discard_prefix(&mut self, prefix_len: usize) {
        self.scan_at -= prefix_len;
        self.valid_prefix_end = self.valid_prefix_end.saturating_sub(prefix_len);
        for (start, _) in &mut self.candidates {
            *start -= prefix_len;
        }
        if let Some(start) = self.cursor_candidate_start.as_mut() {
            *start -= prefix_len;
        }
        if let Some((start, _)) = self.candidate_after_yield.as_mut() {
            *start -= prefix_len;
        }
    }
}

/// Earliest control marker in `haystack`, as `(pos, consume_len)`.
///
/// A PREFIX-form marker (`<function=`, which anchors `<function=NAME>`) consumes
/// through its terminating `>`; stripping only the declared prefix left `NAME>`
/// behind to poison the payload. `None` for a prefix form whose `>` has not
/// streamed yet, so the caller holds the bytes back instead of splitting it.
/// `limit` bounds the terminator search: an invoke's terminator has to belong to
/// THAT invoke. Searching the whole buffer let a `</function>` occurring far later
/// — inside a guided argument string, past the end of the thought — be claimed as
/// the terminator, swallowing the reasoning closer and the entire payload with it,
/// so the call was silently dropped and payload fragments were shown as thinking.
/// Where a prefix-form marker's header must end.
///
/// ONE rule, used by both the consume path (`control_marker_at`) and the holdback
/// (`guided_holdback_len`). Two predicates drifted twice: first the `>` scan was
/// unbounded, then it was bounded only by the payload start — which let a stray
/// `<function=` BORROW the `>` from a later `<think>`, so
/// `<function=<think>secret</think>[…]` consumed through the thought opener and
/// emitted the model's private reasoning as visible text (`I3`).
///
/// The boundary is the earliest of: the payload start, and any competing control or
/// reasoning marker. A header that has no `>` before that point is not a complete
/// header — it is literal text the model happened to write.
pub(super) fn prefix_header_end(
    haystack: &str,
    at: usize,
    limit: Option<usize>,
    competing: &[&str],
) -> usize {
    let mut bound = limit
        .filter(|&end| end > at)
        .unwrap_or(haystack.len())
        .min(haystack.len());
    for m in competing.iter().copied() {
        if let Some(rel) = haystack[at..bound]
            .match_indices(m)
            .map(|(rel, _)| rel)
            .find(|&rel| rel > 0)
        {
            bound = at + rel;
        }
    }
    bound
}

pub(super) fn control_marker_at(
    haystack: &str,
    markers: &[String],
    invoke_end: &str,
    limit: Option<usize>,
    competing: &[&str],
    flush: bool,
    boundary_owned: Option<&str>,
) -> Option<(usize, usize)> {
    let competitors: Vec<&str> = competing
        .iter()
        .copied()
        .chain(markers.iter().map(String::as_str))
        .collect();
    markers
        .iter()
        .filter(|marker| boundary_owned != Some(marker.as_str()))
        .filter_map(|m| {
            let at = haystack.find(m.as_str())?;
            control_marker_len_at(haystack, at, m, invoke_end, limit, &competitors, flush)
                .map(|len| (at, len))
        })
        .min_by_key(|(at, _)| *at)
}

/// Whether a control marker is a PREFIX FORM — it introduces a NAME that runs to a
/// terminating `>`, rather than standing for itself.
///
/// Two spellings, one shape: qwen3's `<function=` opens the name directly, while
/// ATEM's `<atem:invoke name="` opens it as an attribute value. Keying on a trailing
/// `=` alone recognised the first and not the second, so every ATEM opener fell
/// through to the standalone branch, was never bounded at the payload, and reached
/// the user as visible text with the call lost behind it.
///
/// ONE predicate, consulted by both the length rule below and the chunk-boundary
/// holdback. They used to spell this test independently, which is how a marker could
/// be consumed by one and not retained by the other.
pub(super) fn is_prefix_form(marker: &str) -> bool {
    marker.ends_with('=') || marker.ends_with("=\"")
}

/// Length of `marker` when it owns syntax at the exact byte `at`.
/// All guided syntax consumers use this owner so prefix-form completeness and
/// its bounded terminator rule cannot differ between leading, reasoning, and
/// post-payload paths.
pub(super) fn control_marker_len_at(
    haystack: &str,
    at: usize,
    marker: &str,
    invoke_end: &str,
    limit: Option<usize>,
    competing: &[&str],
    flush: bool,
) -> Option<usize> {
    if !haystack[at..].starts_with(marker) {
        return None;
    }
    if is_prefix_form(marker) {
        // A COMPLETE native invoke owns its own closer, and it owns it BEFORE the
        // payload bound applies. `limit` exists to stop a BARE header from borrowing
        // a `>` out of the guided payload; it must not stop a TERMINATED invoke from
        // reaching the closer that ends it, because an argument VALUE may itself open
        // with `{` and that brace is argument data, not the start of a payload.
        // Without this, `<function=f><parameter=p>{"x":1}</parameter></function>` was
        // cut at its header and the parameter body went to the user as visible text,
        // with no call dispatched.
        let pair_bound = prefix_header_end(haystack, at, None, competing);
        if let Some(end) = haystack[at..pair_bound].find(invoke_end)
            && let Some(gt) = haystack[at..at + end].find('>')
            // ...but only when the body between them is NATIVE markup, not the
            // payload itself. `<function=f>{"city":"Paris"}</function>` is a guided
            // payload WRAPPED in native markup: the call is recovered from the JSON
            // and the markup stripped around it. `<function=f><parameter=p>{"x":1}
            // </parameter></function>` is a native invoke whose ARGUMENT VALUE opens
            // with a brace, and there the pair owns everything between its ends.
            // Both start with the same two bytes after the header, so the test has to
            // be on what follows the header, not on whether a brace exists at all.
            && !json_payload_started(&haystack[at + gt + 1..at + end])
        {
            return Some(end + invoke_end.len());
        }
        // BOTH searches stop at `limit`. Bounding only the `</function>`
        // search let the `>` scan run into the payload: for
        // `<function=[{"city": "a>b"}]` it consumed through the `>` INSIDE
        // an argument string and emitted the tail `b"}}]` as text, losing
        // the call; with no `>` anywhere the flush arm consumed the whole
        // buffer and the turn produced nothing at all.
        let bound = prefix_header_end(haystack, at, limit, competing);
        match haystack[at..bound].find('>') {
            // An invoke opener owns its terminator: stripping `<function=NAME>`
            // and leaving `</function>` behind put that fragment in the shown
            // thinking. Consume the pair when the tail is present; a BARE
            // terminator elsewhere stays text, as it is natively.
            Some(rel) => match haystack[at..bound].find(invoke_end) {
                Some(end) => Some(end + invoke_end.len()),
                // A complete prefix header is not necessarily a complete native
                // invoke. Keep it with the streamed body until the terminator
                // arrives; consuming only the header made a split immediately
                // after `>` leak the parameter markup as visible text. A payload
                // or competing marker is a known boundary and EOF cannot gain a
                // terminator, so those cases retain the existing header-only
                // recovery instead of swallowing the guided payload.
                None if !flush && bound == haystack.len() => None,
                None => Some(rel + 1),
            },
            // No `>` before the boundary: this is NOT a header, it is the
            // literal marker text. Strip it alone so the payload behind it
            // still parses (taking everything to EOF here swallowed the call),
            // and strip it NOW when the boundary is already known — a competing
            // marker or the payload is present, so more input cannot put a `>`
            // in front of it. Waiting emitted `<function=` to the user as text
            // and left it inside the thought (`I3`).
            None if flush || bound < haystack.len() => Some(marker.len()),
            None => None,
        }
    } else {
        Some(marker.len())
    }
}

/// Hold back a guided prefix only when it can still occupy the trailing invoke-marker suffix.
pub(super) fn guided_pending_suffix_len<F>(
    input: &str,
    invoke_start: &str,
    policy: F,
    context: GuidedPrefixContext<'_>,
) -> usize
where
    F: Fn(GuidedPrefixContext<'_>) -> GuidedPrefix,
{
    input
        .char_indices()
        .rev()
        .take_while(|(at, _)| input.len() - *at <= invoke_start.len())
        .filter_map(|(at, _)| {
            (policy(GuidedPrefixContext { at, ..context }) == GuidedPrefix::Pending)
                .then_some(input.len() - at)
        })
        .max()
        .unwrap_or(0)
}

/// Trailing bytes the guided drain must retain across a chunk boundary.
///
/// Two reasons to hold back, and missing either one loses the payload:
/// a marker SPLIT across the boundary (`<tool_ca` | `ll>`), and a COMPLETE
/// prefix-form marker still waiting for its terminator (`<function=` | `NAME>`).
/// The second is not a partial marker, so the prefix scan does not see it, and it
/// was flushed into the payload buffer where it broke the parse.
#[allow(clippy::too_many_arguments)]
pub(super) fn guided_holdback_len(
    input: &str,
    reasoning_markers: &[&str],
    control: &[String],
    invoke_end: &str,
    invoke_start: &str,
    start_label: Option<(&str, &str)>,
    guided_prefix_policy: Option<GuidedPrefixPolicy>,
    boundary_owned: bool,
    flush: bool,
) -> usize {
    if flush {
        return 0;
    }
    let split = marker_prefix_suffix_len(
        input,
        reasoning_markers
            .iter()
            .copied()
            .chain(control.iter().map(String::as_str)),
    );
    // A prefix-form marker counts as COMPLETE only when its `>` arrives before the
    // payload does — the same rule `control_marker_at` uses, and it has to be the
    // same or the two disagree about the identical bytes. It used to accept any `>`
    // ANYWHERE after the marker, which a `>` inside an argument string satisfies:
    // `<function=[{"city": "a > b"}]` was then neither consumed (no `>` before the
    // payload) nor held back (a `>` exists somewhere), so the marker flushed into
    // the payload buffer, the JSON failed to parse, and the user got the call as
    // raw text with `<function=` still attached.
    let payload_at = input.find(['{', '[']);
    let competitors: Vec<&str> = reasoning_markers
        .iter()
        .copied()
        .chain(control.iter().map(String::as_str))
        .collect();
    let pending_prefix_form = control
        .iter()
        .filter(|m| is_prefix_form(m) && !(boundary_owned && m.as_str() == invoke_start))
        .filter_map(|m| input.rfind(m.as_str()).map(|at| (at, m.as_str())))
        .filter(|(at, marker)| {
            // SAME owner as `control_marker_at`: retain both an incomplete header
            // and a complete header whose native invoke terminator has not arrived.
            control_marker_len_at(
                input,
                *at,
                marker,
                invoke_end,
                payload_at,
                &competitors,
                false,
            )
            .is_none()
        })
        .map(|(at, _)| input.len() - at)
        .max()
        .unwrap_or(0);
    let pending_label = start_label
        .and_then(|(start, label)| {
            let at = input.rfind(start)?;
            let rest = &input[at + start.len()..];
            (rest.len() < label.len() && label.starts_with(rest)).then_some(input.len() - at)
        })
        .unwrap_or(0);
    let context = GuidedPrefixContext {
        text: input,
        at: 0,
        outside_reasoning: true,
        payload_is_empty: true,
        preceded_by_response_text: false,
        followed_by_competing_marker: false,
    };
    let guided = guided_prefix_policy
        .map(|policy| guided_pending_suffix_len(input, invoke_start, policy, context))
        .unwrap_or(0);
    // A lexical prefix directly before an incomplete reasoning marker is undecided
    // until the marker finishes. Releasing it first makes a whole-input parse strip
    // malformed `call:` syntax while a split parse exposes it as visible text.
    let before_reasoning_marker = guided_prefix_policy
        .map(|policy| {
            input
                .match_indices(invoke_start)
                .filter_map(|(at, _)| {
                    let tail = &input[at + invoke_start.len()..];
                    let marker_tail =
                        marker_prefix_suffix_len(tail, reasoning_markers.iter().copied());
                    (marker_tail == tail.len()
                        && marker_tail > 0
                        && matches!(
                            policy(GuidedPrefixContext {
                                at,
                                followed_by_competing_marker: true,
                                ..context
                            }),
                            GuidedPrefix::Strip(_)
                        ))
                    .then_some(input.len() - at)
                })
                .max()
                .unwrap_or(0)
        })
        .unwrap_or(0);
    split
        .max(pending_prefix_form)
        .max(pending_label)
        .max(guided)
        .max(before_reasoning_marker)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn guided_holdback_len_for_grammar(
    input: &str,
    reasoning_markers: &[&str],
    control: &[String],
    grammar: &GuidedGrammar,
    start_label: Option<(&str, &str)>,
    boundary_owned: bool,
    flush: bool,
) -> usize {
    grammar
        .invoke_starts()
        .map(|invoke_start| {
            guided_holdback_len(
                input,
                reasoning_markers,
                control,
                &grammar.invoke_end,
                invoke_start,
                start_label,
                grammar.guided_prefix_policy,
                boundary_owned,
                flush,
            )
        })
        .max()
        .unwrap_or(0)
}

/// Whether a buffered guided run has opened a JSON value. Anything before the
/// first `{`/`[` is prose, not payload.
pub(super) fn json_payload_started(buf: &str) -> bool {
    matches!(buf.trim_start().as_bytes().first(), Some(b'{') | Some(b'['))
}

/// First opening brace/bracket whose suffix is valid JSON so far.
///
/// Response-prefilled output may quote brackets as ordinary prose before the
/// guided payload. A syntactically invalid candidate such as `[docs]` remains
/// visible text; an incomplete valid prefix remains buffered until its payload
/// finishes streaming.
pub(super) fn json_payload_kind(payload: &str) -> &'static str {
    if parsed_json_literal(payload).is_none() {
        return "invalid_json";
    }
    match payload.trim_start().as_bytes()[0] {
        b'{' => "object",
        b'[' => "array",
        b'"' => "string",
        b't' | b'f' => "boolean",
        b'n' => "null",
        _ => "number",
    }
}

/// First control-syntax byte outside a JSON string after a payload has opened.
/// Marker-looking text inside a string remains payload data, including when the
/// JSON is malformed or truncated. Syntax outside a string is returned to the
/// normal channel scanner instead of being trimmed by a tail-only implementation.
pub(super) fn guided_payload_syntax_boundary(
    input: &str,
    reasoning: GuidedReasoning,
    control_markers: &[String],
    invoke_end: &str,
) -> Option<usize> {
    let start = input.len() - input.trim_start().len();
    if !matches!(input.as_bytes().get(start), Some(b'{') | Some(b'[')) {
        return None;
    }

    let mut in_string = false;
    let mut escaped = false;
    let reasoning_markers = reasoning.competitors();
    let competitors: Vec<&str> = reasoning_markers
        .iter()
        .copied()
        .chain(control_markers.iter().map(String::as_str))
        .collect();
    for (relative, ch) in input[start..].char_indices() {
        let at = start + relative;
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        if ch == '"' {
            in_string = true;
            continue;
        }
        if at == start {
            continue;
        }
        // A reasoning marker of EITHER shape ends the payload here. The pair form
        // is two literals; the channel form has to be asked, because its opener is
        // a header whose bytes are not a fixed string.
        if reasoning
            .find_open(
                &input[at..],
                true,
                // Boundary PROBE, not a routing decision: the question is only
                // whether a reasoning marker sits at this byte. The permissive scope
                // is right here — a header the turn would have demoted is still a
                // marker that ends the payload.
                GuidedChannelState {
                    scope: GuidedTurnScope::Unrouted,
                    content_routed: false,
                    content_json: JsonBodyState::default(),
                },
            )
            .is_some_and(|(found, _)| found == 0)
            || reasoning
                .find_close(
                    &input[at..],
                    true,
                    GuidedChannelState {
                        scope: GuidedTurnScope::Unrouted,
                        content_routed: false,
                        content_json: JsonBodyState::default(),
                    },
                )
                .is_some_and(|(found, _)| found == 0)
            || input[at..].starts_with(invoke_end)
            || control_markers.iter().any(|marker| {
                control_marker_len_at(input, at, marker, invoke_end, None, &competitors, true)
                    .is_some()
            })
        {
            return Some(at);
        }
    }
    None
}

impl GuidedState {
    pub(super) fn select_prefilled_tool(&mut self, name: String) {
        if self.named_tool.is_none() {
            self.restore_named_tool(Some(name));
        }
    }

    pub(super) fn restore_named_tool(&mut self, name: Option<String>) {
        let literal_input = self.cursor.literal_input;
        self.cursor = match &name {
            Some(name) => GuidedJsonCursor::named(name.clone()),
            None => GuidedJsonCursor::new(),
        };
        self.cursor.literal_input = literal_input;
        self.named_tool = name;
    }

    // Names decode from the model's text. Arguments and recovered bytes are
    // shielded again, because the output restores each event once.
    fn required_elements(&self, payload: &str) -> Option<Vec<GuidedElement>> {
        if !self.cursor.literal_input {
            return parse_required_guided_elements(payload);
        }
        let mut elements = parse_required_guided_elements(&restore_guided_literals(payload))?;
        for element in &mut elements {
            element.raw = shield_guided_literals(&element.raw);
            if let Some(call) = &mut element.call {
                call.arguments = shield_guided_literals(&call.arguments);
            }
        }
        Some(elements)
    }

    pub(super) fn new(
        reasoning: GuidedReasoning,
        grammar: GuidedGrammar,
        named_tool: Option<String>,
        starting_state: UnifiedParserStartingState,
        invalid_payload: InvalidGuidedPayloadPolicy,
    ) -> Self {
        // `tool_choice` fixes the payload shape for the whole request, so the
        // cursor is built in that shape once here rather than being told again on
        // every advance.
        let cursor = match &named_tool {
            Some(name) => GuidedJsonCursor::named(name.clone()),
            None => GuidedJsonCursor::new(),
        };
        let invoke_boundary = grammar
            .invoke_boundary_factory
            .clone()
            .map(InvokeBoundaryFactory::create);
        let guided_prefix = grammar.guided_prefix_factory.map(|factory| factory());
        let reasoning_filter = reasoning
            .reasoning_filter_factory()
            .map(|create_filter| create_filter());
        Self {
            prose: ProseControlState::default(),
            native_tool_fallback: None,
            native_handoff: false,
            preserve_phases: false,
            open_message: false,
            stripped_markup: false,
            reasoning,
            reasoning_filter,
            grammar,
            invoke_boundary,
            guided_prefix,
            invoke_candidate: GuidedAppendCursor::default(),
            invoke_prefix_candidate: GuidedAppendCursor::default(),
            guided_prefix_candidate: GuidedAppendCursor::default(),
            native_header: GuidedNativeHeader::default(),
            named_tool,
            invalid_payload,
            reasoning_enabled: starting_state != UnifiedParserStartingState::Response,
            single_reasoning_span: false,
            // A prompt that already opened VISIBLE content has routed the turn, so
            // nothing bare may resolve after it — the same seed the native scan uses.
            turn_routed: starting_state == UnifiedParserStartingState::Response,
            // NOT seeded from `Response`. A prompt that opened visible content has
            // still asked for a guided payload — that is `prefilled_response_with_guided_json`
            // — so only a content transition the model itself emits closes the payload
            // off. Seeding it here turned every prefilled-response call into text.
            content_routed: false,
            content_json: JsonBodyState::default(),
            mode: Self::mode_for(starting_state),
            accept_redundant_reasoning_start: starting_state
                == UnifiedParserStartingState::Reasoning,
            payload_emitted: false,
            post_payload_text_started: false,
            cursor,
            response_prefill_probe: ResponsePrefillProbe::default(),
            response_prefill_prose: String::new(),
            response_prefill_text_emitted: false,
            response_prefill_after_marker: false,
            input: String::new(),
            reasoning_tokens: None,
            input_previous: None,
            json: String::new(),
        }
    }

    pub(super) fn mode_for(starting_state: UnifiedParserStartingState) -> GuidedMode {
        match starting_state {
            UnifiedParserStartingState::None => GuidedMode::OutsideReasoning,
            UnifiedParserStartingState::Reasoning => GuidedMode::Reasoning,
            UnifiedParserStartingState::Response => GuidedMode::OutsideReasoning,
        }
    }

    pub(super) fn push_into(
        &mut self,
        chunk: &str,
        output: &mut UnifiedParserOutput,
    ) -> Result<()> {
        if let Some(tokens) = &mut self.reasoning_tokens {
            tokens.end += chunk.len();
        }
        self.push_chunk(chunk, output)
    }

    pub(super) fn push_reasoning_token_texts(
        &mut self,
        pieces: &[&str],
        output: &mut UnifiedParserOutput,
    ) -> Result<()> {
        let GuidedReasoning::Pair(spec) = self.reasoning else {
            unreachable!("reasoning token texts require a marker pair");
        };
        let retained_len = self.input.len() + self.json.len();
        let tokens = self
            .reasoning_tokens
            .get_or_insert_with(|| ReasoningTokenText {
                end: retained_len,
                ..Default::default()
            });
        let consumed = tokens.end.saturating_sub(retained_len);
        while tokens.markers.front().is_some_and(|&at| at < consumed) {
            tokens.markers.pop_front();
        }
        while tokens
            .tokenized
            .front()
            .is_some_and(|range| range.end <= consumed)
        {
            tokens.tokenized.pop_front();
        }
        let start = tokens.end;
        for &piece in pieces {
            if piece == spec.start || piece == spec.end {
                tokens.markers.push_back(tokens.end);
            }
            tokens.end += piece.len();
        }
        if let Some(last) = tokens.tokenized.back_mut().filter(|last| last.end == start) {
            last.end = tokens.end;
        } else if start != tokens.end {
            tokens.tokenized.push_back(start..tokens.end);
        }
        self.push_chunk(&pieces.concat(), output)
    }

    fn push_chunk(&mut self, chunk: &str, output: &mut UnifiedParserOutput) -> Result<()> {
        let retained_at = self
            .input
            .len()
            .saturating_sub(self.native_header.holdback_len);
        let retained_body = self.invoke_boundary.is_none()
            && (self.native_header.native == Some(true)
                || self.native_header.body_pending
                || self.native_header.trailing_whitespace_pending)
            && self.native_header.holdback_len <= self.input.len()
            && self.json.is_empty()
            && self
                .grammar
                .starts_with_invoke_start(&self.input[retained_at..]);
        if self.mode == GuidedMode::VisibleOnly {
            self.json.push_str(chunk);
        } else {
            self.input.push_str(chunk);
        }
        // The envelope owns this entire retained suffix. Until its incremental
        // scanner finds a boundary, neither JSON probing nor channel searches
        // may reinterpret its parameter bytes or rescan the growing buffer.
        if retained_body {
            if self.native_header.trailing_whitespace_pending {
                count_guided_prefix_bytes(chunk.len());
                if chunk.trim().is_empty() {
                    self.native_header.holdback_len = self.input.len() - retained_at;
                    return Ok(());
                }
                self.native_header.trailing_whitespace_pending = false;
            }
            if self
                .native_header
                .body_end(&self.input[retained_at..], &self.grammar.invoke_end, false)
                .is_none()
            {
                self.native_header.holdback_len = self.input.len() - retained_at;
                return Ok(());
            }
        }
        for event in self.drain(false) {
            output.push_event(event);
        }
        // Release whatever the payload now lets us commit to, BEFORE the
        // completion check: the name is usually knowable long before the closing
        // brace, and holding it until then is the reported latency defect.
        let mut incremental = Vec::new();
        self.emit_incremental(&mut incremental);
        for event in incremental {
            output.push_event(event);
        }
        for event in self.emit_completed_json()? {
            output.push_event(event);
        }
        if self.payload_emitted {
            for event in self.drain(false) {
                output.push_event(event);
            }
        }
        Ok(())
    }

    pub(super) fn push_visible_text(&mut self, output: &mut Vec<UnifiedParserEvent>, text: &str) {
        if self.content_routed {
            self.content_json.advance(text);
        }
        push_run(output, Kind::Text, &self.reasoning.strip_text(text));
    }

    pub(super) fn classify_visible_prose(
        prose: &mut ProseControlState,
        text: &str,
        reasoning_markers: &[&str],
        grammar: &GuidedGrammar,
        flush: bool,
    ) -> ProseControl {
        prose.classify(
            text,
            reasoning_markers
                .iter()
                .copied()
                .chain(grammar.control_markers.iter().map(String::as_str)),
            flush,
            |text, at, flush| {
                let suffix = &text[at..];
                if let Some(opener @ ('{' | '[')) = suffix.chars().next() {
                    let mut json = JsonPrefixState::new(opener);
                    for (offset, character) in suffix.char_indices().skip(1) {
                        json.consume(character);
                        if json.invalid {
                            break;
                        }
                        if json.complete {
                            return ProseGrammarSpan::Owned(offset + character.len_utf8());
                        }
                    }
                    if !json.invalid && !flush {
                        return ProseGrammarSpan::Pending;
                    }
                }
                guided_prose_invoke_span(grammar, text, at, flush)
            },
        )
    }

    pub(super) fn push_response_prose(&mut self, output: &mut Vec<UnifiedParserEvent>, text: &str) {
        self.prose
            .consume_recovery(text, self.grammar.invoke_start_for(text));
        if self.response_prefill_text_emitted || !text.trim().is_empty() {
            self.push_visible_text(output, text);
            self.response_prefill_text_emitted = true;
        }
    }

    /// The ONE route for guided reasoning body text.
    pub(super) fn push_reasoning_text(&mut self, output: &mut Vec<UnifiedParserEvent>, text: &str) {
        let text = match self.reasoning_filter.as_mut() {
            Some(filter) => filter.push(text),
            None => text.to_string(),
        };
        push_run(output, Kind::Reasoning, &text);
    }

    /// Close a guided reasoning span and flush any possible reserved-marker prefix.
    pub(super) fn finish_reasoning_text(
        &mut self,
        output: &mut Vec<UnifiedParserEvent>,
        text: &str,
    ) {
        let text = match self.reasoning_filter.as_mut() {
            Some(filter) => filter.finish(text),
            None => text.to_string(),
        };
        push_run(output, Kind::Reasoning, &text);
    }

    pub(super) fn is_guided_payload(&self, payload: &str) -> bool {
        match self.named_tool {
            Some(_) => parsed_json_object(payload).is_some(),
            None => parse_required_guided_calls(payload).is_some_and(|calls| !calls.is_empty()),
        }
    }

    pub(super) fn native_envelope_owns_json_prefix(&mut self) -> bool {
        if self.invoke_boundary.is_some() {
            return false;
        }
        let Some((body_start, _)) = self.grammar.native_body_start.as_ref() else {
            return false;
        };
        let Some((at, invoke_start)) = self.grammar.find_invoke_start(&self.input) else {
            return false;
        };
        if self
            .input
            .find(['{', '['])
            .is_some_and(|payload| at >= payload)
        {
            return false;
        }
        let candidate = &self.input[at..];
        let result = self
            .native_header
            .append(candidate, invoke_start, at, Some(body_start));
        result == Some(true)
    }

    pub(super) fn finish(&mut self) -> Result<Vec<UnifiedParserEvent>> {
        let mut output = self.drain(true);
        if self.native_handoff {
            return Ok(output);
        }
        // EOF may resolve a retained native envelope and expose its guided
        // payload for the first time. Apply the same commit rules as push.
        self.emit_incremental(&mut output);
        output.extend(self.emit_completed_json()?);
        if self.payload_emitted {
            output.extend(self.drain(true));
        } else {
            if let Some(boundary) = guided_payload_syntax_boundary(
                &self.json,
                self.reasoning,
                &self.grammar.control_markers,
                &self.grammar.invoke_end,
            ) {
                let tail = self.json.split_off(boundary);
                let payload_end = self.json.trim_end().len();
                self.json.truncate(payload_end);
                self.input.push_str(&tail);
                self.reset_invoke_candidate();
            }
            if !self.response_prefill_prose.is_empty() {
                let mut prefix = std::mem::take(&mut self.response_prefill_prose);
                prefix.push_str(&self.json);
                self.json = prefix;
            }
            output.extend(self.finish_json()?);
            self.payload_emitted = true;
            // A dispatched payload ROUTES the turn even though no header did, so a
            // bare-looking header after it is a quote (`GuidedTurnScope`).
            self.turn_routed = true;
            self.mode = GuidedMode::OutsideReasoning;
            output.extend(self.drain(true));
        }
        Ok(output)
    }

    pub(super) fn reset(&mut self, starting_state: UnifiedParserStartingState) -> String {
        self.native_handoff = false;
        self.prose.clear();
        let mut recovered = std::mem::take(&mut self.response_prefill_prose);
        recovered.push_str(&std::mem::take(&mut self.json));
        self.open_message = false;
        if let Some(filter) = self.reasoning_filter.as_mut() {
            recovered.push_str(&filter.recover());
        }
        recovered.push_str(&std::mem::take(&mut self.input));
        self.input_previous = None;
        self.reasoning_tokens = None;
        // Buffers alone are not the state. Leaving `mode` at VisibleOnly would make
        // the NEXT stream treat its reasoning as JSON payload and surface it as text,
        // so put the channel back where `new` would have started it.
        self.mode = Self::mode_for(starting_state);
        self.reasoning_enabled = starting_state != UnifiedParserStartingState::Response;
        self.turn_routed = starting_state == UnifiedParserStartingState::Response;
        self.content_routed = false;
        self.content_json.reset();
        self.accept_redundant_reasoning_start =
            starting_state == UnifiedParserStartingState::Reasoning;
        self.stripped_markup = false;
        self.payload_emitted = false;
        self.post_payload_text_started = false;
        self.cursor.reset();
        if let Some(boundary) = self.invoke_boundary.as_mut() {
            boundary.reset();
        }
        self.invoke_candidate.reset();
        self.invoke_prefix_candidate.reset();
        self.reset_guided_prefix_candidate();
        self.native_header = GuidedNativeHeader::default();
        self.response_prefill_probe.reset();
        self.response_prefill_text_emitted = false;
        self.response_prefill_after_marker = false;
        recovered
    }

    /// Emit a complete JSON value as soon as the closing byte arrives. The
    /// stream decoder gives us the exact end of the first value, so bytes after
    /// it go back through the channel/control scanner rather than being mistaken
    /// for JSON or stripped by a separate tail-only marker implementation.
    pub(super) fn emit_completed_json(&mut self) -> Result<Vec<UnifiedParserEvent>> {
        if self.mode != GuidedMode::VisibleOnly
            || self.payload_emitted
            || !json_payload_started(&self.json)
        {
            return Ok(Vec::new());
        }

        let leading = self.json.len() - self.json.trim_start().len();
        let Ok(Some(end)) = parsed_json_prefix_end(&self.json[leading..]) else {
            return Ok(Vec::new());
        };
        let value_end = leading + end;
        let whitespace_end = value_end
            + self.json[value_end..]
                .find(|ch: char| !ch.is_whitespace())
                .unwrap_or(self.json.len() - value_end);
        let syntax_at = guided_payload_syntax_boundary(
            &self.json,
            self.reasoning,
            &self.grammar.control_markers,
            &self.grammar.invoke_end,
        );
        let (payload_end, tail_start) = if syntax_at == Some(whitespace_end) {
            // Whitespace separating the value from control syntax belongs to
            // neither output; the old tail recovery trimmed it with the marker.
            (value_end, whitespace_end)
        } else {
            (value_end, value_end)
        };
        let uncommitted_suffix = self.json[payload_end..].to_string();
        let tail = self.json[tail_start..].to_string();
        self.json.truncate(payload_end);
        // Streaming already put one or more calls on the wire. Re-emitting them from
        // the assembled path would duplicate the name and let `assemble` overwrite
        // the streamed arguments with a second value, so this branch flushes the
        // argument bytes still owed and then settles only what was NOT streamed.
        if self.cursor.has_committed() {
            let mut out = Vec::new();
            self.emit_incremental(&mut out);
            out.extend(self.finish_streamed_remainder());
            // The buffered paths below all clear `json` before returning; this branch
            // did not, so the payload stayed in the buffer and was emitted a SECOND
            // time as visible text on the next advance.
            self.json.clear();
            // Same bookkeeping the assembled path does below: mark the payload done,
            // leave guided-payload mode, and hand the tail back as ordinary input so
            // trailing visible text is still emitted. Skipping this dropped the text
            // after the call entirely.
            self.payload_emitted = true;
            // A dispatched payload ROUTES the turn even though no header did, so a
            // bare-looking header after it is a quote (`GuidedTurnScope`).
            self.turn_routed = true;
            self.mode = GuidedMode::OutsideReasoning;
            self.input.push_str(&tail);
            self.reset_invoke_candidate();
            return Ok(out);
        }
        let mut output = match self.finish_json() {
            Ok(output) => output,
            Err(error) => {
                self.json.push_str(&uncommitted_suffix);
                return Err(error);
            }
        };
        self.payload_emitted = true;
        // A dispatched payload ROUTES the turn even though no header did, so a
        // bare-looking header after it is a quote (`GuidedTurnScope`).
        self.turn_routed = true;
        self.mode = GuidedMode::OutsideReasoning;
        self.input.push_str(&tail);
        self.reset_invoke_candidate();
        Ok(std::mem::take(&mut output))
    }

    /// A redundant echo of the opener the prompt already consumed. It is judged in
    /// the turn's OPENING header slot, not inside the thought it re-opens: the echo is
    /// that slot re-emitted, so the bare form the prompt consumed must resolve here
    /// even for a family whose thought body otherwise admits no unframed header.
    pub(super) fn redundant_opener_state(&self) -> GuidedChannelState {
        GuidedChannelState {
            scope: GuidedTurnScope::Unrouted,
            content_routed: false,
            content_json: JsonBodyState::default(),
        }
    }

    fn permits_reasoning_marker(&self, at: usize) -> bool {
        self.reasoning_tokens
            .as_ref()
            .is_none_or(|tokens| tokens.permits(self.input.len(), at))
    }

    fn find_reasoning_open(&self, flush: bool) -> Option<(usize, usize)> {
        let state = self.channel_state();
        if let (Some(_), GuidedReasoning::Pair(spec)) = (&self.reasoning_tokens, self.reasoning) {
            let (at, _) = self
                .input
                .match_indices(spec.start)
                .find(|(at, _)| self.permits_reasoning_marker(*at))?;
            return self
                .reasoning
                .open_len_at(&self.input, at, flush, state)
                .map(|len| (at, len));
        }
        self.reasoning.find_open(&self.input, flush, state)
    }

    fn find_reasoning_close(&self, flush: bool) -> Option<(usize, usize)> {
        if let (Some(_), GuidedReasoning::Pair(spec)) = (&self.reasoning_tokens, self.reasoning) {
            return self
                .input
                .match_indices(spec.end)
                .find(|(at, _)| self.permits_reasoning_marker(*at))
                .map(|(at, marker)| (at, marker.len()));
        }
        self.reasoning
            .find_close(&self.input, flush, self.channel_state())
    }

    pub(super) fn opener_len_at(&self, at: usize, flush: bool) -> Option<usize> {
        if !self.permits_reasoning_marker(at) {
            return None;
        }
        self.reasoning
            .open_len_at(&self.input, at, flush, self.redundant_opener_state())
    }

    pub(super) fn start_label(&self) -> Option<(&str, &str)> {
        self.reasoning.start_label()
    }

    /// What the family's header hooks need to know about the run so far.
    ///
    /// Derived, never stored: an open thought outranks having been routed, because a
    /// bare header inside one is the recovery boundary rather than a quote.
    pub(super) fn channel_state(&self) -> GuidedChannelState {
        GuidedChannelState {
            content_routed: self.content_routed,
            content_json: self.content_json,
            scope: if self.mode == GuidedMode::Reasoning {
                GuidedTurnScope::InReasoning
            } else if !self.reasoning_enabled {
                GuidedTurnScope::ResponsePrefill
            } else if self.turn_routed {
                GuidedTurnScope::Routed
            } else {
                GuidedTurnScope::Unrouted
            },
        }
    }

    /// Move a RECOVERY boundary past the whitespace the header resolver absorbed.
    ///
    /// A bare header absorbs the separator space in front of it, which is correct when
    /// that header OPENS a channel — the space is template framing between the previous
    /// message and this one. It is wrong when the same header is the recovery point for
    /// a thought whose terminator never arrived: the native scan cuts the body at the
    /// `to=` itself, so that space is the thought's last byte and belongs in the
    /// reasoning run. Guided swallowed it, and the two paths disagreed by one byte on
    /// identical input.
    pub(super) fn recovery_boundary(&self, at: usize, len: usize) -> (usize, usize) {
        let span = &self.input[at..at + len];
        let absorbed = span.len() - span.trim_start().len();
        (at + absorbed, len - absorbed)
    }

    /// Close the bare-header latch if the run being consumed at `at` is a HEADER.
    ///
    /// The native scan drops its latch on the first header that routes the turn, so
    /// this drops it on exactly the same event: a control marker is not a header and
    /// leaves it open. Called before the bytes are drained, while the offsets still
    /// refer to the live buffer.
    /// Whether no guided payload can follow, so bytes belong to the visible answer.
    ///
    /// Two ways to get here: the one payload this turn allows has already been
    /// dispatched, or a content header routed the turn before any payload arrived. The
    /// second was missing, so post-transition bytes were still being pushed into the
    /// JSON accumulator and a visible answer that happened to look like a call was
    /// dispatched as one.
    pub(super) fn answer_only(&self) -> bool {
        self.payload_emitted || self.content_routed
    }

    /// Guided Responses need the same commentary/final boundaries as native parsing.
    pub(super) fn note_message_boundary(
        &mut self,
        at: usize,
        len: usize,
        output: &mut Vec<UnifiedParserEvent>,
    ) {
        if !self.preserve_phases {
            return;
        }
        let state = self.channel_state();
        let transition =
            self.reasoning.find_transition(&self.input, true, state) == Some((at, len));
        let close = self.find_reasoning_close(true) == Some((at, len))
            || self.reasoning.find_turn_end(&self.input, true, state) == Some((at, len));
        if (transition || close) && std::mem::take(&mut self.open_message) {
            output.push(UnifiedParserEvent::MessageEnd);
        }
        if transition {
            // Only a grammar-recognized routing header reaches this branch.
            let header = &self.input[at..at + len];
            let phase = if header.contains("to=commentary") {
                MessagePhase::Commentary
            } else {
                MessagePhase::FinalAnswer
            };
            output.push(UnifiedParserEvent::MessageStart(phase));
            self.open_message = true;
        }
    }

    /// Note that the run consumed at `at` routed the turn to VISIBLE CONTENT, or that
    /// a message CLOSER ended that routing.
    ///
    /// Routing to content is not one-way for the whole turn — the native scan opens a
    /// tool channel after a content message quite happily — it is one-way until the
    /// message ENDS. So a closer puts the turn back where a later header, or a guided
    /// payload, can route it again. Without the second half, a payload legitimately
    /// following `…<|eom|>` was emitted as text and the call was lost, which is the
    /// same defect as the one this method exists to prevent, in the other direction.
    pub(super) fn note_content_transition(&mut self, at: usize, len: usize) {
        let state = self.channel_state();
        if self
            .reasoning
            .find_transition(&self.input, true, state)
            .is_some_and(|hit| hit == (at, len))
        {
            self.content_routed = true;
            self.content_json.reset();
        } else if self
            .reasoning
            .find_turn_end(&self.input, true, state)
            .is_some_and(|hit| hit == (at, len))
        {
            // TURN END, not a message close. There is no later message to route, so the
            // bytes behind it are trailing text — re-opening the payload accumulator here
            // dispatched a call from text that arrived after the turn was over.
            self.content_routed = true;
        } else if self.find_reasoning_close(true) == Some((at, len)) {
            self.content_routed = false;
        }
    }

    pub(super) fn note_consumed(&mut self, at: usize, len: usize) {
        // ROUTING headers only. `find_stray` also yields orphan control markup, and
        // counting that as a header spent the turn's scope on bytes that route nothing —
        // the next real bare header was then demoted and its recipient leaked as text.
        let routed = self
            .reasoning
            .find_routing(&self.input, true, self.channel_state())
            .is_some_and(|hit| hit == (at, len));
        if routed {
            self.turn_routed = true;
        }
    }

    pub(super) fn invoke_end_append(
        &mut self,
        candidate: &str,
        start: usize,
        flush: bool,
    ) -> Option<usize> {
        let context = GuidedInvokePrefixContext {
            outside_reasoning: self.mode == GuidedMode::OutsideReasoning,
            payload_is_empty: !json_payload_started(&self.json),
            followed_by_competing_marker: false,
        };
        let boundary = self.invoke_boundary.as_mut()?;
        let append = self
            .invoke_candidate
            .append(candidate, start)
            .unwrap_or_else(|| {
                boundary.reset();
                self.invoke_candidate.replace(candidate, start)
            });
        boundary.set_guided_context(context);
        boundary.end_append(candidate, append, flush, 0)
    }

    pub(super) fn invoke_prefix_append(
        &mut self,
        candidate: &str,
        start: usize,
        context: GuidedInvokePrefixContext,
    ) -> Option<GuidedInvokePrefix> {
        let boundary = self.invoke_boundary.as_mut()?;
        let append = self
            .invoke_prefix_candidate
            .append(candidate, start)
            .unwrap_or_else(|| {
                boundary.reset();
                self.invoke_prefix_candidate.replace(candidate, start)
            });
        boundary.guided_prefix_append(candidate, append, context)
    }

    pub(super) fn guided_prefix_append(
        &mut self,
        candidate: &str,
        start: usize,
        context: GuidedPrefixContext<'_>,
    ) -> Option<GuidedPrefix> {
        let append = self
            .guided_prefix_candidate
            .append(candidate, start)
            .unwrap_or_else(|| {
                if let Some(prefix) = self.guided_prefix.as_mut() {
                    prefix.reset();
                }
                self.guided_prefix_candidate.replace(candidate, start)
            });
        self.guided_prefix
            .as_mut()
            .map(|prefix| prefix.append(candidate, append, context))
    }

    pub(super) fn reset_invoke_candidate(&mut self) {
        if let Some(boundary) = self.invoke_boundary.as_mut() {
            boundary.reset();
        }
        self.reset_guided_prefix_candidate();
        self.invoke_candidate.reset();
        self.invoke_prefix_candidate.reset();
        self.native_header = GuidedNativeHeader::default();
    }

    /// A drained prose prefix can leave an invocation candidate at the start of
    /// `input`. Its append state still describes those retained bytes, so clear it
    /// only after the candidate itself was consumed.
    pub(super) fn reset_invoke_candidate_if_input_empty(&mut self) {
        if self.input.is_empty() {
            self.reset_invoke_candidate();
        }
    }

    pub(super) fn reset_guided_prefix_candidate(&mut self) {
        if let Some(prefix) = self.guided_prefix.as_mut() {
            prefix.reset();
        }
        self.guided_prefix_candidate.reset();
    }

    pub(super) fn consume_input_prefix(&mut self, bytes: usize) {
        let previous = self.input[..bytes].chars().next_back();
        self.discard_invoke_candidate_prefix(bytes, previous);
        self.input.drain(..bytes);
    }

    pub(super) fn discard_invoke_candidate_prefix(
        &mut self,
        prefix_len: usize,
        previous: Option<char>,
    ) {
        if prefix_len > 0 {
            self.input_previous = previous;
            if let Some(boundary) = self.invoke_boundary.as_mut() {
                boundary.discard_unified_prefix(prefix_len);
            }
        }
        self.invoke_candidate.discard_prefix(prefix_len);
        self.invoke_prefix_candidate.discard_prefix(prefix_len);
        self.guided_prefix_candidate.discard_prefix(prefix_len);
        if let Some(start) = self.native_header.start {
            if start >= prefix_len {
                self.native_header.start = Some(start - prefix_len);
            } else {
                self.native_header = GuidedNativeHeader::default();
            }
        }
    }

    /// Return the bytes owned by the append-aware native-envelope candidate.
    /// The candidate is advanced by `control_marker_at`; holdback only observes
    /// that state, so a one-byte stream never restarts the grammar scan.
    pub(super) fn invoke_holdback_len(&self, text: &str) -> usize {
        let native = self
            .invoke_boundary
            .as_ref()
            .map(|boundary| boundary.holdback_for_unified_input(text))
            .unwrap_or(0);
        let candidate = self.invoke_candidate.len;
        native
            .max(candidate)
            .max(self.native_header.holdback_len)
            .max(self.invoke_prefix_candidate.len)
            .max(self.guided_prefix_candidate.len)
    }

    pub(super) fn invoke_holdback_start(&self, text: &str) -> Option<usize> {
        [
            (self.invoke_candidate.len, self.invoke_candidate.start),
            (
                self.invoke_prefix_candidate.len,
                self.invoke_prefix_candidate.start,
            ),
            (
                self.guided_prefix_candidate.len,
                self.guided_prefix_candidate.start,
            ),
            (self.native_header.holdback_len, self.native_header.start),
        ]
        .into_iter()
        .filter_map(|(len, start)| (len > 0).then_some(start).flatten())
        .chain(self.invoke_boundary.as_ref().and_then(|boundary| {
            let keep = boundary.holdback_for_unified_input(text);
            (keep > 0).then(|| text.len().saturating_sub(keep))
        }))
        .min()
    }

    pub(super) fn response_control_before_json(
        &mut self,
        input: &str,
        flush: bool,
    ) -> (Option<(usize, usize)>, bool) {
        let limit = input.find(['{', '[']);
        // The shared scanner uses limit to bound header terminators. Response
        // additionally excludes markers and pending headers inside JSON values.
        let marker = self
            .control_marker_at(input, self.input_previous, limit, &[], flush)
            .filter(|(at, _)| limit.is_none_or(|limit| *at < limit));
        let pending = self
            .invoke_holdback_start(input)
            .is_some_and(|at| limit.is_none_or(|limit| at < limit));
        (marker, pending)
    }

    pub(super) fn consume_response_control(
        &mut self,
        at: usize,
        len: usize,
        flush: bool,
        output: &mut Vec<UnifiedParserEvent>,
    ) -> bool {
        let end = at + len;
        let preserves_markers = self.reasoning.preserves_response_markers();
        if !preserves_markers
            && self
                .native_header
                .waits_for_following_content(&self.input[at..], len, flush)
        {
            return false;
        }
        let start = if preserves_markers {
            let prefix = self.input[..at].to_string();
            if self.invalid_payload == InvalidGuidedPayloadPolicy::Reject {
                if !self.response_prefill_prose.is_empty()
                    || self.response_prefill_text_emitted
                    || !prefix.trim().is_empty()
                {
                    // Buffered text must match what `push_response_prose` would emit.
                    let prefix = self.reasoning.strip_text(&prefix);
                    self.response_prefill_prose.push_str(&prefix);
                }
            } else {
                self.push_response_prose(output, &prefix);
            }
            self.response_prefill_after_marker = true;
            0
        } else {
            at
        };
        let whitespace = if preserves_markers {
            0
        } else {
            self.input[end..].len() - self.input[end..].trim_start().len()
        };
        self.prose.consume_recovery(
            &self.input[at..end],
            self.grammar.invoke_start_for(&self.input[at..end]),
        );
        self.input.drain(start..end + whitespace);
        self.stripped_markup = true;
        self.reset_invoke_candidate();
        self.response_prefill_probe.reset();
        true
    }

    pub(super) fn response_prefix_holdback(&self, text: &str, flush: bool) -> usize {
        guided_holdback_len_for_grammar(
            text,
            &[],
            &self.grammar.control_markers,
            &self.grammar,
            self.start_label(),
            self.invoke_boundary
                .as_ref()
                .is_some_and(|boundary| boundary.owns_guided_prefix()),
            flush,
        )
        .max(self.reasoning.holdback(text, self.channel_state()))
        .max(if let GuidedReasoning::Channel(channel) = self.reasoning {
            marker_prefix_suffix_len(text, channel.competitors.iter().copied())
        } else {
            0
        })
    }

    /// Whether the bytes at `from` reach the guided payload through nothing but
    /// recognized control markup.
    ///
    /// `Some(true)` -- a payload follows, so an interrupting marker before it was the
    /// point where the model left the reasoning channel without closing it.
    /// `Some(false)` -- ordinary prose follows, so that marker was narration.
    /// `None` -- nothing has arrived yet and neither reading is safe; the caller must
    /// hold the bytes instead of committing to one, or the same input parses
    /// differently depending on where the chunk boundaries fell (`I6`).
    pub(super) fn leads_into_payload(&mut self, from: usize, flush: bool) -> Option<bool> {
        let input = std::mem::take(&mut self.input);
        let mut at = from;
        let result = loop {
            let rest = &input[at..];
            if json_payload_started(rest) {
                break Some(true);
            }
            if rest.trim().is_empty() {
                break flush.then_some(false);
            }
            // Step over further control markup sitting between the recovery point and
            // the payload -- a block opener wrapping the payload is exactly this shape.
            let skip = self
                .control_marker_at(
                    rest,
                    input[..at].chars().next_back().or(self.input_previous),
                    rest.find(['{', '[']),
                    &[],
                    flush,
                )
                .filter(|(pos, _)| *pos == 0)
                .or_else(|| {
                    self.reasoning
                        .find_stray(rest, flush, self.channel_state())
                        .filter(|(pos, _)| *pos == 0)
                });
            match skip {
                Some((_, len)) if len > 0 => at += len,
                _ => break Some(false),
            }
        };
        self.input = input;
        result
    }

    pub(super) fn control_marker_at(
        &mut self,
        haystack: &str,
        previous: Option<char>,
        limit: Option<usize>,
        competing: &[&str],
        flush: bool,
    ) -> Option<(usize, usize)> {
        let guided_prefix_at_payload_boundary =
            self.mode == GuidedMode::OutsideReasoning && !json_payload_started(&self.json);
        let response_controls;
        let mut controls = if (self.answer_only() || !self.reasoning_enabled)
            && self.reasoning.preserves_response_markers()
        {
            let literal_markers = self.reasoning.response_literal_markers();
            response_controls = self
                .grammar
                .control_markers
                .iter()
                .filter(|marker| !literal_markers.contains(&marker.as_str()))
                .cloned()
                .collect::<Vec<_>>();
            response_controls
        } else {
            self.grammar.control_markers.clone()
        };
        if let Some(boundary) = self.invoke_boundary.as_ref() {
            controls.retain(|marker| !boundary.is_guided_invoke_marker(marker));
        }
        if self.mode == GuidedMode::Reasoning {
            // Inside a thought only the body's own terminators are structural for a
            // positional-token envelope; its other tokens are the thought's text.
            let literal = self.reasoning.thought_literal_markers();
            if !literal.is_empty() {
                controls.retain(|marker| !literal.contains(&marker.as_str()));
            }
        }
        let prefix_competitors = self.reasoning.competitors();
        let regular = control_marker_at(
            haystack,
            &controls,
            &self.grammar.invoke_end,
            limit,
            if self.invoke_boundary.is_none() {
                &prefix_competitors
            } else {
                competing
            },
            flush,
            None,
        );
        if self.invoke_boundary.is_none()
            && self.grammar.guided_prefix_policy.is_none()
            && self.grammar.native_body_start.is_none()
        {
            return regular;
        }

        let mut cursor = 0;
        while let Some((relative, invoke_len)) = self
            .invoke_boundary
            .as_ref()
            .and_then(|boundary| boundary.guided_invoke_at(&haystack[cursor..]))
            .or_else(|| {
                self.grammar
                    .find_invoke_start(&haystack[cursor..])
                    .map(|(relative, start)| (relative, start.len()))
            })
        {
            let at = cursor + relative;
            let suffix = &haystack[at..];
            if self.invoke_boundary.as_ref().is_some_and(|boundary| {
                !boundary.accepts_buffer_start(haystack[..at].chars().next_back().or(previous))
            }) {
                cursor = at + invoke_len;
                continue;
            }
            if limit.is_some_and(|limit| at >= limit) {
                break;
            }
            let invoke_start = self
                .grammar
                .invoke_starts()
                .find(|start| suffix.starts_with(start))
                .unwrap_or(&self.grammar.invoke_start);
            // A family with a separate body delimiter can settle a partial
            // header before the native scan sees a delimiter in a later channel.
            if self.grammar.native_body_start.is_some()
                && let Some(policy) = self.grammar.guided_prefix_policy
            {
                let prefix = policy(GuidedPrefixContext {
                    text: haystack,
                    at,
                    outside_reasoning: self.mode == GuidedMode::OutsideReasoning,
                    payload_is_empty: self.json.trim().is_empty(),
                    preceded_by_response_text: !self.reasoning_enabled
                        && self.response_prefill_text_emitted,
                    followed_by_competing_marker: false,
                });
                let strip = match prefix {
                    GuidedPrefix::Match => suffix.find(['{', '[']),
                    GuidedPrefix::Strip(len) => Some(len),
                    GuidedPrefix::Pending if flush => Some(invoke_len),
                    _ => None,
                };
                if let Some(len) = strip {
                    self.reset_invoke_candidate();
                    return regular
                        .filter(|(position, _)| *position < at)
                        .or(Some((at, len)));
                }
            }
            let mut native_header = self.native_header.append(
                suffix,
                invoke_start,
                at,
                self.grammar
                    .native_body_start
                    .as_ref()
                    .map(|(marker, _)| marker.as_str()),
            );
            if let Some(boundary) = self.invoke_boundary.as_ref()
                && !boundary.owns_guided_prefix()
            {
                // Lexical grammars such as Gemma recognize a native body before
                // their narration hook can safely discard the opener alone.
                if boundary.opens(haystack, at) {
                    native_header = Some(true);
                } else if boundary.holdback(suffix) == suffix.len() {
                    native_header = None;
                }
            }
            if native_header.is_none() && !flush {
                self.native_header.holdback_len = suffix.len();
                return regular.filter(|(regular_at, _)| *regular_at < at);
            }
            if native_header == Some(true)
                && self.reasoning_enabled
                && self.invoke_boundary.is_some()
                && (self.grammar.has_prefix_invoke_start()
                    || self.grammar.native_body_start.is_some())
                && !self.native_header.body_channel_checked
            {
                let body = suffix[self.native_header.scanned..].trim_start();
                if self
                    .reasoning
                    .find_open(body, flush, self.channel_state())
                    .is_some_and(|(at, _)| at == 0)
                {
                    // A channel opener before any native body is narration,
                    // not a parameter value owned by the invocation. The family
                    // prefix hook decides which header bytes are syntax.
                    let complete = self.invoke_end_append(suffix, at, flush).is_some();
                    if !complete && !flush && limit.is_none() {
                        self.native_header.holdback_len = suffix.len();
                        return regular.filter(|(regular_at, _)| *regular_at < at);
                    }
                    if complete {
                        if let Some(boundary) = self.invoke_boundary.as_mut() {
                            boundary.reset();
                        }
                        self.invoke_candidate.reset();
                        self.invoke_prefix_candidate.reset();
                        native_header = Some(false);
                        self.native_header.native = native_header;
                    }
                } else if !flush
                    && self
                        .reasoning
                        .find_close(body, flush, self.channel_state())
                        .is_none()
                    && self
                        .reasoning
                        .find_transition(body, flush, self.channel_state())
                        .is_none()
                    && (body.is_empty() || self.reasoning.open_pending(body, self.channel_state()))
                {
                    self.native_header.holdback_len = suffix.len();
                    return regular.filter(|(regular_at, _)| *regular_at < at);
                }
                self.native_header.body_channel_checked = true;
            }
            if native_header == Some(true) && self.invoke_boundary.is_none() {
                self.native_header.begin_body(
                    if self.reasoning_enabled {
                        &prefix_competitors
                    } else {
                        &[]
                    },
                    self.grammar
                        .native_body_start
                        .as_ref()
                        .is_some_and(|(_, json)| *json),
                );
                let len = self
                    .native_header
                    .body_end(suffix, &self.grammar.invoke_end, flush)
                    // EOF settles ownership, not call completeness. Drop an
                    // unfinished native envelope while retaining prose before it.
                    .or_else(|| flush.then_some(suffix.len()));
                if let Some(len) = len {
                    if self
                        .native_header
                        .waits_for_following_content(suffix, len, flush)
                    {
                        return regular.filter(|(regular_at, _)| *regular_at < at);
                    }
                    self.reset_invoke_candidate();
                    return regular
                        .filter(|(regular_at, _)| *regular_at < at)
                        .or(Some((at, len)));
                }
                self.native_header.holdback_len = suffix.len();
                return regular.filter(|(regular_at, _)| *regular_at < at);
            }
            // A malformed prefix cannot borrow its terminator from beyond a
            // channel boundary. Bound both the incremental and batch hooks to
            // the same region; a valid native envelope keeps its body owner.
            let prefix_boundary = (native_header == Some(false)
                && self.grammar.has_prefix_invoke_start())
            .then(|| {
                self.reasoning
                    .find_open(suffix, flush, self.channel_state())
                    .into_iter()
                    .chain(
                        self.reasoning
                            .find_close(suffix, flush, self.channel_state()),
                    )
                    .chain(
                        self.reasoning
                            .find_transition(suffix, flush, self.channel_state()),
                    )
                    .map(|(pos, _)| pos)
                    .chain(
                        prefix_competitors
                            .iter()
                            .filter_map(|marker| suffix.find(marker)),
                    )
                    .filter(|pos| *pos >= invoke_len)
                    .min()
            })
            .flatten();
            let prefix_suffix = if self.invoke_boundary.is_none() {
                &suffix[..prefix_boundary.unwrap_or(suffix.len())]
            } else {
                suffix
            };
            let prefix_context = GuidedPrefixContext {
                text: &haystack[..at + prefix_suffix.len()],
                at,
                outside_reasoning: self.mode == GuidedMode::OutsideReasoning,
                payload_is_empty: self.json.trim().is_empty(),
                preceded_by_response_text: !self.reasoning_enabled
                    && self.response_prefill_text_emitted,
                followed_by_competing_marker: competing
                    .iter()
                    .any(|marker| suffix[invoke_len..].starts_with(marker))
                    || prefix_boundary == Some(invoke_len)
                    || (self.native_header.body_channel_checked
                        && self.native_header.native == Some(false)),
            };
            let boundary_prefix = if native_header == Some(true) {
                Some(GuidedInvokePrefix::NoMatch)
            } else {
                self.invoke_prefix_append(
                    prefix_suffix,
                    at,
                    GuidedInvokePrefixContext {
                        outside_reasoning: prefix_context.outside_reasoning,
                        payload_is_empty: prefix_context.payload_is_empty,
                        followed_by_competing_marker: prefix_context.followed_by_competing_marker,
                    },
                )
            };
            let stateful_prefix = boundary_prefix
                .is_none()
                .then(|| self.guided_prefix_append(prefix_suffix, at, prefix_context))
                .flatten();
            if let Some(GuidedInvokePrefix::Match(len) | GuidedInvokePrefix::Strip(len)) =
                boundary_prefix
            {
                self.reset_invoke_candidate();
                return regular
                    .filter(|(regular_at, _)| *regular_at < at)
                    .or(Some((at, len)));
            }
            let prefix = boundary_prefix
                .map(|prefix| match prefix {
                    GuidedInvokePrefix::NoMatch | GuidedInvokePrefix::NativeBody => {
                        GuidedPrefix::NoMatch
                    }
                    GuidedInvokePrefix::Pending => GuidedPrefix::Pending,
                    GuidedInvokePrefix::Match(_) | GuidedInvokePrefix::Strip(_) => unreachable!(),
                })
                .or(stateful_prefix)
                .or_else(|| {
                    self.grammar
                        .guided_prefix_policy
                        .map(|policy| policy(prefix_context))
                });
            if matches!(
                boundary_prefix,
                Some(GuidedInvokePrefix::NoMatch | GuidedInvokePrefix::NativeBody)
            ) {
                // A completed native header is not a guided prefix, but its
                // append-aware native scan can still be waiting for a terminator.
                // Resetting the shared boundary here made that decision disappear
                // on the next chunk and let malformed DSML header bytes leak.
                self.invoke_prefix_candidate.reset();
            } else if stateful_prefix == Some(GuidedPrefix::NoMatch) {
                self.reset_guided_prefix_candidate();
            }
            match prefix {
                Some(GuidedPrefix::Match) => {
                    if !guided_prefix_at_payload_boundary {
                        cursor = at + invoke_len;
                        continue;
                    }
                    // A family policy may recognize a complete tool name before an
                    // intentionally missing native header terminator. Remove every
                    // byte before the JSON payload, not just the marker literal.
                    let prefix_len = suffix
                        .find(['{', '['])
                        .filter(|payload_at| *payload_at >= invoke_len)
                        .unwrap_or(invoke_len);
                    return regular
                        .filter(|(regular_at, _)| *regular_at < at)
                        .or(Some((at, prefix_len)));
                }
                Some(GuidedPrefix::Pending) if !flush => {
                    if prefix_boundary.is_some() {
                        return regular;
                    }
                    // A family-owned prefix still walking a native envelope
                    // inside a thought owns everything after it: markers there
                    // are its argument data until the envelope resolves.
                    if matches!(boundary_prefix, Some(GuidedInvokePrefix::Pending))
                        && self.mode != GuidedMode::OutsideReasoning
                    {
                        return regular.filter(|(regular_at, _)| *regular_at < at);
                    }
                    if !guided_prefix_at_payload_boundary {
                        cursor = at + invoke_len;
                        continue;
                    }
                    return regular.filter(|(regular_at, _)| *regular_at < at);
                }
                Some(GuidedPrefix::Strip(len)) => {
                    return regular
                        .filter(|(regular_at, _)| *regular_at < at)
                        .or(Some((at, len)));
                }
                // The same envelope still open at EOF is a truncated call (P2):
                // drop it whole, so marker-looking bytes in its arguments can
                // neither end the thought nor dispatch the JSON after them.
                Some(GuidedPrefix::Pending)
                    if matches!(boundary_prefix, Some(GuidedInvokePrefix::Pending))
                        && self.mode != GuidedMode::OutsideReasoning =>
                {
                    self.reset_invoke_candidate();
                    return regular
                        .filter(|(regular_at, _)| *regular_at < at)
                        .or(Some((at, suffix.len())));
                }
                Some(GuidedPrefix::Pending | GuidedPrefix::NoMatch) | None => {}
            }
            if self
                .invoke_boundary
                .as_ref()
                .is_some_and(|boundary| boundary.opens(haystack, at))
            {
                // `tool_index: 0` is provably safe here, not merely convenient:
                // this loop can NEVER walk past a first `invoke_start` match to
                // examine a second one for a family whose `opens` hook always
                // returns `true` (Kimi's `kimi_invoke_opens` does) -- this `if`
                // branch returns unconditionally on the first match, so the
                // `cursor = at + ...` advance below is unreachable for Kimi. And
                // the result only classifies a native-looking marker leaking into
                // otherwise-guided output as stray markup to strip; it never
                // types or emits a call -- that goes entirely through the
                // independent, array-indexed `GuidedJsonCursor`/
                // `emit_completed_json` path, untouched by this value. Proven
                // end-to-end, including a properly closed first marker and
                // an incomplete second marker, by the Kimi guided-reasoning
                // every-split tests in `unified/kimi_k2.rs`.
                let competing_boundary = prefix_boundary.map(|pos| at + pos).or_else(|| {
                    limit.filter(|boundary| {
                        *boundary > at
                            && competing
                                .iter()
                                .any(|marker| haystack[*boundary..].starts_with(marker))
                    })
                });
                // Native scanners decide whether a channel-looking token is
                // argument data. A non-EOF completion is authoritative even
                // across that token; an undecided body retains it until more
                // bytes or EOF establish ownership.
                let native_flush = flush
                    && self
                        .invoke_boundary
                        .as_ref()
                        .is_some_and(|boundary| boundary.owns_guided_prefix());
                let native_end = competing_boundary
                    .and_then(|_| self.invoke_end_append(suffix, at, native_flush));
                if let Some(len) = native_end
                    && competing_boundary.is_some_and(|end| at + len > end)
                {
                    return regular
                        .filter(|(regular_at, _)| *regular_at < at)
                        .or(Some((at, len)));
                }
                if competing_boundary.is_some() && native_end.is_none() && !flush {
                    self.native_header.holdback_len = suffix.len();
                    return regular.filter(|(regular_at, _)| *regular_at < at);
                }
                let local_flush = flush || competing_boundary.is_some();
                // Include the competing marker as boundary evidence, but not
                // bytes beyond it: native body scanners need that evidence to
                // distinguish a real closer from marker-looking argument data.
                let native_suffix = &suffix[..competing_boundary.map_or(suffix.len(), |end| {
                    let marker_len = competing
                        .iter()
                        .chain(prefix_competitors.iter())
                        .filter(|marker| haystack[end..].starts_with(**marker))
                        .map(|marker| marker.len())
                        .max()
                        .unwrap_or(0);
                    end - at + marker_len
                })];
                // A JSON opener can settle a bare header before a later native
                // closer arrives. Consult the same append owner at that boundary
                // first; a real native body remains pending and sees the suffix.
                let prefix_end = limit
                    .filter(|end| {
                        !self.reasoning_enabled
                            && *end > at
                            && haystack[*end..].starts_with(['{', '['])
                            && self.invoke_candidate.len <= end - at + 1
                    })
                    .and_then(|end| {
                        self.invoke_end_append(&haystack[at..end + 1], at, false)
                            .filter(|len| {
                                *len <= end - at
                                    && json_payload_started(&haystack[at + len..end + 1])
                            })
                    });
                if let Some(len) = native_end
                    .or(prefix_end)
                    .or_else(|| self.invoke_end_append(native_suffix, at, local_flush))
                    && competing_boundary.is_none_or(|boundary| at + len <= boundary)
                {
                    if !flush
                        && competing_boundary.is_none()
                        && native_header == Some(true)
                        && !suffix[..len].contains(&self.grammar.invoke_end)
                        && !json_payload_started(&suffix[len..])
                    {
                        return regular.filter(|(regular_at, _)| *regular_at < at);
                    }
                    // Keep ownership until drain consumes the envelope. Its
                    // closer alone does not decide missing-channel-end recovery:
                    // the following chunk may still start the guided payload.
                    return regular
                        .filter(|(regular_at, _)| *regular_at < at)
                        .or(Some((at, len)));
                }
                // A competing reasoning marker proves the native envelope
                // ended locally even while the overall stream remains open.
                // Strip only through that boundary so the reasoning closer
                // and guided JSON after it are scanned independently.
                if let Some(boundary) = competing_boundary {
                    self.reset_invoke_candidate();
                    return regular
                        .filter(|(regular_at, _)| *regular_at < at)
                        .or(Some((at, boundary - at)));
                }
                // At true EOF an unresolved native envelope is an
                // unrecoverable partial call (P2), not visible recovery text.
                // No future bytes can establish a narrower safe boundary.
                if flush {
                    self.reset_invoke_candidate();
                    return regular
                        .filter(|(regular_at, _)| *regular_at < at)
                        .or(Some((at, suffix.len())));
                }
                return regular.filter(|(regular_at, _)| *regular_at < at);
            }
            if !flush
                && self
                    .invoke_boundary
                    .as_ref()
                    .is_some_and(|boundary| boundary.holdback(suffix) == suffix.len())
            {
                return regular.filter(|(regular_at, _)| *regular_at < at);
            }
            self.reset_invoke_candidate();
            cursor = at + invoke_len;
        }
        regular
    }

    /// Strip the reasoning markers wrapping the JSON payload. Once visible
    /// output starts every later byte is JSON data, so native-looking strings
    /// inside argument values stay literal.
    pub(super) fn drain(&mut self, flush: bool) -> Vec<UnifiedParserEvent> {
        // The literal markers this family's reasoning channel contributes. For a
        // marker pair that is the opener and the closer; for a header-routed
        // channel it is the fixed framing only, because the recipient inside a
        // header is data and cannot compete for a terminator.
        let reasoning_markers = self.reasoning.competitors();
        // Hoisted with it: this was rebuilt on every pass of the loop below, so a
        // stream driven one character at a time allocated a marker list per chunk.
        // Neither set can change while a single drain runs.
        let close_markers = self.reasoning.close_markers();
        let mut output = Vec::new();

        loop {
            if self.mode == GuidedMode::Reasoning {
                // Keep a partial channel header intact until its body marker arrives;
                // otherwise control stripping releases role/channel text as reasoning.
                if self.reasoning.header_pending(&self.input, flush) {
                    break;
                }
                let control = self.prose.classify(
                    &self.input,
                    reasoning_markers
                        .iter()
                        .copied()
                        .chain(self.grammar.control_markers.iter().map(String::as_str)),
                    flush,
                    |text, at, flush| guided_prose_invoke_span(&self.grammar, text, at, flush),
                );
                let (length, waiting, unmatched) = match control {
                    ProseControl::Literal(length) => (length, false, false),
                    ProseControl::Pending(at) => (at, true, false),
                    ProseControl::Unmatched(at) => (at, false, true),
                    ProseControl::Ordinary => (0, false, false),
                };
                if length > 0 {
                    let text = self.input[..length].to_owned();
                    self.consume_input_prefix(length);
                    self.prose.consume(&text);
                    // Quoted controls bypass filtering, but pending ordinary
                    // text must be committed before the quoted span.
                    self.finish_reasoning_text(&mut output, "");
                    push_run(&mut output, Kind::Reasoning, &text);
                }
                if waiting {
                    break;
                }
                if unmatched {
                    self.prose.clear();
                } else if length > 0 {
                    continue;
                }
            }
            match self.mode {
                GuidedMode::VisibleOnly => {
                    self.json.push_str(&self.input);
                    self.input.clear();
                    break;
                }
                GuidedMode::OutsideReasoning => {
                    // A complete native header at the payload boundary is
                    // authoritative format evidence. An unfinished header can
                    // still introduce guided JSON, so wait for its terminator.
                    // Handing off before the body preserves argument streaming
                    // and literal marker ownership. Once JSON starts, or while
                    // inside reasoning/quoted prose, native-looking strings remain
                    // data and cannot select this fallback. A turn whose prompt
                    // already opened visible content keeps the shared contract:
                    // native markup there is owned by its invocation and stripped,
                    // and only a following guided payload dispatches.
                    if let Some(wrapper) = self.native_tool_fallback
                        && self.reasoning_enabled
                        && !self.payload_emitted
                        && !self.content_routed
                        && self.json.trim().is_empty()
                        && !self.prose.has_active_quote()
                    {
                        let mut start = self.input.len() - self.input.trim_start().len();
                        if !flush && wrapper.starts_with(&self.input[start..]) {
                            break;
                        }
                        if self.input[start..].starts_with(wrapper) {
                            start += wrapper.len();
                            start +=
                                self.input[start..].len() - self.input[start..].trim_start().len();
                        }
                        let input = std::mem::take(&mut self.input);
                        let prefix = self.invoke_prefix_append(
                            &input[start..],
                            start,
                            GuidedInvokePrefixContext {
                                outside_reasoning: true,
                                payload_is_empty: true,
                                followed_by_competing_marker: false,
                            },
                        );
                        self.input = input;
                        match prefix {
                            Some(GuidedInvokePrefix::NativeBody) => {
                                self.consume_input_prefix(start);
                                self.native_handoff = true;
                                break;
                            }
                            Some(GuidedInvokePrefix::Pending) if !flush => break,
                            _ => {}
                        }
                    }
                    let native_envelope_owns_payload = self.native_envelope_owns_json_prefix();
                    // PAYLOAD FIRST. Once the run has opened a JSON value we are inside
                    // the payload, and a `<think>` from there on is ARGUMENT DATA, not a
                    // channel marker (`I7`). Searching for the opener before this check
                    // meant a whole-input push found the `<think>` embedded in an
                    // argument string, split the payload into text/reasoning/text and
                    // dropped the call — while the same bytes arriving in small chunks
                    // latched here first and parsed correctly. Same input, two answers,
                    // decided by chunking (`I6`).
                    if self.reasoning_enabled
                        && !self.content_routed
                        && !self.payload_emitted
                        && !native_envelope_owns_payload
                        && (json_payload_started(&self.json)
                            || (self.json.trim().is_empty() && json_payload_started(&self.input)))
                    {
                        self.mode = GuidedMode::VisibleOnly;
                        continue;
                    }

                    if !self.answer_only()
                        && (self.invalid_payload != InvalidGuidedPayloadPolicy::Reject
                            || !self.input.is_empty())
                        && !json_payload_started(&self.json)
                        && (!json_payload_started(&self.input) || self.prose.has_active_quote())
                    {
                        // A family with multi-token channel headers can reserve a
                        // partial header before generic marker stripping consumes
                        // its framing and releases the intervening role/channel text.
                        if self.reasoning.header_pending(&self.input, flush) {
                            break;
                        }
                        if !self.reasoning_enabled
                            && !self.json.is_empty()
                            && self.invalid_payload != InvalidGuidedPayloadPolicy::Reject
                        {
                            let mut input = std::mem::take(&mut self.json);
                            input.push_str(&self.input);
                            self.input = input;
                        }
                        let control = Self::classify_visible_prose(
                            &mut self.prose,
                            &self.input,
                            &reasoning_markers,
                            &self.grammar,
                            flush,
                        );
                        let (length, waiting, unmatched) = match control {
                            ProseControl::Literal(length) => (length, false, false),
                            ProseControl::Pending(at) => (at, true, false),
                            ProseControl::Unmatched(at) => (at, false, true),
                            ProseControl::Ordinary => (0, false, false),
                        };
                        if length > 0 {
                            let text = self.input[..length].to_owned();
                            self.consume_input_prefix(length);
                            self.prose.consume(&text);
                            if self.reasoning_enabled {
                                self.json.push_str(&text);
                            } else if self.invalid_payload == InvalidGuidedPayloadPolicy::Reject {
                                self.response_prefill_prose.push_str(&text);
                            } else {
                                push_run(&mut output, Kind::Text, &text);
                                self.response_prefill_text_emitted = true;
                            }
                            self.response_prefill_probe.reset();
                        }
                        if waiting {
                            break;
                        }
                        if unmatched {
                            self.prose.clear();
                        } else if length > 0 {
                            continue;
                        }
                    }

                    // Response means the prompt already opened visible content, so
                    // reasoning markers are literal prose.  Keep that prose out of
                    // the payload buffer even when the guided JSON follows in the
                    // same chunk; otherwise the literal prefix makes the array no
                    // longer look like a payload and the call is emitted as text.
                    // Whitespace stays buffered because it may still be the leading
                    // structural whitespace of a payload split across chunks.
                    if !self.reasoning_enabled && !self.payload_emitted {
                        if self.reasoning.preserves_response_markers() {
                            if self.response_prefill_after_marker && self.json.is_empty() {
                                let leading = self.input.len() - self.input.trim_start().len();
                                if leading > 0 {
                                    self.input.drain(..leading);
                                    self.response_prefill_probe.reset();
                                    self.reset_invoke_candidate();
                                }
                                if self.input.is_empty() && !flush {
                                    break;
                                }
                                self.response_prefill_after_marker = false;
                            }
                            // Resolve native ownership before the JSON probe can select
                            // an object or array belonging to a native tool message.
                            if (!flush || self.json.is_empty())
                                && (self.invoke_boundary.is_some()
                                    || self.grammar.has_prefix_invoke_start()
                                    || self.grammar.native_body_start.is_some())
                            {
                                let mut input = std::mem::take(&mut self.json);
                                input.push_str(&self.input);
                                let (marker, pending) =
                                    self.response_control_before_json(&input, flush);
                                self.input = input;
                                if let Some((at, len)) = marker {
                                    if !self.consume_response_control(at, len, flush, &mut output) {
                                        break;
                                    }
                                    continue;
                                }
                                if pending {
                                    break;
                                }
                            }
                        } else if self
                            .invoke_boundary
                            .as_ref()
                            .is_some_and(|boundary| boundary.owns_guided_prefix())
                        {
                            if !flush || self.json.is_empty() {
                                let mut input = std::mem::take(&mut self.json);
                                input.push_str(&self.input);
                                let (marker, pending) =
                                    self.response_control_before_json(&input, flush);
                                self.input = input;
                                if let Some((at, len)) = marker {
                                    if !self.consume_response_control(at, len, flush, &mut output) {
                                        break;
                                    }
                                    continue;
                                }
                                if pending {
                                    break;
                                }
                            }
                        } else {
                            // Native parameter values can themselves be valid guided
                            // JSON. Resolve their envelope before the response probe
                            // is allowed to select a payload from those bytes.
                            if self.invoke_boundary.is_none()
                                && (self.grammar.has_prefix_invoke_start()
                                    || self.grammar.native_body_start.is_some())
                                && (!flush || self.json.is_empty())
                            {
                                if !self.json.is_empty() {
                                    let mut input = std::mem::take(&mut self.json);
                                    input.push_str(&self.input);
                                    self.input = input;
                                }
                                if let Some((at, invoke_start)) =
                                    self.grammar.find_invoke_start(&self.input)
                                    && self
                                        .input
                                        .find(['{', '['])
                                        .is_none_or(|payload| at < payload)
                                    && self.native_header.append(
                                        &self.input[at..],
                                        invoke_start,
                                        at,
                                        self.grammar
                                            .native_body_start
                                            .as_ref()
                                            .map(|(marker, _)| marker.as_str()),
                                    ) == Some(true)
                                {
                                    self.native_header.begin_body(
                                        &[],
                                        self.grammar
                                            .native_body_start
                                            .as_ref()
                                            .is_some_and(|(_, json)| *json),
                                    );
                                    if let Some(len) = self.native_header.body_end(
                                        &self.input[at..],
                                        &self.grammar.invoke_end,
                                        flush,
                                    ) {
                                        if !self.consume_response_control(
                                            at,
                                            len,
                                            flush,
                                            &mut output,
                                        ) {
                                            break;
                                        }
                                        continue;
                                    }
                                    self.native_header.holdback_len = self.input.len() - at;
                                    break;
                                }
                            }
                        }
                        // A positional-token envelope keeps its markers literal in a
                        // prefilled response, so the marker scan above never owns a
                        // tool-routed header here, and the generic header scan cannot:
                        // its header ends at a channel token, not at `>`, and its body
                        // is native markup. Only the envelope's own resolver knows where
                        // that message ends, so it strips the native call WHOLE before
                        // the probe may read an argument value as the payload.
                        if self.reasoning.is_envelope() && (!flush || self.json.is_empty()) {
                            if !self.json.is_empty() {
                                let mut input = std::mem::take(&mut self.json);
                                input.push_str(&self.input);
                                self.input = input;
                            }
                            let state = self.channel_state();
                            let payload = self.input.find(['{', '[']);
                            if let Some((at, len)) = self
                                .reasoning
                                .find_stray(&self.input, flush, state)
                                .filter(|(at, _)| payload.is_none_or(|payload| *at < payload))
                            {
                                if !self.consume_response_control(at, len, flush, &mut output) {
                                    break;
                                }
                                continue;
                            }
                            // A header or native body still arriving owns the tail,
                            // including any payload-shaped bytes inside it: wait.
                            if !flush {
                                let held = self.reasoning.holdback(&self.input, state);
                                if held > 0
                                    && payload
                                        .is_none_or(|payload| self.input.len() - held <= payload)
                                {
                                    break;
                                }
                            }
                        }
                        if self.reasoning.preserves_response_markers()
                            && self.invalid_payload != InvalidGuidedPayloadPolicy::Reject
                        {
                            let mut combined = std::mem::take(&mut self.json);
                            combined.push_str(&self.input);
                            self.input.clear();
                            let mut streamed_payload = Vec::new();
                            let search = self.response_payload(&combined, &mut streamed_payload);
                            if let ResponsePayloadSearch::ProsePrefix(end) = search {
                                self.push_response_prose(&mut output, &combined[..end]);
                                self.response_prefill_probe.reset();
                                self.reset_invoke_candidate();
                                self.input = combined[end..].to_string();
                                continue;
                            }
                            if let ResponsePayloadSearch::Payload(payload) = search {
                                self.push_response_prose(&mut output, &combined[..payload.start]);
                                output.extend(streamed_payload);
                                self.response_prefill_probe.reset();
                                self.json = combined[payload.start..].to_string();
                                self.mode = GuidedMode::VisibleOnly;
                                continue;
                            }
                            let safe_len = self.response_prefill_probe.safe_prefix_len(&combined);
                            let safe_len = if flush {
                                safe_len
                            } else {
                                safe_len.saturating_sub(
                                    self.response_prefix_holdback(&combined[..safe_len], flush),
                                )
                            };
                            if safe_len > 0 {
                                self.push_response_prose(&mut output, &combined[..safe_len]);
                                self.response_prefill_probe.discard_prefix(safe_len);
                                self.discard_invoke_candidate_prefix(
                                    safe_len,
                                    combined[..safe_len].chars().next_back(),
                                );
                            }
                            self.input = combined[safe_len..].to_string();
                            break;
                        }
                        let reject_buffering = self.invalid_payload
                            == InvalidGuidedPayloadPolicy::Reject
                            && self.json.is_empty();
                        let mut payload = None;
                        let mut non_call_prefix = false;
                        if reject_buffering {
                            while let Some(candidate) =
                                self.response_prefill_probe.next_complete_value(&self.input)
                            {
                                let input = std::mem::take(&mut self.input);
                                let native_owned =
                                    self.native_owns_response_value(&input, candidate.start);
                                self.input = input;
                                if native_owned {
                                    continue;
                                }
                                if self.is_guided_payload(&self.input[candidate.clone()]) {
                                    payload = Some(candidate);
                                    break;
                                }
                                if self
                                    .response_native_body(&self.input, candidate.start)
                                    .is_some()
                                {
                                    continue;
                                }
                                payload = Some(candidate.end..candidate.end);
                                non_call_prefix = true;
                                break;
                            }
                            if payload.is_none() {
                                // Reject is transactional: response prose cannot be
                                // committed until the later guided payload has passed
                                // shape validation. Keep this live buffer in place so
                                // character-sized pushes do not copy it or rescan it.
                                if flush {
                                    self.json = std::mem::take(&mut self.input);
                                    self.reset_invoke_candidate();
                                }
                                break;
                            }
                        }
                        let mut combined = if reject_buffering {
                            std::mem::take(&mut self.input)
                        } else {
                            let mut combined = std::mem::take(&mut self.json);
                            combined.push_str(&self.input);
                            self.input.clear();
                            combined
                        };
                        let mut streamed_payload = Vec::new();
                        if !reject_buffering {
                            match self.response_payload(&combined, &mut streamed_payload) {
                                ResponsePayloadSearch::Payload(candidate) => {
                                    payload = Some(candidate)
                                }
                                ResponsePayloadSearch::ProsePrefix(end) => {
                                    payload = Some(end..end);
                                    non_call_prefix = true;
                                }
                                ResponsePayloadSearch::Pending => {}
                            }
                        }
                        let Some(payload) = payload else {
                            if self.invalid_payload == InvalidGuidedPayloadPolicy::Reject {
                                if flush {
                                    self.json = combined;
                                } else {
                                    self.input = combined;
                                }
                                break;
                            }
                            if self.response_prefill_after_marker {
                                let leading = combined.len() - combined.trim_start().len();
                                if leading > 0 {
                                    self.response_prefill_probe.discard_prefix(leading);
                                    self.discard_invoke_candidate_prefix(
                                        leading,
                                        combined[..leading].chars().next_back(),
                                    );
                                    combined = combined[leading..].to_string();
                                }
                                if combined.trim().is_empty() {
                                    self.input = combined;
                                    break;
                                }
                                self.response_prefill_after_marker = false;
                            }
                            let safe_len = self.response_prefill_probe.safe_prefix_len(&combined);
                            let keep = self.response_prefix_holdback(&combined[..safe_len], flush);
                            let response_marker =
                                self.reasoning.response_marker_at(&combined[..safe_len]);
                            let control_marker = self
                                .control_marker_at(
                                    &combined,
                                    self.input_previous,
                                    Some(combined[..safe_len].find(['{', '[']).unwrap_or(safe_len)),
                                    &[],
                                    flush,
                                )
                                .filter(|(at, _)| *at < safe_len);
                            let response_marker = response_marker
                                .into_iter()
                                .chain(control_marker)
                                .min_by_key(|(at, _)| *at);
                            let visible_end = response_marker.map_or(safe_len, |(at, _)| at);
                            let visible_len = visible_end.saturating_sub(keep);
                            if let Some((marker_at, marker_len)) = response_marker
                                && marker_at <= visible_end
                            {
                                self.push_response_prose(&mut output, &combined[..marker_at]);
                                self.stripped_markup = true;
                                self.response_prefill_after_marker = true;
                                let consumed = marker_at + marker_len;
                                self.prose.consume_control(
                                    &combined[..consumed],
                                    self.grammar.invoke_start_for(&combined[..consumed]),
                                );
                                if consumed > safe_len {
                                    // Native syntax consumed the JSON candidate's
                                    // opener; its lexical state no longer owns the tail.
                                    self.response_prefill_probe.reset();
                                } else {
                                    self.response_prefill_probe.discard_prefix(consumed);
                                }
                                self.discard_invoke_candidate_prefix(
                                    consumed,
                                    combined[..consumed].chars().next_back(),
                                );
                                self.json = combined[consumed..].to_string();
                                self.reset_invoke_candidate();
                                continue;
                            }
                            if visible_len == 0
                                || (combined[..visible_len].trim().is_empty()
                                    && !self.response_prefill_text_emitted)
                            {
                                self.json = combined;
                            } else {
                                let visible = &combined[..visible_len];
                                if self.response_prefill_after_marker {
                                    let leading = visible.len() - visible.trim_start().len();
                                    if leading > 0 {
                                        self.response_prefill_probe.discard_prefix(leading);
                                        self.discard_invoke_candidate_prefix(
                                            leading,
                                            combined[..leading].chars().next_back(),
                                        );
                                        self.input = combined[leading..].to_string();
                                        continue;
                                    }
                                    self.response_prefill_after_marker = false;
                                }
                                // The family may have retained an undecided invocation
                                // while classifying the visible prefix above. It is not
                                // prose merely because no consumable marker exists yet.
                                let visible_len = if flush {
                                    visible_len
                                } else {
                                    visible_len.min(
                                        self.invoke_holdback_start(&combined)
                                            .unwrap_or(visible_len),
                                    )
                                };
                                if !self.response_prefill_text_emitted
                                    && combined[..visible_len].trim().is_empty()
                                {
                                    self.input = combined;
                                    break;
                                }
                                self.push_response_prose(&mut output, &combined[..visible_len]);
                                self.response_prefill_probe.discard_prefix(visible_len);
                                self.discard_invoke_candidate_prefix(
                                    visible_len,
                                    combined[..visible_len].chars().next_back(),
                                );
                                self.input = combined[visible_len..].to_string();
                                self.reset_invoke_candidate_if_input_empty();
                            }
                            break;
                        };
                        if !non_call_prefix && !self.response_prefill_prose.is_empty() {
                            let prefix = std::mem::take(&mut self.response_prefill_prose);
                            push_run(&mut output, Kind::Text, &prefix);
                            self.response_prefill_text_emitted = true;
                        }
                        if payload.start > 0 && !self.response_prefill_text_emitted {
                            let prefix = &combined[..payload.start];
                            if prefix.trim().is_empty() {
                                output.extend(streamed_payload);
                                self.response_prefill_probe.reset();
                                self.json = combined[payload.start..].to_string();
                                self.mode = GuidedMode::VisibleOnly;
                                continue;
                            }
                        }
                        let mut prefix_output = Vec::new();
                        let mut prefix_at = 0;
                        while prefix_at < payload.start {
                            if self.response_prefill_after_marker {
                                while prefix_at < payload.start {
                                    let ch = combined[prefix_at..]
                                        .chars()
                                        .next()
                                        .expect("prefix_at is before the payload");
                                    if !ch.is_whitespace() {
                                        break;
                                    }
                                    prefix_at += ch.len_utf8();
                                }
                                self.response_prefill_after_marker = false;
                                if prefix_at == payload.start {
                                    break;
                                }
                            }
                            let prefix = &combined[prefix_at..payload.start];
                            match Self::classify_visible_prose(
                                &mut self.prose,
                                prefix,
                                &reasoning_markers,
                                &self.grammar,
                                true,
                            ) {
                                ProseControl::Literal(length) if length > 0 => {
                                    let text = &prefix[..length];
                                    self.prose.consume(text);
                                    push_run(&mut prefix_output, Kind::Text, text);
                                    self.response_prefill_text_emitted = true;
                                    prefix_at += length;
                                    continue;
                                }
                                ProseControl::Unmatched(_) => self.prose.clear(),
                                _ => {}
                            }
                            let marker = self
                                .control_marker_at(
                                    // Include the opening JSON delimiter as boundary
                                    // evidence, exactly as when it arrives alone in a
                                    // streamed chunk. It is never part of the prefix.
                                    &combined[prefix_at..(payload.start + 1).min(combined.len())],
                                    combined[..prefix_at]
                                        .chars()
                                        .next_back()
                                        .or(self.input_previous),
                                    Some(prefix.find(['{', '[']).unwrap_or(prefix.len())),
                                    &[],
                                    // The probe already found a complete guided value after
                                    // this prefix, so the prefix-form header cannot grow into
                                    // a native invoke. Let the shared marker owner consume its
                                    // complete header even when the current push is not EOF.
                                    true,
                                )
                                .map(|(at, len)| (at, len.min(prefix.len() - at)));
                            let marker = marker
                                .into_iter()
                                .chain(self.reasoning.response_marker_at(prefix))
                                .min_by_key(|(at, _)| *at);
                            let Some((marker_at, marker_len)) = marker else {
                                let text = &combined[prefix_at..payload.start];
                                if self.response_prefill_text_emitted || !text.trim().is_empty() {
                                    self.push_response_prose(&mut prefix_output, text);
                                    self.response_prefill_text_emitted = true;
                                }
                                break;
                            };
                            let text_end = prefix_at + marker_at;
                            let text = &combined[prefix_at..text_end];
                            if self.response_prefill_text_emitted || !text.trim().is_empty() {
                                self.push_response_prose(&mut prefix_output, text);
                                self.response_prefill_text_emitted = true;
                            }
                            self.stripped_markup = true;
                            self.prose.consume_control(
                                &combined[prefix_at..text_end + marker_len],
                                self.grammar
                                    .invoke_start_for(&combined[prefix_at..text_end + marker_len]),
                            );
                            prefix_at = text_end + marker_len;
                            self.reset_invoke_candidate();
                            self.response_prefill_after_marker = true;
                        }
                        if non_call_prefix {
                            if self.invalid_payload == InvalidGuidedPayloadPolicy::Reject {
                                for event in prefix_output {
                                    if let UnifiedParserEvent::Text(text) = event {
                                        self.response_prefill_prose.push_str(&text);
                                    }
                                }
                            } else {
                                output.extend(prefix_output);
                            }
                            self.response_prefill_probe.reset();
                            self.reset_invoke_candidate();
                            self.input = combined[payload.start..].to_string();
                            self.json.clear();
                            continue;
                        }
                        output.extend(prefix_output);
                        output.extend(streamed_payload);
                        self.response_prefill_probe.reset();
                        self.json = combined[payload.start..].to_string();
                        self.mode = GuidedMode::VisibleOnly;
                        continue;
                    }

                    // A reasoning opener ANYWHERE ahead means the thought has not
                    // started yet and whatever precedes it is ordinary visible text —
                    // not the beginning of the JSON payload. Requiring a
                    // whitespace-only prefix here meant a turn that said anything
                    // before it began thinking (`content_then_reason`, the shape
                    // `UNIFIED.11-content_then_reason_then_tool` and historical `11-7` pin natively) fell through to the payload
                    // buffer, latched VisibleOnly, and then surfaced the markers AND
                    // the model's private thinking to the user as the answer, with the
                    // call never emitted.
                    // Whichever marker comes FIRST wins — position is the ONLY
                    // precedence rule. Deciding by which branch was written first is
                    // what let an orphan closer ahead of a real thought ride out as
                    // text, and an opener beside a stripped closer survive into the
                    // payload. One set from the scanner covers both lookup and the
                    // holdback below, so the two cannot drift apart again.
                    let scan_reasoning = self.reasoning_enabled
                        && (!self.content_routed || !self.reasoning.preserves_response_markers());
                    // ENVELOPE OWNERSHIP FIRST. A header still arriving (or a complete
                    // tool header whose native body is) owns every byte from its first
                    // one, and nothing inside that run — a fixed marker, a header-shaped
                    // run quoted in a parameter value — is yet anything. Consuming one
                    // here released the lead in front of it as text and left the rest of
                    // the header to leak piecemeal; the holdback below retains the same
                    // run, so the two must agree. The envelope's own hooks resolve
                    // ownership over the same bytes (`envelope_resolve`); this filter is
                    // the shared owner's guarantee that EVERY candidate kind honours it.
                    let envelope_pending_at =
                        self.reasoning
                            .pending_from(&self.input, flush, self.channel_state());
                    let unowned = |at: usize| at < envelope_pending_at;
                    let open = scan_reasoning
                        .then(|| self.find_reasoning_open(flush))
                        .flatten()
                        .filter(|(at, _)| unowned(*at));
                    // Position only: an opener still waiting on its label or its
                    // recipient is not YET an opener, but it already proves the
                    // bytes ahead of it are visible text rather than payload.
                    let open_at = scan_reasoning
                        .then(|| self.find_reasoning_open(true))
                        .flatten()
                        .map(|(at, _)| at)
                        .filter(|at| unowned(*at));
                    let payload_start = self.input.find(['{', '[']);
                    let input = std::mem::take(&mut self.input);
                    let marker = self.control_marker_at(
                        &input,
                        self.input_previous,
                        // Nor past the start of the payload itself.
                        payload_start,
                        // A thought marker ahead also ends the header: a stray
                        // `<function=` must not borrow the `>` from `<think>` and
                        // swallow the thought — that put private reasoning in the
                        // user's answer.
                        &reasoning_markers,
                        flush,
                    );
                    self.input = input;
                    if marker.is_none()
                        && self.native_header.native == Some(true)
                        && self.native_header.holdback_len > 0
                    {
                        break;
                    }
                    let owned_len = if self.grammar.has_markup_invoke_start()
                        || self
                            .invoke_boundary
                            .as_ref()
                            .is_some_and(|boundary| boundary.owns_guided_prefix())
                    {
                        self.invoke_candidate
                            .len
                            .max(self.native_header.holdback_len)
                    } else {
                        0
                    };
                    let pending_at = self.input.len().saturating_sub(owned_len);
                    let owns = |at: usize| owned_len > 0 && at > pending_at;
                    let open = open.filter(|(at, _)| !owns(*at));
                    let open_at = open_at.filter(|at| !owns(*at));
                    let stray_close = marker
                        .filter(|(at, _)| unowned(*at))
                        .into_iter()
                        .chain(
                            self.reasoning_enabled
                                .then(|| self.find_reasoning_close(flush))
                                .flatten()
                                .filter(|(at, _)| unowned(*at)),
                        )
                        // A TURN-END marker closes the visible message it ends, the
                        // same way the closer above ends a thought. Only the closer was
                        // consulted, so a `final` body's own terminator reached the
                        // user as text while its sibling `end` was stripped.
                        .chain(
                            self.reasoning_enabled
                                .then(|| {
                                    self.reasoning.find_turn_end(
                                        &self.input,
                                        flush,
                                        self.channel_state(),
                                    )
                                })
                                .flatten()
                                .filter(|(at, _)| unowned(*at)),
                        )
                        .chain(
                            self.reasoning
                                .find_stray(&self.input, flush, self.channel_state())
                                .filter(|(at, _)| unowned(*at)),
                        )
                        .chain(
                            self.reasoning
                                .find_transition(&self.input, flush, self.channel_state())
                                .filter(|(at, _)| unowned(*at)),
                        )
                        // The invoke CLOSER, once the payload is out. It is deliberately
                        // not a standalone control marker — listing it there makes it
                        // bound the opener's own terminator search, which cut a native
                        // invoke at its header and leaked the parameter body. But a
                        // wrapper whose opener was stripped before a guided payload
                        // still has its closer trailing behind the call, and that reached
                        // the user as visible text. Stripped HERE, after the payload,
                        // where it can no longer bound anything.
                        .chain(
                            self.payload_emitted
                                .then(|| {
                                    self.input
                                        .find(&self.grammar.invoke_end)
                                        .map(|at| (at, self.grammar.invoke_end.len()))
                                })
                                .flatten(),
                        )
                        .filter(|(at, _)| !owns(*at))
                        // Consume a resolved header before its shorter framing marker.
                        .min_by_key(|(at, len)| (*at, std::cmp::Reverse(*len)));
                    let close_at = stray_close.map(|(at, _)| at);
                    let closer_first = matches!((open_at, close_at), (Some(o), Some(c)) if c < o)
                        || (open_at.is_none() && close_at.is_some());

                    if !closer_first && let Some((at, open_len)) = open {
                        // Whatever was buffered as "payload so far", plus this prefix,
                        // was visible text after all — a thought is opening behind it.
                        let mut pending = std::mem::take(&mut self.json);
                        pending.push_str(&self.input[..at]);
                        if pending.trim().is_empty() {
                            if !self.payload_emitted && !self.content_routed {
                                self.json = pending;
                            }
                        } else {
                            self.push_visible_text(&mut output, &pending);
                            if self.payload_emitted {
                                self.post_payload_text_started = true;
                            }
                        }
                        self.note_consumed(at, open_len);
                        self.consume_input_prefix(at + open_len);
                        self.reset_invoke_candidate();
                        self.mode = GuidedMode::Reasoning;
                        self.prose.clear();
                        self.accept_redundant_reasoning_start = false;
                        continue;
                    }

                    // An orphan closer with no opener before it is malformed markup,
                    // stripped wherever it appears — the same rule the native scanner's
                    // orphan handler applies. Decide on the COMBINATION of what is
                    // already buffered and this prefix, as the opener branch does:
                    // judging the current prefix alone left prose buffered by an
                    // EARLIER chunk glued to the JSON that followed, losing the call.
                    if let Some((at, close_len)) = stray_close {
                        let mut pending = std::mem::take(&mut self.json);
                        pending.push_str(&self.input[..at]);
                        if pending.trim().is_empty() {
                            if !self.payload_emitted && !self.content_routed {
                                self.json = pending;
                            }
                        } else {
                            self.push_visible_text(&mut output, &pending);
                            if self.payload_emitted {
                                self.post_payload_text_started = true;
                            }
                        }
                        self.stripped_markup = true;
                        self.note_message_boundary(at, close_len, &mut output);
                        self.note_consumed(at, close_len);
                        self.note_content_transition(at, close_len);
                        self.prose.consume_control(
                            &self.input[..at + close_len],
                            self.grammar.invoke_start_for(&self.input[..at + close_len]),
                        );
                        self.consume_input_prefix(at + close_len);
                        self.reset_invoke_candidate();
                        // A competing marker was stripped while the native-looking
                        // candidate stayed buffered. It is not a candidate discard,
                        // so keep its boundary progress for the next drain.
                        continue;
                    }

                    let keep = if flush {
                        0
                    } else {
                        // Same set as the lookup above, plus a complete prefix-form
                        // marker awaiting its `>`. This was `[start, end]` only, so a
                        // control marker split across a boundary went into the payload
                        // and was lost exactly like a whole one.
                        let held = if self.reasoning_enabled {
                            &reasoning_markers[..]
                        } else {
                            &[]
                        };
                        let start_label = self
                            .start_label()
                            .map(|(start, label)| (start.to_owned(), label.to_owned()));
                        guided_holdback_len_for_grammar(
                            &self.input,
                            held,
                            &self.grammar.control_markers,
                            &self.grammar,
                            start_label
                                .as_ref()
                                .map(|(start, label)| (start.as_str(), label.as_str())),
                            self.invoke_boundary
                                .as_ref()
                                .is_some_and(|boundary| boundary.owns_guided_prefix()),
                            flush,
                        )
                        .max(self.invoke_holdback_len(&self.input))
                        .max(if self.reasoning_enabled {
                            self.reasoning.holdback(&self.input, self.channel_state())
                        } else if self.payload_emitted {
                            // Response-prefilled turns do not interpret a later
                            // marker as a reasoning transition, but their visible
                            // text still needs complete marker bytes for the shared
                            // normalizer to strip them across chunk boundaries.
                            self.reasoning.holdback(&self.input, self.channel_state())
                        } else {
                            0
                        })
                        // Same set as the strip above: a split closer must not go out
                        // half-way any more than a whole one may go out at all.
                        .max(if self.payload_emitted {
                            marker_prefix_suffix_len(
                                &self.input,
                                std::iter::once(self.grammar.invoke_end.as_str()),
                            )
                        } else {
                            0
                        })
                        .max(if self.payload_emitted {
                            // A response prefill may resume with arbitrary prose after
                            // a call. Retain an unfinished family framing marker there
                            // so the visible-text normalizer receives it atomically.
                            let mut marker_keep = marker_prefix_suffix_len(
                                &self.input,
                                self.reasoning
                                    .competitors()
                                    .into_iter()
                                    .chain(self.reasoning.close_markers()),
                            );
                            if !self.reasoning_enabled
                                && let Some(at) = self.input.rfind("to=")
                            {
                                marker_keep = marker_keep.max(self.input.len() - at);
                            }
                            marker_keep
                        } else {
                            0
                        })
                    };
                    let visible_len = self.input.len().saturating_sub(keep);
                    if visible_len > 0 {
                        if !self.payload_emitted {
                            self.prose.consume_recovery(
                                &self.input[..visible_len],
                                self.grammar.invoke_start_for(&self.input[..visible_len]),
                            );
                        }
                        if self.payload_emitted
                            && !self.post_payload_text_started
                            && self.input[..visible_len].trim().is_empty()
                        {
                            if !flush {
                                break;
                            }
                            if self.named_tool.is_some() {
                                output.push(UnifiedParserEvent::ToolCall(ToolCallDelta {
                                    tool_index: 0,
                                    name: None,
                                    arguments: self.input[..visible_len].to_string(),
                                    complete: false,
                                }));
                            }
                        } else if self.answer_only() {
                            let visible = self.input[..visible_len].to_string();
                            self.push_visible_text(&mut output, &visible);
                            self.post_payload_text_started = true;
                        } else if !self.reasoning_enabled && self.json.trim().is_empty() {
                            let mut visible = std::mem::take(&mut self.json);
                            visible.push_str(&self.input[..visible_len]);
                            if visible.trim().is_empty() {
                                self.json = visible;
                            } else {
                                self.push_visible_text(&mut output, &visible);
                            }
                        } else {
                            self.json.push_str(&self.input[..visible_len]);
                        }
                        self.consume_input_prefix(visible_len);
                        self.reset_invoke_candidate_if_input_empty();
                        // Latch onto the payload only once it actually LOOKS like
                        // one. Guided decoding constrains the call to bare JSON, so a
                        // run that has not opened a value is prose, and a thought may
                        // still follow it in a later chunk. Latching on any
                        // non-whitespace byte is what let prose arriving in its own
                        // chunk swallow the thought that came after it.
                        if !self.content_routed && json_payload_started(&self.json) {
                            self.mode = GuidedMode::VisibleOnly;
                            continue;
                        }
                    }
                    if flush && !self.input.is_empty() {
                        if self.answer_only() {
                            let visible = std::mem::take(&mut self.input);
                            self.push_visible_text(&mut output, &visible);
                            self.post_payload_text_started = true;
                        } else {
                            self.json.push_str(&self.input);
                        }
                        self.input.clear();
                        self.reset_invoke_candidate();
                    }
                    break;
                }
                GuidedMode::Reasoning => {
                    if self.accept_redundant_reasoning_start {
                        let non_whitespace = self.input.trim_start();
                        let leading = self.input.len() - non_whitespace.len();
                        if let Some(open_len) = self.opener_len_at(leading, flush) {
                            let reasoning = self.input[..leading].to_string();
                            self.push_reasoning_text(&mut output, &reasoning);
                            self.note_consumed(leading, open_len);
                            self.consume_input_prefix(leading + open_len);
                            self.reset_invoke_candidate();
                            self.accept_redundant_reasoning_start = false;
                            continue;
                        }
                        if !flush
                            && self
                                .reasoning
                                .open_pending(non_whitespace, self.redundant_opener_state())
                        {
                            let reasoning = self.input[..leading].to_string();
                            self.push_reasoning_text(&mut output, &reasoning);
                            self.consume_input_prefix(leading);
                            self.reset_invoke_candidate();
                            break;
                        }
                        self.accept_redundant_reasoning_start = false;
                    }

                    // The closer ends the span; anything else in the stray set is
                    // malformed markup to strip, exactly as the native scanner does
                    // (the native path's `stray_in_reasoning`, which this deliberately
                    // does NOT share — see its doc). Guided decoding constrains the TOOL
                    // payload, not the reasoning channel, so the model can still
                    // emit a duplicate opener or a stray tool close inside a thought
                    // — and being inside a thought must not turn markup into content
                    // (`I3`). Taking whichever lands first keeps the two request
                    // modes byte-identical on the same reasoning bytes.
                    // Three ways an open thought can end, in the same precedence the
                    // native scanner uses: its own closer; a TOOL OPENER, which
                    // terminates the span without being consumed because tool
                    // structure dominates reasoning; or a stray, which is stripped
                    // and leaves the span open.
                    // Two ways this thought can END: its own terminator, or the model
                    // ROUTING to another channel. For a marker-pair family only the
                    // first exists; for a header-routed one a `to=user` header is a
                    // channel transition, and treating it as removable markup folded
                    // the model's visible answer into its private thinking — the user
                    // read the answer as chain-of-thought and the payload behind it
                    // never reached the payload buffer.
                    // Two ways this thought can END on its own terms: its own
                    // terminator, or the model ROUTING to another channel. For a
                    // marker-pair family only the first exists; for a header-routed one
                    // a `to=user` header is a channel transition, and treating it as
                    // removable markup folded the model's visible answer into its
                    // private thinking.
                    // Same envelope-ownership precedence as the OutsideReasoning arm: a
                    // fixed marker inside a header still arriving (a framed tool header
                    // narrated mid-thought, say) is owned by that header until it
                    // resolves, and must neither close this thought nor be stripped
                    // out of it. The holdback below retains the same run.
                    let envelope_pending_at =
                        self.reasoning
                            .pending_from(&self.input, flush, self.channel_state());
                    let unowned = |at: usize| at < envelope_pending_at;
                    let ends = self
                        .find_reasoning_close(flush)
                        .filter(|(at, _)| unowned(*at))
                        .into_iter()
                        .chain(
                            self.reasoning
                                .find_transition(&self.input, flush, self.channel_state())
                                .filter(|(at, _)| unowned(*at)),
                        )
                        .min_by_key(|(at, _)| *at);

                    // Everything else that interrupts the run. Under guided decoding the
                    // reasoning channel is UNCONSTRAINED, so the model can narrate
                    // `<tool_call>` while thinking and the real call still arrives later
                    // as JSON — that markup is prose to strip, and terminating on it
                    // discarded the payload that followed.
                    //
                    // A REPEATED opener of this same channel is never a boundary: it is
                    // the missing-terminator recovery shape, and the native scan keeps
                    // one thought open across it.
                    let reopen = self
                        .find_reasoning_open(flush)
                        .filter(|(at, _)| unowned(*at));
                    let input = std::mem::take(&mut self.input);
                    let marker = self
                        .control_marker_at(
                            &input,
                            self.input_previous,
                            // A narrated invoke lives INSIDE this thought, so its
                            // terminator cannot be past the span's closer.
                            ends.map(|(at, _)| at),
                            &close_markers,
                            flush,
                        )
                        .filter(|(at, _)| unowned(*at));
                    self.input = input;
                    // A native envelope that is still waiting for its own end owns
                    // any repeated reasoning opener inside it. Treating that opener
                    // as a stray reset the envelope between chunks, so the next
                    // append released its raw header as reasoning instead of taking
                    // the same EOF recovery path as a whole input. The native scan is
                    // advanced above, so decide this only after it has seen the chunk.
                    // A family-owned guided prefix still walking a native call
                    // (Solar's envelope, whose values may hold `<|think:end|>`)
                    // owns its bytes the same way.
                    let owned_len = self
                        .invoke_candidate
                        .len
                        .max(self.native_header.holdback_len)
                        .max(self.invoke_prefix_candidate.len);
                    let marker_owns = |at: usize| {
                        marker.is_some_and(|(start, len)| start < at && at < start + len)
                    };
                    let ends = ends.filter(|(at, _)| {
                        !marker_owns(*at)
                            && !(((marker.is_none() && self.invoke_boundary.is_some())
                                || self.native_header.body_pending
                                || self.native_header.trailing_whitespace_pending)
                                && owned_len > 0
                                && *at >= self.input.len().saturating_sub(owned_len))
                    });
                    let reopen = reopen.filter(|(at, _)| {
                        !marker_owns(*at)
                            && (owned_len == 0 || *at < self.input.len().saturating_sub(owned_len))
                    });
                    let interrupt = marker
                        .into_iter()
                        .chain(
                            self.reasoning
                                .find_stray(&self.input, flush, self.channel_state())
                                .filter(|(at, _)| !marker_owns(*at) && unowned(*at)),
                        )
                        .min_by_key(|(at, _)| *at);

                    // MISSING-TERMINATOR RECOVERY. An interrupting marker that leads
                    // straight into the guided payload means the model left the
                    // reasoning channel and simply omitted the closer, so the thought
                    // ends HERE and the payload is a call. The same marker with prose
                    // behind it is narration and stays stripped, which is what
                    // `guided_json_narrated_invoke_in_reasoning` pins.
                    //
                    // "Leads into" deliberately allows a run of further control markup
                    // in between: the family's own block opener wraps the payload
                    // exactly that way, and testing for JSON IMMEDIATELY after the first
                    // marker recovered `to=NAME<|message|>[{…}]` while still dropping
                    // the call for `to=NAME<|message|><atem:function_calls>[{…}]` — and
                    // for qwen3's `<tool_call>[{…}]`, which has no routed header at all.
                    // One rule in the shared owner, so no family carries its own copy.
                    let recovers = interrupt
                        .filter(|hit| Some(*hit) != reopen)
                        .map(|(at, len)| {
                            let follows = self.leads_into_payload(at + len, flush);
                            // A resolved channel marker already settles a preceding
                            // envelope as stray markup. Waiting for a future payload
                            // must not let that marker release the envelope as prose.
                            let follows = follows.or_else(|| {
                                ends.into_iter()
                                    .chain(reopen)
                                    .find(|(end_at, _)| *end_at >= at + len)
                                    .map(|_| false)
                            });
                            (at, len, follows)
                        });
                    // Where an UNDECIDED interrupt begins. Everything from here on has
                    // to stay buffered: the marker is complete, so no split-marker rule
                    // retains it, and releasing it as reasoning is the very reading the
                    // next byte may overturn.
                    let undecided_at = match recovers {
                        Some((at, _, None)) => Some(at),
                        _ => None,
                    };
                    // An interrupt that recovers joins `ends`; one that does not is
                    // stripped. A repeated opener is ALWAYS stripped, so it stays in the
                    // strip set whatever the interrupt turned out to be -- dropping it
                    // from that set leaked a duplicate `<think>` into the thought.
                    let recovering = matches!(recovers, Some((_, _, Some(true))));
                    let undecided = matches!(recovers, Some((_, _, None)));
                    let recovery = recovering
                        .then_some(interrupt)
                        .flatten()
                        .map(|(at, len)| self.recovery_boundary(at, len));
                    let close = [ends, recovery]
                        .into_iter()
                        .flatten()
                        .min_by_key(|(at, _)| *at)
                        .map(|(at, len)| (at, len, true));
                    let stray = [
                        reopen,
                        (!recovering && !undecided).then_some(interrupt).flatten(),
                    ]
                    .into_iter()
                    .flatten()
                    .min_by_key(|(at, _)| *at)
                    .map(|(at, len)| (at, len, false));
                    if let Some((at, consume, closes)) = [close, stray]
                        .into_iter()
                        .flatten()
                        .min_by_key(|(at, _, _)| *at)
                    {
                        let filter_owns_control = !closes
                            && self.reasoning_filter.as_ref().is_some_and(|filter| {
                                filter.owns_control(&self.input[at..at + consume])
                            });
                        if filter_owns_control {
                            // A family filter owns this narrated control run. Feed it the
                            // prefix and the complete run together so it can remove only
                            // reserved syntax while preserving values between tags.
                            // Complete invokes stay with the generic guided reader:
                            // native ATEM calls are stray syntax in a JSON-guided payload.
                            let reasoning = self.input[..at + consume].to_string();
                            self.push_reasoning_text(&mut output, &reasoning);
                            self.consume_input_prefix(at + consume);
                            self.reset_invoke_candidate();
                            self.stripped_markup = true;
                            continue;
                        }

                        let reasoning = self.input[..at].to_string();
                        if closes {
                            self.finish_reasoning_text(&mut output, &reasoning);
                            self.prose.clear();
                        } else {
                            self.push_reasoning_text(&mut output, &reasoning);
                            self.prose.consume_control(
                                &self.input[..at + consume],
                                self.grammar.invoke_start_for(&self.input[..at + consume]),
                            );
                        }
                        self.stripped_markup = true;
                        self.note_message_boundary(at, consume, &mut output);
                        self.note_consumed(at, consume);
                        self.note_content_transition(at, consume);
                        self.consume_input_prefix(at + consume);
                        self.reset_invoke_candidate();
                        if closes {
                            if self.single_reasoning_span {
                                self.reasoning_enabled = false;
                            }
                            // Back to OutsideReasoning, NOT straight to VisibleOnly. The
                            // old latch was justified by keeping marker-like bytes inside
                            // a started payload literal, but the payload-first check at
                            // the top of that scope now owns that. Latching here instead
                            // meant markup AFTER a thought — `<think>x</think><tool_call>{…}`
                            // — was never examined, so the opener rode into the payload
                            // and the call was lost. This also handles several thoughts.
                            self.mode = GuidedMode::OutsideReasoning;
                        } else {
                            tracing::debug!(
                                why = "guided_stray_marker_in_reasoning",
                                "stream stripped malformed markup inside a reasoning span"
                            );
                        }
                        continue;
                    }

                    let keep = if flush {
                        0
                    } else {
                        // Same `invoke_scan` awareness the `stray` lookup above
                        // already applies to this exact channel: a COMPLETE
                        // `invoke_start` marker sitting at the tail of buffered
                        // reasoning text, with its own `scan.end` still Pending
                        // (e.g. `<|tool_call_begin|>` with no `functions.NAME`
                        // after it yet), used to fall straight through this `keep`
                        // computation because it hardcoded `None` here instead of
                        // `self.invoke_control()` -- unlike the `OutsideReasoning`
                        // arm's own holdback call, which already passes it. That
                        // flushed the marker out as literal reasoning text one
                        // push early, before `control_marker_at` ever got a
                        // chance to classify it once the rest of the header
                        // streamed in on a later push, and no chunking split it
                        // could still be recovered.
                        let start_label = self
                            .start_label()
                            .map(|(start, label)| (start.to_owned(), label.to_owned()));
                        guided_holdback_len_for_grammar(
                            &self.input,
                            &reasoning_markers,
                            &self.grammar.control_markers,
                            &self.grammar,
                            start_label
                                .as_ref()
                                .map(|(start, label)| (start.as_str(), label.as_str())),
                            self.invoke_boundary
                                .as_ref()
                                .is_some_and(|boundary| boundary.owns_guided_prefix()),
                            flush,
                        )
                        .max(self.invoke_holdback_len(&self.input))
                        .max(self.reasoning.holdback(&self.input, self.channel_state()))
                        .max(undecided_at.map_or(0, |at| self.input.len() - at))
                        .max(self.prose.punctuation_holdback(&self.input))
                    };
                    let reasoning_len = self.input.len().saturating_sub(keep);
                    if reasoning_len > 0 {
                        let reasoning = self.input[..reasoning_len].to_string();
                        if flush {
                            self.finish_reasoning_text(&mut output, &reasoning);
                        } else {
                            self.push_reasoning_text(&mut output, &reasoning);
                        }
                        self.prose.consume(&self.input[..reasoning_len]);
                        self.consume_input_prefix(reasoning_len);
                        self.reset_invoke_candidate_if_input_empty();
                    } else if flush {
                        self.finish_reasoning_text(&mut output, "");
                    }
                    break;
                }
            }
        }
        output
    }

    /// Emit whatever the accumulated payload lets us commit to, incrementally.
    ///
    /// Policy A, the "commit point": the first thing released is the function name,
    /// and only once its JSON string value has CLOSED — at that instant the name can
    /// no longer change and the payload is known to be shaped like a call. Before
    /// that nothing is emitted, so `InvalidGuidedPayloadPolicy::Reject` can still
    /// fire on a payload that never gets there.
    ///
    /// A NAMED choice has no name to wait for: `tool_choice` fixed it before the
    /// first byte. Its commit point is the payload's own opening `{`, which is the
    /// same guarantee stated in the same terms — the argument set must be provably
    /// an OBJECT before any of it goes out.
    ///
    /// After the name is committed, argument bytes are released as they arrive. Only
    /// the bytes already accumulated are released, and only on a character boundary,
    /// so a fragment is never half a UTF-8 codepoint and never has to be taken back.
    /// Settle the elements streaming did NOT put on the wire.
    ///
    /// For a NAMED choice the cursor released the argument bytes, but completion
    /// still needs validation, so this delegates to [`Self::settle_streamed_named`].
    /// Everything below is the required-choice, per-element reconciliation.
    ///
    /// Recovery here is PER CALL, which is the difference
    /// [`InvalidGuidedPayloadPolicy::StreamBestEffort`] declares: an element that is
    /// not a legal call becomes its own recovery text, while the valid elements
    /// around it still dispatch. The atomic contract would have voided all of them
    /// together, and cannot be offered once a fragment is already out.
    pub(super) fn finish_streamed_remainder(&mut self) -> Vec<UnifiedParserEvent> {
        let payload = self.json.trim().to_string();
        let mut out = Vec::new();

        // Named argument fragments are already on the wire, without completion.
        if self.named_tool.is_some() {
            return self.settle_streamed_named();
        }

        let Some(elements) = self.required_elements(&payload) else {
            // This function is called only after the cursor has already streamed a
            // fragment (see the sole caller, `emit_completed_json`'s
            // `self.cursor.has_committed()` guard), so the payload is guided JSON by
            // construction from that point forward. A whole-payload parse failure
            // here means the shape changed after commit, not that the model wrote
            // prose - the leftover bytes are call envelope, not text. Emitting them
            // (as `finish_json`'s twin fallback used to) leaked JSON punctuation into
            // the assistant message on a truncated array; same fix here.
            tracing::warn!(
                why = "unified_guided_json_not_a_tool_call",
                choice = "required",
                payload_bytes = payload.len(),
                payload_kind = json_payload_kind(&payload),
                streamed_calls = self.cursor.committed().len(),
                "guided output did not parse as a tool call after fragments were \
                 already emitted; suppressing the remainder instead of leaking it as text"
            );
            return out;
        };

        for (index, element) in elements.into_iter().enumerate() {
            let streamed = self
                .cursor
                .committed()
                .iter()
                .find(|committed| committed.index == index);
            match (element.call, streamed) {
                // Already on the wire; its fragments carried name and arguments.
                (Some(_), Some(committed)) => {
                    if committed.ambiguous {
                        tracing::warn!(
                            why = "unified_guided_call_became_ambiguous_after_commit",
                            tool_index = index,
                            name = %committed.name,
                            "a second argument alias appeared after this call was \
                             streamed; it cannot be withdrawn"
                        );
                    }
                    out.push(UnifiedParserEvent::ToolCall(ToolCallDelta {
                        tool_index: index,
                        name: None,
                        arguments: String::new(),
                        complete: true,
                    }));
                }
                // Valid but never committed — a parameterless call, or one whose
                // name closed too late to beat its own payload.
                (Some(call), None) => {
                    out.push(UnifiedParserEvent::ToolCall(ToolCallDelta {
                        tool_index: index,
                        name: Some(call.name),
                        arguments: call.arguments,
                        complete: true,
                    }));
                }
                // Invalid, and nothing went out for it: recover just this element.
                (None, None) => {
                    tracing::warn!(
                        why = "unified_guided_element_is_not_a_tool_call",
                        tool_index = index,
                        element_bytes = element.raw.len(),
                        "guided element is not a legal call; emitting it as text"
                    );
                    out.push(UnifiedParserEvent::Text(element.raw));
                }
                // Invalid, but already streamed. A fragment cannot be unsaid.
                (None, Some(committed)) => {
                    tracing::warn!(
                        why = "unified_guided_streamed_call_failed_validation",
                        tool_index = index,
                        name = %committed.name,
                        "this call was streamed before it could be judged invalid; \
                         it stays on the wire"
                    );
                }
            }
        }
        out
    }

    /// Settle a NAMED choice whose call the cursor already streamed.
    ///
    /// The cursor put the name on the first delta and released every byte of the
    /// argument object, up to and including its closing brace. Re-emitting the
    /// assembled arguments would deliver the whole
    /// argument object a SECOND time, and `assemble` would concatenate the two into
    /// `{…}{…}`. That is the one failure this path exists to prevent, which is why
    /// BOTH completion routes — [`Self::finish_streamed_remainder`] and
    /// [`Self::finish_json`] — go through this single rule rather than each
    /// deciding for itself.
    ///
    /// What it still owes the caller: a completion delta after the object validates,
    /// the envelope warning the buffered path emits, and any
    /// bytes that fell OUTSIDE the argument object, which were never released and
    /// are not arguments.
    pub(super) fn settle_streamed_named(&self) -> Vec<UnifiedParserEvent> {
        let Some(named_tool) = self.named_tool.as_deref() else {
            return Vec::new();
        };
        let mut output = Vec::new();
        if let Some(obj) = parsed_json_object(self.json.trim()) {
            warn_if_named_payload_looks_like_an_envelope(named_tool, &obj);
            output.push(UnifiedParserEvent::ToolCall(ToolCallDelta {
                tool_index: 0,
                name: None,
                arguments: String::new(),
                complete: true,
            }));
        }
        // The cursor lexes `self.json`, so its offset slices that buffer directly.
        let released_end = self.cursor.released_end().min(self.json.len());
        let remainder = self.json[released_end..].trim().to_string();
        if remainder.is_empty() {
            return output;
        }
        tracing::warn!(
            why = "unified_guided_named_payload_has_trailing_bytes",
            named_tool = %named_tool,
            remainder_bytes = remainder.len(),
            "bytes followed the named-choice argument object; emitting them as text"
        );
        output.push(UnifiedParserEvent::Text(remainder));
        output
    }

    pub(super) fn response_native_body(
        &self,
        input: &str,
        candidate_start: usize,
    ) -> Option<(usize, usize)> {
        let boundary = self.invoke_boundary.as_ref()?;
        let (at, _) = self.grammar.find_invoke_start(input)?;
        if at >= candidate_start {
            return None;
        }
        let body = boundary.guided_native_body_start(input, at)?;
        Some((at, body))
    }

    pub(super) fn native_owns_response_value(
        &mut self,
        input: &str,
        candidate_start: usize,
    ) -> bool {
        let Some((at, body)) = self.response_native_body(input, candidate_start) else {
            return false;
        };
        // A JSON body can itself be a guided wrapper. Values nested inside a
        // lexical native body stay native until that scanner releases its span.
        body < candidate_start
            && self
                .invoke_end_append(&input[at..], at, false)
                .is_none_or(|len| candidate_start < at + len)
    }

    /// Response prose remains speculative until the existing payload cursor owns a
    /// call. Reusing that cursor preserves its argument offsets across the handoff.
    pub(super) fn response_payload(
        &mut self,
        input: &str,
        streamed: &mut Vec<UnifiedParserEvent>,
    ) -> ResponsePayloadSearch {
        loop {
            if let Some(candidate) = self.response_prefill_probe.next_value(
                input,
                self.invalid_payload == InvalidGuidedPayloadPolicy::StreamBestEffort,
            ) {
                if self.native_owns_response_value(input, candidate.start) {
                    continue;
                }
                if self.is_guided_payload(&input[candidate.clone()]) {
                    self.cursor.reset();
                    self.response_prefill_probe.cursor_candidate_start = None;
                    return ResponsePayloadSearch::Payload(candidate);
                }
                if self.invalid_payload == InvalidGuidedPayloadPolicy::StreamBestEffort
                    && self.response_prefill_probe.json.invalid
                    && self.stream_response_candidate(input, candidate.start, streamed)
                {
                    return ResponsePayloadSearch::Payload(candidate);
                }
                self.cursor.reset();
                self.response_prefill_probe.cursor_candidate_start = None;
                if self.response_native_body(input, candidate.start).is_some() {
                    continue;
                }
                return ResponsePayloadSearch::ProsePrefix(candidate.end);
            }
            if self.invalid_payload != InvalidGuidedPayloadPolicy::StreamBestEffort {
                return ResponsePayloadSearch::Pending;
            }
            let candidate_start = self
                .response_prefill_probe
                .candidates
                .first()
                .map(|root| root.0);
            if self.response_prefill_probe.cursor_candidate_start != candidate_start {
                self.cursor.reset();
                self.response_prefill_probe.cursor_candidate_start = None;
            }
            let Some(start) = candidate_start else {
                return ResponsePayloadSearch::Pending;
            };
            if self.native_owns_response_value(input, start) {
                return ResponsePayloadSearch::Pending;
            }
            if self.stream_response_candidate(input, start, streamed) {
                return ResponsePayloadSearch::Payload(start..input.len());
            }
            if self.response_prefill_probe.scan_at == input.len() {
                return ResponsePayloadSearch::Pending;
            }
        }
    }

    pub(super) fn stream_response_candidate(
        &mut self,
        input: &str,
        start: usize,
        streamed: &mut Vec<UnifiedParserEvent>,
    ) -> bool {
        // A bare opener can still be malformed native-envelope debris. Wait
        // until the lexical owner sees a member before committing named calls.
        let valid_end = self.response_prefill_probe.valid_prefix_end;
        if input[start + 1..valid_end].trim().is_empty() {
            return false;
        }
        if self.response_prefill_probe.cursor_candidate_start != Some(start) {
            self.cursor.reset();
            self.response_prefill_probe.cursor_candidate_start = Some(start);
        }
        let mut deltas = Vec::new();
        // A malformed tail cannot undo the commitment an earlier valid prefix
        // would make when delivered separately; whole chunks take that same path.
        self.cursor.advance(&input[start..valid_end], &mut deltas);
        if !self.cursor.has_committed() {
            return false;
        }
        self.cursor.advance(&input[start..], &mut deltas);
        if !self.cursor.has_committed() {
            return false;
        }
        streamed.extend(deltas.into_iter().map(UnifiedParserEvent::ToolCall));
        true
    }

    /// Drive the cursor over the payload accumulated so far.
    ///
    /// Under the two buffering contracts this is a no-op, so their behaviour is
    /// byte-identical to before the streaming path existed.
    pub(super) fn emit_incremental(&mut self, output: &mut Vec<UnifiedParserEvent>) {
        if self.invalid_payload != InvalidGuidedPayloadPolicy::StreamBestEffort
            || self.mode != GuidedMode::VisibleOnly
        {
            return;
        }
        // Both choices stream. A named choice's payload is BARE arguments with no
        // `{"name": .., "arguments": ..}` envelope, so the cursor was built in its
        // own mode (`GuidedJsonCursor::named`) with the name the request already
        // fixed; the driving is identical from here.
        let mut deltas = Vec::new();
        self.cursor.advance(&self.json, &mut deltas);
        for delta in deltas {
            output.push(UnifiedParserEvent::ToolCall(delta));
        }
    }

    /// Parse the accumulated payload. Anything that does not parse as the
    /// expected call shape is surfaced as visible text rather than dropped
    /// (policy P2 — best-effort recovery, never silent loss).
    pub(super) fn finish_json(&mut self) -> Result<Vec<UnifiedParserEvent>> {
        let payload = self.json.trim();
        if payload.is_empty() {
            if self.stripped_markup {
                tracing::warn!(
                    why = "unified_guided_output_was_only_markup",
                    choice = if self.named_tool.is_some() {
                        "named"
                    } else {
                        "required"
                    },
                    named_tool = self.named_tool.as_deref().unwrap_or("-"),
                    stripped_markup = true,
                    "guided output contained no JSON payload, only control markup; \
                     emitting nothing (is the backend's guided decoding actually on?)"
                );
            }
            if self.invalid_payload == InvalidGuidedPayloadPolicy::Reject {
                return Err(InvalidGuidedPayload {
                    kind: InvalidGuidedPayloadKind::Missing,
                    choice: if self.named_tool.is_some() {
                        "named"
                    } else {
                        "required"
                    },
                }
                .into());
            }
            // The turn produced ONLY control markup — everything was stripped and
            // there is nothing left to parse. Emitting no events is right (markup is
            // not an answer), but doing it silently is not: the caller cannot tell
            // this from a model that legitimately said nothing, and the usual cause
            // is a backend configured for guided decoding against a model still
            // emitting its native call grammar. P2 is best-effort recovery, NOT
            // silent loss, and the sibling not-a-tool-call path is instrumented for
            // exactly this reason — so this one is too.
            self.json.clear();
            return Ok(Vec::new());
        }

        // Output conservation for a NAMED choice that already streamed. Today
        // `emit_completed_json` intercepts every complete payload before this
        // function sees it, so a committed named cursor reaches here only on a
        // TRUNCATED payload — but "unreachable" is not a guarantee, and the cost of
        // being wrong is the client executing the tool with its arguments doubled.
        // The rule is structural instead: once a fragment is out, completion may
        // only settle what was never released.
        if self.named_tool.is_some() && self.cursor.has_committed() {
            let out = self.settle_streamed_named();
            self.json.clear();
            return Ok(out);
        }

        let raw_payload = self.json.clone();
        let calls = match &self.named_tool {
            // A named choice constrains output to that tool's ARGUMENTS alone,
            // so the payload is the argument object and the name is known.
            // Arguments are an OBJECT. A bare string / number / null / array is
            // syntactically valid JSON but is not an argument set, and EMITTING it
            // would hand the tool a shape it cannot bind — surface it as text instead.
            Some(name) => parsed_json_object(payload).map(|obj| {
                warn_if_named_payload_looks_like_an_envelope(name, &obj);
                vec![GuidedCall {
                    name: name.clone(),
                    arguments: raw_payload.clone(),
                }]
            }),
            None => self
                .required_elements(payload)
                .and_then(|elements| elements.into_iter().map(|element| element.call).collect()),
        };

        let Some(calls) = calls.filter(|calls| !calls.is_empty()) else {
            if self.invalid_payload == InvalidGuidedPayloadPolicy::Reject {
                return Err(InvalidGuidedPayload {
                    kind: if parsed_json_literal(payload).is_some() {
                        InvalidGuidedPayloadKind::WrongShape
                    } else {
                        InvalidGuidedPayloadKind::InvalidJson
                    },
                    choice: if self.named_tool.is_some() {
                        "named"
                    } else {
                        "required"
                    },
                }
                .into());
            }
            // The SAME bytes the parse was given, not the raw buffer. Trailing
            // control markup was stripped above precisely because it is markup, and
            // handing it back here would put `</tool_call>` in the user's visible
            // answer — a marker leak (`I3`) on the one path that exists to recover
            // gracefully. `raw_payload` is already the tail-trimmed value, and it
            // stays byte-identical to the buffer when nothing was stripped (`I7`).
            //
            // Output conservation: bytes already dispatched as call fragments must
            // NOT come back as visible text, or a client executes the tool and then
            // renders its JSON as prose. Once the cursor has committed anything, the
            // buffer is guided JSON by construction, so a rebuild failure here means
            // the tail is call envelope (e.g. `},{"name":` on a truncated array, a
            // bare `}` on a truncated single call, or a duplicate key that makes an
            // otherwise-complete payload fail to deserialize) - not model text.
            let had_committed = self.cursor.has_committed();
            if had_committed {
                tracing::warn!(
                    why = "unified_guided_json_not_a_tool_call",
                    choice = if self.named_tool.is_some() {
                        "named"
                    } else {
                        "required"
                    },
                    named_tool = self.named_tool.as_deref().unwrap_or("-"),
                    payload_bytes = payload.len(),
                    payload_kind = json_payload_kind(payload),
                    "guided output did not parse as a tool call after fragments were \
                     already emitted; suppressing the remainder instead of leaking it as text"
                );
            } else {
                // Best-effort (P2): guided decoding promised a tool call and did not
                // deliver one, so the payload goes out as visible text rather than
                // being dropped. That recovery is NOT silent — to a caller the
                // result is indistinguishable from a model that simply chose to
                // answer in prose, so without this the backend's guided-decoding
                // failure never surfaces.
                tracing::warn!(
                    why = "unified_guided_json_not_a_tool_call",
                    choice = if self.named_tool.is_some() {
                        "named"
                    } else {
                        "required"
                    },
                    named_tool = self.named_tool.as_deref().unwrap_or("-"),
                    payload_bytes = payload.len(),
                    payload_kind = json_payload_kind(payload),
                    "guided output did not parse as a tool call; emitting it as text"
                );
            }
            self.json.clear();
            if had_committed {
                return Ok(Vec::new());
            }
            let released_end = self.cursor.released_end().min(raw_payload.len());
            let remainder = raw_payload[released_end..].to_string();
            if remainder.is_empty() {
                return Ok(Vec::new());
            }
            return Ok(vec![UnifiedParserEvent::Text(remainder)]);
        };

        self.json.clear();
        Ok(calls
            .into_iter()
            .enumerate()
            .map(|(tool_index, call)| {
                UnifiedParserEvent::ToolCall(ToolCallDelta {
                    tool_index,
                    name: Some(call.name),
                    arguments: call.arguments,
                    complete: true,
                })
            })
            .collect())
    }
}

/// One judged call: its decoded function name, and its argument object as raw JSON
/// text (never re-serialized, so argument bytes reach the caller verbatim).
pub(super) struct GuidedCall {
    pub(super) name: String,
    pub(super) arguments: String,
}

/// One element of a required payload: the call it judges to (`None` when the
/// element is not a legal call), paired with that element's raw bytes for recovery.
pub(super) struct GuidedElement {
    pub(super) call: Option<GuidedCall>,
    pub(super) raw: String,
}

/// Warn when a NAMED choice's payload carries a whole call envelope.
///
/// The payload IS this tool's argument object and is forwarded verbatim.
///
/// An earlier revision unwrapped a `{"name", "arguments"}` shape to tolerate a
/// backend that emits the whole call envelope despite `tool_choice` already naming
/// the tool. That heuristic is unsound: the shape is not exclusive to envelopes,
/// and a tool like `register_handler({"name": …, "parameters": …})` produces it. It
/// broke BOTH ways — a non-matching inner name voided a legitimate forced call
/// entirely, and a matching one forwarded only the inner value as the argument set.
/// Guided decoding is schema-constrained by the backend, so the payload is trusted;
/// a wrapping backend is out of spec and gets a warning rather than a guess.
///
/// One implementation, because BOTH named paths reach it now: the buffered
/// completion path and the streamed one, which has already put these very bytes on
/// the wire and can only report the suspicion, not act on it.
pub(super) fn warn_if_named_payload_looks_like_an_envelope(named_tool: &str, obj: &ParsedValue) {
    let Some(obj) = obj.as_object() else {
        return;
    };
    if obj.contains_key("name") && (obj.contains_key("arguments") || obj.contains_key("parameters"))
    {
        tracing::warn!(
            why = "guided_named_payload_looks_like_an_envelope",
            named_tool = %named_tool,
            "named-choice payload carries `name` plus `arguments`/`parameters`; forwarding it verbatim as the argument set"
        );
    }
}

/// Judge ONE required-choice call element.
///
/// The single implementation of what makes a call legal, shared by the atomic
/// whole-array path ([`parse_required_guided_calls`]) and the per-call path the
/// streaming contract uses ([`parse_required_guided_elements`]). Two copies of this
/// judgement would let the two recovery modes disagree about the same bytes.
pub(super) fn convert_guided_call(call: GuidedToolCall) -> Option<GuidedCall> {
    // No argument key means NO ARGUMENTS, not a malformed call. `UNIFIED.6-empty_args`
    // already fixes that semantic on the native path — same tool, no parameter
    // block, golden `arguments: {}` — so voiding it here made guided disagree with
    // native on an identical shape and made a parameterless tool uncallable. What
    // makes an element invalid is a missing `name` (required on GuidedToolCall);
    // that still voids the whole array, per `31-3` / `51.b`.
    let arguments = match (call.parameters, call.arguments) {
        // PRESENT but not an object is a malformed call, the same judgement the
        // NAMED path makes on its whole payload: arguments that are a string or
        // a number cannot bind to the tool's parameters, so emitting it would
        // hand the tool a shape it cannot use. Absent is different — that means
        // no arguments, and stays valid (see the note above).
        (Some(raw), None) | (None, Some(raw)) => {
            parsed_json_object(raw.get())?;
            raw.get().to_string()
        }
        (None, None) => "{}".to_string(),
        // The aliases are alternatives, not two independently meaningful
        // argument sets. Choosing one silently can emit different bytes from
        // what the backend intended, so reject the ambiguous call fail-closed.
        (Some(_), Some(_)) => return None,
    };
    Some(GuidedCall {
        name: call.name,
        arguments,
    })
}

/// A required (un-named) choice emits one call object or an array of them.
///
/// ATOMIC: one invalid element voids the whole payload, which is what
/// [`InvalidGuidedPayloadPolicy::RecoverAsText`] promises.
pub(super) fn parse_required_guided_calls(payload: &str) -> Option<Vec<GuidedCall>> {
    parse_required_guided_elements(payload)?
        .into_iter()
        .map(|element| element.call)
        .collect()
}

/// Per-element view of a required payload, paired with each element's raw bytes.
///
/// `None` in the first slot marks an element that is not a legal call. Only the
/// streaming contract uses this shape, because only it recovers PER CALL; the
/// atomic path folds the same elements into one all-or-nothing answer above, so
/// both agree element for element by construction.
pub(super) fn parse_required_guided_elements(payload: &str) -> Option<Vec<GuidedElement>> {
    if let Ok(raw_calls) = serde_json::from_str::<Vec<Box<serde_json::value::RawValue>>>(payload) {
        return Some(
            raw_calls
                .into_iter()
                .map(|raw| {
                    let element = raw.get().to_string();
                    let call = serde_json::from_str::<GuidedToolCall>(raw.get())
                        .ok()
                        .and_then(convert_guided_call);
                    GuidedElement { call, raw: element }
                })
                .collect(),
        );
    }

    let call = serde_json::from_str::<GuidedToolCall>(payload).ok()?;
    Some(vec![GuidedElement {
        call: convert_guided_call(call),
        raw: payload.to_string(),
    }])
}
