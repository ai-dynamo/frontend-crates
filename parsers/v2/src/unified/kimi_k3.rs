// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Kimi K3 XTML parsing.
//!
//! K3 has nested reasoning, response, tools, call, and argument channels, so it
//! owns one family state machine rather than forcing that grammar through the
//! wrapped-block scanner. The legacy tool parser projects this parser's events;
//! it does not maintain a second buffer or parser.

use std::collections::HashMap;

use uuid::Uuid;

#[cfg(test)]
use serde_json::Value;

use crate::tool_calling::arguments::{parsed_json_literal, parsed_json_object};
use crate::tool_calling::json_prefix::JsonPrefixState;
use crate::tool_calling::kimi_progress::KimiProgress;
use crate::tool_calling::scan::{
    GuidedInvokePrefix, GuidedInvokePrefixContext, InvokeBoundary, InvokeBoundaryFactory,
    JsonAnswer, JsonAnswerScan, JsonStringState, ProseControl, ProseControlState, ProseGrammarSpan,
    find_first_outside_strings, json_value_end, marker_prefix_suffix_len,
};
use crate::tool_calling::traits::{Tool, ToolCallDelta};
use crate::unified::{
    GuidedChannel, GuidedChannelState, GuidedGrammar, GuidedReasoning, GuidedRouted,
    MalformedToolCall, MalformedToolCallPolicy, NativeToolCompletion, NativeUnified,
    ResponseFraming, ToolCallPolicy, UnifiedParser, UnifiedParserInit, UnifiedParserOutput,
    UnifiedParserStartingState, restore_guided_literals,
};

const OPEN: &str = "<|open|>";
const CLOSE: &str = "<|close|>";
const END_OF_MSG: &str = "<|end_of_msg|>";

const THINK_OPEN: Marker = Marker::pair("<|open|>think<|sep|>", "<|open|> think <|sep|>");
const THINK_CLOSE: Marker = Marker::pair("<|close|>think<|sep|>", "<|close|> think <|sep|>");
const THINK_CLOSE_HEAD: Marker = Marker::pair("<|close|>think", "<|close|> think");
const SHORT_THINK_OPEN: Marker = Marker::single("<|open|>think>");
const SHORT_THINK_CLOSE: Marker = Marker::single("<|close|>think>");
const RESPONSE_OPEN: Marker = Marker::pair("<|open|>response<|sep|>", "<|open|> response <|sep|>");
const RESPONSE_CLOSE: Marker =
    Marker::pair("<|close|>response<|sep|>", "<|close|> response <|sep|>");
const TOOLS_OPEN: Marker = Marker::pair("<|open|>tools<|sep|>", "<|open|> tools <|sep|>");
const TOOLS_CLOSE: Marker = Marker::pair("<|close|>tools<|sep|>", "<|close|> tools <|sep|>");
const MESSAGE_OPEN: Marker = Marker::pair("<|open|>message", "<|open|> message");
const ASSISTANT_MESSAGE_OPEN: Marker = Marker::pair(
    "<|open|>message role=\"assistant\"<|sep|>",
    "<|open|> message role=\"assistant\" <|sep|>",
);
const MESSAGE_CLOSE: Marker = Marker::pair("<|close|>message<|sep|>", "<|close|> message <|sep|>");
const CALL_OPEN: Marker = Marker::pair("<|open|>call", "<|open|> call");
const CALL_CLOSE: Marker = Marker::pair("<|close|>call<|sep|>", "<|close|> call <|sep|>");
const ARG_OPEN: Marker = Marker::pair("<|open|>argument", "<|open|> argument");
const ARG_CLOSE: Marker = Marker::pair("<|close|>argument<|sep|>", "<|close|> argument <|sep|>");
const JSON_OPEN: Marker = Marker::pair("<|open|>json", "<|open|> json");
const JSON_CLOSE: Marker = Marker::pair("<|close|>json<|sep|>", "<|close|> json <|sep|>");

const ALL_MARKERS: &[Marker] = &[
    SHORT_THINK_OPEN,
    SHORT_THINK_CLOSE,
    THINK_OPEN,
    THINK_CLOSE,
    RESPONSE_OPEN,
    RESPONSE_CLOSE,
    TOOLS_OPEN,
    TOOLS_CLOSE,
    ASSISTANT_MESSAGE_OPEN,
    MESSAGE_CLOSE,
    CALL_OPEN,
    CALL_CLOSE,
    ARG_OPEN,
    ARG_CLOSE,
    JSON_OPEN,
    JSON_CLOSE,
    Marker::single(END_OF_MSG),
];

const IDLE_MARKERS: &[Marker] = ALL_MARKERS;
const SEP_MARKER: Marker = Marker::pair("<|sep|>", " <|sep|>");
const REASONING_MARKERS: &[Marker] = &[
    SHORT_THINK_OPEN,
    SHORT_THINK_CLOSE,
    THINK_CLOSE_HEAD,
    THINK_OPEN,
    THINK_CLOSE,
    RESPONSE_OPEN,
    RESPONSE_CLOSE,
    TOOLS_OPEN,
    TOOLS_CLOSE,
    CALL_OPEN,
    CALL_CLOSE,
    ARG_OPEN,
    ARG_CLOSE,
    JSON_OPEN,
    JSON_CLOSE,
    MESSAGE_CLOSE,
    Marker::single(END_OF_MSG),
];
const RESPONSE_MARKERS: &[Marker] = &[
    SHORT_THINK_OPEN,
    SHORT_THINK_CLOSE,
    THINK_OPEN,
    THINK_CLOSE,
    RESPONSE_OPEN,
    RESPONSE_CLOSE,
    TOOLS_OPEN,
    CALL_OPEN,
    MESSAGE_CLOSE,
    Marker::single(END_OF_MSG),
];
const TOOLS_MARKERS: &[Marker] = &[
    CALL_OPEN,
    RESPONSE_OPEN,
    TOOLS_CLOSE,
    MESSAGE_CLOSE,
    Marker::single(END_OF_MSG),
];
#[derive(Clone, Copy)]
struct Marker {
    canonical: &'static str,
    spaced: Option<&'static str>,
}

impl Marker {
    const fn single(canonical: &'static str) -> Self {
        Self {
            canonical,
            spaced: None,
        }
    }

    const fn pair(canonical: &'static str, spaced: &'static str) -> Self {
        Self {
            canonical,
            spaced: Some(spaced),
        }
    }

    fn variants(self) -> impl Iterator<Item = &'static str> {
        std::iter::once(self.canonical).chain(self.spaced)
    }

    fn match_at(self, text: &str) -> Option<(usize, usize)> {
        self.variants().find_map(|variant| {
            text.starts_with(variant)
                .then_some((0, variant.len()))
                .or_else(|| {
                    variant
                        .strip_prefix(' ')
                        .filter(|variant| text.starts_with(variant))
                        .map(|variant| (0, variant.len()))
                })
        })
    }

    fn prefix_len(self, text: &str) -> Option<usize> {
        self.match_at(text).map(|(_, len)| len)
    }

    fn find(self, text: &str) -> Option<(usize, usize)> {
        self.variants()
            .filter_map(|variant| text.find(variant).map(|at| (at, variant.len())))
            .min_by_key(|(at, _)| *at)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum Mode {
    #[default]
    Idle,
    Reasoning,
    Response,
    Tools,
    Call,
    Done,
}

struct ActiveCall {
    name: String,
    id: String,
    return_mode: Mode,
    progress: KimiProgress,
    arguments: NativeArguments,
}

struct NativeArguments {
    cursor: usize,
    header: KimiK3HeaderScan,
    active: Option<NativeArgument>,
    json_start: Option<usize>,
    field_count: usize,
    blocked: bool,
}

struct NativeArgument {
    key: String,
    arg_type: String,
    start: usize,
    released: usize,
    close: ArgumentCloseScan,
    started: bool,
    /// Compaction state for a typed object/array value streamed before its close.
    container: Option<JsonStringState>,
}

impl NativeArguments {
    fn advance_whitespace(text: &str, cursor: &mut usize) {
        for ch in text[*cursor..].chars() {
            #[cfg(test)]
            crate::tool_calling::kimi_progress::count_work(2, ch.len_utf8());
            if !ch.is_whitespace() {
                break;
            }
            *cursor += ch.len_utf8();
        }
    }

    fn new(cursor: usize) -> Self {
        Self {
            cursor,
            header: KimiK3HeaderScan::new(),
            active: None,
            json_start: None,
            field_count: 0,
            blocked: false,
        }
    }

    fn advance(
        &mut self,
        text: &str,
        payload_end: usize,
        progress: &mut KimiProgress,
    ) -> Option<ToolCallDelta> {
        if self.blocked {
            return None;
        }
        if let Some(start) = self.json_start.as_mut() {
            if !progress.published() {
                Self::advance_whitespace(text, start);
            }
            return Self::advance_json(&text[*start..payload_end.max(*start)], progress);
        }
        let mut output = String::new();
        loop {
            if self.active.is_none() {
                Self::advance_whitespace(text, &mut self.cursor);
                let tail = &text[self.cursor..];
                let (open, json) = if JSON_OPEN.prefix_len(tail).is_some() {
                    (JSON_OPEN, true)
                } else if ARG_OPEN.prefix_len(tail).is_some() {
                    (ARG_OPEN, false)
                } else {
                    break;
                };
                let open_len = open.prefix_len(tail).expect("matched above");
                let Some((at, len)) = self.header.advance(&tail[open_len..], false) else {
                    break;
                };
                let Some(attrs) = parse_attrs(&tail[open_len..open_len + at]) else {
                    self.blocked = true;
                    break;
                };
                self.cursor += open_len + at + len;
                self.header = KimiK3HeaderScan::new();
                if json {
                    Self::advance_whitespace(text, &mut self.cursor);
                    self.json_start = Some(self.cursor);
                    return Self::advance_json(
                        &text[self.cursor..payload_end.max(self.cursor)],
                        progress,
                    );
                }
                let arg_type = attr_value(&attrs, "type").unwrap_or("string").to_string();
                self.active = Some(NativeArgument {
                    key: attr_value(&attrs, "key").unwrap_or_default().to_string(),
                    close: ArgumentCloseScan::new(self.cursor, arg_type != "string"),
                    arg_type,
                    start: self.cursor,
                    released: self.cursor,
                    started: false,
                    container: None,
                });
            }
            let active = self.active.as_mut().expect("initialized above");
            let confirmed = active.close.advance(text, false);
            let end = confirmed.map_or_else(|| active.close.payload_end(), |hit| hit.at);
            if active.arg_type == "string" {
                if !active.started {
                    output.push_str(if self.field_count == 0 { "{" } else { "," });
                    output.push_str(&serde_json::to_string(&active.key).expect("string encoding"));
                    output.push_str(":\"");
                    active.started = true;
                }
                if end > active.released {
                    let encoded = encode_argument_value("string", &text[active.released..end]);
                    output.push_str(&encoded[1..encoded.len() - 1]);
                    active.released = end;
                }
            } else if !active.started {
                // Typed objects and arrays can be large, so stream them as soon as
                // the value opens; scalars stay buffered until the argument closes.
                Self::advance_whitespace(&text[..end], &mut active.released);
                if text[active.released..end].starts_with(['{', '[']) {
                    output.push_str(if self.field_count == 0 { "{" } else { "," });
                    output.push_str(&serde_json::to_string(&active.key).expect("string encoding"));
                    output.push(':');
                    active.started = true;
                    active.container = Some(JsonStringState::default());
                }
            }
            if let Some(quoted) = active.container.as_mut()
                && end > active.released
            {
                active.released +=
                    compact_streamed_json(&text[active.released..end], quoted, &mut output);
            }
            let Some(close) = confirmed else {
                break;
            };
            if active.arg_type == "string" {
                output.push('"');
            } else if let Some(quoted) = active.container.as_mut() {
                compact_json_into(&text[active.released..close.at], quoted, &mut output);
            } else {
                output.push_str(if self.field_count == 0 { "{" } else { "," });
                output.push_str(&serde_json::to_string(&active.key).expect("string encoding"));
                output.push(':');
                output.push_str(&encode_argument_value(
                    &active.arg_type,
                    &text[active.start..close.at],
                ));
            }
            self.field_count += 1;
            self.cursor = close.end();
            self.active = None;
            self.header = KimiK3HeaderScan::new();
        }
        (!output.is_empty()).then(|| progress.delta(output, false))
    }

    fn advance_json(payload: &str, progress: &mut KimiProgress) -> Option<ToolCallDelta> {
        let markers: Vec<_> = SCANNER_MARKERS
            .iter()
            .flat_map(|(_, marker)| marker.variants())
            .collect();
        progress.advance_json_with_markers(payload, &markers, false)
    }
}

#[derive(Debug, Clone, Copy)]
struct KimiK3HeaderScan {
    scanned: usize,
    #[cfg(test)]
    examined_bytes: usize,
}

impl KimiK3HeaderScan {
    fn new() -> Self {
        Self {
            scanned: 0,
            #[cfg(test)]
            examined_bytes: 0,
        }
    }

    fn advance(&mut self, text: &str, flush: bool) -> Option<(usize, usize)> {
        if text.len() < self.scanned {
            self.scanned = 0;
        }
        while self.scanned < text.len() {
            #[cfg(test)]
            crate::tool_calling::kimi_progress::count_work(1, 1);
            let suffix = &text[self.scanned..];
            #[cfg(test)]
            {
                self.examined_bytes += suffix.chars().next().map_or(0, char::len_utf8);
            }
            if let Some(len) = header_separator_at(suffix) {
                return Some((self.scanned, len));
            }
            if !flush && header_separator_is_partial(suffix) {
                break;
            }
            let character = suffix
                .chars()
                .next()
                .expect("non-empty Kimi K3 header suffix");
            self.scanned += character.len_utf8();
        }
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CallBoundary {
    Complete { body_end: usize, consumed: usize },
    Recover { body_end: usize },
    SkipMalformed { consumed: usize },
    Resync { at: usize },
    Pending,
    Malformed,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CallBoundaryContext {
    Native,
    Guided,
}

/// Request context for the shared K3 call-boundary owner.
///
/// Guided mode may strip an incomplete native wrapper immediately before its JSON
/// payload. Native mode must instead wait for later native structure, because an
/// object- or array-shaped suffix can still be typed-string data.
struct KimiK3CallBoundary {
    context: CallBoundaryContext,
    return_channel: Mode,
    scanned: usize,
    header_len: Option<usize>,
    body_kind: CallBodyKind,
    root_call_open: Option<usize>,
    pending_call_open: Option<usize>,
    complete_call_opens: Vec<usize>,
    pending_call_is_literal: bool,
    literal_call_opens: Vec<usize>,
    literal_before_outer_close: bool,
    outer_call_closed: bool,
    provisional_string_close: bool,
    literal_argument_depths: Vec<usize>,
    pending_argument_open: Option<usize>,
    string_argument: bool,
    json_argument: Option<JsonStringState>,
    literal_json_argument: bool,
    ignore_literal_json: bool,
    argument_close_pending: bool,
    call_closes: Vec<CallCloseHit>,
    arg_opens: Vec<TokenHit>,
    arg_closes: Vec<TokenHit>,
    json_closes: Vec<TokenHit>,
    outer_closes: Vec<TokenHit>,
    response_open: Option<(TokenHit, Option<usize>)>,
    restart_prefix: Option<ToolsRestartPrefix>,
    restart_calls: Vec<(usize, usize)>,
    completed_arguments: Option<String>,
    guided_prefix: GuidedBareCallPrefix,
    #[cfg(test)]
    scanned_bytes: usize,
    #[cfg(test)]
    parsed_body_bytes: usize,
    #[cfg(test)]
    body_parse_count: usize,
}

impl KimiK3CallBoundary {
    fn new(context: CallBoundaryContext) -> Self {
        Self {
            context,
            return_channel: Mode::Idle,
            scanned: 0,
            header_len: None,
            body_kind: CallBodyKind::Unknown,
            root_call_open: None,
            pending_call_open: None,
            complete_call_opens: Vec::new(),
            pending_call_is_literal: false,
            literal_call_opens: Vec::new(),
            literal_before_outer_close: false,
            outer_call_closed: false,
            provisional_string_close: false,
            literal_argument_depths: Vec::new(),
            pending_argument_open: None,
            string_argument: false,
            json_argument: None,
            literal_json_argument: false,
            ignore_literal_json: false,
            argument_close_pending: false,
            call_closes: Vec::new(),
            arg_opens: Vec::new(),
            arg_closes: Vec::new(),
            json_closes: Vec::new(),
            outer_closes: Vec::new(),
            response_open: None,
            restart_prefix: None,
            restart_calls: Vec::new(),
            completed_arguments: None,
            guided_prefix: GuidedBareCallPrefix::default(),
            #[cfg(test)]
            scanned_bytes: 0,
            #[cfg(test)]
            parsed_body_bytes: 0,
            #[cfg(test)]
            body_parse_count: 0,
        }
    }

    fn begin(&mut self, header_len: usize, return_channel: Mode) {
        self.reset();
        self.header_len = Some(header_len);
        self.return_channel = return_channel;
    }

    fn advance(&mut self, text: &str, flush: bool) -> CallBoundary {
        self.scan_appended(text, flush, None);
        let reconsider_unterminated_json =
            flush && self.json_argument.is_some() && !self.literal_json_argument;
        if reconsider_unterminated_json {
            // An unterminated JSON string can hide the structural close and the
            // next call. At EOF, reopen only the unresolved JSON string;
            // earlier delimiter-settled strings still own their literal markers.
            let unfinished_string = if self.body_kind == CallBodyKind::RawJson {
                self.raw_json_unfinished_string(text)
            } else {
                Some(self.header_len.unwrap_or(0))
            };
            self.reset_progress();
            self.scan_appended(text, true, unfinished_string);
        }
        if flush && self.literal_json_argument && self.json_argument.is_some() {
            // Invalid JSON in a quoted native passage is still outer string data.
            // Only EOF proves its unmatched quote cannot later close; rescan the
            // literal envelope without letting that quote swallow outer syntax.
            self.reset_progress();
            self.ignore_literal_json = true;
            self.scan_appended(text, true, None);
        }
        let Some(header_len) = self.header_len else {
            return if flush {
                CallBoundary::Malformed
            } else {
                CallBoundary::Pending
            };
        };

        if reconsider_unterminated_json
            && self.context == CallBoundaryContext::Guided
            && let Some(consumed) = self.guided_malformed_envelope_end(text, header_len)
        {
            return CallBoundary::SkipMalformed { consumed };
        }

        let response_boundary = self.response_boundary(text, header_len, flush);
        if let Some(boundary) = response_boundary
            && !matches!(boundary, CallBoundary::Pending)
        {
            return boundary;
        }

        let restart_fence = self
            .restart_calls
            .first()
            .map(|(fence, _)| *fence)
            .or_else(|| self.restart_prefix.map(ToolsRestartPrefix::fence));
        if let Some(fence) = restart_fence {
            if let Some(next_call) = self
                .complete_call_opens
                .iter()
                .copied()
                .find(|at| *at < fence)
                && let Some((close, arguments)) =
                    self.structural_call_close(text, header_len, false, next_call)
            {
                self.completed_arguments = Some(arguments);
                return CallBoundary::Complete {
                    body_end: close.at,
                    consumed: close.end(),
                };
            }
            // A nested tools section can still be literal string data. Wait for
            // finish so an actual outer argument and call closer can settle ownership.
            if !flush {
                if let Some(boundary) = self.resolve_tools_restarts(text, header_len, flush) {
                    return boundary;
                }
                return CallBoundary::Pending;
            }
        }
        if let Some(boundary) = response_boundary {
            return boundary;
        }
        if let Some(boundary) = self.resolve_tools_restarts(text, header_len, flush) {
            return boundary;
        }

        // A channel fence settles balanced candidates without waiting for EOF.
        // An unmatched embedded header may borrow the outer closers, so that
        // remaining ambiguity still requires best-effort recovery at EOF.
        let last_outer_close = self.call_closes.iter().rev().find(|close| !close.literal);
        let recover_literal = !self.outer_call_closed
            && (flush
                || (!self.literal_before_outer_close || last_outer_close.is_some())
                    && !self.outer_closes.is_empty()
                    && self.literal_argument_depths.is_empty());
        let call_opens = if recover_literal {
            &self.literal_call_opens
        } else {
            &self.complete_call_opens
        };
        let call_closes: Vec<_> = self
            .call_closes
            .iter()
            .filter(|close| !close.literal || recover_literal)
            .map(|close| close.hit)
            .collect();
        let recovery_start = last_outer_close.map_or(header_len, |close| close.hit.end());
        for next_call in call_opens
            .clone()
            .into_iter()
            .filter(|at| *at > header_len && (!recover_literal || *at >= recovery_start))
        {
            if let Some(call_close) = call_closes
                .iter()
                .copied()
                .filter(|close| close.end() <= next_call)
                .find(|close| {
                    let rest = text[close.end()..next_call].trim_start();
                    TOOLS_CLOSE.prefix_len(rest).is_some() || rest.is_empty()
                })
            {
                let arguments = self.parse_body(&text[header_len..call_close.at]);
                if arguments.is_none() {
                    return CallBoundary::Resync { at: next_call };
                }
                if text[call_close.end()..next_call].trim().is_empty() {
                    self.completed_arguments = arguments;
                    return CallBoundary::Complete {
                        body_end: call_close.at,
                        consumed: call_close.end(),
                    };
                }
            }
            if let Some(body_end) = self.recovery_body_end(text, header_len, next_call) {
                let recovered = self.recover_at(text, header_len, body_end);
                if recovered != CallBoundary::Malformed {
                    return recovered;
                }
            }
            if let Some(call_close) = call_closes
                .iter()
                .copied()
                .rev()
                .find(|close| close.end() <= next_call)
                && let Some(arguments) = self.parse_body(&text[header_len..call_close.at])
            {
                self.completed_arguments = Some(arguments);
                return CallBoundary::Complete {
                    body_end: call_close.at,
                    consumed: call_close.end(),
                };
            }
            if self.body_kind == CallBodyKind::Malformed {
                return CallBoundary::Resync { at: next_call };
            }
        }

        if !recover_literal && !self.outer_call_closed && !self.literal_call_opens.is_empty() {
            return CallBoundary::Pending;
        }

        if let Some((call_close, arguments)) =
            self.structural_call_close(text, header_len, flush, text.len())
        {
            self.completed_arguments = Some(arguments);
            return CallBoundary::Complete {
                body_end: call_close.at,
                consumed: call_close.end(),
            };
        }

        if !flush {
            return CallBoundary::Pending;
        }
        let recovery_limit = self
            .outer_closes
            .iter()
            .copied()
            .find(|outer| {
                !self.outer_boundary_is_typed_data(
                    text,
                    header_len,
                    TokenHit {
                        at: outer.end(),
                        len: 0,
                    },
                    None,
                )
            })
            .map_or(text.len(), |outer| outer.at);
        if let Some(body_end) = self.recovery_body_end(text, header_len, recovery_limit) {
            return self.recover_at(text, header_len, body_end);
        }
        if self.context == CallBoundaryContext::Guided
            && let Some(body_end) = self.guided_recovery_body_end(text, header_len)
        {
            return self.recover_at(text, header_len, body_end);
        }
        CallBoundary::Malformed
    }

    fn resolve_tools_restart(
        &mut self,
        text: &str,
        header_len: usize,
        at: usize,
        next_fence: Option<usize>,
        flush: bool,
    ) -> Option<CallBoundary> {
        let (attrs, retry_header) = parse_call_header(&text[at..])?;
        if attr_value(&attrs, "tool").is_none_or(str::is_empty) {
            return None;
        }
        let retry_body = at + retry_header;
        let tools_close = self.outer_closes.iter().copied().find(|hit| {
            hit.at >= retry_body
                && next_fence.is_none_or(|next| hit.end() <= next)
                && TOOLS_CLOSE.prefix_len(&text[hit.at..]).is_some()
        })?;

        // A later argument close confirms that the inner tools section belongs
        // to the original string. Its call close must precede the real tools close.
        if next_fence.is_none()
            && let Some(arg) = self
                .arg_closes
                .iter()
                .find(|arg| arg.at >= tools_close.end())
            && let Some(outer) = self
                .call_closes
                .iter()
                .filter(|close| !close.literal)
                .map(|close| close.hit)
                .find(|hit| {
                    let tail = text[hit.end()..].trim_start();
                    let has_outer_tools_terminator = self.outer_closes.iter().any(|close| {
                        if close.at < hit.end()
                            || TOOLS_CLOSE.prefix_len(&text[close.at..]).is_none()
                        {
                            return false;
                        }
                        let suffix = text[close.end()..].trim_start();
                        if suffix.is_empty() {
                            flush
                        } else {
                            MESSAGE_CLOSE.prefix_len(suffix).is_some()
                                || suffix.starts_with(END_OF_MSG)
                        }
                    });
                    arg.end() <= hit.at
                        && has_outer_tools_terminator
                        && (TOOLS_CLOSE.prefix_len(tail).is_some()
                            || parse_call_header(tail).is_some())
                })
            && let Some(arguments) = self.parse_body(&text[header_len..outer.at])
        {
            self.completed_arguments = Some(arguments);
            return Some(CallBoundary::Complete {
                body_end: outer.at,
                consumed: outer.end(),
            });
        }

        let tail = text[tools_close.end()..].trim_start();
        if tail.is_empty() && !flush {
            return None;
        }
        if !tail.is_empty()
            && MESSAGE_CLOSE.prefix_len(tail).is_none()
            && !tail.starts_with(END_OF_MSG)
        {
            return None;
        }
        let first_call_close = self.call_closes.iter().map(|close| close.hit).find(|hit| {
            if hit.at < retry_body || hit.end() > tools_close.at {
                return false;
            }
            let next = text[hit.end()..tools_close.at].trim_start();
            next.is_empty() || CALL_OPEN.prefix_len(next).is_some()
        })?;
        self.parse_body(&text[retry_body..first_call_close.at])
            .map(|_| CallBoundary::Resync { at })
    }

    fn resolve_tools_restarts(
        &mut self,
        text: &str,
        header_len: usize,
        flush: bool,
    ) -> Option<CallBoundary> {
        for index in 0..self.restart_calls.len() {
            let (_, call_at) = self.restart_calls[index];
            let next_fence = self.restart_calls.get(index + 1).map(|(fence, _)| *fence);
            if let Some(boundary) =
                self.resolve_tools_restart(text, header_len, call_at, next_fence, flush)
            {
                return Some(boundary);
            }
        }
        None
    }

    fn response_boundary(
        &mut self,
        text: &str,
        header_len: usize,
        flush: bool,
    ) -> Option<CallBoundary> {
        let (response, string_owner) = self.response_open?;
        if self
            .complete_call_opens
            .iter()
            .chain(&self.literal_call_opens)
            .any(|at| *at > header_len && *at < response.at)
        {
            return None;
        }
        if let Some(outer) = self
            .outer_closes
            .first()
            .copied()
            .filter(|outer| outer.at < response.at)
            && let Some((call_close, arguments)) =
                self.structural_call_close(text, header_len, flush, outer.at)
        {
            self.completed_arguments = Some(arguments);
            return Some(CallBoundary::Complete {
                body_end: call_close.at,
                consumed: call_close.end(),
            });
        }
        if let Some(owner) = string_owner {
            if !flush {
                return Some(CallBoundary::Pending);
            }
            let limit = self
                .complete_call_opens
                .iter()
                .chain(&self.literal_call_opens)
                .copied()
                .filter(|at| *at > response.at)
                .min()
                .unwrap_or(text.len());
            // Lexical argument openers can themselves be string data. Resolve
            // the retained owner with the same close scanner as normalization,
            // without borrowing an argument close from a following call.
            if let Some(close) = self.arg_closes.iter().rfind(|close| close.end() <= limit)
                && let Some((_, len)) = parse_tag_header(&text[owner..], ARG_OPEN)
                && ArgumentCloseScan::new(owner + len, false)
                    .advance(&text[..close.end()], true)
                    .is_some_and(|close| close.at > response.at)
            {
                return None;
            }
        }
        // A later close of the same typed value makes this response literal.
        if self.body_kind == CallBodyKind::Arguments
            && self.outer_boundary_is_typed_data(
                text,
                header_len,
                TokenHit {
                    at: response.end(),
                    len: 0,
                },
                Some(response),
            )
        {
            return None;
        }
        if let Some((call_close, arguments)) =
            self.structural_call_close(text, header_len, flush, response.at)
        {
            self.completed_arguments = Some(arguments);
            return Some(CallBoundary::Complete {
                body_end: call_close.at,
                consumed: call_close.end(),
            });
        }
        if self
            .recovery_body_end(text, header_len, response.at)
            .is_some()
        {
            let recovered = self.recover_at(text, header_len, response.at);
            if recovered != CallBoundary::Malformed {
                return Some(recovered);
            }
        }
        (self.body_kind != CallBodyKind::Arguments).then_some(CallBoundary::SkipMalformed {
            consumed: response.at,
        })
    }

    fn raw_json_unfinished_string(&self, text: &str) -> Option<usize> {
        let header = self.header_len?;
        let body = &text[header..];
        let start = header + body.len() - body.trim_start().len();
        let (_, len) = parse_tag_header(&text[start..], JSON_OPEN)?;
        let payload = start + len;
        let mut syntax = JsonPrefixState::default();
        let mut started = false;
        let mut string_start = None;
        let mut ambiguous = None;
        for (at, ch) in text[payload..].char_indices() {
            if !started {
                if ch.is_whitespace() {
                    continue;
                }
                syntax = JsonPrefixState::new(ch);
                started = true;
                continue;
            }
            let inside = syntax.in_string();
            if inside
                && ch == '<'
                && ambiguous.is_none()
                && scanner_marker_at(&text[payload + at..]).is_some()
            {
                ambiguous = string_start;
            }
            syntax.consume(ch);
            if syntax.invalid {
                return ambiguous.or(string_start);
            }
            if !inside && syntax.in_string() {
                string_start = Some(payload + at);
            }
            if !syntax.in_string() && matches!(ch, ',' | ':' | '}' | ']') {
                ambiguous = None;
                string_start = None;
            }
            if syntax.complete {
                return None;
            }
        }
        ambiguous.or(string_start)
    }

    fn structural_call_close(
        &mut self,
        text: &str,
        header_len: usize,
        flush: bool,
        limit: usize,
    ) -> Option<(TokenHit, String)> {
        let call_closes: Vec<_> = self
            .call_closes
            .iter()
            .filter(|close| close.hit.end() <= limit && (!close.literal || flush))
            .map(|close| (close.hit, close.literal, close.ambiguous))
            .collect();
        for (call_close, literal, ambiguous) in call_closes.into_iter().rev() {
            // Later text or an outer close cannot turn a marker inside argument data
            // into the call boundary. The real close is recorded separately once the
            // typed argument has ended and the JSON string, if any, is outside its value.
            let boundary_evidence = self
                .outer_closes
                .iter()
                .any(|outer| outer.at >= call_close.end() && outer.at <= limit)
                || self
                    .complete_call_opens
                    .iter()
                    .any(|at| *at >= call_close.end() && *at <= limit)
                || self.response_open.is_some_and(|(response, _)| {
                    response.at >= call_close.end() && response.at <= limit
                })
                || self.context == CallBoundaryContext::Guided
                    && guided_payload_starts(&text[call_close.end()..limit])
                || flush && text[call_close.end()..limit].trim().is_empty();
            let literal_root_close = literal
                && ambiguous
                && self.argument_close_pending
                && self.outer_closes.iter().any(|outer| {
                    outer.at >= call_close.end()
                        && !self.arg_closes.iter().any(|argument| {
                            argument.at > call_close.end() && argument.at < outer.at
                        })
                });
            let boundary = (!literal || literal_root_close) && (!ambiguous || boundary_evidence);
            if !boundary && (!flush || !text[call_close.end()..].trim().is_empty()) {
                continue;
            }
            let typed_data = self.outer_boundary_is_typed_data(text, header_len, call_close, None);
            let arguments = (!typed_data)
                .then(|| self.parse_body(&text[header_len..call_close.at]))
                .flatten();
            if let Some(arguments) = arguments {
                return Some((call_close, arguments));
            }
        }
        None
    }

    fn outer_boundary_is_typed_data(
        &self,
        text: &str,
        header_len: usize,
        call_close: TokenHit,
        response: Option<TokenHit>,
    ) -> bool {
        let Some((outer, arg_close, real_arg_open)) = self
            .outer_closes
            .iter()
            .copied()
            .chain(response)
            .filter(|outer| outer.at >= header_len && outer.at < call_close.at)
            .find_map(|outer| {
                let arg_close = self
                    .arg_closes
                    .iter()
                    .copied()
                    .rfind(|close| close.end() <= outer.at)?;
                let real_arg_open = self
                    .arg_opens
                    .iter()
                    .copied()
                    .rfind(|open| open.at < arg_close.at)?;
                let arg_type = parse_tag_header(&text[real_arg_open.at..], ARG_OPEN)
                    .and_then(|(attrs, _)| attr_value(&attrs, "type").map(str::to_string));
                let string_argument = arg_type.is_none_or(|arg_type| arg_type == "string");
                let later_arg_close = self
                    .arg_closes
                    .iter()
                    .copied()
                    .find(|close| close.at > outer.at)?;
                let later_arg_open = self
                    .arg_opens
                    .iter()
                    .copied()
                    .rfind(|open| open.at < later_arg_close.at)?;
                (string_argument && later_arg_open.at == real_arg_open.at).then_some((
                    outer,
                    arg_close,
                    real_arg_open,
                ))
            })
        else {
            return false;
        };
        if outer.end() < call_close.at {
            return self.arg_closes.iter().any(|close| close.at > outer.at)
                && self
                    .arg_opens
                    .iter()
                    .copied()
                    .rfind(|open| open.at < call_close.at)
                    .is_some_and(|open| open.at == real_arg_open.at);
        }
        let value_start = parse_tag_header(&text[real_arg_open.at..], ARG_OPEN)
            .map(|(_, len)| real_arg_open.at + len);
        value_start.is_some_and(|value_start| value_start <= arg_close.at)
    }

    fn recover_at(&mut self, text: &str, header_len: usize, body_end: usize) -> CallBoundary {
        match self.parse_body(&text[header_len..body_end]) {
            Some(arguments) => {
                self.completed_arguments = Some(arguments);
                CallBoundary::Recover { body_end }
            }
            None => CallBoundary::Malformed,
        }
    }

    fn parse_body(&mut self, body: &str) -> Option<String> {
        #[cfg(test)]
        {
            self.body_parse_count += 1;
            self.parsed_body_bytes += body.len();
        }
        if self.context == CallBoundaryContext::Native {
            parse_call_body_ordered(body, true)
        } else {
            parse_call_body(body)
        }
    }

    fn recovery_body_end(&self, text: &str, header_len: usize, limit: usize) -> Option<usize> {
        if self
            .call_closes
            .iter()
            .any(|close| close.hit.end() <= limit)
        {
            return None;
        }
        let candidate = match self.body_kind {
            CallBodyKind::Empty => Some(header_len),
            CallBodyKind::Arguments => self
                .arg_closes
                .iter()
                .copied()
                .rev()
                .find(|close| {
                    close.end() <= limit
                        && text[close.end()..limit].trim().is_empty()
                        && !self.outer_boundary_is_typed_data(
                            text,
                            header_len,
                            TokenHit { at: limit, len: 0 },
                            None,
                        )
                })
                .map(TokenHit::end),
            CallBodyKind::RawJson => self
                .json_closes
                .iter()
                .copied()
                .rev()
                .find(|close| close.end() <= limit && text[close.end()..limit].trim().is_empty())
                .map(TokenHit::end)
                .or(Some(limit)),
            CallBodyKind::Unknown | CallBodyKind::Malformed => None,
        }?;
        (candidate <= limit && text[candidate..limit].trim().is_empty()).then_some(candidate)
    }

    fn guided_recovery_body_end(&self, text: &str, header_len: usize) -> Option<usize> {
        let candidates: Box<dyn Iterator<Item = usize> + '_> = match self.body_kind {
            CallBodyKind::Empty => Box::new(std::iter::once(header_len)),
            CallBodyKind::Arguments => {
                Box::new(self.arg_closes.iter().copied().rev().map(TokenHit::end))
            }
            CallBodyKind::RawJson => {
                Box::new(self.json_closes.iter().copied().rev().map(TokenHit::end))
            }
            CallBodyKind::Unknown | CallBodyKind::Malformed => Box::new(std::iter::empty()),
        };
        candidates.into_iter().find(|body_end| {
            let prefix = text[header_len..*body_end].trim();
            if self.context == CallBoundaryContext::Guided
                && !prefix.is_empty()
                && !prefix.contains("<|open|>")
                && !prefix.contains("<|close|>")
            {
                return false;
            }
            let rest = text[*body_end..].trim_start();
            let Some(end) = json_value_end(rest) else {
                return false;
            };
            let payload = &rest[..end];
            parsed_json_literal(payload).is_some()
                && rest[end..].trim().is_empty()
                && (self.context != CallBoundaryContext::Guided || guided_payload_starts(rest))
        })
    }

    fn guided_malformed_envelope_end(&mut self, text: &str, header_len: usize) -> Option<usize> {
        if self.body_kind != CallBodyKind::RawJson {
            return None;
        }
        let call_closes: Vec<_> = self
            .call_closes
            .iter()
            .filter(|close| !close.literal)
            .map(|close| close.hit)
            .collect();
        let first_close = *call_closes.first()?;
        if self.parse_body(&text[header_len..first_close.at]).is_some() {
            return None;
        }
        for close in call_closes {
            let Some(outer) = self
                .outer_closes
                .iter()
                .copied()
                .find(|outer| outer.at >= close.end())
            else {
                continue;
            };
            let suffix = text[outer.end()..].trim_start();
            let Some(end) = json_value_end(suffix) else {
                continue;
            };
            if parsed_json_literal(&suffix[..end]).is_some() && suffix[end..].trim().is_empty() {
                return Some(outer.end());
            }
        }
        None
    }

    fn take_arguments(&mut self) -> Option<String> {
        self.completed_arguments.take()
    }

    fn scan_appended(&mut self, text: &str, flush: bool, ignore_json_from: Option<usize>) {
        if text.len() < self.scanned {
            self.reset_progress();
        }
        while self.scanned < text.len() {
            let suffix = &text[self.scanned..];
            let character = suffix.chars().next().expect("non-empty scanner suffix");
            let ignore_json_strings = ignore_json_from.is_some_and(|at| self.scanned >= at);
            if self
                .json_argument
                .as_mut()
                .filter(|_| !ignore_json_strings)
                .is_some_and(|quoted| quoted.advance(character))
            {
                self.scanned += character.len_utf8();
                #[cfg(test)]
                {
                    self.scanned_bytes += character.len_utf8();
                    crate::tool_calling::kimi_progress::count_work(1, character.len_utf8());
                }
                continue;
            }
            let expects_tools_open =
                matches!(self.restart_prefix, Some(ToolsRestartPrefix::Tools(_)));
            if !flush
                && (scanner_marker_is_partial(suffix)
                    || expects_tools_open
                        && TOOLS_OPEN
                            .variants()
                            .any(|marker| marker.starts_with(suffix)))
            {
                break;
            }
            let marker = if expects_tools_open {
                TOOLS_OPEN
                    .prefix_len(suffix)
                    .map(|len| (ScannerToken::ToolsOpen, len))
            } else {
                None
            };
            if let Some((kind, len)) = marker.or_else(|| scanner_marker_at(suffix)) {
                let hit = TokenHit {
                    at: self.scanned,
                    len,
                };
                self.note_token(text, kind, hit, ignore_json_strings);
                self.scanned += len;
                #[cfg(test)]
                {
                    self.scanned_bytes += len;
                    crate::tool_calling::kimi_progress::count_work(1, len);
                }
                continue;
            }

            if !character.is_whitespace() {
                self.restart_prefix = None;
            }
            if self
                .header_len
                .is_some_and(|header_len| self.scanned >= header_len)
                && self.body_kind == CallBodyKind::Unknown
                && !character.is_whitespace()
            {
                self.body_kind = CallBodyKind::Malformed;
            }
            if !character.is_whitespace()
                && self.pending_call_open.is_none()
                && self.pending_argument_open.is_none()
                && self.literal_argument_depths.is_empty()
            {
                self.argument_close_pending = false;
                if self.provisional_string_close {
                    if matches!(self.return_channel, Mode::Response | Mode::Reasoning) {
                        // Keep the close provisional until a later argument close
                        // proves it was literal or a channel fence settles it.
                        self.outer_call_closed = false;
                    } else {
                        self.string_argument = true;
                        self.outer_call_closed = false;
                        self.provisional_string_close = false;
                    }
                }
            }
            self.scanned += character.len_utf8();
            #[cfg(test)]
            {
                self.scanned_bytes += character.len_utf8();
                crate::tool_calling::kimi_progress::count_work(1, character.len_utf8());
            }
        }
    }

    fn reset_progress(&mut self) {
        let context = self.context;
        let return_channel = self.return_channel;
        let header_len = self.header_len;
        *self = Self::new(context);
        self.return_channel = return_channel;
        self.header_len = header_len;
    }

    fn has_open_argument_value(&self) -> bool {
        self.arg_opens.last().is_some_and(|open| {
            self.arg_closes
                .last()
                .is_none_or(|close| close.at < open.at)
        })
    }

    fn note_token(
        &mut self,
        text: &str,
        kind: ScannerToken,
        hit: TokenHit,
        ignore_json_strings: bool,
    ) {
        let call_close_is_ambiguous = self.provisional_string_close
            || self.string_argument
            || self
                .json_argument
                .as_ref()
                .is_some_and(JsonStringState::is_inside);
        if kind == ScannerToken::ArgumentClose
            && self.response_open.is_some_and(|(_, owner)| {
                owner.is_some() && owner == self.arg_opens.last().map(|open| open.at)
            })
        {
            self.response_open = None;
        }
        if kind == ScannerToken::ArgumentClose
            && self.provisional_string_close
            && matches!(self.return_channel, Mode::Response | Mode::Reasoning)
        {
            // A later argument close proves the earlier paired markers were
            // inside the quoted value, so resume string ownership there.
            self.provisional_string_close = false;
            self.string_argument = true;
            self.outer_call_closed = false;
        }
        if kind == ScannerToken::CallOpen {
            let provisional_response_close = self.provisional_string_close
                && matches!(self.return_channel, Mode::Response | Mode::Reasoning);
            if !provisional_response_close {
                self.provisional_string_close = false;
            }
            if self.root_call_open.is_none() {
                self.root_call_open = Some(hit.at);
            } else {
                // A header inside an open argument can borrow the real outer
                // closers. A channel fence alone cannot settle that ambiguity.
                if self.string_argument
                    && !self.argument_close_pending
                    && !self.call_closes.iter().any(|close| !close.literal)
                {
                    self.literal_before_outer_close = true;
                }
                self.pending_call_open = Some(hit.at);
                self.pending_call_is_literal = !self.literal_argument_depths.is_empty()
                    || self.string_argument
                    || provisional_response_close;
            }
        }
        if kind == ScannerToken::Sep {
            if self.header_len.is_none()
                && let Some(at) = self.root_call_open
                && let Some((_, len)) = parse_call_header(&text[at..])
                && at + len == hit.end()
            {
                self.header_len = Some(hit.end());
            }
            if let Some(at) = self.pending_call_open
                && let Some((_, len)) = parse_call_header(&text[at..])
                && at + len == hit.end()
            {
                if self.pending_call_is_literal {
                    self.literal_argument_depths.push(0);
                    self.literal_call_opens.push(at);
                } else {
                    self.complete_call_opens.push(at);
                }
                self.pending_call_open = None;
            }
        }

        // Native and Guided share the distinction between literal nested envelopes
        // and an argument close followed by its owning call close.
        let mut literal = !self.literal_argument_depths.is_empty();
        if let Some(depth) = self.literal_argument_depths.last_mut() {
            match kind {
                ScannerToken::ArgumentOpen => *depth += 1,
                ScannerToken::ArgumentClose if *depth == 0 => {
                    self.literal_argument_depths.clear();
                    literal = false;
                }
                ScannerToken::ArgumentClose => {
                    *depth -= 1;
                    if *depth == 0 && self.string_argument {
                        self.argument_close_pending = true;
                    }
                }
                ScannerToken::CallClose => {
                    self.literal_argument_depths.pop();
                }
                _ => {}
            }
        }
        if kind == ScannerToken::ArgumentOpen
            && (literal || !self.string_argument || self.argument_close_pending)
        {
            self.pending_argument_open = Some(hit.at);
        }
        if kind == ScannerToken::Sep
            && let Some(at) = self.pending_argument_open
            && let Some((attrs, len)) = parse_tag_header(&text[at..], ARG_OPEN)
            && at + len == hit.end()
        {
            let string_argument = attr_value(&attrs, "type").unwrap_or("string") == "string";
            self.json_argument = (!string_argument && (!literal || !self.ignore_literal_json))
                .then(JsonStringState::default);
            self.literal_json_argument = literal && self.json_argument.is_some();
            if !literal {
                self.string_argument = string_argument;
                self.argument_close_pending = false;
            }
            self.pending_argument_open = None;
        }
        if kind == ScannerToken::JsonOpen
            && (!self.string_argument || literal && !self.ignore_literal_json)
            && !ignore_json_strings
        {
            self.json_argument = Some(JsonStringState::default());
            self.literal_json_argument = literal;
        } else if matches!(kind, ScannerToken::ArgumentClose | ScannerToken::JsonClose) {
            self.json_argument = None;
            self.literal_json_argument = false;
        }
        if !literal {
            if kind == ScannerToken::ArgumentClose {
                self.argument_close_pending = true;
            }
            if kind == ScannerToken::CallClose
                && (!self.string_argument || self.argument_close_pending)
            {
                // Following prose makes a paired argument/call close literal;
                // only the next structural boundary commits this ownership.
                self.provisional_string_close = self.string_argument;
                self.string_argument = false;
                self.argument_close_pending = false;
                self.outer_call_closed = true;
            }
        }

        let Some(header_len) = self.header_len else {
            return;
        };
        if hit.at >= header_len && self.body_kind == CallBodyKind::Unknown {
            self.body_kind = match kind {
                ScannerToken::ArgumentOpen => CallBodyKind::Arguments,
                ScannerToken::JsonOpen => CallBodyKind::RawJson,
                ScannerToken::CallClose => CallBodyKind::Empty,
                ScannerToken::Sep => return,
                _ => CallBodyKind::Malformed,
            };
        }
        if hit.at < header_len {
            return;
        }
        self.restart_prefix = match (self.restart_prefix, kind) {
            (_, ScannerToken::ResponseClose)
                if self.context == CallBoundaryContext::Native
                    && self.return_channel == Mode::Tools
                    && (self.string_argument || self.has_open_argument_value())
                    && !literal =>
            {
                Some(ToolsRestartPrefix::Tools(hit.at))
            }
            (_, ScannerToken::CallClose)
                if self.context == CallBoundaryContext::Native
                    && self.return_channel == Mode::Tools
                    && (self.string_argument || self.has_open_argument_value())
                    && !self.argument_close_pending
                    && !literal =>
            {
                Some(ToolsRestartPrefix::Tools(hit.at))
            }
            (Some(ToolsRestartPrefix::Tools(fence)), ScannerToken::ToolsClose) => {
                Some(ToolsRestartPrefix::Tools(fence))
            }
            (Some(ToolsRestartPrefix::Tools(fence)), ScannerToken::ToolsOpen) => {
                Some(ToolsRestartPrefix::Call(fence))
            }
            (Some(ToolsRestartPrefix::Call(fence)), ScannerToken::CallOpen) => {
                self.restart_calls.push((fence, hit.at));
                None
            }
            _ => None,
        };
        if matches!(
            kind,
            ScannerToken::ToolsClose | ScannerToken::MessageClose | ScannerToken::EndOfMessage
        ) || kind == ScannerToken::ThinkClose && self.return_channel == Mode::Reasoning
            || kind == ScannerToken::ResponseClose && self.return_channel == Mode::Response
        {
            self.provisional_string_close = false;
        }
        match kind {
            ScannerToken::CallClose => self.call_closes.push(CallCloseHit {
                hit,
                literal,
                ambiguous: call_close_is_ambiguous,
            }),
            ScannerToken::ArgumentOpen => self.arg_opens.push(hit),
            ScannerToken::ArgumentClose => self.arg_closes.push(hit),
            ScannerToken::JsonClose => self.json_closes.push(hit),
            ScannerToken::ToolsClose
                if !self.string_argument
                    || self.argument_close_pending
                    || self.restart_prefix.is_some()
                    || !self.restart_calls.is_empty() =>
            {
                self.outer_closes.push(hit)
            }
            ScannerToken::MessageClose | ScannerToken::EndOfMessage => self.outer_closes.push(hit),
            ScannerToken::ResponseOpen if !self.string_argument || self.argument_close_pending => {
                if self.response_open.is_none() {
                    let owner = (self.string_argument || self.provisional_string_close)
                        .then(|| self.arg_opens.last().map(|open| open.at))
                        .flatten();
                    self.response_open = Some((hit, owner));
                }
            }
            ScannerToken::ResponseOpen => {}
            ScannerToken::ThinkClose if self.return_channel == Mode::Reasoning => {
                self.outer_closes.push(hit)
            }
            ScannerToken::ResponseClose if self.return_channel == Mode::Response => {
                self.outer_closes.push(hit)
            }
            ScannerToken::CallOpen
            | ScannerToken::ToolsOpen
            | ScannerToken::ToolsClose
            | ScannerToken::JsonOpen
            | ScannerToken::Sep
            | ScannerToken::ThinkClose
            | ScannerToken::ResponseClose => {}
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum CallBodyKind {
    #[default]
    Unknown,
    Empty,
    Arguments,
    RawJson,
    Malformed,
}

#[derive(Debug, Clone, Copy)]
struct CallCloseHit {
    hit: TokenHit,
    literal: bool,
    ambiguous: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TokenHit {
    at: usize,
    len: usize,
}

impl TokenHit {
    fn end(self) -> usize {
        self.at + self.len
    }
}

#[derive(Clone, Copy)]
enum ToolsRestartPrefix {
    Tools(usize),
    Call(usize),
}

impl ToolsRestartPrefix {
    fn fence(self) -> usize {
        match self {
            Self::Tools(at) | Self::Call(at) => at,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScannerToken {
    ToolsOpen,
    CallOpen,
    CallClose,
    ArgumentOpen,
    ArgumentClose,
    JsonOpen,
    JsonClose,
    ToolsClose,
    MessageClose,
    ThinkClose,
    ResponseClose,
    ResponseOpen,
    EndOfMessage,
    Sep,
}

const SCANNER_MARKERS: &[(ScannerToken, Marker)] = &[
    (ScannerToken::CallOpen, CALL_OPEN),
    (ScannerToken::CallClose, CALL_CLOSE),
    (ScannerToken::ArgumentOpen, ARG_OPEN),
    (ScannerToken::ArgumentClose, ARG_CLOSE),
    (ScannerToken::JsonOpen, JSON_OPEN),
    (ScannerToken::JsonClose, JSON_CLOSE),
    (ScannerToken::ToolsClose, TOOLS_CLOSE),
    (ScannerToken::MessageClose, MESSAGE_CLOSE),
    (ScannerToken::ThinkClose, THINK_CLOSE),
    (ScannerToken::ResponseClose, RESPONSE_CLOSE),
    (ScannerToken::ResponseOpen, RESPONSE_OPEN),
    (ScannerToken::EndOfMessage, Marker::single(END_OF_MSG)),
    (ScannerToken::Sep, SEP_MARKER),
];

fn scanner_marker_at(text: &str) -> Option<(ScannerToken, usize)> {
    SCANNER_MARKERS
        .iter()
        .flat_map(|(kind, marker)| marker.variants().map(|variant| (*kind, variant)))
        .filter_map(|(kind, marker)| text.starts_with(marker).then_some((kind, marker.len())))
        .max_by_key(|(_, len)| *len)
}

fn scanner_marker_is_partial(text: &str) -> bool {
    SCANNER_MARKERS
        .iter()
        .flat_map(|(_, marker)| marker.variants())
        .any(|marker| marker.len() > text.len() && marker.starts_with(text))
}

fn header_separator_at(text: &str) -> Option<usize> {
    SEP_MARKER
        .variants()
        .find(|variant| text.starts_with(variant))
        .map(str::len)
}

fn header_separator_is_partial(text: &str) -> bool {
    SEP_MARKER
        .variants()
        .any(|variant| variant.len() > text.len() && variant.starts_with(text))
}

fn guided_payload_starts(text: &str) -> bool {
    let text = text.trim_start();
    json_value_end(text).is_some_and(|end| parsed_json_literal(&text[..end]).is_some())
}

fn kimi_k3_call_boundary() -> Box<dyn InvokeBoundary> {
    Box::new(KimiK3CallBoundary::new(CallBoundaryContext::Guided))
}

impl InvokeBoundary for KimiK3CallBoundary {
    fn set_guided_context(&mut self, context: GuidedInvokePrefixContext) {
        self.return_channel = if context.outside_reasoning {
            Mode::Response
        } else {
            Mode::Reasoning
        };
    }

    fn owns_guided_prefix(&self) -> bool {
        true
    }

    fn guided_invoke_at(&self, text: &str) -> Option<(usize, usize)> {
        CALL_OPEN.find(text)
    }

    fn is_guided_invoke_marker(&self, marker: &str) -> bool {
        CALL_OPEN.variants().any(|variant| variant == marker)
    }

    fn guided_prefix_append(
        &mut self,
        candidate: &str,
        _append: &str,
        context: GuidedInvokePrefixContext,
    ) -> Option<GuidedInvokePrefix> {
        // A reasoning closer bounds this call just as it does in native mode;
        // without the return channel, the boundary can swallow following prose.
        self.set_guided_context(context);
        Some(match self.guided_prefix.advance(candidate) {
            BareCallPrefix::NoMatch => GuidedInvokePrefix::NoMatch,
            BareCallPrefix::Pending => GuidedInvokePrefix::Pending,
            BareCallPrefix::Complete(len) => GuidedInvokePrefix::Strip(len),
        })
    }

    fn end_append(
        &mut self,
        candidate: &str,
        _append: &str,
        flush: bool,
        _tool_index: usize,
    ) -> Option<usize> {
        match self.guided_prefix.advance(candidate) {
            BareCallPrefix::Complete(len) => return Some(len),
            BareCallPrefix::Pending => return None,
            BareCallPrefix::NoMatch => {}
        }
        match self.advance(candidate, flush) {
            CallBoundary::Complete { consumed, .. } => Some(consumed),
            CallBoundary::Recover { body_end } => Some(body_end),
            CallBoundary::SkipMalformed { consumed } => Some(consumed),
            CallBoundary::Resync { .. } => None,
            CallBoundary::Pending | CallBoundary::Malformed => None,
        }
    }

    fn opens(&self, text: &str, at: usize) -> bool {
        CALL_OPEN.prefix_len(&text[at..]).is_some()
    }

    fn holdback(&self, text: &str) -> usize {
        if let Some(at) = CALL_OPEN
            .variants()
            .filter_map(|marker| text.rfind(marker))
            .max()
            && parse_call_header(&text[at..]).is_none()
        {
            return text.len() - at;
        }
        marker_prefix_suffix_len(
            text,
            [CALL_CLOSE, ARG_OPEN, ARG_CLOSE, JSON_OPEN, JSON_CLOSE]
                .into_iter()
                .flat_map(Marker::variants),
        )
    }

    fn resync(&mut self, text: &str, _flush: bool, _tool_index: usize) -> Option<usize> {
        match self.advance(text, false) {
            CallBoundary::Resync { at } => Some(at),
            CallBoundary::Complete { .. }
            | CallBoundary::Recover { .. }
            | CallBoundary::SkipMalformed { .. }
            | CallBoundary::Pending
            | CallBoundary::Malformed => None,
        }
    }

    fn reset(&mut self) {
        let context = self.context;
        *self = Self::new(context);
    }
}

/// K3-owned native state. [`GuidedRouted`] adds the shared guided-JSON mode.
pub(crate) struct KimiK3Native {
    token_policy: Option<MalformedToolCallPolicy>,
    incomplete: bool,
    buffer: String,
    prose: ProseControlState,
    mode: Mode,
    active_call: Option<ActiveCall>,
    call_header_scan: Option<KimiK3HeaderScan>,
    call_boundary: KimiK3CallBoundary,
    tools_open: String,
    tools_return_mode: Option<Mode>,
    next_tool_index: usize,
    call_ids: Vec<String>,
    warned_trailing_after_done: bool,
    response_framing: ResponseFraming,
    json_answer: JsonAnswer,
}

impl KimiK3Native {
    fn new() -> Self {
        Self {
            token_policy: None,
            incomplete: false,
            buffer: String::new(),
            prose: ProseControlState::default(),
            mode: Mode::Idle,
            active_call: None,
            call_header_scan: None,
            call_boundary: KimiK3CallBoundary::new(CallBoundaryContext::Native),
            tools_open: String::new(),
            tools_return_mode: None,
            next_tool_index: 0,
            call_ids: Vec::new(),
            warned_trailing_after_done: false,
            response_framing: ResponseFraming::default(),
            json_answer: JsonAnswer::default(),
        }
    }

    fn drain(&mut self, flush: bool, output: &mut UnifiedParserOutput) -> anyhow::Result<()> {
        loop {
            // See [`JsonAnswer`]: only the visible answer is scanned.
            if matches!(self.mode, Mode::Idle | Mode::Response) {
                match self.json_answer.scan(&self.buffer, flush) {
                    JsonAnswerScan::Pending => break,
                    JsonAnswerScan::Text(length) if length > 0 => {
                        output.push_text(self.buffer.drain(..length).collect::<String>());
                        self.prose.clear();
                        continue;
                    }
                    JsonAnswerScan::Text(_) | JsonAnswerScan::Inactive => {}
                }
            }
            if matches!(self.mode, Mode::Idle | Mode::Response | Mode::Reasoning)
                && self.buffer.contains('<')
            {
                let control = self.prose.classify(
                    &self.buffer,
                    ALL_MARKERS.iter().flat_map(|marker| marker.variants()),
                    flush,
                    |text, at, flush| {
                        let suffix = &text[at..];
                        if !flush
                            && CALL_OPEN
                                .variants()
                                .any(|marker| marker.starts_with(suffix))
                        {
                            return ProseGrammarSpan::Pending;
                        }
                        if CALL_OPEN.prefix_len(suffix).is_none() {
                            return ProseGrammarSpan::NotOwned;
                        }
                        if !flush {
                            return ProseGrammarSpan::Pending;
                        }
                        let mut boundary = KimiK3CallBoundary::new(CallBoundaryContext::Native);
                        boundary
                            .end_append(suffix, suffix, true, 0)
                            .map(ProseGrammarSpan::Owned)
                            .unwrap_or(ProseGrammarSpan::Pending)
                    },
                );
                let (length, waiting, unmatched) = match control {
                    ProseControl::Literal(length) => (length, false, false),
                    ProseControl::Pending(at) => (at, true, false),
                    ProseControl::Unmatched(at) => (at, false, true),
                    ProseControl::Ordinary => (0, false, false),
                };
                if length > 0 {
                    let text: String = self.buffer.drain(..length).collect();
                    self.prose.consume(&text);
                    if self.mode == Mode::Reasoning {
                        output.push_reasoning(text);
                    } else {
                        self.json_answer.note_text(&text);
                        output.push_text(text);
                    }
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
            let previous_mode = self.mode;
            let progressed = match self.mode {
                Mode::Idle => self.drain_idle(flush, output),
                Mode::Reasoning => self.drain_reasoning(flush, output),
                Mode::Response => self.drain_response(flush, output),
                Mode::Tools => self.drain_tools(flush, output),
                Mode::Call => self.drain_call(flush, output),
                Mode::Done => self.drain_done(flush),
            };
            if self.incomplete && self.token_policy == Some(MalformedToolCallPolicy::Reject) {
                return Err(MalformedToolCall {
                    reason: "malformed or incomplete Kimi K3 call",
                }
                .into());
            }
            if self.mode != previous_mode {
                self.prose.clear();
            }
            if !progressed {
                break;
            }
        }
        Ok(())
    }

    fn drain_done(&mut self, flush: bool) -> bool {
        let mut rest = self.buffer.as_str();
        loop {
            let trimmed = rest.trim_start();
            if let Some(after) = trimmed.strip_prefix(END_OF_MSG) {
                rest = after;
                continue;
            }
            rest = trimmed;
            break;
        }
        if rest.is_empty() {
            self.buffer.clear();
            return false;
        }
        if !flush && END_OF_MSG.starts_with(rest) {
            let keep = rest.to_string();
            self.buffer = keep;
            return false;
        }
        if !self.warned_trailing_after_done {
            self.warned_trailing_after_done = true;
            tracing::warn!(
                why = "kimi_k3_trailing_after_message_end",
                dropped_bytes = rest.len(),
                "discarding Kimi K3 output after message end"
            );
        }
        self.buffer.clear();
        false
    }

    fn consume_response_open(&mut self) -> bool {
        if !self.consume(RESPONSE_OPEN) {
            return false;
        }
        self.tools_open.clear();
        self.tools_return_mode = None;
        self.mode = Mode::Response;
        true
    }

    fn drain_idle(&mut self, flush: bool, output: &mut UnifiedParserOutput) -> bool {
        if self.consume_assistant_message_open() {
            return true;
        }
        if self
            .consume_any_at_start(&[THINK_OPEN, SHORT_THINK_OPEN])
            .is_some()
        {
            self.mode = Mode::Reasoning;
            return true;
        }
        if self.consume_response_open() {
            return true;
        }
        if self.consume_tools_open(Mode::Idle) {
            self.mode = Mode::Tools;
            return true;
        }
        if self.consume_call_open(Mode::Tools, flush, output) {
            if self.active_call.is_some() {
                self.mode = Mode::Call;
            }
            return true;
        }
        if self.consume_message_end() {
            self.mode = Mode::Done;
            return true;
        }
        if let Some(len) = self.consume_any_at_start(&[
            THINK_CLOSE,
            RESPONSE_CLOSE,
            TOOLS_CLOSE,
            CALL_CLOSE,
            ARG_OPEN,
            ARG_CLOSE,
            JSON_OPEN,
            JSON_CLOSE,
        ]) {
            tracing::warn!(
                why = "kimi_k3_orphan_marker",
                skipped_bytes = len,
                "stripping orphan Kimi K3 XTML marker"
            );
            return true;
        }
        self.emit_safe(flush, IDLE_MARKERS, output, |output, text| {
            output.push_text(text)
        })
    }

    fn drain_reasoning(&mut self, flush: bool, output: &mut UnifiedParserOutput) -> bool {
        if self.consume_reasoning_close(flush) {
            self.mode = Mode::Idle;
            return true;
        }
        if self.consume_response_open() {
            tracing::warn!(
                why = "kimi_k3_elided_think_close",
                "recovering Kimi K3 response channel without a think close"
            );
            return true;
        }
        if self.consume_tools_open(Mode::Reasoning) {
            tracing::warn!(
                why = "kimi_k3_elided_think_close",
                "recovering Kimi K3 tools channel without a think close"
            );
            self.mode = Mode::Tools;
            return true;
        }
        if self.consume_call_open(Mode::Reasoning, flush, output) {
            tracing::warn!(
                why = "kimi_k3_elided_think_close",
                "recovering Kimi K3 call without a think close"
            );
            if self.active_call.is_some() {
                self.mode = Mode::Call;
            }
            return true;
        }
        if self.consume_message_end() {
            self.mode = Mode::Done;
            return true;
        }
        if self.consume_reasoning_structure(flush) {
            return true;
        }
        if let Some(len) = self.consume_any_at_start(&[
            SHORT_THINK_OPEN,
            THINK_OPEN,
            RESPONSE_CLOSE,
            TOOLS_CLOSE,
            CALL_CLOSE,
            ARG_CLOSE,
            JSON_CLOSE,
        ]) {
            tracing::warn!(
                why = "kimi_k3_orphan_marker_in_reasoning",
                skipped_bytes = len,
                "quarantining orphan Kimi K3 structure inside reasoning"
            );
            return true;
        }
        self.emit_safe(flush, REASONING_MARKERS, output, |output, text| {
            output.push_reasoning(text)
        })
    }

    fn drain_response(&mut self, flush: bool, output: &mut UnifiedParserOutput) -> bool {
        // XTML channel controls are structural in an open response, including orphans.
        // Call parsing keeps marker-looking argument strings out of this drain.
        if let Some(len) = self.consume_any_at_start(&[
            SHORT_THINK_OPEN,
            SHORT_THINK_CLOSE,
            THINK_OPEN,
            THINK_CLOSE,
            RESPONSE_OPEN,
        ]) {
            tracing::warn!(
                why = "kimi_k3_orphan_marker_in_response",
                skipped_bytes = len,
                "quarantining orphan Kimi K3 structure inside response"
            );
            return true;
        }
        if self.consume(RESPONSE_CLOSE) {
            self.mode = Mode::Idle;
            return true;
        }
        if self.consume_tools_open(Mode::Idle) {
            self.mode = Mode::Tools;
            return true;
        }
        if self.consume_call_open(Mode::Response, flush, output) {
            if self.active_call.is_some() {
                self.mode = Mode::Call;
            }
            return true;
        }
        if self.consume_message_end() {
            self.mode = Mode::Done;
            return true;
        }
        self.emit_safe(flush, RESPONSE_MARKERS, output, |output, text| {
            output.push_text(text)
        })
    }

    fn drain_tools(&mut self, flush: bool, output: &mut UnifiedParserOutput) -> bool {
        if self.consume_response_open() {
            return true;
        }
        if self.consume_call_open(Mode::Tools, flush, output) {
            if self.active_call.is_some() {
                self.mode = Mode::Call;
            }
            return true;
        }
        if self.consume(TOOLS_CLOSE) {
            self.tools_open.clear();
            self.mode = self.tools_return_mode.take().unwrap_or(Mode::Idle);
            return true;
        }
        if self.consume_message_end() {
            self.mode = Mode::Done;
            return true;
        }
        self.drop_safe(flush, TOOLS_MARKERS)
    }

    fn reject_malformed_call(&mut self) -> bool {
        if self.token_policy != Some(MalformedToolCallPolicy::Reject) {
            return false;
        }
        self.incomplete = true;
        true
    }

    fn drain_call(&mut self, flush: bool, output: &mut UnifiedParserOutput) -> bool {
        let boundary = self.call_boundary.advance(&self.buffer, flush);
        let malformed = match boundary {
            CallBoundary::Complete { .. } => self.call_boundary.completed_arguments.is_none(),
            CallBoundary::Pending => flush,
            _ => true,
        };
        if malformed && self.reject_malformed_call() {
            return false;
        }
        match boundary {
            CallBoundary::Complete { body_end, consumed } => {
                self.complete_call(body_end, consumed, output);
                true
            }
            CallBoundary::Recover { body_end } => {
                tracing::warn!(
                    why = "kimi_k3_recovered_missing_call_close",
                    recovered_bytes = body_end,
                    "recovering delimiter-terminated Kimi K3 call before an outer boundary"
                );
                self.complete_call(body_end, body_end, output);
                self.consume_response_open();
                true
            }
            CallBoundary::Resync { at } => {
                tracing::warn!(
                    why = "kimi_k3_resynchronized_after_incomplete_call",
                    skipped_bytes = at,
                    "dropping malformed Kimi K3 call and resuming at the next call"
                );
                self.buffer.drain(..at);
                self.abandon_active_call(output);
                self.call_header_scan = None;
                self.call_boundary.reset();
                self.mode = Mode::Tools;
                true
            }
            CallBoundary::SkipMalformed { consumed } => {
                tracing::warn!(
                    why = "kimi_k3_malformed_call_body",
                    skipped_bytes = consumed,
                    "dropping malformed Kimi K3 call before the next channel"
                );
                self.buffer.drain(..consumed);
                self.abandon_active_call(output);
                self.call_header_scan = None;
                self.call_boundary.reset();
                self.mode = Mode::Tools;
                true
            }
            CallBoundary::Pending if !flush => {
                let boundary = &self.call_boundary;
                if boundary.restart_prefix.is_some() || !boundary.restart_calls.is_empty() {
                    return false;
                }
                let progress_limit = if boundary.return_channel == Mode::Tools
                    && boundary.string_argument
                    && RESPONSE_CLOSE
                        .variants()
                        .any(|marker| marker.starts_with(&self.buffer[boundary.scanned..]))
                {
                    boundary.scanned
                } else {
                    self.buffer.len()
                };
                if let Some(call) = self.active_call.as_mut()
                    && !call.name.is_empty()
                    && let Some(delta) = call.arguments.advance(
                        &self.buffer[..progress_limit],
                        self.call_boundary
                            .json_closes
                            .iter()
                            .chain(&self.call_boundary.outer_closes)
                            .chain(
                                self.call_boundary
                                    .response_open
                                    .as_ref()
                                    .map(|(hit, _)| hit),
                            )
                            .map(|hit| hit.at)
                            .min()
                            .unwrap_or(self.call_boundary.scanned)
                            .min(progress_limit),
                        &mut call.progress,
                    )
                {
                    let index = delta.tool_index;
                    if self.call_ids.len() <= index {
                        self.call_ids.resize(index + 1, String::new());
                        self.call_ids[index] = call.id.clone();
                        self.next_tool_index += 1;
                    }
                    output.push_call(delta);
                }
                false
            }
            CallBoundary::Pending | CallBoundary::Malformed => {
                self.incomplete = true;
                tracing::warn!(
                    why = "kimi_k3_incomplete_call",
                    buffered_bytes = self.buffer.len(),
                    "dropping incomplete Kimi K3 call at EOF"
                );
                self.buffer.clear();
                self.abandon_active_call(output);
                self.call_boundary.reset();
                self.mode = Mode::Tools;
                true
            }
        }
    }

    fn complete_call(
        &mut self,
        _body_end: usize,
        consumed: usize,
        output: &mut UnifiedParserOutput,
    ) {
        let arguments = self.call_boundary.take_arguments();
        self.buffer.drain(..consumed);
        self.call_boundary.reset();
        self.finish_call(arguments, output);
    }

    fn abandon_active_call(&mut self, output: &mut UnifiedParserOutput) {
        if let Some(call) = self.active_call.take() {
            let tool_index = call.progress.tool_index;
            if call.progress.published() {
                output.push_abandoned_call(tool_index);
            }
        }
    }

    fn finish_call(&mut self, arguments: Option<String>, output: &mut UnifiedParserOutput) {
        let Some(mut call) = self.active_call.take() else {
            self.mode = Mode::Tools;
            return;
        };
        self.mode = call.return_mode;
        if call.name.is_empty() {
            tracing::warn!(
                why = "kimi_k3_missing_tool_name",
                "dropping Kimi K3 call without a tool name"
            );
            return;
        }
        let Some(arguments) = arguments else {
            tracing::warn!(
                why = "kimi_k3_malformed_call_body",
                "dropping malformed Kimi K3 call"
            );
            return;
        };

        let tool_index = call.progress.tool_index;
        if !call.progress.published() {
            self.next_tool_index += 1;
            self.call_ids.resize(tool_index + 1, String::new());
            self.call_ids[tool_index] = call.id;
        }
        if let Some(delta) = call.progress.finish_json(&arguments) {
            output.push_call(delta);
        }
    }

    fn consume_call_open(
        &mut self,
        return_mode: Mode,
        flush: bool,
        _output: &mut UnifiedParserOutput,
    ) -> bool {
        let Some(open_len) = CALL_OPEN.prefix_len(&self.buffer) else {
            self.call_header_scan = None;
            return false;
        };

        let scan = self
            .call_header_scan
            .get_or_insert_with(KimiK3HeaderScan::new);
        let separator = scan.advance(&self.buffer[open_len..], flush);
        let Some((sep_at, sep_len)) = separator else {
            if flush {
                if self.reject_malformed_call() {
                    return true;
                }
                tracing::warn!(
                    why = "kimi_k3_incomplete_call_header",
                    skipped_bytes = self.buffer.len(),
                    "dropping incomplete Kimi K3 call header at EOF"
                );
                if let Some((_, consumed)) = parse_attrs_prefix(&self.buffer[open_len..]) {
                    self.buffer.drain(..open_len + consumed);
                    self.emit_safe(true, IDLE_MARKERS, _output, |output, text| {
                        output.push_text(text)
                    });
                } else {
                    self.buffer.clear();
                }
                self.call_header_scan = None;
                return true;
            }
            return false;
        };

        self.call_header_scan = None;
        let header_end = open_len + sep_at;
        let Some(attrs) = parse_attrs(&self.buffer[open_len..header_end]) else {
            if self.reject_malformed_call() {
                return true;
            }
            let malformed_len = header_end + sep_len;
            let competitors: &[Marker] = match self.mode {
                Mode::Idle => &[
                    TOOLS_OPEN,
                    CALL_OPEN,
                    RESPONSE_OPEN,
                    THINK_OPEN,
                    ASSISTANT_MESSAGE_OPEN,
                ],
                Mode::Reasoning | Mode::Tools => &[TOOLS_OPEN, CALL_OPEN, RESPONSE_OPEN],
                _ => &[TOOLS_OPEN, CALL_OPEN],
            };
            // Earlier malformed openers cannot restart scans over the same suffix.
            let malformed_len = competitors
                .iter()
                .flat_map(|marker| marker.variants())
                .filter_map(|marker| {
                    self.buffer[open_len..malformed_len]
                        .rfind(marker)
                        .map(|at| open_len + at)
                })
                .max()
                .unwrap_or(malformed_len);
            tracing::warn!(
                why = "kimi_k3_malformed_call_header",
                skipped_bytes = malformed_len,
                "dropping malformed Kimi K3 call header"
            );
            self.buffer.drain(..malformed_len);
            return true;
        };
        let name = attr_value(&attrs, "tool").unwrap_or_default();
        // Decoded pieces arrive shielded, and the output restores only arguments.
        let name = match self.token_policy {
            Some(_) => restore_guided_literals(name),
            None => name.to_string(),
        };
        if name.is_empty() && self.reject_malformed_call() {
            return true;
        }
        // XTML indices restart on every response and are not conversation-wide IDs.
        let id = format!("call-{}", Uuid::new_v4());
        self.active_call = Some(ActiveCall {
            progress: KimiProgress::new(self.next_tool_index, name.clone()),
            arguments: NativeArguments::new(header_end + sep_len),
            name,
            id,
            return_mode,
        });
        self.call_boundary.begin(header_end + sep_len, self.mode);
        true
    }

    fn consume_tools_open(&mut self, return_mode: Mode) -> bool {
        let Some(len) = TOOLS_OPEN.prefix_len(&self.buffer) else {
            return false;
        };
        self.tools_open = self.buffer[..len].to_string();
        self.buffer.drain(..len);
        self.tools_return_mode = Some(return_mode);
        true
    }

    fn consume_assistant_message_open(&mut self) -> bool {
        let Some((attrs, header_len)) = parse_tag_header(&self.buffer, MESSAGE_OPEN) else {
            return false;
        };
        if attr_value(&attrs, "role") != Some("assistant") {
            return false;
        }
        self.buffer.drain(..header_len);
        true
    }

    fn consume_reasoning_structure(&mut self, flush: bool) -> bool {
        let Some((open, close)) = [(ARG_OPEN, ARG_CLOSE), (JSON_OPEN, JSON_CLOSE)]
            .into_iter()
            .find(|(open, _)| open.prefix_len(&self.buffer).is_some())
        else {
            return false;
        };
        let open_len = open.prefix_len(&self.buffer).expect("matched opener");
        let Some((sep_at, sep_len)) = SEP_MARKER.find(&self.buffer[open_len..]) else {
            if flush {
                self.buffer.clear();
                return true;
            }
            return false;
        };
        let value_start = open_len + sep_at + sep_len;
        let close_hit = if close.canonical == JSON_CLOSE.canonical {
            find_first_outside_strings(
                &self.buffer[value_start..],
                [close.canonical, close.spaced.expect("paired marker")],
            )
        } else {
            close.find(&self.buffer[value_start..])
        };
        let Some((close_at, close_len)) = close_hit else {
            if flush {
                self.buffer.clear();
                return true;
            }
            return false;
        };
        let consumed = value_start + close_at + close_len;
        self.buffer.drain(..consumed);
        tracing::warn!(
            why = "kimi_k3_structure_in_reasoning",
            skipped_bytes = consumed,
            "quarantining Kimi K3 argument/json structure inside reasoning"
        );
        true
    }

    fn consume_reasoning_close(&mut self, flush: bool) -> bool {
        if self.consume(SHORT_THINK_CLOSE) {
            return true;
        }
        let Some(head_len) = THINK_CLOSE_HEAD.prefix_len(&self.buffer) else {
            return false;
        };
        if let Some(sep_len) = SEP_MARKER.prefix_len(&self.buffer[head_len..]) {
            self.buffer.drain(..head_len + sep_len);
            return true;
        }
        let tail = &self.buffer[head_len..];
        if tail.is_empty() && flush
            || [OPEN, CLOSE, END_OF_MSG]
                .iter()
                .any(|marker| tail.starts_with(marker))
        {
            self.buffer.drain(..head_len);
            return true;
        }
        false
    }

    fn consume_message_end(&mut self) -> bool {
        self.consume(MESSAGE_CLOSE) || self.consume(Marker::single(END_OF_MSG))
    }

    fn consume(&mut self, marker: Marker) -> bool {
        let Some(len) = marker.prefix_len(&self.buffer) else {
            return false;
        };
        self.buffer.drain(..len);
        true
    }

    fn consume_any_at_start(&mut self, markers: &[Marker]) -> Option<usize> {
        let len = markers
            .iter()
            .filter_map(|marker| marker.prefix_len(&self.buffer))
            .min()?;
        self.buffer.drain(..len);
        Some(len)
    }

    fn emit_safe(
        &mut self,
        flush: bool,
        markers: &[Marker],
        output: &mut UnifiedParserOutput,
        emit: impl FnOnce(&mut UnifiedParserOutput, String),
    ) -> bool {
        let len = safe_len(&self.buffer, markers, flush).min(self.buffer.len().saturating_sub(
            if flush {
                0
            } else {
                self.prose.punctuation_holdback(&self.buffer)
            },
        ));
        if len == 0 {
            return false;
        }
        let text: String = self.buffer.drain(..len).collect();
        self.prose.consume(&text);
        if matches!(self.mode, Mode::Idle | Mode::Response) {
            self.json_answer.note_text(&text);
        }
        emit(output, text);
        true
    }

    fn drop_safe(&mut self, flush: bool, markers: &[Marker]) -> bool {
        let len = safe_len(&self.buffer, markers, flush);
        if len == 0 {
            return false;
        }
        self.buffer.drain(..len);
        true
    }

    fn reset_state(&mut self) {
        self.incomplete = false;
        self.prose.clear();
        self.mode = Mode::Idle;
        self.active_call = None;
        self.call_header_scan = None;
        self.call_boundary.reset();
        self.tools_open.clear();
        self.tools_return_mode = None;
        self.next_tool_index = 0;
        self.call_ids.clear();
        self.warned_trailing_after_done = false;
        self.json_answer.reset(self.response_framing);
    }
}

impl NativeUnified for KimiK3Native {
    fn set_response_framing(&mut self, framing: ResponseFraming) {
        self.response_framing = framing;
        self.json_answer.reset(framing);
    }

    fn has_pending_native_tool_call(&self) -> bool {
        self.token_policy.is_some() && self.active_call.is_some()
    }

    fn set_tool_policy(&mut self, policy: ToolCallPolicy) -> bool {
        let Some(malformed) = &mut self.token_policy else {
            return false;
        };
        *malformed = policy.malformed;
        true
    }

    fn native_tool_completion(&self) -> Option<NativeToolCompletion> {
        self.token_policy.map(|_| {
            if self.incomplete {
                NativeToolCompletion::IncompleteCall
            } else {
                NativeToolCompletion::NoIncompleteCall
            }
        })
    }

    fn preserve_special_tokens(&self) -> bool {
        true
    }

    fn tool_call_id(&self, tool_index: usize) -> Option<&str> {
        self.call_ids.get(tool_index).map(String::as_str)
    }

    fn guided_reasoning(&self) -> Option<GuidedReasoning> {
        Some(GuidedReasoning::Channel(GuidedChannel {
            find_open: guided_find_open,
            find_close: |haystack, _, _| guided_find_close(haystack),
            find_turn_end: |haystack, _, _| guided_find_turn_end(haystack),
            find_transition: guided_find_transition,
            find_stray: guided_find_stray,
            find_routing: guided_find_routing,
            holdback: guided_holdback,
            strip_text: guided_strip_text,
            // Kimi does not need Spark's cleanup of narrated ATEM syntax.
            reasoning_filter: None,
            competitors: GUIDED_COMPETITORS,
            close_markers: GUIDED_CLOSE_MARKERS,
            response_literal_markers: RESPONSE_LITERAL_MARKERS,
            header_pending: None,
            envelope_owned: false,
        }))
    }

    fn guided_grammar(&self) -> GuidedGrammar {
        GuidedGrammar {
            control_markers: ALL_MARKERS
                .iter()
                .flat_map(|marker| marker.variants())
                .map(str::to_string)
                .collect(),
            invoke_start: CALL_OPEN.canonical.to_string(),
            invoke_start_alternates: Vec::new(),
            invoke_end: CALL_CLOSE.canonical.to_string(),
            native_body_start: None,
            invoke_boundary_factory: Some(InvokeBoundaryFactory::custom(kimi_k3_call_boundary)),
            guided_prefix_policy: None,
            guided_prefix_factory: None,
        }
    }

    fn apply_native_init(&mut self, init: &UnifiedParserInit) -> anyhow::Result<()> {
        self.buffer.clear();
        self.reset_state();
        self.restore_native_state(init.starting_state);
        Ok(())
    }

    fn restore_native_state(&mut self, starting_state: UnifiedParserStartingState) {
        self.mode = match starting_state {
            UnifiedParserStartingState::None => Mode::Idle,
            UnifiedParserStartingState::Reasoning => Mode::Reasoning,
            UnifiedParserStartingState::Response => Mode::Response,
        };
    }

    fn push_native(&mut self, delta: &str, output: &mut UnifiedParserOutput) -> anyhow::Result<()> {
        self.buffer.push_str(delta);
        self.drain(false, output)
    }

    fn finish_native(&mut self, output: &mut UnifiedParserOutput) -> anyhow::Result<()> {
        self.drain(true, output)?;
        match self.mode {
            Mode::Idle | Mode::Response => output.push_text(std::mem::take(&mut self.buffer)),
            Mode::Reasoning => output.push_reasoning(std::mem::take(&mut self.buffer)),
            Mode::Tools | Mode::Call | Mode::Done => {
                self.buffer.clear();
                self.tools_open.clear();
            }
        }
        self.mode = Mode::Idle;
        self.active_call = None;
        self.call_header_scan = None;
        self.call_boundary.reset();
        Ok(())
    }

    fn reset_native(&mut self) -> String {
        let mut buffered = std::mem::take(&mut self.tools_open);
        buffered.push_str(&std::mem::take(&mut self.buffer));
        self.reset_state();
        buffered
    }
}

/// Dedicated control IDs for Kimi K3.
pub const CONTROLS: &[(u32, &str)] = &[
    (163587, OPEN),
    (163588, CLOSE),
    (163589, "<|sep|>"),
    (163586, END_OF_MSG),
];

/// Only whole controls in [`CONTROLS`] introduce markers. Text is literal.
pub fn with_decoded_pieces() -> Box<dyn UnifiedParser> {
    let mut parser = GuidedRouted::new(KimiK3Native::new());
    parser.native.token_policy = Some(MalformedToolCallPolicy::Drop);
    parser.controls = CONTROLS;
    Box::new(parser)
}

/// Build a native and guided Kimi K3 parser for one request stream.
pub(crate) fn kimi_k3_unified(_tools: &[Tool]) -> Box<dyn UnifiedParser> {
    Box::new(GuidedRouted::new(KimiK3Native::new()))
}

const GUIDED_COMPETITORS: &[&str] = &[
    "<|open|>think<|sep|>",
    "<|open|> think <|sep|>",
    "<|close|>think<|sep|>",
    "<|close|> think <|sep|>",
    "<|open|>response<|sep|>",
    "<|open|> response <|sep|>",
    "<|close|>message<|sep|>",
    "<|close|> message <|sep|>",
    END_OF_MSG,
];
const GUIDED_CLOSE_MARKERS: &[&str] = &["<|close|>think<|sep|>", "<|close|> think <|sep|>"];
const RESPONSE_LITERAL_MARKERS: &[&str] = &[
    "<|open|>think<|sep|>",
    "<|open|> think <|sep|>",
    "<|close|>think<|sep|>",
    "<|close|> think <|sep|>",
];

fn guided_find_open(
    haystack: &str,
    _flush: bool,
    _state: GuidedChannelState,
) -> Option<(usize, usize)> {
    THINK_OPEN.find(haystack)
}

fn guided_find_close(haystack: &str) -> Option<(usize, usize)> {
    THINK_CLOSE.find(haystack).or_else(|| {
        THINK_CLOSE_HEAD
            .variants()
            .filter_map(|head| {
                haystack.match_indices(head).find_map(|(at, _)| {
                    let tail = &haystack[at + head.len()..];
                    [OPEN, CLOSE, END_OF_MSG]
                        .iter()
                        .any(|marker| tail.starts_with(marker))
                        .then_some((at, head.len()))
                        .or_else(|| {
                            tail.trim_start()
                                .as_bytes()
                                .first()
                                .filter(|byte| matches!(byte, b'{' | b'['))
                                .map(|_| (at, head.len()))
                        })
                })
            })
            .min_by_key(|(at, _)| *at)
    })
}

fn guided_find_turn_end(haystack: &str) -> Option<(usize, usize)> {
    Marker::single(END_OF_MSG).find(haystack)
}

fn guided_find_transition(
    haystack: &str,
    _flush: bool,
    _state: GuidedChannelState,
) -> Option<(usize, usize)> {
    RESPONSE_OPEN.find(haystack)
}

fn guided_find_stray(
    _haystack: &str,
    _flush: bool,
    _state: GuidedChannelState,
) -> Option<(usize, usize)> {
    None
}

fn guided_find_routing(
    haystack: &str,
    flush: bool,
    state: GuidedChannelState,
) -> Option<(usize, usize)> {
    guided_find_transition(haystack, flush, state)
}

fn guided_holdback(haystack: &str, _state: GuidedChannelState) -> usize {
    haystack.len()
        - safe_len(
            haystack,
            &[THINK_OPEN, THINK_CLOSE, THINK_CLOSE_HEAD, RESPONSE_OPEN],
            false,
        )
}

/// Response-mode think controls stay out of the guided control set so they cannot
/// open a reasoning span, but like the native Response path they are XTML
/// structure, not visible prose.
fn guided_strip_text(text: &str) -> String {
    RESPONSE_LITERAL_MARKERS
        .iter()
        .fold(text.to_string(), |text, marker| text.replace(marker, ""))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BareCallPrefix {
    NoMatch,
    Pending,
    Complete(usize),
}

#[derive(Default)]
struct GuidedBareCallPrefix {
    scanned: usize,
    stage: GuidedBareCallPrefixStage,
    consumed: usize,
    pending_marker: Option<usize>,
    result: Option<BareCallPrefix>,
}

#[derive(Default)]
enum GuidedBareCallPrefixStage {
    #[default]
    Open,
    Whitespace,
    Tool {
        matched: usize,
    },
    Quote,
    Header {
        first: bool,
        name_closed: bool,
    },
}

impl GuidedBareCallPrefix {
    fn advance(&mut self, text: &str) -> BareCallPrefix {
        if let Some(result) = self.result {
            return result;
        }
        if matches!(self.stage, GuidedBareCallPrefixStage::Open) {
            let Some(open_len) = CALL_OPEN
                .variants()
                .find_map(|marker| text.starts_with(marker).then_some(marker.len()))
            else {
                return if CALL_OPEN.variants().any(|marker| marker.starts_with(text)) {
                    BareCallPrefix::Pending
                } else {
                    self.result = Some(BareCallPrefix::NoMatch);
                    BareCallPrefix::NoMatch
                };
            };
            self.scanned = open_len;
            self.stage = GuidedBareCallPrefixStage::Whitespace;
            count_guided_prefix_bytes(open_len);
        }
        while self.scanned < text.len() {
            match &mut self.stage {
                GuidedBareCallPrefixStage::Open => unreachable!(),
                GuidedBareCallPrefixStage::Whitespace => {
                    let ch = text[self.scanned..].chars().next().expect("header suffix");
                    if ch.is_whitespace() {
                        self.scanned += ch.len_utf8();
                        count_guided_prefix_bytes(ch.len_utf8());
                    } else {
                        self.stage = GuidedBareCallPrefixStage::Tool { matched: 0 };
                    }
                }
                GuidedBareCallPrefixStage::Tool { matched } => {
                    let expected = b"tool=";
                    let byte = text.as_bytes()[self.scanned];
                    count_guided_prefix_bytes(1);
                    if byte != expected[*matched] {
                        self.result = Some(BareCallPrefix::NoMatch);
                        break;
                    }
                    self.scanned += 1;
                    *matched += 1;
                    if *matched == expected.len() {
                        self.stage = GuidedBareCallPrefixStage::Quote;
                    }
                }
                GuidedBareCallPrefixStage::Quote => {
                    count_guided_prefix_bytes(1);
                    if text.as_bytes()[self.scanned] != b'"' {
                        self.result = Some(BareCallPrefix::NoMatch);
                        break;
                    }
                    self.scanned += 1;
                    self.consumed = self.scanned;
                    self.stage = GuidedBareCallPrefixStage::Header {
                        first: true,
                        name_closed: false,
                    };
                }
                GuidedBareCallPrefixStage::Header { first, name_closed } => {
                    if let Some(at) = self.pending_marker {
                        let rest = &text[at..];
                        if ALL_MARKERS.iter().any(|marker| {
                            marker.variants().any(|variant| rest.starts_with(variant))
                        }) {
                            self.result = Some(BareCallPrefix::Complete(self.consumed));
                            break;
                        }
                        if ALL_MARKERS.iter().any(|marker| {
                            marker.variants().any(|variant| variant.starts_with(rest))
                        }) {
                            break;
                        }
                        self.pending_marker = None;
                    }
                    let ch = text[self.scanned..].chars().next().expect("header body");
                    count_guided_prefix_bytes(ch.len_utf8());
                    if (*first || *name_closed) && matches!(ch, '{' | '[') {
                        self.result = Some(BareCallPrefix::Complete(self.consumed));
                        break;
                    }
                    *first = false;
                    if ch == '"' && !*name_closed {
                        *name_closed = true;
                        self.scanned += ch.len_utf8();
                        self.consumed = self.scanned;
                        continue;
                    }
                    if *name_closed {
                        self.result = Some(BareCallPrefix::NoMatch);
                        break;
                    }
                    if ch == '<' {
                        self.pending_marker = Some(self.scanned);
                    }
                    self.scanned += ch.len_utf8();
                }
            }
        }
        self.result.unwrap_or(BareCallPrefix::Pending)
    }
}

#[cfg(test)]
std::thread_local! {
    static GUIDED_PREFIX_EXAMINED_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn count_guided_prefix_bytes(bytes: usize) {
    #[cfg(test)]
    GUIDED_PREFIX_EXAMINED_BYTES.with(|examined| examined.set(examined.get() + bytes));
    #[cfg(not(test))]
    let _ = bytes;
}

fn safe_len(text: &str, markers: &[Marker], flush: bool) -> usize {
    // Every XTML channel marker, including each spaced variant, starts with '<'.
    if !text.contains('<') {
        return text.len();
    }
    if let Some(position) = markers
        .iter()
        .filter_map(|marker| marker.find(text).map(|(at, _)| at))
        .min()
    {
        return position;
    }
    if flush {
        return text.len();
    }
    let holdback = markers
        .iter()
        .flat_map(|marker| marker.variants())
        .filter_map(|marker| {
            marker
                .char_indices()
                .map(|(at, _)| at)
                .filter(|at| *at > 0)
                .rev()
                .find(|at| text.ends_with(&marker[..*at]))
        })
        .max()
        .unwrap_or_default();
    text.len() - holdback
}

fn parse_tag_header(text: &str, open: Marker) -> Option<(Vec<(String, String)>, usize)> {
    let open_len = open.prefix_len(text)?;
    let (sep_at, sep_len) = SEP_MARKER.find(&text[open_len..])?;
    let header_end = open_len + sep_at;
    Some((
        parse_attrs(&text[open_len..header_end])?,
        header_end + sep_len,
    ))
}

fn parse_call_header(text: &str) -> Option<(Vec<(String, String)>, usize)> {
    parse_tag_header(text, CALL_OPEN)
}

fn parse_call_body(body: &str) -> Option<String> {
    parse_call_body_ordered(body, false)
}

fn parse_call_body_ordered(body: &str, preserve_duplicates: bool) -> Option<String> {
    #[cfg(test)]
    crate::tool_calling::kimi_progress::count_work(2, body.len());
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return Some("{}".to_string());
    }

    if let Some(open_len) = JSON_OPEN.prefix_len(trimmed) {
        let (sep_at, sep_len) = SEP_MARKER.find(&trimmed[open_len..])?;
        let value_start = open_len + sep_at + sep_len;
        let close = find_first_outside_strings(
            &trimmed[value_start..],
            [
                JSON_CLOSE.canonical,
                JSON_CLOSE.spaced.expect("paired marker"),
            ],
        );
        let (close_at, close_len) = close.unwrap_or((trimmed.len() - value_start, 0));
        let value_end = value_start + close_at;
        if !trimmed[value_end + close_len..].trim().is_empty() {
            return None;
        }
        let raw = &trimmed[value_start..value_end];
        parsed_json_object(raw)?;
        if close.is_none() {
            tracing::warn!(
                why = "kimi_k3_recovered_missing_json_close",
                recovered_bytes = raw.len(),
                "recovering complete Kimi K3 JSON without its channel close"
            );
        }
        return Some(if preserve_duplicates {
            raw.trim().to_string()
        } else {
            compact_json(raw)
        });
    }

    let mut fields = Vec::<(String, String)>::new();
    let mut field_positions = HashMap::<String, usize>::new();
    let mut cursor = 0;
    while cursor < trimmed.len() {
        cursor += trimmed[cursor..].len() - trimmed[cursor..].trim_start().len();
        if cursor == trimmed.len() {
            break;
        }
        let open_len = ARG_OPEN.prefix_len(&trimmed[cursor..])?;
        let (sep_at, sep_len) = SEP_MARKER.find(&trimmed[cursor + open_len..])?;
        let header_end = cursor + open_len + sep_at;
        let attrs = parse_attrs(&trimmed[cursor + open_len..header_end])?;
        let value_start = header_end + sep_len;
        let key = attr_value(&attrs, "key").unwrap_or_default().to_string();
        let arg_type = attr_value(&attrs, "type").unwrap_or("string");
        let tail = &trimmed[value_start..];
        let close = ArgumentCloseScan::new(0, arg_type != "string")
            .advance(tail, true)
            .or_else(|| {
                // EOF recovery retains malformed typed JSON as a string; it cannot
                // authorize provisional fragments while a quoted value is still open.
                if arg_type == "string" {
                    return None;
                }
                let close = ArgumentCloseScan::new(0, false).advance(tail, true)?;
                tracing::warn!(
                    why = "kimi_k3_unterminated_typed_json",
                    recovered_bytes = close.at,
                    "recovering malformed typed JSON at the argument boundary"
                );
                Some(close)
            })?;
        let (close_at, close_len) = (close.at, close.len);
        let value_end = value_start + close_at;
        let field_end = value_end + close_len;
        let value = encode_argument_value(arg_type, &trimmed[value_start..value_end]);
        count_argument_field_lookup();
        if !preserve_duplicates && let Some(position) = field_positions.get(&key).copied() {
            fields[position].1 = value;
        } else {
            field_positions.insert(key.clone(), fields.len());
            fields.push((key, value));
        }
        cursor = field_end;
    }

    let mut output = String::from("{");
    for (position, (key, value)) in fields.iter().enumerate() {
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

#[derive(Clone, Copy)]
enum NextArgument {
    None,
    AfterClose(TokenHit),
    Header(TokenHit, HeaderPhase),
}

#[derive(Clone, Copy)]
enum HeaderPhase {
    Whitespace,
    Key,
    Quote,
    Value,
}

struct ArgumentCloseScan {
    cursor: usize,
    next_argument: NextArgument,
    json_value: bool,
    quoted: JsonStringState,
}

impl ArgumentCloseScan {
    fn new(cursor: usize, json_value: bool) -> Self {
        Self {
            cursor,
            next_argument: NextArgument::None,
            json_value,
            quoted: JsonStringState::default(),
        }
    }

    fn payload_end(&self) -> usize {
        match self.next_argument {
            NextArgument::None => self.cursor,
            NextArgument::AfterClose(close) | NextArgument::Header(close, _) => close.at,
        }
    }

    // NativeArguments and final normalization must agree before fragments commit.
    // A non-string argument owns quoted JSON markers; raw strings use XTML framing.
    fn advance(&mut self, text: &str, flush: bool) -> Option<TokenHit> {
        while self.cursor < text.len() {
            let suffix = &text[self.cursor..];
            let ch = suffix.chars().next()?;
            if matches!(self.next_argument, NextArgument::None)
                && self.json_value
                && self.quoted.advance(ch)
            {
                count_argument_scan(ch.len_utf8());
                self.cursor += ch.len_utf8();
                continue;
            }
            if !flush
                && ARG_CLOSE
                    .variants()
                    .any(|marker| suffix.len() < marker.len() && marker.starts_with(suffix))
            {
                break;
            }
            if let Some(close_len) = argument_close_len(suffix) {
                count_argument_scan(close_len);
                self.next_argument = NextArgument::AfterClose(TokenHit {
                    at: self.cursor,
                    len: close_len,
                });
                self.cursor += close_len;
                continue;
            }

            match self.next_argument {
                NextArgument::AfterClose(close) => {
                    if ch.is_whitespace() {
                        count_argument_scan(ch.len_utf8());
                        self.cursor += ch.len_utf8();
                        continue;
                    }
                    if let Some(open_len) = ARG_OPEN.prefix_len(suffix) {
                        count_argument_scan(open_len);
                        self.cursor += open_len;
                        self.next_argument = NextArgument::Header(close, HeaderPhase::Whitespace);
                        continue;
                    }
                    if !flush
                        && ALL_MARKERS
                            .iter()
                            .flat_map(|marker| marker.variants())
                            .any(|marker| marker.starts_with(suffix) || suffix.starts_with(marker))
                    {
                        break;
                    }
                    self.next_argument = NextArgument::None;
                }
                NextArgument::Header(close, phase) => {
                    if let Some(sep_len) = SEP_MARKER.prefix_len(suffix) {
                        count_argument_scan(sep_len);
                        if matches!(phase, HeaderPhase::Whitespace) {
                            return Some(close);
                        }
                        self.next_argument = NextArgument::None;
                        self.cursor += sep_len;
                        continue;
                    }
                    if SEP_MARKER
                        .variants()
                        .any(|marker| marker.starts_with(suffix))
                    {
                        break;
                    }
                    let next_phase = match phase {
                        HeaderPhase::Whitespace if ch.is_whitespace() => HeaderPhase::Whitespace,
                        HeaderPhase::Whitespace if ch.is_alphanumeric() || ch == '_' => {
                            HeaderPhase::Key
                        }
                        HeaderPhase::Key if ch.is_alphanumeric() || ch == '_' => HeaderPhase::Key,
                        HeaderPhase::Key if ch == '=' => HeaderPhase::Quote,
                        HeaderPhase::Quote if ch == '"' => HeaderPhase::Value,
                        HeaderPhase::Value if ch == '"' => HeaderPhase::Whitespace,
                        HeaderPhase::Value => HeaderPhase::Value,
                        HeaderPhase::Whitespace | HeaderPhase::Key | HeaderPhase::Quote => {
                            self.next_argument = NextArgument::None;
                            continue;
                        }
                    };
                    count_argument_scan(ch.len_utf8());
                    self.cursor += ch.len_utf8();
                    self.next_argument = NextArgument::Header(close, next_phase);
                    continue;
                }
                NextArgument::None => {}
            }
            count_argument_scan(ch.len_utf8());
            self.cursor += ch.len_utf8();
        }
        match self.next_argument {
            NextArgument::AfterClose(close) if flush => Some(close),
            _ => None,
        }
    }
}

fn argument_close_len(text: &str) -> Option<usize> {
    ARG_CLOSE
        .variants()
        .find(|marker| marker_matches(text, marker))
        .map(str::len)
}

fn marker_matches(text: &str, marker: &str) -> bool {
    if text.len() < marker.len() {
        return false;
    }
    text.as_bytes()
        .iter()
        .zip(marker.as_bytes())
        .take(marker.len())
        .all(|(actual, expected)| {
            count_argument_comparison();
            actual == expected
        })
}

#[cfg(test)]
std::thread_local! {
    static ARGUMENT_SCAN_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static ARGUMENT_MARKER_COMPARISONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static ARGUMENT_FIELD_LOOKUPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn count_argument_scan(bytes: usize) {
    #[cfg(test)]
    crate::tool_calling::kimi_progress::count_work(2, bytes);
    #[cfg(test)]
    ARGUMENT_SCAN_BYTES.with(|scanned| scanned.set(scanned.get() + bytes));
    #[cfg(not(test))]
    let _ = bytes;
}

fn count_argument_comparison() {
    #[cfg(test)]
    ARGUMENT_MARKER_COMPARISONS.with(|comparisons| comparisons.set(comparisons.get() + 1));
}

fn count_argument_field_lookup() {
    #[cfg(test)]
    ARGUMENT_FIELD_LOOKUPS.with(|lookups| lookups.set(lookups.get() + 1));
}

#[cfg(test)]
fn reset_argument_work() {
    ARGUMENT_SCAN_BYTES.with(|scanned| scanned.set(0));
    ARGUMENT_MARKER_COMPARISONS.with(|comparisons| comparisons.set(0));
    ARGUMENT_FIELD_LOOKUPS.with(|lookups| lookups.set(0));
}

#[cfg(test)]
fn argument_work() -> (usize, usize, usize) {
    (
        ARGUMENT_SCAN_BYTES.with(std::cell::Cell::get),
        ARGUMENT_MARKER_COMPARISONS.with(std::cell::Cell::get),
        ARGUMENT_FIELD_LOOKUPS.with(std::cell::Cell::get),
    )
}

fn encode_argument_value(arg_type: &str, raw: &str) -> String {
    if arg_type == "string" {
        return serde_json::to_string(raw).expect("serializing a Rust string cannot fail");
    }
    // Objects and arrays stream before they close, so they are always compacted,
    // even when malformed: released bytes cannot be rewritten as a quoted string.
    if raw.trim_start().starts_with(['{', '[']) || parsed_json_literal(raw).is_some() {
        compact_json(raw)
    } else {
        serde_json::to_string(raw).expect("serializing a Rust string cannot fail")
    }
}

fn compact_json(raw: &str) -> String {
    let mut output = String::with_capacity(raw.len());
    compact_json_into(raw, &mut JsonStringState::default(), &mut output);
    output
}

/// Streams a typed container like [`compact_json_into`], but stops at `<|`
/// inside a JSON string: if the string never closes, EOF recovery may cut the
/// value there, so those bytes wait for the argument close. Returns bytes consumed.
fn compact_streamed_json(raw: &str, quoted: &mut JsonStringState, output: &mut String) -> usize {
    for (at, character) in raw.char_indices() {
        if character == '<'
            && quoted.is_inside()
            && matches!(raw[at + 1..].chars().next(), None | Some('|'))
        {
            return at;
        }
        if quoted.advance(character) || !character.is_whitespace() {
            output.push(character);
        }
    }
    raw.len()
}

/// Drops whitespace outside JSON strings; resumable across chunks.
fn compact_json_into(raw: &str, quoted: &mut JsonStringState, output: &mut String) {
    for character in raw.chars() {
        if quoted.advance(character) || !character.is_whitespace() {
            output.push(character);
        }
    }
}

fn parse_attrs(input: &str) -> Option<Vec<(String, String)>> {
    parse_attrs_prefix(input).map(|(attrs, _)| attrs)
}

fn parse_attrs_prefix(input: &str) -> Option<(Vec<(String, String)>, usize)> {
    let mut attrs = Vec::new();
    let mut cursor = 0;
    while cursor < input.len() {
        cursor += input[cursor..].len() - input[cursor..].trim_start().len();
        if cursor == input.len() {
            break;
        }
        let rest = &input[cursor..];
        let key_len = rest
            .char_indices()
            .take_while(|(_, character)| character.is_alphanumeric() || *character == '_')
            .map(|(at, character)| at + character.len_utf8())
            .last()?;
        let key = &rest[..key_len];
        let value = rest[key_len..].strip_prefix("=\"")?;
        let end = value.find('"')?;
        attrs.push((key.to_string(), unescape_attr(&value[..end])));
        cursor += key_len + 2 + end + 1;
    }
    Some((attrs, cursor))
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
    use super::*;
    use crate::tool_calling::traits::ToolParser;
    use crate::unified::{
        InvalidGuidedPayloadPolicy, UnifiedEvent, UnifiedParserExt, UnifiedParserInit,
        UnifiedToolOutputMode, assemble,
    };

    const SEP: &str = "<|sep|>";

    #[test]
    fn malformed_call_header_preserves_admitted_idle_channels() {
        for (suffix, expected) in [
            (
                format!(
                    "{}Visible café{}",
                    RESPONSE_OPEN.canonical, RESPONSE_CLOSE.canonical
                ),
                UnifiedEvent::Text {
                    text: "Visible café".into(),
                },
            ),
            (
                format!("{}café{}", THINK_OPEN.canonical, THINK_CLOSE.canonical),
                UnifiedEvent::Reasoning {
                    text: "café".into(),
                },
            ),
            (
                format!(
                    "{}Visible café{}",
                    ASSISTANT_MESSAGE_OPEN.canonical, MESSAGE_CLOSE.canonical
                ),
                UnifiedEvent::Text {
                    text: "Visible café".into(),
                },
            ),
            (
                format!(
                    "<|open|>message role=\"user\"{SEP}Visible café{}",
                    MESSAGE_CLOSE.canonical
                ),
                UnifiedEvent::Text {
                    text: "Visible café".into(),
                },
            ),
        ] {
            let input = format!("{} malformed{suffix}", CALL_OPEN.canonical);
            assert_native_fragmentations(&input, &[expected]);
        }
    }

    #[test]
    fn repeated_malformed_call_headers_scan_linearly() {
        fn work(repetitions: usize) -> (usize, usize) {
            crate::tool_calling::kimi_progress::reset_work();
            let input = format!(
                "{}{}",
                CALL_OPEN.canonical.repeat(repetitions),
                call("run", "1", &arg("cmd", "string", "café"))
            );
            assert_eq!(
                run(&input, UnifiedParserStartingState::Response).0,
                [UnifiedEvent::ToolCall {
                    name: "run".into(),
                    arguments: serde_json::json!({"cmd": "café"}),
                }]
            );
            (crate::tool_calling::kimi_progress::work()[1], input.len())
        }

        let small = work(128);
        let large = work(256);
        eprintln!("malformed header scan work: {small:?} -> {large:?}");
        assert!(
            large.0 <= small.0 * 2 + 512,
            "malformed header scan grew faster than linearly: {small:?} -> {large:?}"
        );
        assert!(large.0 <= 16 * large.1, "malformed scan work: {large:?}");
    }

    #[test]
    fn response_recovery_keeps_the_original_typed_string_owner() {
        for header in [
            "<|open|>argument key=\"x\" type=\"string\"<|sep|>",
            "<|open|>argument key=\"x\" type=\"number\"<|sep|>",
            "<|open|>argument key=\"x\"<|sep|>",
            "<|open|>argument WHAT<|sep|>",
            "",
        ] {
            let literal = format!(
                "α{}{}{header}東京",
                ARG_CLOSE.canonical, RESPONSE_OPEN.canonical,
            );
            for wrapped in [false, true] {
                for closed in [false, true] {
                    let wire = format!(
                        "{}<|open|>call tool=\"lookup\" index=\"1\"{SEP}{}{}{}",
                        if wrapped { TOOLS_OPEN.canonical } else { "" },
                        arg("q", "string", &literal),
                        if closed { CALL_CLOSE.canonical } else { "" },
                        if wrapped && closed {
                            TOOLS_CLOSE.canonical
                        } else {
                            ""
                        },
                    );
                    for state in [
                        UnifiedParserStartingState::None,
                        UnifiedParserStartingState::Reasoning,
                        UnifiedParserStartingState::Response,
                    ] {
                        assert_native_fragmentations_from_state(
                            &wire,
                            state,
                            &[UnifiedEvent::ToolCall {
                                name: "lookup".into(),
                                arguments: serde_json::json!({"q":literal}),
                            }],
                        );
                        let guided = format!(
                            "{wire}{}",
                            serde_json::json!({"name":"next","arguments":{"n":7}})
                        );
                        assert_guided_all_utf8_fragmentations(
                            &guided,
                            state,
                            &[UnifiedEvent::ToolCall {
                                name: "next".into(),
                                arguments: serde_json::json!({"n":7}),
                            }],
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn response_recovery_from_direct_calls_consumes_the_response_header() {
        for body in [
            format!("{}\n ", arg("q", "string", "first")),
            arg("q", "string", "first"),
            format!(
                "<|open|>json type=\"object\"{SEP}{{\"q\":\"first\"}}{}",
                JSON_CLOSE.canonical,
            ),
            format!("<|open|>json type=\"object\"{SEP}{{\"q\":\"first\"}}"),
        ] {
            let wire = format!(
                "<|open|>call tool=\"lookup\" index=\"1\"{SEP}{body}{}recovered{}",
                RESPONSE_OPEN.canonical, RESPONSE_CLOSE.canonical,
            );
            assert_native_fragmentations_from_state(
                &wire,
                UnifiedParserStartingState::Response,
                &[
                    UnifiedEvent::ToolCall {
                        name: "lookup".into(),
                        arguments: serde_json::json!({"q":"first"}),
                    },
                    UnifiedEvent::Text {
                        text: "recovered".into(),
                    },
                ],
            );
        }
        let literal = format!("before{}literal", RESPONSE_OPEN.canonical);
        assert_native_fragmentations_from_state(
            &literal,
            UnifiedParserStartingState::Response,
            &[UnifiedEvent::Text {
                text: "beforeliteral".into(),
            }],
        );
    }

    #[test]
    fn native_response_strips_repeated_think_to_response_handoffs() {
        let mut input = String::from("Answer: 天气。");
        for close in THINK_CLOSE.variants() {
            for open in RESPONSE_OPEN.variants() {
                input.push_str(&format!(" .{close}{open}."));
            }
        }
        let expected = [UnifiedEvent::Text {
            text: "Answer: 天气。 .. .. .. ..".into(),
        }];
        assert_native_fragmentations_from_state(
            &input,
            UnifiedParserStartingState::Response,
            &expected,
        );
    }

    #[test]
    fn native_response_strips_orphan_reasoning_markers() {
        for marker in [THINK_OPEN, THINK_CLOSE, RESPONSE_OPEN] {
            for variant in marker.variants() {
                let input = format!("before{variant}after");
                assert_native_fragmentations_from_state(
                    &input,
                    UnifiedParserStartingState::Response,
                    &[UnifiedEvent::Text {
                        text: "beforeafter".into(),
                    }],
                );
            }
        }

        let separated = format!(
            "before{} \n{}after",
            THINK_CLOSE.canonical, RESPONSE_OPEN.canonical
        );
        assert_native_fragmentations_from_state(
            &separated,
            UnifiedParserStartingState::Response,
            &[UnifiedEvent::Text {
                text: "before \nafter".into(),
            }],
        );
    }

    #[test]
    fn native_reasoning_recovery_strips_later_response_markers() {
        let input = format!(
            "plan{}body{}A{}B{}C",
            RESPONSE_OPEN.canonical,
            THINK_OPEN.canonical,
            THINK_CLOSE.canonical,
            RESPONSE_OPEN.canonical
        );
        assert_native_fragmentations_from_state(
            &input,
            UnifiedParserStartingState::Reasoning,
            &[
                UnifiedEvent::Reasoning {
                    text: "plan".into(),
                },
                UnifiedEvent::Text {
                    text: "bodyABC".into(),
                },
            ],
        );
    }

    #[test]
    fn native_short_reasoning_markers_do_not_leak() {
        let input = format!(
            "{}plan{}{}answer",
            SHORT_THINK_OPEN.canonical, SHORT_THINK_CLOSE.canonical, RESPONSE_OPEN.canonical
        );
        assert_native_fragmentations_from_state(
            &input,
            UnifiedParserStartingState::None,
            &[
                UnifiedEvent::Reasoning {
                    text: "plan".into(),
                },
                UnifiedEvent::Text {
                    text: "answer".into(),
                },
            ],
        );

        let prefilled = format!(
            "plan{}{}answer",
            SHORT_THINK_CLOSE.canonical, RESPONSE_OPEN.canonical
        );
        assert_native_fragmentations_from_state(
            &prefilled,
            UnifiedParserStartingState::Reasoning,
            &[
                UnifiedEvent::Reasoning {
                    text: "plan".into(),
                },
                UnifiedEvent::Text {
                    text: "answer".into(),
                },
            ],
        );

        let response = format!(
            "before{}{}after",
            SHORT_THINK_OPEN.canonical, SHORT_THINK_CLOSE.canonical
        );
        assert_native_fragmentations_from_state(
            &response,
            UnifiedParserStartingState::Response,
            &[UnifiedEvent::Text {
                text: "beforeafter".into(),
            }],
        );
    }

    // Capture records can pin deltas, but cannot assert scanner work or retained ownership.
    #[test]
    fn literal_response_markers_do_not_accumulate_channel_candidates() {
        let header = "<|open|>call tool=\"lookup\" index=\"1\"<|sep|>";
        let body = format!("{header}<|open|>argument key=\"q\" type=\"string\"{SEP}");
        let wire = format!(
            "{body}{}",
            format!(
                "{}{}literal{}tail",
                ARG_CLOSE.canonical, RESPONSE_OPEN.canonical, RESPONSE_CLOSE.canonical
            )
            .repeat(256)
        );
        let mut boundary = KimiK3CallBoundary::new(CallBoundaryContext::Native);
        boundary.begin(header.len(), Mode::Idle);
        for end in 1..=wire.len() {
            assert_eq!(boundary.advance(&wire[..end], false), CallBoundary::Pending);
            assert!(
                boundary
                    .response_open
                    .is_none_or(|(_, owner)| owner.is_some())
            );
        }
        assert_eq!(boundary.scanned_bytes, wire.len());
    }

    #[test]
    fn response_recovers_complete_json_without_outer_closes() {
        let input = format!(
            "{}{}{}{{\"q\":\"unfinished\"}}{}{}recovered{}",
            TOOLS_OPEN.canonical,
            "<|open|>call tool=\"lookup\" index=\"1\"<|sep|>",
            "<|open|>json type=\"object\"<|sep|>",
            JSON_CLOSE.canonical,
            RESPONSE_OPEN.canonical,
            RESPONSE_CLOSE.canonical,
        );
        assert_native_fragmentations(
            &input,
            &[
                UnifiedEvent::ToolCall {
                    name: "lookup".into(),
                    arguments: serde_json::json!({"q":"unfinished"}),
                },
                UnifiedEvent::Text {
                    text: "recovered".into(),
                },
            ],
        );
    }

    #[test]
    fn response_survives_unterminated_json_string() {
        let input = format!(
            "{}{}{}{{\"q\":\"abc{}{}{}{}Answer{}",
            TOOLS_OPEN.canonical,
            "<|open|>call tool=\"lookup\" index=\"1\"<|sep|>",
            "<|open|>json type=\"object\"<|sep|>",
            JSON_CLOSE.canonical,
            CALL_CLOSE.canonical,
            TOOLS_CLOSE.canonical,
            RESPONSE_OPEN.canonical,
            RESPONSE_CLOSE.canonical,
        );
        assert_native_fragmentations(
            &input,
            &[UnifiedEvent::Text {
                text: "Answer".into(),
            }],
        );
    }

    #[test]
    fn response_recovery_preserves_modes_spacing_and_following_calls() {
        for (body, expected_arguments) in [
            (
                arg("q", "string", "Café"),
                Some(serde_json::json!({"q":"Café"})),
            ),
            (
                arg("q", "object", "{\"city\":\"東京\"}"),
                Some(serde_json::json!({"q":{"city":"東京"}})),
            ),
            (
                format!(
                    "<|open|>json type=\"object\"{SEP}{{\"q\":\"Café\"}}{}",
                    JSON_CLOSE.canonical
                ),
                Some(serde_json::json!({"q":"Café"})),
            ),
            (
                format!("<|open|>json type=\"object\"{SEP}{{\"q\":\"abc"),
                None,
            ),
            (
                format!(
                    "<|open|>json type=\"object\"{SEP}not-json{}",
                    JSON_CLOSE.canonical
                ),
                None,
            ),
        ] {
            for spaced in [false, true] {
                let wire = format!(
                    "{}<|open|>call tool=\"lookup\" index=\"1\"{SEP}{body}{}réponse{}{}{}",
                    TOOLS_OPEN.canonical,
                    RESPONSE_OPEN.canonical,
                    RESPONSE_CLOSE.canonical,
                    call("next", "2", &arg("n", "number", "7")),
                    MESSAGE_CLOSE.canonical,
                );
                let wire = if spaced {
                    wire.replace("<|open|>", "<|open|> ")
                        .replace("<|close|>", "<|close|> ")
                        .replace(SEP, " <|sep|>")
                } else {
                    wire
                };
                let mut expected = Vec::new();
                if let Some(arguments) = expected_arguments.clone() {
                    expected.push(UnifiedEvent::ToolCall {
                        name: "lookup".into(),
                        arguments,
                    });
                }
                expected.extend([
                    UnifiedEvent::Text {
                        text: "réponse".into(),
                    },
                    UnifiedEvent::ToolCall {
                        name: "next".into(),
                        arguments: serde_json::json!({"n":7}),
                    },
                ]);
                for state in [
                    UnifiedParserStartingState::None,
                    UnifiedParserStartingState::Reasoning,
                    UnifiedParserStartingState::Response,
                ] {
                    assert_native_fragmentations_from_state(&wire, state, &expected);
                }
            }
        }
    }

    #[test]
    fn response_markers_remain_literal_in_complete_arguments() {
        let literal = format!(
            "α{}quoted{}ω",
            RESPONSE_OPEN.canonical, RESPONSE_CLOSE.canonical
        );
        for (body, arguments) in [
            (
                arg("q", "string", &literal),
                serde_json::json!({"q":literal}),
            ),
            (
                arg(
                    "q",
                    "object",
                    &serde_json::to_string(&serde_json::json!({"nested":literal})).unwrap(),
                ),
                serde_json::json!({"q":{"nested":literal}}),
            ),
            (
                format!(
                    "<|open|>json type=\"object\"{SEP}{}{}",
                    serde_json::json!({"q":literal}),
                    JSON_CLOSE.canonical
                ),
                serde_json::json!({"q":literal}),
            ),
        ] {
            assert_native_fragmentations(
                &call("lookup", "1", &body),
                &[UnifiedEvent::ToolCall {
                    name: "lookup".into(),
                    arguments,
                }],
            );
        }
        let literal = format!(
            "before{}{}literal{}after",
            ARG_CLOSE.canonical, RESPONSE_OPEN.canonical, RESPONSE_CLOSE.canonical,
        );
        assert_native_fragmentations(
            &call("lookup", "1", &arg("q", "string", &literal)),
            &[UnifiedEvent::ToolCall {
                name: "lookup".into(),
                arguments: serde_json::json!({"q":literal}),
            }],
        );
        let raw = format!(
            "<|open|>json type=\"object\"{SEP}{}",
            serde_json::json!({"q":literal})
        );
        assert_native_fragmentations(
            &call("lookup", "1", &raw),
            &[UnifiedEvent::ToolCall {
                name: "lookup".into(),
                arguments: serde_json::json!({"q":literal}),
            }],
        );
    }

    #[test]
    fn closed_calls_before_response_are_not_recovery_prefixes() {
        for body in [
            arg("q", "string", "Café"),
            format!(
                "<|open|>json type=\"object\"{SEP}{{\"q\":\"Café\"}}{}",
                JSON_CLOSE.canonical
            ),
        ] {
            let wire = format!(
                "{}{}Answer{}",
                call("lookup", "1", &body),
                RESPONSE_OPEN.canonical,
                RESPONSE_CLOSE.canonical
            );
            assert_native_fragmentations(
                &wire,
                &[
                    UnifiedEvent::ToolCall {
                        name: "lookup".into(),
                        arguments: serde_json::json!({"q":"Café"}),
                    },
                    UnifiedEvent::Text {
                        text: "Answer".into(),
                    },
                ],
            );
            let wire = format!(
                "{}{}{}{}Answer{}",
                TOOLS_OPEN.canonical,
                call("lookup", "1", &body),
                TOOLS_CLOSE.canonical,
                RESPONSE_OPEN.canonical,
                RESPONSE_CLOSE.canonical
            );
            let mut parser = crate::create_unified_parser_for_family("kimi_k3", &[]).unwrap();
            let events = parser.push(&wire).unwrap();
            assert_eq!(
                assemble(&events),
                vec![
                    UnifiedEvent::ToolCall {
                        name: "lookup".into(),
                        arguments: serde_json::json!({"q":"Café"})
                    },
                    UnifiedEvent::Text {
                        text: "Answer".into()
                    },
                ]
            );
        }
    }

    #[test]
    fn settled_json_marker_strings_release_later_field_progress() {
        use crate::unified::UnifiedParserEvent;
        let mut parser = crate::create_unified_parser_for_family("kimi_k3", &[]).unwrap();
        let header = format!(
            "<|open|>call tool=\"lookup\" index=\"1\"{SEP}<|open|>json type=\"object\"{SEP}"
        );
        let mut events = parser.push(&format!("{header}{{\"q\":\"foo")).unwrap();
        let middle = format!("{}bar\",\"content\":\"", RESPONSE_OPEN.canonical);
        events.extend(parser.push(&middle).unwrap());
        let long = "x".repeat(4096);
        let progress = parser.push(&long).unwrap();
        assert!(!progress.is_empty());
        assert!(
            progress.iter().all(
                |event| matches!(event, UnifiedParserEvent::ToolCall(delta) if !delta.complete)
            )
        );
        events.extend(progress);
        events.extend(
            parser
                .push(&format!(
                    "\"}}{}{}",
                    JSON_CLOSE.canonical, CALL_CLOSE.canonical
                ))
                .unwrap(),
        );
        events.extend(parser.finish().unwrap().events);
        assert_eq!(
            assemble(&events),
            vec![UnifiedEvent::ToolCall {
                name: "lookup".into(),
                arguments: serde_json::json!({"q":format!("foo{}bar",RESPONSE_OPEN.canonical),"content":long}),
            }]
        );
    }

    #[test]
    fn raw_json_progress_holds_ambiguous_markers_and_resumes_without_rewriting() {
        use crate::unified::UnifiedParserEvent;

        let header = format!(
            "{}<|open|>call tool=\"lookup\" index=\"1\"{SEP}<|open|>json type=\"object\"{SEP}",
            TOOLS_OPEN.canonical
        );
        for valid in [false, true] {
            let mut parser = crate::create_unified_parser_for_family("kimi_k3", &[]).unwrap();
            parser
                .initialize_request(UnifiedParserInit::default())
                .unwrap();
            let mut events = parser.push(&format!("{header}{{\"q\":\"abc")).unwrap();
            assert_eq!(
                events
                    .iter()
                    .filter_map(|event| match event {
                        UnifiedParserEvent::ToolCall(delta) => Some(delta.arguments.as_str()),
                        _ => None,
                    })
                    .collect::<String>(),
                "{\"q\":\"abc"
            );
            let ambiguous = format!(
                "{}{}{}{}Answer{}",
                JSON_CLOSE.canonical,
                CALL_CLOSE.canonical,
                TOOLS_CLOSE.canonical,
                RESPONSE_OPEN.canonical,
                RESPONSE_CLOSE.canonical
            );
            for ch in ambiguous.chars() {
                assert!(parser.push(&ch.to_string()).unwrap().is_empty());
            }
            if valid {
                events.extend(
                    parser
                        .push(&format!(
                            "尾\"}}{}{}{}",
                            JSON_CLOSE.canonical, CALL_CLOSE.canonical, TOOLS_CLOSE.canonical
                        ))
                        .unwrap(),
                );
            }
            events.extend(parser.finish().unwrap().events);
            let deltas: Vec<_> = events
                .iter()
                .filter_map(|event| match event {
                    UnifiedParserEvent::ToolCall(delta) => Some(delta),
                    _ => None,
                })
                .collect();
            assert_eq!(
                deltas.iter().filter(|delta| delta.name.is_some()).count(),
                1
            );
            assert!(deltas.iter().all(|delta| delta.tool_index == 0));
            assert_eq!(
                deltas.iter().filter(|delta| delta.complete).count(),
                usize::from(valid)
            );
            assert_uuid_id(parser.tool_call_id(0));
            let expected = if valid {
                vec![UnifiedEvent::ToolCall {
                    name: "lookup".into(),
                    arguments: serde_json::json!({"q":format!("abc{ambiguous}尾")}),
                }]
            } else {
                vec![UnifiedEvent::Text {
                    text: "Answer".into(),
                }]
            };
            assert_eq!(assemble(&events), expected);
            parser.reset();
            parser
                .initialize_request(UnifiedParserInit::default())
                .unwrap();
            let mut reused = parser
                .push(&call("next", "1", &arg("n", "number", "7")))
                .unwrap();
            reused.extend(parser.finish().unwrap().events);
            assert_eq!(
                assemble(&reused),
                vec![UnifiedEvent::ToolCall {
                    name: "next".into(),
                    arguments: serde_json::json!({"n":7})
                }]
            );
            assert_uuid_id(parser.tool_call_id(0));
        }
    }

    fn arg(key: &str, arg_type: &str, value: &str) -> String {
        format!("{OPEN}argument key=\"{key}\" type=\"{arg_type}\"{SEP}{value}{CLOSE}argument{SEP}")
    }

    fn call(name: &str, index: &str, body: &str) -> String {
        format!("{OPEN}call tool=\"{name}\" index=\"{index}\"{SEP}{body}{CLOSE}call{SEP}")
    }

    fn run(input: &str, state: UnifiedParserStartingState) -> (Vec<UnifiedEvent>, Vec<String>) {
        let mut parser = kimi_k3_unified(&[]);
        parser
            .initialize_request(UnifiedParserInit {
                starting_state: state,
                ..UnifiedParserInit::default()
            })
            .unwrap();
        let mut events = parser.push(input).unwrap();
        events.extend(parser.finish().unwrap().events);
        let ids = (0..4)
            .filter_map(|index| parser.tool_call_id(index).map(str::to_string))
            .collect();
        (assemble(&events), ids)
    }

    fn native_events_from_state(
        input: &str,
        chunks: &[usize],
        starting_state: UnifiedParserStartingState,
    ) -> Vec<crate::UnifiedParserEvent> {
        let mut parser = kimi_k3_unified(&[]);
        parser
            .initialize_request(UnifiedParserInit {
                starting_state,
                ..UnifiedParserInit::default()
            })
            .unwrap();
        let mut events = Vec::new();
        let mut start = 0;
        for end in chunks.iter().copied().chain(std::iter::once(input.len())) {
            events.extend(parser.push(&input[start..end]).unwrap());
            start = end;
        }
        events.extend(parser.finish().unwrap().events);
        events
    }

    fn assert_native_fragmentations_from_state(
        input: &str,
        starting_state: UnifiedParserStartingState,
        expected: &[UnifiedEvent],
    ) {
        let boundaries: Vec<usize> = (1..input.len())
            .filter(|at| input.is_char_boundary(*at))
            .collect();
        assert_eq!(
            assemble(&native_events_from_state(input, &[], starting_state)),
            expected
        );
        for split in &boundaries {
            assert_eq!(
                assemble(&native_events_from_state(input, &[*split], starting_state)),
                expected,
                "split at byte {split}"
            );
        }
        assert_eq!(
            assemble(&native_events_from_state(
                input,
                &boundaries,
                starting_state,
            )),
            expected,
            "one Unicode scalar per push"
        );
    }

    fn assert_native_fragmentations(input: &str, expected: &[UnifiedEvent]) {
        assert_native_fragmentations_from_state(input, UnifiedParserStartingState::None, expected);
    }

    fn guided_events(
        input: &str,
        chunks: &[usize],
        starting_state: UnifiedParserStartingState,
    ) -> Vec<UnifiedEvent> {
        let mut parser = kimi_k3_unified(&[]);
        parser
            .initialize_request(UnifiedParserInit {
                starting_state,
                tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
                invalid_guided_payload: InvalidGuidedPayloadPolicy::RecoverAsText,
                ..UnifiedParserInit::default()
            })
            .unwrap();
        let mut events = Vec::new();
        let mut start = 0;
        for end in chunks.iter().copied().chain(std::iter::once(input.len())) {
            events.extend(parser.push(&input[start..end]).unwrap());
            start = end;
        }
        events.extend(parser.finish().unwrap().events);
        assemble(&events)
    }

    fn assert_guided_all_utf8_fragmentations(
        input: &str,
        starting_state: UnifiedParserStartingState,
        expected: &[UnifiedEvent],
    ) {
        let boundaries: Vec<usize> = (1..input.len())
            .filter(|at| input.is_char_boundary(*at))
            .collect();
        assert_eq!(guided_events(input, &[], starting_state), expected);
        for split in &boundaries {
            assert_eq!(
                guided_events(input, &[*split], starting_state),
                expected,
                "split at byte {split}"
            );
        }
        assert_eq!(
            guided_events(input, &boundaries, starting_state),
            expected,
            "one Unicode scalar per push"
        );
    }

    #[test]
    fn ordered_channels_typed_arguments_ids_and_all_splits() {
        let body = [
            arg("city", "string", "Zürich"),
            arg("days", "number", "1.0"),
            arg("rain", "boolean", "true"),
        ]
        .concat();
        let input = format!(
            "{OPEN}think{SEP}plan{CLOSE}think{SEP}{OPEN}response{SEP}checking{CLOSE}response{SEP}{OPEN}tools{SEP}{}{OPEN}call tool=\"second\" index=\"raw\"{SEP}{CLOSE}call{SEP}{CLOSE}tools{SEP}{CLOSE}message{SEP}{END_OF_MSG}",
            call("weather", "1", &body)
        );
        let expected = vec![
            UnifiedEvent::Reasoning {
                text: "plan".into(),
            },
            UnifiedEvent::Text {
                text: "checking".into(),
            },
            UnifiedEvent::ToolCall {
                name: "weather".into(),
                arguments: serde_json::json!({"city":"Zürich","days":1.0,"rain":true}),
            },
            UnifiedEvent::ToolCall {
                name: "second".into(),
                arguments: serde_json::json!({}),
            },
        ];
        assert_native_fragmentations(&input, &expected);
        let (_, ids) = run(&input, UnifiedParserStartingState::None);
        assert_eq!(ids.len(), 2);
        for id in &ids {
            assert_uuid_id(Some(id));
        }
        assert_ne!(ids[0], ids[1]);
    }

    #[test]
    fn every_closed_channel_returns_to_idle_for_later_channels() {
        let first = call("f", "1", &arg("x", "number", "1"));
        let second = call("g", "2", &arg("y", "string", "Zürich"));
        let input = format!(
            "{}before{}{}{}{}{}mid{}{}{}{}{}after{}{}final{}",
            RESPONSE_OPEN.canonical,
            RESPONSE_CLOSE.canonical,
            TOOLS_OPEN.canonical,
            first,
            TOOLS_CLOSE.canonical,
            THINK_OPEN.canonical,
            THINK_CLOSE.canonical,
            TOOLS_OPEN.canonical,
            second,
            TOOLS_CLOSE.canonical,
            RESPONSE_OPEN.canonical,
            RESPONSE_CLOSE.canonical,
            THINK_OPEN.canonical,
            THINK_CLOSE.canonical,
        );
        assert_native_fragmentations(
            &input,
            &[
                UnifiedEvent::Text {
                    text: "before".into(),
                },
                UnifiedEvent::ToolCall {
                    name: "f".into(),
                    arguments: serde_json::json!({"x":1}),
                },
                UnifiedEvent::Reasoning { text: "mid".into() },
                UnifiedEvent::ToolCall {
                    name: "g".into(),
                    arguments: serde_json::json!({"y":"Zürich"}),
                },
                UnifiedEvent::Text {
                    text: "after".into(),
                },
                UnifiedEvent::Reasoning {
                    text: "final".into(),
                },
            ],
        );
    }

    #[test]
    fn spaced_markers_and_prefilled_channels() {
        let input = concat!(
            "private<|close|> think <|sep|>",
            "<|open|> response <|sep|>visible",
            "<|close|> response <|sep|>",
            "<|close|> message <|sep|>"
        );
        assert_eq!(
            run(input, UnifiedParserStartingState::Reasoning).0,
            vec![
                UnifiedEvent::Reasoning {
                    text: "private".into()
                },
                UnifiedEvent::Text {
                    text: "visible".into()
                }
            ]
        );
        assert_eq!(
            run(
                "visible<|close|>response<|sep|>",
                UnifiedParserStartingState::Response
            )
            .0,
            vec![UnifiedEvent::Text {
                text: "visible".into()
            }]
        );
    }

    #[test]
    fn elided_think_close_hands_off_to_response_or_tools() {
        let response = format!("private{}visible", RESPONSE_OPEN.canonical);
        assert_eq!(
            run(&response, UnifiedParserStartingState::Reasoning).0,
            vec![
                UnifiedEvent::Reasoning {
                    text: "private".into()
                },
                UnifiedEvent::Text {
                    text: "visible".into()
                }
            ]
        );
        let tool = format!(
            "private{}{}{}",
            TOOLS_OPEN.canonical,
            call("calc", "x", &arg("n", "number", "4")),
            TOOLS_CLOSE.canonical
        );
        assert_eq!(
            run(&tool, UnifiedParserStartingState::Reasoning).0,
            vec![
                UnifiedEvent::Reasoning {
                    text: "private".into()
                },
                UnifiedEvent::ToolCall {
                    name: "calc".into(),
                    arguments: serde_json::json!({"n":4})
                }
            ]
        );
    }

    #[test]
    fn elided_think_close_head_hands_off_to_structure_or_eof() {
        let response = format!(
            "private{}{}visible",
            THINK_CLOSE_HEAD.canonical, RESPONSE_OPEN.canonical
        );
        assert_eq!(
            run(&response, UnifiedParserStartingState::Reasoning).0,
            vec![
                UnifiedEvent::Reasoning {
                    text: "private".into()
                },
                UnifiedEvent::Text {
                    text: "visible".into()
                }
            ]
        );
        assert_eq!(
            run(
                &format!("private{}", THINK_CLOSE_HEAD.canonical),
                UnifiedParserStartingState::Reasoning
            )
            .0,
            vec![UnifiedEvent::Reasoning {
                text: "private".into()
            }]
        );
    }

    #[test]
    fn raw_json_and_marker_like_argument_data_survive() {
        let raw = r#"{"command":"literal <|close|>call<|sep|>, <|close|>json<|sep|>, and <|open|>call data"}"#;
        let body = format!("{OPEN}json type=\"object\"{SEP}{raw}{CLOSE}json{SEP}");
        let input = format!(
            "{}{}{}",
            TOOLS_OPEN.canonical,
            call("run", "2", &body),
            TOOLS_CLOSE.canonical
        );
        let expected = vec![UnifiedEvent::ToolCall {
            name: "run".into(),
            arguments: serde_json::from_str(raw).unwrap(),
        }];
        assert_native_fragmentations(&input, &expected);
    }

    #[test]
    fn raw_json_must_be_a_valid_object_before_call_commit() {
        for raw in ["{", r#"{"x":}"#, r#""scalar""#, "[]", "null"] {
            let body = format!("{OPEN}json type=\"object\"{SEP}{raw}{CLOSE}json{SEP}");
            let invalid = call("bad", "1", &body);
            let valid = call("good", "2", &arg("x", "number", "7"));
            let input = format!(
                "{}{}{}{}",
                TOOLS_OPEN.canonical, invalid, valid, TOOLS_CLOSE.canonical
            );

            for split in (0..=input.len()).filter(|at| input.is_char_boundary(*at)) {
                let mut parser = kimi_k3_unified(&[]);
                let mut events = parser.push(&input[..split]).unwrap();
                events.extend(parser.push(&input[split..]).unwrap());
                events.extend(parser.finish().unwrap().events);
                assert_eq!(
                    assemble(&events),
                    vec![UnifiedEvent::ToolCall {
                        name: "good".into(),
                        arguments: serde_json::json!({"x":7}),
                    }],
                    "raw JSON {raw:?}, split at byte {split}"
                );
                let completed: Vec<_> = events
                    .iter()
                    .filter_map(|event| match event {
                        crate::UnifiedParserEvent::ToolCall(delta) if delta.complete => Some(delta),
                        _ => None,
                    })
                    .collect();
                assert_eq!(completed.len(), 1);
                let index = completed[0].tool_index;
                assert!(
                    parser.tool_call_id(index).is_some(),
                    "completed call index {index} has no ID: {events:?}"
                );
                assert_uuid_id(parser.tool_call_id(index));
                assert_eq!(parser.tool_call_id(index + 1), None);
            }
        }
    }

    fn assert_uuid_id(id: Option<&str>) {
        let uuid = Uuid::parse_str(id.unwrap().strip_prefix("call-").unwrap()).unwrap();
        assert_eq!(uuid.get_version_num(), 4);
    }

    #[test]
    fn repeated_tool_and_index_get_unique_ids_across_turns() {
        let input = call("Bash", "1", &arg("command", "string", "echo ok"));
        let mut parser = kimi_k3_unified(&[]);
        let mut ids = std::collections::HashSet::new();
        for _ in 0..2 {
            parser
                .initialize_request(UnifiedParserInit::default())
                .unwrap();
            let mut events = Vec::new();
            let mut turn_id = None;
            for ch in input.chars() {
                let deltas = parser.push(&ch.to_string()).unwrap();
                if let Some(id) = parser.tool_call_id(0) {
                    assert_uuid_id(Some(id));
                    assert_eq!(turn_id.get_or_insert_with(|| id.to_string()), id);
                }
                events.extend(deltas);
            }
            events.extend(parser.finish().unwrap().events);
            assert_eq!(
                assemble(&events),
                vec![UnifiedEvent::ToolCall {
                    name: "Bash".into(),
                    arguments: serde_json::json!({"command":"echo ok"}),
                }]
            );
            let id = parser.tool_call_id(0).unwrap();
            assert_eq!(turn_id.as_deref(), Some(id));
            assert!(ids.insert(id.to_string()), "new turns must get new IDs");
            parser.reset();
            assert_eq!(parser.tool_call_id(0), None);
        }
    }

    #[test]
    fn repeated_or_missing_indices_get_unique_ids_at_every_split() {
        for index in [
            None,
            Some(""),
            Some("1"),
            Some("raw"),
            Some("0"),
            Some("-2"),
            Some("+2"),
            Some("9223372036854775807"),
            Some("-9223372036854775808"),
        ] {
            let attrs = index
                .map(|index| format!(" index=\"{index}\""))
                .unwrap_or_default();
            let call = format!("{OPEN}call tool=\"Bash\"{attrs}{SEP}{CLOSE}call{SEP}");
            let input = format!(
                "{}{call}{call}{}",
                TOOLS_OPEN.canonical, TOOLS_CLOSE.canonical
            );
            for split in input.char_indices().map(|(at, _)| at).chain([input.len()]) {
                let mut parser = kimi_k3_unified(&[]);
                let mut events = parser.push(&input[..split]).unwrap();
                events.extend(parser.push(&input[split..]).unwrap());
                events.extend(parser.finish().unwrap().events);
                assert_eq!(
                    assemble(&events),
                    vec![
                        UnifiedEvent::ToolCall {
                            name: "Bash".into(),
                            arguments: serde_json::json!({}),
                        };
                        2
                    ]
                );
                let first = parser.tool_call_id(0);
                let second = parser.tool_call_id(1);
                assert_uuid_id(first);
                assert_uuid_id(second);
                assert_ne!(first, second, "index={index:?}, split={split}");
                assert_eq!(parser.tool_call_id(2), None);
            }
        }
    }

    #[test]
    fn typed_string_preserves_argument_close_marker_data() {
        let value = "before<|close|>argument<|sep|>after";
        let input = format!(
            "{}{}{}",
            TOOLS_OPEN.canonical,
            call("echo", "1", &arg("value", "string", value)),
            TOOLS_CLOSE.canonical
        );
        assert_native_fragmentations(
            &input,
            &[UnifiedEvent::ToolCall {
                name: "echo".into(),
                arguments: serde_json::json!({"value": value}),
            }],
        );
    }

    #[test]
    fn typed_string_preserves_argument_close_before_brace_or_bracket() {
        for marker in ARG_CLOSE.variants() {
            for suffix in [
                "{literal}after",
                "[literal]after",
                "{\"city\":\"Zürich\"}",
                "[\"Zürich\"]",
                "{\"city\":\"Zürich\"}after",
                "[\"Zürich\"]after",
            ] {
                let value = format!("before{marker}{suffix}");
                let input = format!(
                    "{}{}{}",
                    TOOLS_OPEN.canonical,
                    call("echo", "1", &arg("value", "string", &value)),
                    TOOLS_CLOSE.canonical
                );
                assert_native_fragmentations(
                    &input,
                    &[UnifiedEvent::ToolCall {
                        name: "echo".into(),
                        arguments: serde_json::json!({"value": value}),
                    }],
                );
            }
        }
    }

    #[test]
    fn typed_string_owns_every_marker_like_suffix_until_real_close() {
        let suffixes = [
            TOOLS_CLOSE.canonical,
            MESSAGE_CLOSE.canonical,
            END_OF_MSG,
            THINK_CLOSE.canonical,
            RESPONSE_CLOSE.canonical,
            ARG_OPEN.canonical,
            CALL_CLOSE.canonical,
            "{literal}[bytes]",
            "arbitrary Zürich text",
        ];
        for arg_close in ARG_CLOSE.variants() {
            for suffix in suffixes {
                let value = format!("before{arg_close}{suffix} after");
                let body = [
                    arg("first", "number", "1"),
                    arg("value", "string", &value),
                    arg("last", "boolean", "true"),
                ]
                .concat();
                let input = format!(
                    "{}{}{}",
                    TOOLS_OPEN.canonical,
                    call("echo", "1", &body),
                    TOOLS_CLOSE.canonical
                );
                assert_native_fragmentations(
                    &input,
                    &[UnifiedEvent::ToolCall {
                        name: "echo".into(),
                        arguments: serde_json::json!({
                            "first": 1,
                            "value": value,
                            "last": true,
                        }),
                    }],
                );
            }
        }
    }

    #[test]
    fn call_boundary_scan_work_is_linear_for_one_character_chunks() {
        fn work(size: usize) -> (usize, usize, usize) {
            let value = "x".repeat(size);
            let input = call("echo", "1", &arg("value", "string", &value));
            let (_, header_len) = parse_call_header(&input).expect("complete call header");
            let mut boundary = KimiK3CallBoundary::new(CallBoundaryContext::Native);
            boundary.begin(header_len, Mode::Tools);
            for end in (1..=input.len()).filter(|at| input.is_char_boundary(*at)) {
                let flush = end == input.len();
                let _ = boundary.advance(&input[..end], flush);
            }
            (
                boundary.scanned_bytes,
                boundary.parsed_body_bytes,
                boundary.body_parse_count,
            )
        }

        let small = work(4_096);
        let large = work(8_192);
        assert!(small.0 <= 4_096 + 160, "small scan work: {small:?}");
        assert!(large.0 <= 8_192 + 160, "large scan work: {large:?}");
        assert!(
            large.0 <= small.0 * 2,
            "scan work did not double: {small:?} -> {large:?}"
        );
        assert_eq!(small.2, 1, "small body parses: {small:?}");
        assert_eq!(large.2, 1, "large body parses: {large:?}");
        assert!(
            large.1 <= small.1 * 2,
            "parse work did not double: {small:?} -> {large:?}"
        );
    }

    #[test]
    fn incomplete_native_call_headers_scan_linearly_and_drop_at_eof() {
        fn work(size: usize) -> (usize, Vec<UnifiedEvent>) {
            let header = format!("{OPEN}call tool=\"echo\" index=\"1\"{}", "x".repeat(size));
            let mut parser = KimiK3Native::new();
            let mut output = UnifiedParserOutput::default();
            for character in header.chars() {
                parser.buffer.push(character);
                parser.drain(false, &mut output).unwrap();
            }
            let examined = parser
                .call_header_scan
                .as_ref()
                .map_or(0, |scan| scan.examined_bytes);
            parser.drain(true, &mut output).unwrap();
            (examined, assemble(&output.events))
        }

        let (small_work, small_events) = work(4_096);
        let (large_work, large_events) = work(8_192);
        assert!(small_work > 0, "header scan must examine input");
        assert!(
            large_work <= small_work * 2 + 128,
            "incomplete header scan grew faster than linearly: {small_work} -> {large_work}"
        );
        assert!(
            small_events.is_empty(),
            "incomplete header leaked: {small_events:?}"
        );
        assert!(
            large_events.is_empty(),
            "incomplete header leaked: {large_events:?}"
        );
    }

    #[test]
    fn incomplete_native_call_headers_preserve_separator_spellings_and_reset_state() {
        for separator in SEP_MARKER.variants() {
            let complete = format!(
                "before{OPEN}call tool=\"echo\" index=\"1\"{separator}{}{call_close}{}after",
                arg("value", "string", "ok"),
                TOOLS_CLOSE.canonical,
                call_close = CALL_CLOSE.canonical,
            );
            assert_native_fragmentations(
                &complete,
                &[
                    UnifiedEvent::Text {
                        text: "before".into(),
                    },
                    UnifiedEvent::ToolCall {
                        name: "echo".into(),
                        arguments: serde_json::json!({"value":"ok"}),
                    },
                    UnifiedEvent::Text {
                        text: "after".into(),
                    },
                ],
            );

            for prefix_end in separator
                .char_indices()
                .map(|(at, _)| at)
                .chain([separator.len()])
            {
                let incomplete = format!(
                    "prose before{OPEN}call tool=\"echo\" index=\"1\"{}",
                    &separator[..prefix_end]
                );
                let expected = vec![UnifiedEvent::Text {
                    text: "prose before".into(),
                }];
                assert_native_fragmentations(&incomplete, &expected);
                let (events, _) = run(&incomplete, UnifiedParserStartingState::None);
                assert_eq!(events, expected, "incomplete {separator:?} header");
            }
        }

        let mut parser = kimi_k3_unified(&[]);
        parser
            .push("before<|open|>call tool=\"echo\" index=\"1\"")
            .unwrap();
        parser.finish().unwrap();
        parser.reset();
        let events = parser.push("after").unwrap();
        assert_eq!(
            assemble(&events),
            vec![UnifiedEvent::Text {
                text: "after".into()
            }]
        );
    }

    #[test]
    fn typed_argument_parse_work_is_linear_for_size_doubling() {
        fn work(repetitions: usize) -> (usize, usize, usize) {
            reset_argument_work();
            let false_close = format!("{}literal", ARG_CLOSE.canonical);
            let body = arg("value", "string", &false_close.repeat(repetitions));
            parse_call_body(&body).expect("typed argument body");
            argument_work()
        }

        let small = work(128);
        let large = work(256);
        println!("K3 typed size work: 128={small:?}, 256={large:?}");
        assert!(small.0 > 0 && small.1 > 0, "small work: {small:?}");
        assert!(
            large.0 <= small.0 * 2 + 64,
            "scan bytes grew faster than linearly: {small:?} -> {large:?}"
        );
        assert!(
            large.1 <= small.1 * 2 + 64,
            "marker comparisons grew faster than linearly: {small:?} -> {large:?}"
        );
        assert_eq!(small.2, 1);
        assert_eq!(large.2, 1);
    }

    #[test]
    fn typed_argument_parse_work_is_linear_in_field_count() {
        fn work(field_count: usize) -> (usize, usize, usize) {
            reset_argument_work();
            let body = (0..field_count)
                .map(|index| arg(&format!("field_{index}"), "number", &index.to_string()))
                .collect::<String>();
            let parsed = parse_call_body(&body).expect("many typed arguments");
            let value: Value = serde_json::from_str(&parsed).expect("arguments JSON");
            assert_eq!(
                value.as_object().expect("arguments object").len(),
                field_count
            );
            argument_work()
        }

        let small = work(128);
        let large = work(256);
        println!("K3 typed field work: 128={small:?}, 256={large:?}");
        assert_eq!(small.2, 128, "one map lookup per small field: {small:?}");
        assert_eq!(large.2, 256, "one map lookup per large field: {large:?}");
        assert!(
            large.0 <= small.0 * 2 + 1_024,
            "scan bytes grew faster than bytes plus fields: {small:?} -> {large:?}"
        );
        assert!(
            large.1 <= small.1 * 2 + 1_024,
            "marker comparisons grew faster than bytes plus fields: {small:?} -> {large:?}"
        );
    }

    #[test]
    fn duplicate_typed_arguments_keep_first_position_and_last_value() {
        let body = [
            arg("first", "number", "1"),
            arg("duplicate", "string", "old"),
            arg("last", "boolean", "true"),
            arg("duplicate", "string", "new"),
        ]
        .concat();
        assert_eq!(
            parse_call_body(&body).as_deref(),
            Some(r#"{"first":1,"duplicate":"new","last":true}"#)
        );
    }

    #[test]
    fn malformed_close_candidate_inside_string_preserves_multi_argument_split_parity() {
        let malformed_next = format!("{} broken{SEP}", ARG_OPEN.canonical);
        let value = format!(
            "before{}{}after",
            ARG_CLOSE.spaced.expect("paired marker"),
            malformed_next
        );
        let body = [
            arg("first", "string", &value),
            arg(
                "second",
                "object",
                r#"{"marker":"<|close|>argument<|sep|>"}"#,
            ),
            arg("third", "number", "3"),
        ]
        .concat();
        let input = format!(
            "{}{}{}",
            TOOLS_OPEN.canonical,
            call("echo", "1", &body),
            TOOLS_CLOSE.canonical
        );
        assert_native_fragmentations(
            &input,
            &[UnifiedEvent::ToolCall {
                name: "echo".into(),
                arguments: serde_json::json!({
                    "first": value,
                    "second": {"marker":"<|close|>argument<|sep|>"},
                    "third": 3,
                }),
            }],
        );
    }

    #[test]
    fn mixed_argument_close_spellings_keep_source_order() {
        let first = format!(
            "{OPEN}argument key=\"first\" type=\"string\"{SEP}one{}",
            ARG_CLOSE.spaced.expect("paired marker")
        );
        let body = format!("{first}{}", arg("second", "string", "two"));
        let input = format!(
            "{}{}{}",
            TOOLS_OPEN.canonical,
            call("echo", "1", &body),
            TOOLS_CLOSE.canonical
        );
        assert_native_fragmentations(
            &input,
            &[UnifiedEvent::ToolCall {
                name: "echo".into(),
                arguments: serde_json::json!({"first":"one","second":"two"}),
            }],
        );
    }

    #[test]
    fn non_string_json_keeps_argument_close_inside_quoted_data() {
        for (arg_type, value, expected) in [
            (
                "object",
                r#"{"x":"before<|close|>argument<|sep|>{literal}after"}"#,
                serde_json::json!({"x":"before<|close|>argument<|sep|>{literal}after"}),
            ),
            (
                "array",
                r#"["before<|close|>argument<|sep|>[literal]after"]"#,
                serde_json::json!(["before<|close|>argument<|sep|>[literal]after"]),
            ),
        ] {
            let input = format!(
                "{}{}{}",
                TOOLS_OPEN.canonical,
                call("echo", "1", &arg("value", arg_type, value)),
                TOOLS_CLOSE.canonical
            );
            assert_native_fragmentations(
                &input,
                &[UnifiedEvent::ToolCall {
                    name: "echo".into(),
                    arguments: serde_json::json!({"value": expected}),
                }],
            );
        }
    }

    #[test]
    fn typed_containers_stream_before_argument_close() {
        use crate::unified::UnifiedParserEvent;

        for (arg_type, value, early, expected) in [
            (
                "object",
                "{\n  \"a\": [1, 2],\n  \"b\": \"x y\"\n}",
                "{\"value\":{\"a\":[1,2],\"b\":\"x y\"}",
                serde_json::json!({"a": [1, 2], "b": "x y"}),
            ),
            (
                "array",
                "[ {\"a\": 1}, 2 ]",
                "{\"value\":[{\"a\":1},2]",
                serde_json::json!([{"a": 1}, 2]),
            ),
        ] {
            let mut parser = crate::create_unified_parser_for_family("kimi_k3", &[]).unwrap();
            parser
                .initialize_request(UnifiedParserInit::default())
                .unwrap();
            let opened = format!(
                "{}{OPEN}call tool=\"echo\" index=\"1\"{SEP}{OPEN}argument key=\"value\" type=\"{arg_type}\"{SEP}{value}",
                TOOLS_OPEN.canonical
            );
            let streamed: String = parser
                .push(&opened)
                .unwrap()
                .iter()
                .filter_map(|event| match event {
                    UnifiedParserEvent::ToolCall(delta) => Some(delta.arguments.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(streamed, early, "{arg_type} streams before its close");

            let input = format!(
                "{}{}{}",
                TOOLS_OPEN.canonical,
                call("echo", "1", &arg("value", arg_type, value)),
                TOOLS_CLOSE.canonical
            );
            assert_native_fragmentations(
                &input,
                &[UnifiedEvent::ToolCall {
                    name: "echo".into(),
                    arguments: serde_json::json!({"value": expected}),
                }],
            );
        }
    }

    #[test]
    fn malformed_typed_container_keeps_its_streamed_bytes() {
        let input = format!(
            "{}{}{}",
            TOOLS_OPEN.canonical,
            call("echo", "1", &arg("value", "object", "{\"a\": 1, }")),
            TOOLS_CLOSE.canonical
        );
        let raw: String = native_events_from_state(&input, &[], UnifiedParserStartingState::None)
            .iter()
            .filter_map(|event| match event {
                crate::unified::UnifiedParserEvent::ToolCall(delta) => {
                    Some(delta.arguments.as_str())
                }
                _ => None,
            })
            .collect();
        assert_eq!(raw, "{\"value\":{\"a\":1,}}");
    }

    #[test]
    fn typed_string_ending_in_argument_close_marker_is_not_truncated() {
        let value = "ends with <|close|>argument<|sep|>";
        let input = format!(
            "{}{}{}",
            TOOLS_OPEN.canonical,
            call("echo", "1", &arg("value", "string", value)),
            TOOLS_CLOSE.canonical
        );
        assert_native_fragmentations(
            &input,
            &[UnifiedEvent::ToolCall {
                name: "echo".into(),
                arguments: serde_json::json!({"value": value}),
            }],
        );
    }

    #[test]
    fn typed_string_preserves_argument_and_call_close_marker_data() {
        for value in [
            "before<|close|>argument<|sep|><|close|>call<|sep|>after",
            "before<|close|> argument <|sep|><|close|> call <|sep|>after",
        ] {
            let input = format!(
                "{}{}{}",
                TOOLS_OPEN.canonical,
                call("echo", "1", &arg("value", "string", value)),
                TOOLS_CLOSE.canonical
            );
            assert_native_fragmentations(
                &input,
                &[UnifiedEvent::ToolCall {
                    name: "echo".into(),
                    arguments: serde_json::json!({"value": value}),
                }],
            );
        }
    }

    #[test]
    fn typed_string_call_open_is_data_not_a_resync_boundary() {
        let value = format!(
            "before{}after",
            call("quoted", "8", &arg("nested", "string", "literal"))
        );
        let input = format!(
            "{}{}{}",
            TOOLS_OPEN.canonical,
            call("echo", "1", &arg("value", "string", value.as_str())),
            TOOLS_CLOSE.canonical
        );
        assert_native_fragmentations(
            &input,
            &[UnifiedEvent::ToolCall {
                name: "echo".into(),
                arguments: serde_json::json!({"value": value}),
            }],
        );
    }

    #[test]
    fn adjacent_calls_keep_each_boundary_at_every_split() {
        for count in 1..=4 {
            for repeated in [false, true]
                .into_iter()
                .filter(|&repeated| count > 1 || !repeated)
            {
                let mut body = String::new();
                let mut expected = Vec::new();
                for index in 1..=count {
                    let value = if repeated {
                        "Paris".into()
                    } else {
                        format!("city{index}")
                    };
                    body.push_str(&call(
                        "get_weather",
                        &index.to_string(),
                        &arg("city", "string", &value),
                    ));
                    expected.push(UnifiedEvent::ToolCall {
                        name: "get_weather".into(),
                        arguments: serde_json::json!({"city": value}),
                    });
                }
                let input = format!("{}{body}{}", TOOLS_OPEN.canonical, TOOLS_CLOSE.canonical);
                assert_native_fragmentations(&input, &expected);
            }
        }
    }

    #[test]
    fn grouped_calls_progress_before_finish_and_survive_public_reuse() {
        let body = (1..=3)
            .map(|index| {
                call(
                    "weather",
                    &index.to_string(),
                    &arg("city", "string", "Paris"),
                )
            })
            .collect::<String>();
        let envelope = format!("{}{body}{}", TOOLS_OPEN.canonical, TOOLS_CLOSE.canonical);
        let expected = vec![
            UnifiedEvent::ToolCall {
                name: "weather".into(),
                arguments: serde_json::json!({"city":"Paris"}),
            };
            3
        ];
        for guided in [false, true] {
            let input = if guided {
                format!(
                    "{envelope}[{{\"name\":\"weather\",\"arguments\":{{\"city\":\"Paris\"}}}},{{\"name\":\"weather\",\"arguments\":{{\"city\":\"Paris\"}}}},{{\"name\":\"weather\",\"arguments\":{{\"city\":\"Paris\"}}}}]"
                )
            } else {
                envelope.clone()
            };
            let mut parser = kimi_k3_unified(&[]);
            for _ in 0..2 {
                parser
                    .initialize_request(UnifiedParserInit {
                        tool_output_mode: if guided {
                            UnifiedToolOutputMode::GuidedJson { named_tool: None }
                        } else {
                            UnifiedToolOutputMode::Native
                        },
                        ..UnifiedParserInit::default()
                    })
                    .unwrap();
                let mut events = parser.push(&input).unwrap();
                assert_eq!(
                    assemble(&events),
                    expected,
                    "progress before finish, guided={guided}"
                );
                if !guided {
                    for index in 0..3 {
                        assert_uuid_id(parser.tool_call_id(index));
                    }
                }
                events.extend(parser.finish().unwrap().events);
                assert_eq!(assemble(&events), expected);
                assert_eq!(parser.reset(), "");
                assert_eq!(parser.tool_call_id(0), None);
            }
        }
    }

    #[test]
    fn typed_string_header_candidates_do_not_hide_later_calls() {
        let literal = call("quoted", "8", &arg("nested", "string", "Zürich"));
        let nested = call("quoted", "9", &arg("nested", "string", &literal));
        let raw = call(
            "quoted",
            "10",
            "<|open|>json<|sep|>{\"x\":1}<|close|>json<|sep|>",
        );
        for (value, spaced) in [
            (literal.clone(), false),
            (literal.repeat(2), false),
            (literal.repeat(2), true),
            (nested.repeat(2), false),
            (raw.repeat(2), false),
            (format!("{}{literal}{literal}", ARG_CLOSE.canonical), false),
            (format!("{}{literal}{literal}", CALL_CLOSE.canonical), false),
            (format!("{}{literal}{literal}", TOOLS_CLOSE.canonical), false),
            (format!("{}{}after{literal}{literal}", ARG_CLOSE.canonical, CALL_CLOSE.canonical), false),
            (format!("{}{}after{literal}{literal}", ARG_CLOSE.canonical, CALL_CLOSE.canonical), true),
            (format!("<|open|>argument key=\"nested\" type=\"number\"<|sep|>{literal}{literal}"), false),
            ("<|open|>call tool=\"quoted\" index=\"8\"<|sep|><|open|>argument key=\"value\" type=\"string\"<|sep|>unfinished".into(), false),
            (
                "<|open|>call tool=\"quoted\" index=\"8\"<|sep|>".into(),
                false,
            ),
            ("<|open|>call tool=\"quoted\"".into(), false),
        ] {
            let value = format!("before{value}after");
            let value = if spaced {
                value
                    .replace("<|open|>", "<|open|> ")
                    .replace("<|close|>", "<|close|> ")
                    .replace("<|sep|>", " <|sep|>")
            } else {
                value
            };
            let arguments = serde_json::json!({"first":1, "value":value, "last":true});
            let body = format!(
                "{}{}{}",
                arg("first", "number", "1"),
                arg("value", "string", &value),
                arg("last", "boolean", "true")
            );
            let first = call("echo", "1", &body);
            let rest = format!(
                "{}{}",
                call("echo", "2", &arg("value", "string", "second")),
                call("echo", "3", &arg("value", "string", "third"))
            );
            let input = format!(
                "{}{first}{rest}{}",
                TOOLS_OPEN.canonical, TOOLS_CLOSE.canonical
            );
            let expected = [
                UnifiedEvent::ToolCall {
                    name: "echo".into(),
                    arguments: arguments.clone(),
                },
                UnifiedEvent::ToolCall {
                    name: "echo".into(),
                    arguments: serde_json::json!({"value":"second"}),
                },
                UnifiedEvent::ToolCall {
                    name: "echo".into(),
                    arguments: serde_json::json!({"value":"third"}),
                },
            ];
            assert_native_fragmentations(&input, &expected);
            if value.contains("unfinished") {
                assert_native_fragmentations(&format!("{first}{rest}"), &expected);
            }
            let guided = format!("{input}[{{\"name\":\"tail\",\"arguments\":{{}}}}]");
            assert_guided_all_utf8_fragmentations(
                &guided,
                UnifiedParserStartingState::None,
                &[UnifiedEvent::ToolCall {
                    name: "tail".into(),
                    arguments: serde_json::json!({}),
                }],
            );
            for context in [CallBoundaryContext::Native, CallBoundaryContext::Guided] {
                let mut boundary = KimiK3CallBoundary::new(context);
                let (_, header_len) = parse_call_header(&first).unwrap();
                for _ in 0..2 {
                    boundary.begin(header_len, Mode::Tools);
                    let boundary_input = format!("{first}{rest}");
                    let recover_at_eof = value.contains("unfinished");
                    if recover_at_eof {
                        assert_eq!(boundary.advance(&boundary_input, false), CallBoundary::Pending);
                        assert_eq!(
                            boundary.advance(&format!("{boundary_input}{}", TOOLS_CLOSE.canonical), false),
                            CallBoundary::Pending
                        );
                    }
                    assert_eq!(
                        boundary.advance(&boundary_input, recover_at_eof),
                        CallBoundary::Complete {
                            body_end: first.len() - CALL_CLOSE.canonical.len(),
                            consumed: first.len()
                        }
                    );
                    assert_eq!(
                        serde_json::from_str::<serde_json::Value>(
                            &boundary.take_arguments().unwrap()
                        )
                        .unwrap(),
                        arguments
                    );
                }
            }
        }
    }

    #[test]
    fn tools_closer_inside_typed_string_does_not_end_the_call() {
        let input = concat!(
            "<|open|>tools<|sep|><|open|>call tool=\"get_weather\" index=\"1\"<|sep|>",
            "<|open|>argument key=\"location\" type=\"string\"<|sep|>unfinished",
            "<|close|>tools<|sep|><|open|>tools<|sep|>",
            "<|open|>call tool=\"get_weather\" index=\"1\"<|sep|>",
            "<|open|>argument key=\"location\" type=\"string\"<|sep|>Paris",
            "<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|>"
        );
        assert_native_fragmentations(
            input,
            &[UnifiedEvent::ToolCall {
                name: "get_weather".into(),
                arguments: serde_json::json!({
                    "location": "unfinished<|close|>tools<|sep|><|open|>tools<|sep|><|open|>call tool=\"get_weather\" index=\"1\"<|sep|><|open|>argument key=\"location\" type=\"string\"<|sep|>Paris"
                }),
            }],
        );
    }

    #[test]
    fn embedded_call_ownership_drops_at_eof_and_resets_during_a_literal() {
        let partial = format!(
            "{}{}{}{}{}",
            TOOLS_OPEN.canonical,
            "<|open|>call tool=\"echo\" index=\"1\"<|sep|>",
            "<|open|>argument key=\"value\" type=\"string\"<|sep|>",
            "<|open|>call tool=\"quoted\" index=\"8\"<|sep|>",
            "<|open|>argument key=\"value\" type=\"string\"<|sep|>unfinished"
        );
        for guided in [false, true] {
            for finish in [false, true] {
                let mut parser = kimi_k3_unified(&[]);
                let init = UnifiedParserInit {
                    tool_output_mode: if guided {
                        UnifiedToolOutputMode::GuidedJson { named_tool: None }
                    } else {
                        UnifiedToolOutputMode::Native
                    },
                    ..UnifiedParserInit::default()
                };
                parser.initialize_request(init.clone()).unwrap();
                let partial_events = parser.push(&partial).unwrap();
                assert!(assemble(&partial_events).is_empty());
                assert!(partial_events.iter().all(|event| !matches!(event, crate::UnifiedParserEvent::ToolCall(delta) if delta.complete)));
                if finish {
                    if guided {
                        assert!(parser.finish().is_err());
                    } else {
                        let events = parser.finish().unwrap().events;
                        assert!(events.iter().all(|event| matches!(
                            event,
                            crate::UnifiedParserEvent::ToolCallAbandoned { .. }
                        )));
                    }
                }
                parser.reset();
                parser.initialize_request(init).unwrap();
                let input = if guided {
                    "[{\"name\":\"echo\",\"arguments\":{\"value\":\"ok\"}}]".into()
                } else {
                    format!(
                        "{}{}{}",
                        TOOLS_OPEN.canonical,
                        call("echo", "1", &arg("value", "string", "ok")),
                        TOOLS_CLOSE.canonical
                    )
                };
                let mut events = parser.push(&input).unwrap();
                events.extend(parser.finish().unwrap().events);
                assert_eq!(
                    assemble(&events),
                    vec![UnifiedEvent::ToolCall {
                        name: "echo".into(),
                        arguments: serde_json::json!({"value":"ok"})
                    }]
                );
            }
        }
    }

    #[test]
    fn call_inside_reasoning_restores_reasoning_and_quarantines_reserved_structure() {
        let input = format!(
            "{}before{}after{}",
            THINK_OPEN.canonical,
            call("echo", "1", &arg("value", "string", "ok")),
            THINK_CLOSE.canonical
        );
        assert_native_fragmentations(
            &input,
            &[
                UnifiedEvent::Reasoning {
                    text: "before".into(),
                },
                UnifiedEvent::ToolCall {
                    name: "echo".into(),
                    arguments: serde_json::json!({"value":"ok"}),
                },
                UnifiedEvent::Reasoning {
                    text: "after".into(),
                },
            ],
        );

        let quarantined = format!(
            "{}a{}b{}c{} type=\"object\"{}{{\"x\":1}}{}d{}e{}f{}g{}h{}",
            THINK_OPEN.canonical,
            arg("hidden", "string", "secret"),
            ARG_CLOSE.canonical,
            JSON_OPEN.canonical,
            SEP,
            JSON_CLOSE.canonical,
            JSON_CLOSE.canonical,
            RESPONSE_CLOSE.canonical,
            CALL_CLOSE.canonical,
            TOOLS_CLOSE.canonical,
            THINK_CLOSE.canonical,
        );
        assert_native_fragmentations(
            &quarantined,
            &[UnifiedEvent::Reasoning {
                text: "abcdefgh".into(),
            }],
        );
    }

    #[test]
    fn missing_call_close_recovers_at_each_outer_boundary() {
        for boundary in [TOOLS_CLOSE.canonical, MESSAGE_CLOSE.canonical, END_OF_MSG] {
            let input = format!(
                "{}{OPEN}call tool=\"calc\" index=\"1\"{SEP}{}{boundary}",
                TOOLS_OPEN.canonical,
                arg("n", "number", "4")
            );
            assert_native_fragmentations(
                &input,
                &[UnifiedEvent::ToolCall {
                    name: "calc".into(),
                    arguments: serde_json::json!({"n":4}),
                }],
            );
        }
    }

    #[test]
    fn missing_call_close_recovers_at_active_return_channel_close() {
        for (close, state, leading) in [
            (
                THINK_CLOSE,
                UnifiedParserStartingState::Reasoning,
                UnifiedEvent::Reasoning {
                    text: "before Zürich".into(),
                },
            ),
            (
                RESPONSE_CLOSE,
                UnifiedParserStartingState::Response,
                UnifiedEvent::Text {
                    text: "before Zürich".into(),
                },
            ),
        ] {
            for close in close.variants() {
                let input = format!(
                    "before Zürich{OPEN}call tool=\"calc\" index=\"1\"{SEP}{}{close}after",
                    arg("n", "number", "4")
                );
                assert_native_fragmentations_from_state(
                    &input,
                    state,
                    &[
                        leading.clone(),
                        UnifiedEvent::ToolCall {
                            name: "calc".into(),
                            arguments: serde_json::json!({"n":4}),
                        },
                        UnifiedEvent::Text {
                            text: "after".into(),
                        },
                    ],
                );
            }
        }
    }

    #[test]
    fn reset_returns_the_full_uncommitted_native_envelope() {
        let input = format!(
            "{}{}{}",
            TOOLS_OPEN.canonical,
            call("calc", "1", &arg("n", "string", "Paris")),
            TOOLS_CLOSE.canonical
        );
        let call_close = input.find(CALL_CLOSE.canonical).expect("call close");
        for split in (1..=call_close).filter(|at| input.is_char_boundary(*at)) {
            let mut parser = kimi_k3_unified(&[]);
            parser.push(&input[..split]).unwrap();
            let recovered = parser.reset();
            let mut reparsed = kimi_k3_unified(&[]);
            let mut events = reparsed.push(&recovered).unwrap();
            events.extend(reparsed.push(&input[split..]).unwrap());
            events.extend(reparsed.finish().unwrap().events);
            assert_eq!(
                assemble(&events),
                vec![UnifiedEvent::ToolCall {
                    name: "calc".into(),
                    arguments: serde_json::json!({"n":"Paris"}),
                }],
                "reset at byte {split}"
            );
        }
    }

    #[test]
    fn native_stream_commits_name_arguments_index_and_id_at_call_close() {
        let header = format!(
            "{}{OPEN}call tool=\"echo\" index=\"1\"{SEP}",
            TOOLS_OPEN.canonical
        );
        let mut parser = kimi_k3_unified(&[]);
        assert!(parser.push(&header).unwrap().is_empty());
        assert_eq!(parser.tool_call_id(0), None);
        let body = arg("value", "number", "7");
        let mut events = parser.push(&body).unwrap();
        assert!(events.iter().all(
            |event| !matches!(event, crate::UnifiedParserEvent::ToolCall(delta) if delta.complete)
        ));
        let closed = parser.push(CALL_CLOSE.canonical).unwrap();
        assert_eq!(closed.len(), 1);
        assert!(
            matches!(&closed[0], crate::UnifiedParserEvent::ToolCall(delta) if delta.complete && delta.name.as_deref() == Some("echo")),
            "call-close events: {closed:?}"
        );
        events.extend(closed);
        let id = parser.tool_call_id(0).unwrap().to_string();
        assert_uuid_id(Some(&id));
        let tools_closed = parser.push(TOOLS_CLOSE.canonical).unwrap();
        assert!(tools_closed.iter().all(
            |event| !matches!(event, crate::UnifiedParserEvent::ToolCall(delta) if delta.complete)
        ));
        events.extend(tools_closed);
        events.extend(parser.finish().unwrap().events);
        assert_eq!(parser.tool_call_id(0), Some(id.as_str()));
        assert_eq!(
            assemble(&events),
            vec![UnifiedEvent::ToolCall {
                name: "echo".into(),
                arguments: serde_json::json!({"value":7}),
            }]
        );
    }

    #[test]
    fn assistant_message_header_and_renderer_envelope_are_stripped_at_every_split() {
        let visible = "visible Zürich";
        for header in [
            r#"<|open|>message role="assistant"<|sep|>"#,
            r#"<|open|> message role="assistant" <|sep|>"#,
        ] {
            for channel in [
                format!(
                    "{}{}{}",
                    RESPONSE_OPEN.canonical, visible, RESPONSE_CLOSE.canonical
                ),
                visible.to_string(),
            ] {
                let input = format!("{header}{channel}{}{}", MESSAGE_CLOSE.canonical, END_OF_MSG);
                assert_native_fragmentations(
                    &input,
                    &[UnifiedEvent::Text {
                        text: visible.into(),
                    }],
                );
            }
        }
    }

    #[test]
    fn legacy_and_unified_are_exact_native_projections_at_every_split() {
        let input = format!(
            "{}private{}{}{}after{}",
            THINK_OPEN.canonical,
            call("echo", "1", &arg("value", "string", "Zürich")),
            ARG_CLOSE.canonical,
            "more",
            THINK_CLOSE.canonical
        );
        for split in (0..=input.len()).filter(|at| input.is_char_boundary(*at)) {
            let mut unified = kimi_k3_unified(&[]);
            let mut unified_events = unified.push(&input[..split]).unwrap();
            unified_events.extend(unified.push(&input[split..]).unwrap());
            unified_events.extend(unified.finish().unwrap().events);

            let mut legacy = crate::KimiK3ToolStreamParser::new(&[]);
            let mut legacy_result = legacy.push(&input[..split]).unwrap();
            legacy_result.append(legacy.push(&input[split..]).unwrap());
            legacy_result.append(legacy.finish().unwrap());
            assert_eq!(
                legacy_result,
                crate::ToolParseResult::from_deltas(unified_events),
                "split at byte {split}"
            );
        }
    }

    #[test]
    fn guided_native_xtml_wrapper_is_stripped_as_one_boundary() {
        let payload = r#"[{"name":"weather","arguments":{"city":"Zürich"}}]"#;
        let wrappers = [
            format!(
                "{}{OPEN}call tool=\"ignored\" index=\"1\"{SEP}{}{}{}",
                TOOLS_OPEN.canonical,
                arg("quoted", "string", "literal"),
                CALL_CLOSE.canonical,
                TOOLS_CLOSE.canonical
            ),
            format!(
                "{}{OPEN}call tool=\"ignored\" index=\"1\"{SEP}{}",
                TOOLS_OPEN.canonical,
                arg("quoted", "string", "literal")
            ),
            format!(
                "{}{} tool=\"ignored\" index=\"1\"{SEP}{}{}{}",
                TOOLS_OPEN.canonical,
                CALL_OPEN.spaced.unwrap(),
                arg("quoted", "string", "literal"),
                CALL_CLOSE.canonical,
                TOOLS_CLOSE.canonical
            ),
        ];
        for wrapper in wrappers {
            let input = format!("{wrapper}{payload}");
            assert_guided_all_utf8_fragmentations(
                &input,
                UnifiedParserStartingState::None,
                &[UnifiedEvent::ToolCall {
                    name: "weather".into(),
                    arguments: serde_json::json!({"city":"Zürich"}),
                }],
            );
        }
    }

    #[test]
    fn guided_incomplete_call_headers_are_hidden_at_eof_and_reset_cleanly() {
        for header in [
            r#"<|open|>call tool="weather" index="1""#,
            r#"<|open|> call tool="weather" index="1" "#,
        ] {
            assert_guided_all_utf8_fragmentations(header, UnifiedParserStartingState::None, &[]);

            let mut parser = kimi_k3_unified(&[]);
            parser
                .initialize_request(UnifiedParserInit {
                    tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
                    invalid_guided_payload: InvalidGuidedPayloadPolicy::RecoverAsText,
                    ..UnifiedParserInit::default()
                })
                .unwrap();
            assert!(parser.push(header).unwrap().is_empty());
            assert!(parser.finish().unwrap().events.is_empty());
            assert_eq!(
                parser.reset(),
                "",
                "recognized incomplete {header:?} control markup must not be recovered as text"
            );

            parser
                .initialize_request(UnifiedParserInit {
                    tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
                    invalid_guided_payload: InvalidGuidedPayloadPolicy::RecoverAsText,
                    ..UnifiedParserInit::default()
                })
                .unwrap();
            let mut events = parser
                .push(r#"[{"name":"weather","arguments":{"city":"Paris"}}]"#)
                .unwrap();
            events.extend(parser.finish().unwrap().events);
            assert_eq!(
                assemble(&events),
                vec![UnifiedEvent::ToolCall {
                    name: "weather".into(),
                    arguments: serde_json::json!({"city":"Paris"}),
                }],
                "reset left the incomplete {header:?} header in the next request"
            );
        }
    }

    #[test]
    fn guided_recovery_does_not_dispatch_json_after_prose() {
        let input = format!(
            "{}{OPEN}call tool=\"weather\" index=\"1\"{SEP}{}{close}{{\"x\":1}}",
            TOOLS_OPEN.canonical,
            arg("city", "string", "Paris"),
            close = CALL_CLOSE.canonical,
        );
        assert_guided_all_utf8_fragmentations(
            &input,
            UnifiedParserStartingState::None,
            &[UnifiedEvent::Text {
                text: "{\"x\":1}".into(),
            }],
        );
    }

    #[test]
    fn guided_required_recovery_rejects_non_call_json() {
        for payload in [r#"{"x":1}"#, "[]", "null", "1"] {
            let mut parser = kimi_k3_unified(&[]);
            parser
                .initialize_request(UnifiedParserInit {
                    tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
                    invalid_guided_payload: InvalidGuidedPayloadPolicy::RecoverAsText,
                    ..UnifiedParserInit::default()
                })
                .unwrap();
            let mut events = parser.push(payload).unwrap();
            events.extend(parser.finish().unwrap().events);
            assert_eq!(
                assemble(&events),
                vec![UnifiedEvent::Text {
                    text: payload.into()
                }],
                "payload {payload:?}"
            );
        }
    }

    #[test]
    fn eof_recovers_delimiter_terminated_call_but_drops_partial_value() {
        let recovered = format!(
            "{}{OPEN}call tool=\"calc\" index=\"1\"{SEP}{}",
            TOOLS_OPEN.canonical,
            arg("n", "number", "4")
        );
        assert_eq!(
            run(&recovered, UnifiedParserStartingState::None).0,
            vec![UnifiedEvent::ToolCall {
                name: "calc".into(),
                arguments: serde_json::json!({"n":4})
            }]
        );
        let partial = format!(
            "{}{OPEN}call tool=\"calc\" index=\"1\"{SEP}{OPEN}argument key=\"n\" type=\"string\"{SEP}Par",
            TOOLS_OPEN.canonical
        );
        assert!(run(&partial, UnifiedParserStartingState::None).0.is_empty());
    }

    #[test]
    fn abandoned_typed_argument_does_not_borrow_retry_closers() {
        let before_retry = format!(
            "{}Visible text{}{}{OPEN}call tool=\"bash\" index=\"1\"{SEP}{OPEN}argument key=\"command\" type=\"string\"{SEP}echo first{}",
            RESPONSE_OPEN.canonical,
            RESPONSE_CLOSE.canonical,
            TOOLS_OPEN.canonical,
            RESPONSE_CLOSE.canonical,
        );
        let retry = call("bash", "1", &arg("command", "string", "echo retry"));
        let second = call("bash", "2", &arg("command", "string", "echo again"));
        let cases = [
            (String::new(), retry.clone(), "echo retry", None),
            (
                String::new(),
                format!("\n {retry} \n{second}\n"),
                "echo retry",
                Some("echo again"),
            ),
            (
                format!(
                    "{}{OPEN}call garbage{}",
                    TOOLS_OPEN.canonical, RESPONSE_CLOSE.canonical
                ),
                retry,
                "echo retry",
                None,
            ),
        ];
        for (false_restart, retry_calls, first, second) in cases {
            let input = format!(
                "{before_retry}{false_restart}{}{retry_calls}{}{}ignored epilogue",
                TOOLS_OPEN.canonical, TOOLS_CLOSE.canonical, MESSAGE_CLOSE.canonical,
            );
            let mut expected = vec![
                UnifiedEvent::Text {
                    text: "Visible text".into(),
                },
                UnifiedEvent::ToolCall {
                    name: "bash".into(),
                    arguments: serde_json::json!({"command":first}),
                },
            ];
            if let Some(command) = second {
                expected.push(UnifiedEvent::ToolCall {
                    name: "bash".into(),
                    arguments: serde_json::json!({"command":command}),
                });
            }
            assert_native_fragmentations(&input, &expected);
        }
    }

    #[test]
    fn complete_typed_value_before_response_and_new_tools_keeps_all_events() {
        let input = format!(
            "{}{OPEN}call tool=\"echo\" index=\"1\"{SEP}{}{}Visible text{}{}{}{}",
            TOOLS_OPEN.canonical,
            arg("value", "string", "first"),
            RESPONSE_OPEN.canonical,
            RESPONSE_CLOSE.canonical,
            TOOLS_OPEN.canonical,
            call("echo", "2", &arg("value", "string", "second")),
            TOOLS_CLOSE.canonical,
        );
        assert_native_fragmentations(
            &input,
            &[
                UnifiedEvent::ToolCall {
                    name: "echo".into(),
                    arguments: serde_json::json!({"value":"first"}),
                },
                UnifiedEvent::Text {
                    text: "Visible text".into(),
                },
                UnifiedEvent::ToolCall {
                    name: "echo".into(),
                    arguments: serde_json::json!({"value":"second"}),
                },
            ],
        );
    }

    #[test]
    fn completed_call_before_abandoned_call_survives_resynchronization() {
        let checkpoint = call("echo", "1", &arg("value", "string", "checkpoint"));
        let input = format!(
            "{}{checkpoint}{OPEN}call tool=\"echo\" index=\"2\"{SEP}{OPEN}argument key=\"value\" type=\"string\"{SEP}abandoned{}{}{}{}{}",
            TOOLS_OPEN.canonical,
            RESPONSE_CLOSE.canonical,
            TOOLS_OPEN.canonical,
            call("echo", "3", &arg("value", "string", "retry")),
            TOOLS_CLOSE.canonical,
            MESSAGE_CLOSE.canonical,
        );
        let expected = ["checkpoint", "retry"].map(|value| UnifiedEvent::ToolCall {
            name: "echo".into(),
            arguments: serde_json::json!({"value": value}),
        });
        assert_native_fragmentations(&input, &expected);
    }

    #[test]
    fn abandoned_retry_keeps_provisional_and_completed_calls_separate() {
        let prefix = format!(
            "{}{OPEN}call tool=\"bash\" index=\"1\"{SEP}{OPEN}argument key=\"command\" type=\"string\"{SEP}echo first",
            TOOLS_OPEN.canonical,
        );
        let rest = format!(
            "{}{}{}{}{}",
            RESPONSE_CLOSE.canonical,
            TOOLS_OPEN.canonical,
            call("bash", "1", &arg("command", "string", "echo retry")),
            TOOLS_CLOSE.canonical,
            MESSAGE_CLOSE.canonical,
        );
        let mut parser = kimi_k3_unified(&[]);
        let before_restart = parser.push(&prefix).unwrap();
        let [crate::UnifiedParserEvent::ToolCall(first)] = before_restart.as_slice() else {
            panic!("expected a provisional call before the restart");
        };
        assert_eq!(first.arguments, r#"{"command":"echo first"#);
        assert!(!first.complete);

        let events = parser.push(&rest).unwrap();
        let [
            crate::UnifiedParserEvent::ToolCallAbandoned { tool_index },
            crate::UnifiedParserEvent::ToolCall(retry),
        ] = events.as_slice()
        else {
            panic!(
                "expected abandonment and a completed retry on the tools-close push, got {events:?}"
            );
        };
        assert_eq!(*tool_index, first.tool_index);
        assert!(
            retry.complete,
            "retry must complete before finish: {events:?}"
        );
        assert_ne!(retry.tool_index, first.tool_index);
        assert_ne!(
            parser.tool_call_id(retry.tool_index),
            parser.tool_call_id(first.tool_index),
        );
        assert_eq!(retry.arguments, r#"{"command":"echo retry"}"#);
        assert!(parser.finish().unwrap().events.is_empty());
    }

    #[test]
    fn abandoned_number_argument_resynchronizes_to_completed_retry() {
        let abandoned = format!(
            "{}{OPEN}call tool=\"calc\" index=\"1\"{SEP}{OPEN}argument key=\"n\" type=\"number\"{SEP}12",
            TOOLS_OPEN.canonical,
        );
        let retry = format!(
            "{}{}{}{}{}",
            RESPONSE_CLOSE.canonical,
            TOOLS_OPEN.canonical,
            call("bash", "1", &arg("command", "string", "echo retry")),
            TOOLS_CLOSE.canonical,
            MESSAGE_CLOSE.canonical,
        );
        let input = format!(
            "{}Visible text{}{abandoned}{retry}",
            RESPONSE_OPEN.canonical, RESPONSE_CLOSE.canonical
        );
        assert_native_fragmentations(
            &input,
            &[
                UnifiedEvent::Text {
                    text: "Visible text".into(),
                },
                UnifiedEvent::ToolCall {
                    name: "bash".into(),
                    arguments: serde_json::json!({"command":"echo retry"}),
                },
            ],
        );

        let prefix = format!(
            "{}Visible text{}{abandoned}",
            RESPONSE_OPEN.canonical, RESPONSE_CLOSE.canonical,
        );
        let mut parser = kimi_k3_unified(&[]);
        let prefix_events = parser.push(&prefix).unwrap();
        let [crate::UnifiedParserEvent::Text(text)] = prefix_events.as_slice() else {
            panic!("expected visible text before the retry, got {prefix_events:?}");
        };
        assert_eq!(text, "Visible text");

        let retry_events = parser.push(&retry).unwrap();
        let [crate::UnifiedParserEvent::ToolCall(retry_call)] = retry_events.as_slice() else {
            panic!("expected only the completed bash retry, got {retry_events:?}");
        };
        assert!(retry_call.complete);
        assert_eq!(retry_call.name.as_deref(), Some("bash"));
        assert_eq!(retry_call.arguments, r#"{"command":"echo retry"}"#);
        assert!(parser.finish().unwrap().events.is_empty());
    }

    #[test]
    fn complete_outer_argument_owns_literal_retry_envelope() {
        let value = format!(
            "before{}{}{}{}after",
            RESPONSE_CLOSE.canonical,
            TOOLS_OPEN.canonical,
            call(
                "sample",
                "2",
                &arg("example", "string", "literal<|close|>tools<|sep|>x"),
            ),
            TOOLS_CLOSE.canonical,
        );
        let outer = call("echo", "1", &arg("value", "string", &value));
        let sibling = call("echo", "3", &arg("value", "string", "sibling"));
        for following in ["", &sibling] {
            let input = format!(
                "{}{outer}{following}{}{}",
                TOOLS_OPEN.canonical, TOOLS_CLOSE.canonical, MESSAGE_CLOSE.canonical,
            );
            let mut expected = vec![UnifiedEvent::ToolCall {
                name: "echo".into(),
                arguments: serde_json::json!({"value": value}),
            }];
            if !following.is_empty() {
                expected.push(UnifiedEvent::ToolCall {
                    name: "echo".into(),
                    arguments: serde_json::json!({"value": "sibling"}),
                });
            }
            assert_native_fragmentations(&input, &expected);
        }
    }

    #[test]
    fn malformed_first_call_resynchronizes_to_a_later_complete_call() {
        let input = format!(
            "{}{OPEN}call tool=\"bad\" index=\"1\"{SEP}not-an-argument{}{}",
            TOOLS_OPEN.canonical,
            call("good", "2", &arg("x", "number", "7")),
            TOOLS_CLOSE.canonical
        );
        assert_native_fragmentations(
            &input,
            &[UnifiedEvent::ToolCall {
                name: "good".into(),
                arguments: serde_json::json!({"x":7}),
            }],
        );
    }

    #[test]
    fn malformed_then_valid_call_has_no_ghost_name_index_or_id() {
        let malformed = format!("{OPEN}call tool=\"bad\" index=\"1\"{SEP}not-an-argument");
        let valid = call("good", "2", &arg("x", "number", "7"));
        let input = format!(
            "{}{}{}{}",
            TOOLS_OPEN.canonical, malformed, valid, TOOLS_CLOSE.canonical
        );

        for split in (0..=input.len()).filter(|at| input.is_char_boundary(*at)) {
            let mut parser = kimi_k3_unified(&[]);
            let mut events = parser.push(&input[..split]).unwrap();
            events.extend(parser.push(&input[split..]).unwrap());
            events.extend(parser.finish().unwrap().events);
            assert_eq!(
                events,
                vec![crate::UnifiedParserEvent::ToolCall(ToolCallDelta {
                    tool_index: 0,
                    name: Some("good".into()),
                    arguments: r#"{"x":7}"#.into(),
                    complete: true,
                })],
                "split at byte {split}"
            );
            assert_uuid_id(parser.tool_call_id(0));
            assert_eq!(parser.tool_call_id(1), None);
        }
    }

    #[test]
    fn complete_call_survives_a_truncated_later_call() {
        let input = format!(
            "{}{}{OPEN}call tool=\"later\" index=\"2\"{SEP}{OPEN}argument key=\"x\" type=\"string\"{SEP}unfinished",
            TOOLS_OPEN.canonical,
            call("first", "1", &arg("x", "number", "1"))
        );
        assert_native_fragmentations(
            &input,
            &[UnifiedEvent::ToolCall {
                name: "first".into(),
                arguments: serde_json::json!({"x":1}),
            }],
        );
    }

    #[test]
    fn guided_required_and_named_modes_use_the_shared_router() {
        for (named_tool, input, expected_name) in [
            (
                None,
                r#"[{"name":"weather","arguments":{"city":"Paris"}}]"#,
                "weather",
            ),
            (
                Some("weather".to_string()),
                r#"{"city":"Paris"}"#,
                "weather",
            ),
        ] {
            let mut parser = kimi_k3_unified(&[]);
            parser
                .initialize_request(UnifiedParserInit {
                    starting_state: UnifiedParserStartingState::None,
                    tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool },
                    invalid_guided_payload: InvalidGuidedPayloadPolicy::RecoverAsText,
                    ..UnifiedParserInit::default()
                })
                .unwrap();
            let mut events = parser.push(input).unwrap();
            events.extend(parser.finish().unwrap().events);
            assert_eq!(
                assemble(&events),
                vec![UnifiedEvent::ToolCall {
                    name: expected_name.into(),
                    arguments: serde_json::json!({"city":"Paris"})
                }]
            );
        }
    }

    #[test]
    fn guided_spaced_reasoning_markers_are_split_invariant() {
        let payload = r#"[{"name":"weather","arguments":{"city":"Paris"}}]"#;
        let input = format!("<|open|> think <|sep|>private<|close|> think <|sep|>{payload}");
        let expected = vec![
            UnifiedEvent::Reasoning {
                text: "private".into(),
            },
            UnifiedEvent::ToolCall {
                name: "weather".into(),
                arguments: serde_json::json!({"city":"Paris"}),
            },
        ];
        for split in (0..=input.len()).filter(|split| input.is_char_boundary(*split)) {
            let mut parser = kimi_k3_unified(&[]);
            parser
                .initialize_request(UnifiedParserInit {
                    tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
                    invalid_guided_payload: InvalidGuidedPayloadPolicy::RecoverAsText,
                    ..UnifiedParserInit::default()
                })
                .unwrap();
            let mut events = parser.push(&input[..split]).unwrap();
            events.extend(parser.push(&input[split..]).unwrap());
            events.extend(parser.finish().unwrap().events);
            assert_eq!(assemble(&events), expected, "split at byte {split}");
        }
    }

    #[test]
    fn guided_elided_reasoning_close_is_split_invariant() {
        let payload = r#"[{"name":"weather","arguments":{"city":"Paris"}}]"#;
        let input = format!("<|open|>think<|sep|>private<|close|>think{payload}");
        let expected = vec![
            UnifiedEvent::Reasoning {
                text: "private".into(),
            },
            UnifiedEvent::ToolCall {
                name: "weather".into(),
                arguments: serde_json::json!({"city":"Paris"}),
            },
        ];
        for split in (0..=input.len()).filter(|split| input.is_char_boundary(*split)) {
            let mut parser = kimi_k3_unified(&[]);
            parser
                .initialize_request(UnifiedParserInit {
                    tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
                    invalid_guided_payload: InvalidGuidedPayloadPolicy::RecoverAsText,
                    ..UnifiedParserInit::default()
                })
                .unwrap();
            let mut events = parser.push(&input[..split]).unwrap();
            events.extend(parser.push(&input[split..]).unwrap());
            events.extend(parser.finish().unwrap().events);
            assert_eq!(assemble(&events), expected, "split at byte {split}");
        }
    }

    #[test]
    fn guided_bare_call_prefixes_are_owned_before_any_split_can_release_them() {
        let payload = r#"[{"name":"weather","arguments":{"city":"a > b"}}]"#;
        let malformed = r#"[{"name":"weather","arguments":{"city":"#;
        for (input, expected) in [
            (
                format!("{OPEN}call tool=\"{payload}"),
                vec![UnifiedEvent::ToolCall {
                    name: "weather".into(),
                    arguments: serde_json::json!({"city":"a > b"}),
                }],
            ),
            (
                format!("{OPEN}call tool=\"{malformed}"),
                vec![UnifiedEvent::Text {
                    text: malformed.into(),
                }],
            ),
        ] {
            assert_guided_all_utf8_fragmentations(
                &input,
                UnifiedParserStartingState::None,
                &expected,
            );
        }

        let narrated = format!(
            "{}I'll call {OPEN}call tool=\"weather{}{payload}",
            THINK_OPEN.canonical, THINK_CLOSE.canonical
        );
        assert_guided_all_utf8_fragmentations(
            &narrated,
            UnifiedParserStartingState::None,
            &[
                UnifiedEvent::Reasoning {
                    text: "I'll call weather".into(),
                },
                UnifiedEvent::ToolCall {
                    name: "weather".into(),
                    arguments: serde_json::json!({"city":"a > b"}),
                },
            ],
        );

        let before_reasoning = format!(
            "{OPEN}call tool=\"{}secret{}{payload}",
            THINK_OPEN.canonical, THINK_CLOSE.canonical
        );
        assert_guided_all_utf8_fragmentations(
            &before_reasoning,
            UnifiedParserStartingState::None,
            &[
                UnifiedEvent::Reasoning {
                    text: "secret".into(),
                },
                UnifiedEvent::ToolCall {
                    name: "weather".into(),
                    arguments: serde_json::json!({"city":"a > b"}),
                },
            ],
        );
    }

    #[test]
    fn guided_incomplete_and_malformed_header_work_scales_linearly() {
        fn work(size: usize, terminated: bool) -> usize {
            GUIDED_PREFIX_EXAMINED_BYTES.with(|examined| examined.set(0));
            let suffix = if terminated { "\"" } else { "" };
            let input = format!("{OPEN}call tool=\"{}{suffix}", "x".repeat(size));
            let mut parser = kimi_k3_unified(&[]);
            parser
                .initialize_request(UnifiedParserInit {
                    tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
                    invalid_guided_payload: InvalidGuidedPayloadPolicy::RecoverAsText,
                    ..UnifiedParserInit::default()
                })
                .expect("initialize");
            for ch in input.chars() {
                parser.push(&ch.to_string()).expect("push character");
            }
            parser.finish().expect("finish");
            GUIDED_PREFIX_EXAMINED_BYTES.with(std::cell::Cell::get)
        }

        for terminated in [false, true] {
            let small = work(4_096, terminated);
            let large = work(8_192, terminated);
            println!("K3 guided header terminated={terminated}: {small} -> {large}");
            assert!(
                large <= small * 2 + 256,
                "guided header scan work grew faster than linearly: {small} -> {large}"
            );
        }
    }

    #[test]
    fn guided_response_prefill_strips_channel_markup_without_reasoning() {
        let payload = r#"[{"name":"weather","arguments":{"city":"Paris"}}]"#;
        let markup = format!(
            "I mean {}self literal{}",
            THINK_OPEN.canonical, THINK_CLOSE.canonical
        );
        // Like the native Response path: XTML controls are structure, not prose,
        // and a prefilled response never reopens reasoning.
        let quote = "I mean self literal".to_string();
        for input in [format!("{markup}{payload}"), format!("{payload}{markup}")] {
            let expected = if input.starts_with('[') {
                vec![
                    UnifiedEvent::ToolCall {
                        name: "weather".into(),
                        arguments: serde_json::json!({"city":"Paris"}),
                    },
                    UnifiedEvent::Text {
                        text: quote.clone(),
                    },
                ]
            } else {
                vec![
                    UnifiedEvent::Text {
                        text: quote.clone(),
                    },
                    UnifiedEvent::ToolCall {
                        name: "weather".into(),
                        arguments: serde_json::json!({"city":"Paris"}),
                    },
                ]
            };
            assert_guided_all_utf8_fragmentations(
                &input,
                UnifiedParserStartingState::Response,
                &expected,
            );
        }
    }

    #[test]
    fn reset_restarts_channels_indices_and_lifecycle() {
        let first = format!(
            "{}{}{}",
            TOOLS_OPEN.canonical,
            call("first", "1", ""),
            TOOLS_CLOSE.canonical
        );
        let second = format!(
            "{}{}{}",
            TOOLS_OPEN.canonical,
            call("second", "1", ""),
            TOOLS_CLOSE.canonical
        );
        let mut parser = kimi_k3_unified(&[]);
        assert_eq!(parser.push(&first).unwrap().len(), 1);
        assert!(parser.finish().unwrap().events.is_empty());
        assert!(parser.push("later").is_err());
        assert_eq!(parser.reset(), "");
        let events = parser.push(&second).unwrap();
        let crate::UnifiedParserEvent::ToolCall(call) = &events[0] else {
            panic!("expected a tool call")
        };
        assert_eq!(call.tool_index, 0);
        assert_uuid_id(parser.tool_call_id(0));
    }

    #[test]
    fn done_mode_discards_trailing_output_and_warns_once_on_non_whitespace() {
        use std::sync::{
            Arc, Once,
            atomic::{AtomicUsize, Ordering},
        };
        use tracing::field::{Field, Visit};
        use tracing_subscriber::layer::SubscriberExt;

        struct TrailingWarningVisitor {
            matched: bool,
        }
        impl Visit for TrailingWarningVisitor {
            fn record_str(&mut self, field: &Field, value: &str) {
                if field.name() == "why" && value == "kimi_k3_trailing_after_message_end" {
                    self.matched = true;
                }
            }
            fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
                if field.name() == "why"
                    && format!("{value:?}").trim_matches('"')
                        == "kimi_k3_trailing_after_message_end"
                {
                    self.matched = true;
                }
            }
        }

        struct CountTrailingWarnings(Arc<AtomicUsize>);
        impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for CountTrailingWarnings {
            fn on_event(
                &self,
                event: &tracing::Event<'_>,
                _ctx: tracing_subscriber::layer::Context<'_, S>,
            ) {
                if *event.metadata().level() == tracing::Level::WARN {
                    let mut visitor = TrailingWarningVisitor { matched: false };
                    event.record(&mut visitor);
                    if visitor.matched {
                        self.0.fetch_add(1, Ordering::SeqCst);
                    }
                }
            }
        }

        static GLOBAL_SUB: Once = Once::new();
        GLOBAL_SUB.call_once(|| {
            let _ = tracing::subscriber::set_global_default(
                tracing_subscriber::fmt()
                    .with_writer(std::io::sink)
                    .with_max_level(tracing::Level::WARN)
                    .finish(),
            );
            tracing::callsite::rebuild_interest_cache();
        });

        let warnings = Arc::new(AtomicUsize::new(0));
        let sub = tracing_subscriber::registry().with(CountTrailingWarnings(warnings.clone()));

        tracing::subscriber::with_default(sub, || {
            let whitespace_only = format!(
                "{}ok{}{}\n \t ",
                RESPONSE_OPEN.canonical, RESPONSE_CLOSE.canonical, MESSAGE_CLOSE.canonical
            );
            let mut parser = KimiK3Native::new();
            let mut output = UnifiedParserOutput::default();
            parser.push_native(&whitespace_only, &mut output).unwrap();
            parser.finish_native(&mut output).unwrap();
            assert_eq!(
                assemble(&output.events),
                vec![UnifiedEvent::Text { text: "ok".into() }]
            );
            assert!(
                !parser.warned_trailing_after_done,
                "whitespace-only trailing bytes after message end should not warn"
            );
            assert_eq!(warnings.load(Ordering::SeqCst), 0);

            // Normal `<|end_of_msg|>` EOS after `<|close|>message<|sep|>` (whole or split) must not warn.
            let eom_whole = format!(
                "{}ok{}{}{}",
                RESPONSE_OPEN.canonical,
                RESPONSE_CLOSE.canonical,
                MESSAGE_CLOSE.canonical,
                END_OF_MSG
            );
            let mut parser = KimiK3Native::new();
            let mut output = UnifiedParserOutput::default();
            parser.push_native(&eom_whole, &mut output).unwrap();
            parser.finish_native(&mut output).unwrap();
            assert_eq!(
                assemble(&output.events),
                vec![UnifiedEvent::Text { text: "ok".into() }]
            );
            assert!(
                !parser.warned_trailing_after_done,
                "benign trailing <|end_of_msg|> after message close should not warn"
            );
            assert_eq!(warnings.load(Ordering::SeqCst), 0);

            let mut parser = KimiK3Native::new();
            let mut output = UnifiedParserOutput::default();
            let head_only = format!(
                "{}ok{}{}",
                RESPONSE_OPEN.canonical, RESPONSE_CLOSE.canonical, MESSAGE_CLOSE.canonical
            );
            parser.push_native(&head_only, &mut output).unwrap();
            parser.push_native(" <|end_of_", &mut output).unwrap();
            parser
                .push_native(
                    "msg|>
",
                    &mut output,
                )
                .unwrap();
            parser.finish_native(&mut output).unwrap();
            assert!(
                !parser.warned_trailing_after_done,
                "split trailing <|end_of_msg|> after message close should not warn"
            );
            assert_eq!(warnings.load(Ordering::SeqCst), 0);

            let mut parser = KimiK3Native::new();
            let mut output = UnifiedParserOutput::default();
            let head = format!(
                "{}ok{}{}",
                RESPONSE_OPEN.canonical, RESPONSE_CLOSE.canonical, MESSAGE_CLOSE.canonical
            );
            parser.push_native(&head, &mut output).unwrap();
            assert_eq!(parser.mode, Mode::Done);
            assert!(!parser.warned_trailing_after_done);

            parser.push_native("  \n\t", &mut output).unwrap();
            assert!(!parser.warned_trailing_after_done);
            assert_eq!(warnings.load(Ordering::SeqCst), 0);

            parser
                .push_native("trailing payload after message close", &mut output)
                .unwrap();
            assert!(parser.warned_trailing_after_done);
            assert!(parser.buffer.is_empty());
            assert_eq!(warnings.load(Ordering::SeqCst), 1);

            parser
                .push_native("more trailing payload", &mut output)
                .unwrap();
            assert!(parser.warned_trailing_after_done);
            assert!(parser.buffer.is_empty());
            assert_eq!(warnings.load(Ordering::SeqCst), 1);

            parser.finish_native(&mut output).unwrap();
            assert_eq!(
                assemble(&output.events),
                vec![UnifiedEvent::Text { text: "ok".into() }]
            );
            assert_eq!(warnings.load(Ordering::SeqCst), 1);

            assert_eq!(parser.reset_native(), "");
            assert!(!parser.warned_trailing_after_done);
        });
    }

    #[test]
    fn decoded_native_call_name_keeps_its_literal_text() {
        use crate::unified::DecodedPiece::{Control, Text};
        for name in ["a<b", "a\u{e001}b", "a\u{e000}b"] {
            let header = format!("call tool=\"{name}\" index=\"1\"");
            let mut parser = with_decoded_pieces();
            parser
                .initialize_request(UnifiedParserInit::default())
                .unwrap();
            let mut out = UnifiedParserOutput::default();
            parser
                .parse_decoded_pieces_into(
                    &[
                        Control(163587),
                        Text(&header),
                        Control(163589),
                        Control(163588),
                        Text("call"),
                        Control(163589),
                    ],
                    &mut out,
                )
                .unwrap();
            out.append(&mut parser.finish().unwrap());
            assert_eq!(
                assemble(&out.events),
                [UnifiedEvent::ToolCall {
                    name: name.into(),
                    arguments: serde_json::json!({}),
                }],
                "{name:?}"
            );
        }
    }
}
