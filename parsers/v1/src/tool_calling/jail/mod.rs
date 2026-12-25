// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo **v1** tool-call handling: the *jail-and-batch* mechanism.
//!
//! The jail buffers ("jails") the model's streamed output until it can decide
//! whether a span is a tool call, then **batch-parses** the accumulated text
//! and emits the result — it accumulates, then parses, rather than parsing
//! token-by-token. This is the v1 path and is **being deprecated**: the
//! pure-streaming v2 parser under `parsers/v2/` is under development and will
//! fully replace it, at which point this v1 crate is removed outright.
//!
//! This module is a relocation, not a rewrite: it was moved from dynamo
//! `lib/llm/src/protocols/openai/chat_completions/jail.rs` so all of v1 lives
//! in one repo during the transition. v1 behavior is unchanged.

// TODO: Deprecate this when v2 streaming (parsers/v2/) fully replaces v1 —
// at that point the jail-and-batch mechanism and this whole v1 crate are removed.

pub mod annotated;
mod boundary;
mod guided_stream;
use guided_stream::{GuidedDelta, GuidedStreamCursor};
mod prefix_matcher;

use async_stream::stream;
// These are all shared `dynamo-*` types, which is why moving the jail here is
// safe. The jail's inputs and outputs are defined once in `dynamo-protocols`
// (and `ToolDefinition` etc. in `dynamo-parsers`), and dynamo consumes the exact
// same published crates — there is no duplicated definition and nothing to
// drift, so a change lands in one place and both the jail (here) and dynamo pick
// it up on the next version bump. The only dynamo-local layers are the
// `Nv{inner, nvext}` newtype and dynamo-runtime's `Annotated`, which dynamo
// re-wraps at its own boundary after the move.
use dynamo_protocols::types::{
    ChatChoiceLogprobs, ChatChoiceStream, ChatCompletionMessageContent,
    ChatCompletionMessageToolCallChunk, ChatCompletionStreamResponseDelta,
    ChatCompletionTokenLogprob, CreateChatCompletionStreamResponse, FinishReason,
    FunctionCallStream, FunctionType, Role,
};
use futures::{Stream, StreamExt};
use serde_json::value::RawValue;
use std::collections::{HashMap, HashSet};
use uuid::Uuid;

use crate::tool_calling::config::{JsonParserConfig, ParserConfig, TerminalMarkerPolicy};
use crate::tool_calling::gemma4::split_partial_call_prefix_gemma4;
use crate::tool_calling::harmony::harmony_parser::{
    get_harmony_encoding, harmony_body_action_markers, harmony_header_spans, harmony_tool_headers,
};
use crate::tool_calling::harmony::payload::{HarmonyPayload, HarmonyVisible};
use crate::tool_calling::json::base_json_parser::parse_indexed_calls;
use crate::tool_calling::json::{JsonParserType, try_tool_call_parse_basic_json};
use crate::tool_calling::parsers::get_tool_parser_map;
use crate::tool_calling::xtml::{
    RESPONSE_CLOSE, SPACED_RESPONSE_CLOSE, preserve_unparsed_argument_suffix,
};
use crate::tool_calling::{
    ToolCallResponse, detect_tool_call_start, find_tool_call_end_position,
    try_tool_call_parse_aggregate, try_tool_call_parse_aggregate_finalize,
};

pub use self::annotated::Annotated;
pub use self::boundary::{
    JailChoiceCountError, apply_jail_terminal_error_contract, validate_jail_nvext_choice_count,
};
use self::prefix_matcher::{MarkerMatcher, MatchResult};

/// Whitespace held before visible text is released past this size.
const MAX_HELD_BLANK_BYTES: usize = 4096;

/// Which whitespace-only emissions `hold_blank_content` may take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Absorb {
    All,
    /// A terminal chunk: whitespace after a call there is the terminal filter's
    /// (`normalize_terminal_emissions` drops it with its logprobs, as before #406).
    BeforeFirstCall,
    Nothing,
}

/// Held whitespace is dropped only when the turn finished successfully after a
/// call. A truncated or filtered turn (`length`, `content_filter`) or one with no
/// finish keeps it, so the caller sees exactly what the model generated (#406).
/// The jail rewrites `stop` to `tool_calls` after a call, so both count.
fn drops_held_blank(finish: Option<FinishReason>, made_tool_call: bool) -> bool {
    made_tool_call && matches!(finish, Some(FinishReason::Stop | FinishReason::ToolCalls))
}

/// Whether the jail holds whitespace-only content for the tool-only-turn rule (#406).
///
/// Only the parser pair Nemotron V3 serves with, where the rule was measured: its
/// chat template trims assistant content, so dropping the call framing newlines
/// re-renders the same prompt tokens. Other templates render content verbatim, and
/// dropping it there would cost prefix-cache reuse on the next turn.
///
/// The reasoning name is matched case-insensitively, as the reasoning parser
/// registry resolves it; the tool parser name is exact, as the jail resolves it.
fn holds_blank_tool_only_content(
    tool_parser: Option<&str>,
    reasoning_parser: Option<&str>,
) -> bool {
    tool_parser == Some("qwen3_coder")
        && reasoning_parser.is_some_and(|name| {
            name.eq_ignore_ascii_case("nemotron_v3") || name.eq_ignore_ascii_case("nemotron3")
        })
}

fn is_harmony_parser(parser: Option<&str>) -> bool {
    parser == Some("harmony")
}

fn is_kimi_k3_parser(parser: Option<&str>) -> bool {
    matches!(parser, Some("kimi_k3" | "kimi-k3"))
}

fn contains_harmony_protocol(text: &str) -> bool {
    text.contains("<|channel|>")
}

/// Fix a K3 response or tool call that was incorrectly placed in
/// `reasoning_content`.
///
/// Keep the text before the K3 marker as reasoning and move the marker and
/// everything after it to content, where the K3 jail can parse it normally.
/// If there is no K3 marker, return `None` without allocating.
fn recover_kimi_k3_reasoning_handoff(
    choice: &ChatChoiceStream,
) -> Option<(ChatChoiceStream, bool)> {
    let reasoning = choice.delta.reasoning_content.as_deref()?;
    let (reasoning_prefix, protocol_suffix) =
        crate::tool_calling::xtml::split_reasoning_handoff(reasoning)?;

    let content_suffix = match choice.delta.content.as_ref() {
        Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(content)) => {
            content.as_str()
        }
        Some(dynamo_protocols::types::ChatCompletionMessageContent::Parts(_)) => return None,
        None => "",
    };
    let is_call_opener_handoff = protocol_suffix.starts_with("<|open|>call");

    let mut recovered = choice.clone();
    recovered.delta.reasoning_content =
        (!reasoning_prefix.is_empty()).then(|| reasoning_prefix.to_string());

    let mut content = String::with_capacity(protocol_suffix.len() + content_suffix.len());
    content.push_str(protocol_suffix);
    content.push_str(content_suffix);
    recovered.delta.content = Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(
        content,
    ));
    Some((recovered, is_call_opener_handoff))
}

/// Represents what a choice wants to emit after processing content
#[derive(Debug, Clone)]
pub enum ChoiceEmission {
    /// Pass through content unchanged (choice is not jailed)
    PassThrough(ChatChoiceStream),
    /// Emit parsed tool calls (choice finished jailing with tool calls)
    ToolCall(ChatChoiceStream),
    /// Emit accumulated content (choice finished jailing without tool calls)
    Content(ChatChoiceStream),
    /// Emit trailing content after tool call end (choice has trailing after unjail)
    Trailing(ChatChoiceStream),
}

fn append_logprobs(target: &mut Option<ChatChoiceLogprobs>, extra: Option<ChatChoiceLogprobs>) {
    let Some(extra) = extra else {
        return;
    };
    let Some(target) = target.as_mut() else {
        *target = Some(extra);
        return;
    };
    for (into, from) in [
        (&mut target.content, extra.content),
        (&mut target.refusal, extra.refusal),
    ] {
        if let Some(from) = from {
            into.get_or_insert_with(Vec::new).extend(from);
        }
    }
}

/// Pack emissions into frames that hold each choice index at most once, in
/// emission order. A same-index entry folds into the current frame when that
/// loses nothing and crosses no boundary; otherwise it opens the next frame.
fn pack_choices(emissions: Vec<ChoiceEmission>) -> Vec<Vec<ChatChoiceStream>> {
    let mut frames: Vec<Vec<ChatChoiceStream>> = vec![Vec::new()];
    for choice in emissions.into_iter().map(ChoiceEmission::into_choice) {
        let frame = frames.last_mut().expect("frames is never empty");
        match frame.iter_mut().find(|seen| seen.index == choice.index) {
            None => frame.push(choice),
            Some(seen) if choices_merge(seen, &choice) => merge_choice(seen, choice),
            Some(_) => frames.push(vec![choice]),
        }
    }
    frames
}

/// Whether two entries for one choice fold without losing anything or
/// crossing a boundary. `Parts` content has no concatenation, and reasoning
/// stays apart from the answer (content or tool calls) that follows it.
/// Keep prose separate from tool calls so their relative order survives packing.
fn choices_merge(a: &ChatChoiceStream, b: &ChatChoiceStream) -> bool {
    let parts = |c: &ChatChoiceStream| {
        matches!(
            c.delta.content,
            Some(ChatCompletionMessageContent::Parts(_))
        )
    };
    let both = |has: fn(&ChatChoiceStream) -> bool| has(a) && has(b);
    let reasoning = |c: &ChatChoiceStream| c.delta.reasoning_content.is_some();
    let tools = |c: &ChatChoiceStream| {
        c.delta
            .tool_calls
            .as_ref()
            .is_some_and(|calls| !calls.is_empty())
    };
    let content = |c: &ChatChoiceStream| match c.delta.content.as_ref() {
        Some(ChatCompletionMessageContent::Text(text)) => !text.is_empty(),
        Some(ChatCompletionMessageContent::Parts(_)) => true,
        None => false,
    };
    let answer = |c: &ChatChoiceStream| content(c) || tools(c);
    #[allow(deprecated)]
    let conflicts = (reasoning(a) && answer(b))
        || (answer(a) && reasoning(b))
        || (content(a) && tools(b))
        || (tools(a) && content(b))
        || (parts(a) && b.delta.content.is_some())
        || (parts(b) && a.delta.content.is_some())
        || both(|c| c.delta.refusal.is_some())
        || both(|c| c.delta.function_call.is_some())
        || both(|c| c.finish_reason.is_some());
    !conflicts
}

fn merge_choice(base: &mut ChatChoiceStream, extra: ChatChoiceStream) {
    let ChatChoiceStream {
        index: _,
        delta,
        finish_reason,
        logprobs,
        // Nothing in v1 populates token ids, so there is never a value to
        // merge and `base` simply keeps its own. Carrying them through a
        // jailed region would be a v1 feature change, which is out of scope
        // here: this field exists for the v2 route.
        token_ids: _,
    } = extra;
    #[allow(deprecated)]
    let ChatCompletionStreamResponseDelta {
        role,
        content,
        tool_calls,
        function_call,
        refusal,
        reasoning_content,
    } = delta;
    let target = &mut base.delta;
    target.content = match (target.content.take(), content) {
        (
            Some(ChatCompletionMessageContent::Text(mut text)),
            Some(ChatCompletionMessageContent::Text(more)),
        ) => {
            text.push_str(&more);
            Some(ChatCompletionMessageContent::Text(text))
        }
        (existing, added) => existing.or(added),
    };
    target.reasoning_content = match (target.reasoning_content.take(), reasoning_content) {
        (Some(mut text), Some(more)) => {
            text.push_str(&more);
            Some(text)
        }
        (existing, added) => existing.or(added),
    };
    if let Some(calls) = tool_calls {
        let merged = target.tool_calls.get_or_insert_with(Vec::new);
        for call in calls {
            // A nameless entry continues the call already at its index.
            let continues =
                call.id.is_none() && call.function.as_ref().is_none_or(|f| f.name.is_none());
            match merged
                .iter_mut()
                .find(|seen| continues && seen.index == call.index)
                .and_then(|seen| seen.function.as_mut())
            {
                Some(function) => {
                    let more = call.function.and_then(|f| f.arguments).unwrap_or_default();
                    function
                        .arguments
                        .get_or_insert_with(String::new)
                        .push_str(&more);
                }
                None => merged.push(call),
            }
        }
    }
    target.role = target.role.or(role);
    target.refusal = target.refusal.take().or(refusal);
    #[allow(deprecated)]
    {
        target.function_call = target.function_call.take().or(function_call);
    }
    base.finish_reason = base.finish_reason.or(finish_reason);
    append_logprobs(&mut base.logprobs, logprobs);
}

impl ChoiceEmission {
    /// Extract the ChatChoiceStream from any emission type
    pub fn into_choice(self) -> ChatChoiceStream {
        match self {
            ChoiceEmission::PassThrough(choice) => choice,
            ChoiceEmission::ToolCall(choice) => choice,
            ChoiceEmission::Content(choice) => choice,
            ChoiceEmission::Trailing(choice) => choice,
        }
    }

    /// Get the choice index
    pub fn index(&self) -> u32 {
        match self {
            ChoiceEmission::PassThrough(choice) => choice.index,
            ChoiceEmission::ToolCall(choice) => choice.index,
            ChoiceEmission::Content(choice) => choice.index,
            ChoiceEmission::Trailing(choice) => choice.index,
        }
    }

    /// Get immutable access to the underlying choice.
    fn choice(&self) -> &ChatChoiceStream {
        match self {
            ChoiceEmission::PassThrough(choice) => choice,
            ChoiceEmission::ToolCall(choice) => choice,
            ChoiceEmission::Content(choice) => choice,
            ChoiceEmission::Trailing(choice) => choice,
        }
    }

    /// Get mutable access to the underlying choice.
    fn choice_mut(&mut self) -> &mut ChatChoiceStream {
        match self {
            ChoiceEmission::PassThrough(choice) => choice,
            ChoiceEmission::ToolCall(choice) => choice,
            ChoiceEmission::Content(choice) => choice,
            ChoiceEmission::Trailing(choice) => choice,
        }
    }

    fn has_tool_calls(&self) -> bool {
        self.choice()
            .delta
            .tool_calls
            .as_ref()
            .is_some_and(|calls| !calls.is_empty())
    }

    /// A parsed emission left with nothing to send after its content was held.
    fn is_empty_remainder(&self) -> bool {
        let choice = self.choice();
        #[allow(deprecated)]
        let empty = choice.delta.content.is_none()
            && choice.delta.tool_calls.as_ref().is_none_or(Vec::is_empty)
            && choice.delta.function_call.is_none()
            && choice.delta.refusal.is_none()
            && choice.delta.reasoning_content.is_none()
            && choice.finish_reason.is_none()
            && choice.logprobs.is_none();
        empty && (choice.delta.role.is_none() || !matches!(self, ChoiceEmission::PassThrough(_)))
    }

    fn is_whitespace_only_content(&self) -> bool {
        let choice = self.choice();
        choice.delta.tool_calls.as_ref().is_none_or(Vec::is_empty)
            && choice.delta.function_call.is_none()
            && choice.delta.refusal.is_none()
            && choice.delta.reasoning_content.is_none()
            && matches!(
                &choice.delta.content,
                Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(content))
                    if content.trim().is_empty()
            )
    }
}

/// Configuration for jail detection and parsing
#[derive(Debug, Clone)]
pub struct JailConfig<'a> {
    pub jail_start_sequences: &'a [String],
    pub jail_end_sequences: &'a [String],
    pub tool_call_parser: Option<&'a str>,
}

/// Jail activation mode
#[derive(Debug, Clone, PartialEq)]
pub enum JailMode {
    /// Traditional: wait for start marker, then jail
    MarkerBased,
    /// Immediate: start jailed from first token (for tool_choice)
    Immediate { format: ToolChoiceFormat },
}

/// Format for tool_choice immediate jail mode
#[derive(Debug, Clone, PartialEq)]
pub enum ToolChoiceFormat {
    /// tool_choice=named: expect single object {"location": "Paris", ...}
    SingleObject { tool_name: String },
    /// tool_choice=required: expect array [{name:"search", parameters:{...}}, ...]
    ArrayOfTools,
}

/// Records held behind a contentless chunk while text stays held, in source order.
#[derive(Debug, Clone)]
enum HeldRecords {
    /// A contentless chunk's records; they cover no held characters.
    Contentless(ChatChoiceLogprobs),
    /// Records for held text that arrived after a contentless chunk.
    Text(ChatChoiceLogprobs),
}

/// Whether `text` is an unresolved prefix of a parser's reserved end marker.
fn is_reserved_partial_marker(text: &str, policy: TerminalMarkerPolicy) -> bool {
    policy
        .truncated_end_markers
        .iter()
        .any(|(marker, prefix)| text.starts_with(prefix) && marker.starts_with(text))
}

fn joined_text_starts_with_marker(prefix: &str, text: &str, marker: &str) -> bool {
    prefix.starts_with(marker)
        || (marker.starts_with(prefix) && text.starts_with(&marker[prefix.len()..]))
}

fn joined_text_is_partial_marker(prefix: &str, text: &str, marker: &str) -> bool {
    marker.starts_with(prefix)
        && prefix.len() + text.len() < marker.len()
        && marker[prefix.len()..].starts_with(text)
}

/// State tracking for an individual choice during jail processing
#[derive(Debug, Clone)]
struct ChoiceJailState {
    /// The choice index (0, 1, 2, ...)
    index: u32,
    /// Whether this choice is currently jailed
    is_jailed: bool,
    /// Accumulated content for this choice while jailed
    accumulated_content: String,
    /// A call opener following reasoning is structural; cut its quoted tail
    /// from parser normal_text while still parsing any later complete call.
    kimi_k3_call_opener_handoff: bool,
    /// K3 may split the reasoning handoff from its content opener across chunks.
    kimi_k3_saw_reasoning: bool,
    /// Accumulated logprobs for this choice while jailed.
    /// Logprobs from each jailed chunk are appended so the full token-level
    /// log-probability information is preserved when the jail emits.
    accumulated_logprobs: Option<ChatChoiceLogprobs>,
    /// Buffer for partial marker matches across chunks
    partial_match_buffer: String,
    /// Line context immediately before the retained partial buffer.
    prose_line_indent: usize,
    /// Logprob records held with `partial_match_buffer` until it emits or enters jail.
    partial_logprobs_buffer: Option<ChatChoiceLogprobs>,
    /// Leading held characters whose records were already emitted.
    partial_released_chars: usize,
    /// Records from the first contentless chunk after the held text onward. They
    /// stay out of the char-aligned `partial_logprobs_buffer` to keep source order.
    held_after_contentless: Vec<HeldRecords>,
    /// Possible parser-owned terminal suffix, held until EOF or more visible text.
    terminal_suffix_buffer: String,
    /// Whole token records belonging to the held suffix.
    terminal_suffix_logprobs: Vec<ChatCompletionTokenLogprob>,
    /// A parsed call was emitted, with no subsequent visible prose.
    terminal_suffix_after_tool_call: bool,
    /// Whitespace-only content held until visible text or the finish decides it.
    /// Its logprobs stay on the chunk that generated them.
    blank_content_buffer: String,
    /// Holding is over: visible text arrived or the hold reached its limit.
    blank_hold_closed: bool,
    /// Stream finish reason
    stream_finish_reason: Option<FinishReason>,
    /// Number of tool calls already emitted for this choice
    emitted_tool_calls_count: usize,
    /// Reasoning content collected while waiting for a suitable emission.
    pending_reasoning_content: Option<String>,
    /// Incremental lexical progress used to decide when parser validation is
    /// worthwhile. Parser acceptance is never cached here.
    completion_progress: JailCompletionProgress,
    // Reasoning removes final envelopes and separates visible messages with a
    // newline. Retain that payload context across chunks and pending markers.
    harmony_visible: HarmonyVisible,
    /// Guided-payload cursor, present only in `Immediate` mode. Under a guided
    /// grammar the payload's shape is already known, so calls can be released as
    /// they arrive instead of at the closing brace.
    guided_cursor: Option<GuidedStreamCursor>,
}

#[derive(Debug, Clone, Default)]
struct JailCompletionProgress {
    next_end_search_start: usize,
    pending_end_marker: Option<usize>,
    pending_parse: Option<ParsedToolCalls>,
    json: JsonCompletionProgress,
    minimax: MinimaxCompletionProgress,
    harmony_json: HarmonyJsonProgress,
}

impl JailCompletionProgress {
    fn reset(&mut self) {
        self.next_end_search_start = 0;
        self.pending_end_marker = None;
        self.pending_parse = None;
        self.json.reset();
        self.minimax = MinimaxCompletionProgress::default();
        self.harmony_json = HarmonyJsonProgress::default();
    }
}

#[derive(Debug, Clone, Default)]
struct MinimaxCompletionProgress {
    cursor: usize,
    in_parameter: bool,
    in_header: bool,
}

impl MinimaxCompletionProgress {
    fn end_marker(&mut self, text: &str, markers: &[String]) -> Option<usize> {
        const OPEN: &str = "<parameter name=";
        const CLOSE: &str = "</parameter>";
        let mut positions = vec![None; markers.len()];
        while self.cursor < text.len() {
            let tail = &text[self.cursor..];
            if self.in_header {
                if let Some(end) = tail.find('>') {
                    self.cursor += end + 1;
                    self.in_header = false;
                    self.in_parameter = true;
                } else {
                    self.cursor = text.len();
                    break;
                }
            } else if self.in_parameter {
                if let Some(end) = tail.find(CLOSE) {
                    self.cursor += end + CLOSE.len();
                    self.in_parameter = false;
                } else {
                    self.cursor += tail.len().saturating_sub(CLOSE.len() - 1);
                    while !text.is_char_boundary(self.cursor) {
                        self.cursor -= 1;
                    }
                    break;
                }
            } else if tail.starts_with(OPEN) {
                self.cursor += OPEN.len();
                self.in_header = true;
            } else {
                for (index, marker) in markers.iter().enumerate() {
                    if !marker.is_empty()
                        && tail.starts_with(marker.as_str())
                        && positions[index].is_none()
                    {
                        positions[index] = Some(self.cursor + marker.len());
                    }
                }
                if OPEN.starts_with(tail)
                    || markers
                        .iter()
                        .any(|marker| !marker.is_empty() && marker.starts_with(tail))
                {
                    break;
                }
                self.cursor += tail.chars().next().unwrap().len_utf8();
            }
        }
        positions.into_iter().flatten().next()
    }
}

#[derive(Debug, Clone, Default)]
struct HarmonyJsonProgress {
    scanned_len: usize,
    payload: HarmonyPayload,
}

impl HarmonyJsonProgress {
    fn find_end_marker(
        &mut self,
        content: &str,
        end_sequences: &[String],
        encoding: Option<&openai_harmony::HarmonyEncoding>,
    ) -> Option<usize> {
        const MESSAGE: &[u8] = b"<|message|>";
        let bytes = content.as_bytes();
        while self.scanned_len < bytes.len() {
            if !self.payload.in_json() {
                let remaining = &bytes[self.scanned_len..];
                if let Some(ending) = end_sequences
                    .iter()
                    .find(|ending| !ending.is_empty() && remaining.starts_with(ending.as_bytes()))
                {
                    self.scanned_len += ending.len();
                    if let Some(encoding) = encoding {
                        let mut prefix = content[..self.scanned_len].to_string();
                        prefix.push_str("<|message|>");
                        let tools: Vec<_> = harmony_tool_headers(&prefix, encoding).collect();
                        let headers = harmony_header_spans(&prefix, encoding, &tools);
                        if !harmony_body_action_markers(&prefix, &headers)
                            .iter()
                            .any(|marker| marker.end() == self.scanned_len)
                        {
                            continue;
                        }
                    }
                    return Some(self.scanned_len);
                }
                if remaining.starts_with(MESSAGE) {
                    self.scanned_len += MESSAGE.len();
                    self.payload.begin_body();
                    continue;
                }
                if MESSAGE.starts_with(remaining)
                    || end_sequences
                        .iter()
                        .any(|ending| ending.as_bytes().starts_with(remaining))
                {
                    return None;
                }
            }

            let byte = bytes[self.scanned_len];
            self.scanned_len += 1;
            self.payload.push_bytes(&[byte]);
        }
        None
    }
}

#[derive(Debug, Clone, Default)]
struct JsonCompletionProgress {
    scanned_len: usize,
    next_start_search_start: usize,
    last_start_end: Option<usize>,
    started: bool,
    depth: usize,
    in_string: bool,
    escape: bool,
    last_complete_end: Option<usize>,
    last_reported_end: Option<usize>,
}

impl JsonCompletionProgress {
    fn reset(&mut self) {
        *self = Self::default();
    }

    fn reset_lexer_at(&mut self, offset: usize) {
        self.scanned_len = offset;
        self.started = false;
        self.depth = 0;
        self.in_string = false;
        self.escape = false;
        self.last_complete_end = None;
        self.last_reported_end = None;
    }

    fn find_new_start(&mut self, content: &str, start_tokens: &[String]) -> Option<usize> {
        let max_token_len = start_tokens
            .iter()
            .filter(|token| !token.is_empty())
            .map(String::len)
            .max()?;
        let mut search_start = self
            .next_start_search_start
            .min(content.len())
            .saturating_sub(max_token_len.saturating_sub(1));
        while search_start > 0 && !content.is_char_boundary(search_start) {
            search_start -= 1;
        }

        let newest = start_tokens
            .iter()
            .filter(|token| !token.is_empty())
            .filter_map(|token| {
                content[search_start..]
                    .match_indices(token)
                    .map(|(offset, _)| search_start + offset + token.len())
                    .filter(|end| self.last_start_end.is_none_or(|previous| *end > previous))
                    .last()
            })
            .max();

        self.next_start_search_start = content.len();
        if let Some(end) = newest {
            self.last_start_end = Some(end);
        }
        newest
    }

    /// Scan only newly appended bytes and report each completed top-level JSON
    /// boundary once. A new configured start marker resets lexical state to
    /// mirror parsers that resynchronize with `split(start_token)`.
    fn new_complete_end(&mut self, content: &str, start_tokens: &[String]) -> Option<usize> {
        if self.scanned_len > content.len() || self.next_start_search_start > content.len() {
            self.reset();
        }

        if let Some(start_end) = self.find_new_start(content, start_tokens) {
            self.reset_lexer_at(start_end);
        }

        for (offset, ch) in content[self.scanned_len..].char_indices() {
            let pos = self.scanned_len + offset;

            if !self.started {
                if ch == '{' || ch == '[' {
                    self.started = true;
                    self.depth = 1;
                }
                continue;
            }

            if self.escape {
                self.escape = false;
                continue;
            }

            if self.in_string {
                match ch {
                    '\\' => self.escape = true,
                    '"' => self.in_string = false,
                    _ => {}
                }
                continue;
            }

            match ch {
                '"' => self.in_string = true,
                '{' | '[' => self.depth += 1,
                '}' | ']' => {
                    self.depth = self.depth.saturating_sub(1);
                    if self.depth == 0 {
                        self.last_complete_end = Some(pos + ch.len_utf8());
                        self.started = false;
                    }
                }
                _ => {}
            }
        }

        self.scanned_len = content.len();
        if self.last_complete_end != self.last_reported_end {
            self.last_reported_end = self.last_complete_end;
            return self.last_complete_end;
        }
        None
    }
}

type ParsedToolCalls = (Vec<ToolCallResponse>, Option<String>);
type MarkerParseResult = anyhow::Result<ParsedToolCalls>;

fn truncate_kimi_k3_call_opener_tail(normal_text: Option<String>) -> Option<String> {
    normal_text.map(|mut text| {
        if let Some(opener) = text.find("<|open|>call") {
            text.truncate(opener);
        }
        text
    })
}

#[derive(Debug, Clone)]
enum CompletionStrategy {
    EndMarker,
    JsonBoundary { start_tokens: Vec<String> },
    ParserDriven,
}

enum ParsedCompletion {
    Complete(CompletedJail),
    Pending(ParsedToolCalls),
    Invalid,
}

struct CompletedJail {
    split_pos: usize,
    marker_parse_result: Option<MarkerParseResult>,
}

struct ToolCallChoiceOptions {
    tool_call_offset: usize,
    is_finalize: bool,
    marker_parse_result: Option<MarkerParseResult>,
    kimi_k3_call_opener_handoff: bool,
}

enum JailCompletion {
    Incomplete,
    Complete(CompletedJail),
}

/// A token that would cross `prefix_chars` stays with the suffix: entries
/// are emitted with the chunk where their token completes, so the prefix
/// never carries an entry for bytes it did not emit.
fn split_logprobs_at_chars(
    logprobs: &Option<ChatChoiceLogprobs>,
    prefix_chars: usize,
) -> (Option<ChatChoiceLogprobs>, Option<ChatChoiceLogprobs>) {
    let Some(lp) = logprobs else {
        return (None, None);
    };
    let Some(content) = lp.content.as_ref() else {
        return (Some(lp.clone()), None);
    };
    let mut split_at = content.len();
    let mut chars = 0usize;
    for (i, entry) in content.iter().enumerate() {
        if chars >= prefix_chars {
            split_at = i;
            break;
        }
        let token_chars = entry.token.chars().count();
        if chars + token_chars > prefix_chars {
            split_at = i;
            break;
        }
        chars += token_chars;
    }
    let mut prefix = lp.clone();
    let mut suffix = lp.clone();
    prefix.content = Some(content[..split_at].to_vec());
    suffix.content = Some(content[split_at..].to_vec());
    // Refusal entries have no char alignment to the content split; emit
    // them once with the prefix instead of cloning them into both halves.
    suffix.refusal = None;
    if suffix.content.as_ref().is_some_and(|c| c.is_empty()) {
        suffix.content = None;
    }
    if prefix.content.as_ref().is_some_and(|c| c.is_empty()) {
        prefix.content = None;
    }
    (Some(prefix), Some(suffix))
}

fn merge_held_logprobs(
    held: &mut Option<ChatChoiceLogprobs>,
    current: Option<ChatChoiceLogprobs>,
) -> Option<ChatChoiceLogprobs> {
    let held_taken = held.take();
    match (held_taken, current) {
        (None, c) => c,
        (h, None) => h,
        (Some(mut h), Some(c)) => {
            match (h.content.as_mut(), c.content.as_ref()) {
                (Some(hc), Some(cc)) => hc.extend(cc.iter().cloned()),
                (None, Some(cc)) => h.content = Some(cc.clone()),
                _ => {}
            }
            match (h.refusal.as_mut(), c.refusal.as_ref()) {
                (Some(hr), Some(cr)) => hr.extend(cr.iter().cloned()),
                (None, Some(cr)) => h.refusal = Some(cr.clone()),
                _ => {}
            }
            Some(h)
        }
    }
}

fn create_choice_stream(
    index: u32,
    role: Option<Role>,
    content: &str,
    tool_calls: Option<Vec<ChatCompletionMessageToolCallChunk>>,
    finish_reason: Option<FinishReason>,
    logprobs: Option<ChatChoiceLogprobs>,
) -> ChatChoiceStream {
    #[allow(deprecated)]
    ChatChoiceStream {
        index,
        delta: ChatCompletionStreamResponseDelta {
            role,
            content: Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(
                content.to_string(),
            )),
            tool_calls,
            function_call: None,
            refusal: None,
            reasoning_content: None,
        },
        finish_reason,
        logprobs,
        token_ids: None,
    }
}

/// Build a single-choice terminal chunk from a prior response used as a template.
///
/// Ported with the jail from dynamo `chat_completions.rs`; adapted to the shared
/// `CreateChatCompletionStreamResponse` (no `Nv` newtype / `llm_metrics`). Used by
/// `fix_finish_reason` to synthesize a `tool_calls` finish_reason chunk when the
/// upstream stream ended without one.
fn stream_choice_chunk_from_template(
    template: &CreateChatCompletionStreamResponse,
    index: u32,
    content: Option<dynamo_protocols::types::ChatCompletionMessageContent>,
    tool_calls: Option<Vec<ChatCompletionMessageToolCallChunk>>,
    finish_reason: Option<FinishReason>,
) -> Annotated<CreateChatCompletionStreamResponse> {
    let mut response = template.clone();
    response.usage = None;
    #[allow(deprecated)]
    let choice = ChatChoiceStream {
        index,
        delta: ChatCompletionStreamResponseDelta {
            role: None,
            content,
            tool_calls,
            function_call: None,
            refusal: None,
            reasoning_content: None,
        },
        finish_reason,
        logprobs: None,
        token_ids: None,
    };
    response.choices = vec![choice];
    Annotated {
        data: Some(response),
        id: None,
        event: None,
        comment: None,
        error: None,
    }
}

impl ChoiceJailState {
    /// Create a new jail state for a choice
    fn new(index: u32, starts_jailed: bool, guided: Option<&ToolChoiceFormat>) -> Self {
        Self {
            index,
            is_jailed: starts_jailed,
            accumulated_content: String::new(),
            kimi_k3_call_opener_handoff: false,
            kimi_k3_saw_reasoning: false,
            accumulated_logprobs: None,
            partial_match_buffer: String::new(),
            prose_line_indent: 0,
            partial_logprobs_buffer: None,
            partial_released_chars: 0,
            held_after_contentless: Vec::new(),
            terminal_suffix_buffer: String::new(),
            terminal_suffix_logprobs: Vec::new(),
            terminal_suffix_after_tool_call: false,
            blank_content_buffer: String::new(),
            blank_hold_closed: false,
            stream_finish_reason: None,
            emitted_tool_calls_count: 0,
            pending_reasoning_content: None,
            completion_progress: JailCompletionProgress::default(),
            harmony_visible: HarmonyVisible::default(),
            guided_cursor: guided.map(GuidedStreamCursor::new),
        }
    }

    /// Append a chunk's logprob entries to the pending pool. Every arm
    /// below draws from this pool, so entries stay in text order whether
    /// the chunk is emitted, held, or jailed.
    fn feed_entries(&mut self, current: Option<ChatChoiceLogprobs>) {
        let merged = merge_held_logprobs(&mut self.partial_logprobs_buffer, current);
        self.partial_logprobs_buffer = merged;
    }

    /// Consume pending logprob entries for `chars` characters of emitted
    /// text, leaving the remainder held for the text still buffered; a
    /// token that crosses the boundary stays pending for the next
    /// emission.
    fn consume_pending_entries(&mut self, chars: usize) -> Option<ChatChoiceLogprobs> {
        let released = self.partial_released_chars.min(chars);
        self.partial_released_chars -= released;
        let available = self.partial_logprobs_buffer.take()?;
        let (front, rest) = split_logprobs_at_chars(&Some(available), chars - released);
        self.partial_logprobs_buffer = rest;
        front
    }

    /// Take every held record, in source order, as the held text resolves.
    fn take_held_entries(&mut self) -> Option<ChatChoiceLogprobs> {
        self.partial_released_chars = 0;
        let mut logprobs = self.partial_logprobs_buffer.take();
        for held in self.held_after_contentless.drain(..) {
            let (HeldRecords::Contentless(records) | HeldRecords::Text(records)) = held;
            append_logprobs(&mut logprobs, Some(records));
        }
        logprobs
    }

    /// Drop the held text's records at a token limit, keeping contentless ones.
    fn take_contentless_entries(&mut self) -> Option<ChatChoiceLogprobs> {
        self.partial_logprobs_buffer = None;
        let mut logprobs = None;
        for held in self.held_after_contentless.drain(..) {
            if let HeldRecords::Contentless(records) = held {
                append_logprobs(&mut logprobs, Some(records));
            }
        }
        logprobs
    }

    /// Emit held records ahead of a later chunk's while their text stays held.
    fn release_held_entries(&mut self) -> Option<ChatChoiceLogprobs> {
        let logprobs = self.take_held_entries();
        self.partial_released_chars = self.partial_match_buffer.chars().count();
        logprobs
    }

    fn begin_jail(&mut self, content: String, logprobs: Option<ChatChoiceLogprobs>) {
        self.is_jailed = true;
        self.accumulated_content = content;
        self.accumulated_logprobs = logprobs;
        self.held_after_contentless.clear();
        self.completion_progress.reset();
    }

    /// Add content and logprobs to this choice's accumulation
    fn accumulate(&mut self, content: &str, logprobs: Option<&ChatChoiceLogprobs>) {
        if self.is_jailed {
            self.accumulated_content.push_str(content);
            // Accumulate logprobs so they are preserved across jailed chunks.
            append_logprobs(&mut self.accumulated_logprobs, logprobs.cloned());
        }
    }

    /// Consume the accumulated logprobs, replacing them with `None`.
    fn take_accumulated_logprobs(&mut self) -> Option<ChatChoiceLogprobs> {
        self.accumulated_logprobs.take()
    }

    fn has_reserved_partial_marker(&self, policy: TerminalMarkerPolicy) -> bool {
        is_reserved_partial_marker(&self.partial_match_buffer, policy)
    }

    fn take_contentless_logprobs(
        &mut self,
        extra: Option<ChatChoiceLogprobs>,
        policy: TerminalMarkerPolicy,
    ) -> Option<ChatChoiceLogprobs> {
        let mut logprobs = if self.is_jailed {
            self.take_accumulated_logprobs()
        } else if self.has_reserved_partial_marker(policy) {
            if self.stream_finish_reason.is_none() {
                self.held_after_contentless
                    .extend(extra.map(HeldRecords::Contentless));
                return None;
            }
            if self.stream_finish_reason == Some(FinishReason::Length) {
                self.take_contentless_entries()
            } else {
                self.release_held_entries()
            }
        } else {
            self.release_held_entries()
        };
        append_logprobs(&mut logprobs, extra);
        logprobs
    }

    /// Send buffered K3 reasoning before the response or tool call.
    ///
    /// A backend chunk can contain both pieces. Emit them separately so clients
    /// always receive the reasoning first.
    fn take_pending_reasoning_emission(&mut self) -> Option<ChoiceEmission> {
        let reasoning_content = self.pending_reasoning_content.take()?;
        #[allow(deprecated)]
        let choice = ChatChoiceStream {
            index: self.index,
            delta: ChatCompletionStreamResponseDelta {
                role: None,
                content: None,
                tool_calls: None,
                function_call: None,
                refusal: None,
                reasoning_content: Some(reasoning_content),
            },
            finish_reason: None,
            logprobs: None,
            token_ids: None,
        };
        Some(ChoiceEmission::PassThrough(choice))
    }

    /// End jailing and return the accumulated content
    fn end_jail(&mut self) -> String {
        self.is_jailed = false;
        self.harmony_visible = HarmonyVisible::default();
        self.accumulated_logprobs = None;
        self.held_after_contentless.clear();
        self.completion_progress.reset();
        // The cursor's byte offsets describe THIS payload. Carrying them into a
        // second jailed value would suppress its arguments as already streamed.
        if let Some(cursor) = self.guided_cursor.as_mut() {
            cursor.reset();
        }
        std::mem::take(&mut self.accumulated_content)
    }

    /// Hold whitespace-only content until the choice shows visible text, so a
    /// turn that only calls tools can drop its framing newlines when it finishes.
    /// Visible text anywhere in `emissions` still closes the hold and releases it in
    /// front of that text; `absorb` only limits which blank emissions are taken.
    /// Returns whether holding removed every emission.
    fn hold_blank_content(&mut self, emissions: &mut Vec<ChoiceEmission>, absorb: Absorb) -> bool {
        let had_emissions = !emissions.is_empty();
        let mut absorbing = absorb != Absorb::Nothing;
        let mut index = 0;
        while index < emissions.len() && !self.blank_hold_closed {
            let has_tool_calls = emissions[index].has_tool_calls();
            if has_tool_calls && absorb == Absorb::BeforeFirstCall {
                absorbing = false;
            }
            let choice = emissions[index].choice_mut();
            let Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(text)) =
                choice.delta.content.as_mut()
            else {
                index += 1;
                continue;
            };
            if text.is_empty() {
                index += 1;
                continue;
            }
            let blank = text.trim().is_empty();
            if !blank || self.blank_content_buffer.len() + text.len() > MAX_HELD_BLANK_BYTES {
                text.insert_str(0, &std::mem::take(&mut self.blank_content_buffer));
                self.blank_hold_closed = true;
                break;
            }
            if has_tool_calls || !absorbing {
                index += 1;
                continue;
            }
            self.blank_content_buffer.push_str(&std::mem::take(text));
            choice.delta.content = None;
            if emissions[index].is_empty_remainder() {
                emissions.remove(index);
                continue;
            }
            index += 1;
        }
        had_emissions && emissions.is_empty()
    }

    fn made_tool_call(&self, emissions: &[ChoiceEmission]) -> bool {
        self.emitted_tool_calls_count > 0 || emissions.iter().any(ChoiceEmission::has_tool_calls)
    }

    /// Settle held whitespace once the choice finishes: drop it after a tool
    /// call, otherwise put it back in front of the first emission.
    fn settle_blank_content(&mut self, emissions: &mut Vec<ChoiceEmission>, made_tool_call: bool) {
        let text = std::mem::take(&mut self.blank_content_buffer);
        if text.is_empty() || made_tool_call {
            return;
        }
        if let Some(first) = emissions.first_mut() {
            let delta = &mut first.choice_mut().delta;
            match delta.content.as_mut() {
                Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(content)) => {
                    content.insert_str(0, &text);
                    return;
                }
                None if delta.tool_calls.is_none() && delta.reasoning_content.is_none() => {
                    delta.content = Some(
                        dynamo_protocols::types::ChatCompletionMessageContent::Text(text),
                    );
                    return;
                }
                _ => {}
            }
        }
        // Match the neighbor's kind: the stream emits pass-through before parsed output.
        let choice = create_choice_stream(self.index, None, &text, None, None, None);
        let released = match emissions.first() {
            None | Some(ChoiceEmission::PassThrough(_)) => ChoiceEmission::PassThrough(choice),
            Some(ChoiceEmission::Trailing(_)) => ChoiceEmission::Trailing(choice),
            Some(ChoiceEmission::ToolCall(_) | ChoiceEmission::Content(_)) => {
                ChoiceEmission::Content(choice)
            }
        };
        emissions.insert(0, released);
    }

    fn has_deferred_output(&self) -> bool {
        self.is_jailed
            || !self.partial_match_buffer.is_empty()
            || !self.terminal_suffix_buffer.is_empty()
    }

    /// Transfer an upstream terminal reason to exactly one emitted choice.
    ///
    /// One terminal engine delta can split into a parsed tool call and trailing
    /// content. Both emissions are derived from the same base choice, so without
    /// normalization both inherit its finish reason. Terminal formatting
    /// whitespace after a tool call is also parser framing rather than assistant
    /// content and should not become a second content delta.
    fn normalize_terminal_emissions(
        &mut self,
        choice: &ChatChoiceStream,
        had_tool_calls_before: bool,
        emissions: &mut Vec<ChoiceEmission>,
    ) {
        let Some(finish_reason) = choice.finish_reason else {
            return;
        };

        let drop_blank = drops_held_blank(
            Some(finish_reason),
            had_tool_calls_before || self.made_tool_call(emissions),
        );

        let mut saw_tool_call = had_tool_calls_before;
        emissions.retain(|emission| {
            if emission
                .choice()
                .delta
                .tool_calls
                .as_ref()
                .is_some_and(|tool_calls| !tool_calls.is_empty())
            {
                saw_tool_call = true;
                return true;
            }

            !(saw_tool_call && emission.is_whitespace_only_content())
        });

        // Settle after the terminal filter above, which already handles whitespace
        // that arrived in this chunk; released held text must not be filtered again.
        if !self.has_deferred_output() {
            self.settle_blank_content(emissions, drop_blank);
        }

        // Every split emission was built from `choice`, so remove copied finish
        // reasons before assigning ownership to the actual final output.
        for emission in emissions.iter_mut() {
            emission.choice_mut().finish_reason = None;
        }

        // A terminal marker may still be buffered. `finalize` owns the finish
        // reason in that case and reads it from `stream_finish_reason`.
        if self.has_deferred_output() {
            return;
        }

        if emissions.is_empty() {
            #[allow(deprecated)]
            let terminal_choice = ChatChoiceStream {
                index: choice.index,
                delta: ChatCompletionStreamResponseDelta {
                    role: None,
                    content: None,
                    tool_calls: None,
                    function_call: None,
                    refusal: None,
                    reasoning_content: None,
                },
                finish_reason: Some(finish_reason),
                logprobs: None,
                token_ids: None,
            };
            emissions.push(ChoiceEmission::PassThrough(terminal_choice));
            return;
        }

        if let Some(terminal_emission) = emissions.last_mut() {
            terminal_emission.choice_mut().finish_reason = Some(finish_reason);
        }
    }

    /// `logprobs` are the records this trailing text owns. `None` means the
    /// completed jail already emitted them, so the text counts as released.
    fn handle_trailing_content(
        &mut self,
        content: &str,
        choice: &ChatChoiceStream,
        logprobs: Option<ChatChoiceLogprobs>,
        jail_stream: &JailedStream,
        emissions: &mut Vec<ChoiceEmission>,
    ) {
        if content.is_empty() {
            return;
        }
        if logprobs.is_none() {
            // Text held from here must not claim a later chunk's records.
            self.partial_released_chars += content.chars().count();
        }

        // Combine a pending hold with this chunk, mirroring process_content:
        // the matcher resolves it and the split re-measures against the
        // combined text, so a second consecutive short-suffix chunk cannot
        // discard the first hold's text.
        let held_text;
        let content = if self.partial_match_buffer.is_empty() {
            content
        } else {
            held_text = format!(
                "{}{}",
                std::mem::take(&mut self.partial_match_buffer),
                content
            );
            &held_text
        };

        self.feed_entries(logprobs);
        let protected_len = if is_harmony_parser(jail_stream.tool_call_parser.as_deref()) {
            self.harmony_visible_prefix_len(content, jail_stream)
        } else {
            0
        };
        let (protected, content) = content.split_at(protected_len);
        self.emit_harmony_visible_prefix(protected, choice, emissions, ChoiceEmission::Trailing);
        if content.is_empty() {
            return;
        }

        match jail_stream.marker_matcher.process_chunk_with_indent(
            content,
            "",
            self.prose_line_indent,
        ) {
            MatchResult::Partial {
                prefix, partial, ..
            } => {
                self.prose_line_indent =
                    super::code_spans::advance_line_indent(self.prose_line_indent, &prefix);
                if !prefix.is_empty() {
                    let prefix_lp = self.consume_pending_entries(prefix.chars().count());
                    #[allow(deprecated)]
                    let trailing_choice = create_choice_stream(
                        choice.index,
                        choice.delta.role,
                        &prefix,
                        None,
                        None,
                        prefix_lp,
                    );
                    emissions.push(ChoiceEmission::Trailing(trailing_choice));
                }
                self.partial_match_buffer = partial;
                return;
            }
            // The chunk that closed one call can already carry the full start
            // marker of the next (parallel calls with multi-token deltas). Re-jail
            // from that marker, as process_content does; otherwise the gemma4
            // call-prefix split below emits the marker as content and the
            // next call can be lost.
            MatchResult::Complete {
                prefix,
                marker,
                suffix,
                ..
            } => {
                let prefix_has_harmony_protocol =
                    is_harmony_parser(jail_stream.tool_call_parser.as_deref())
                        && contains_harmony_protocol(&prefix);
                let jailed = if prefix_has_harmony_protocol {
                    format!("{prefix}{marker}{suffix}")
                } else {
                    if !prefix.is_empty() {
                        let prefix_lp = self.consume_pending_entries(prefix.chars().count());
                        #[allow(deprecated)]
                        let trailing_choice = create_choice_stream(
                            choice.index,
                            choice.delta.role,
                            &prefix,
                            None,
                            None,
                            prefix_lp,
                        );
                        emissions.push(ChoiceEmission::Trailing(trailing_choice));
                    }
                    format!("{marker}{suffix}")
                };
                let remaining = self.take_held_entries();
                self.begin_jail(jailed, remaining);
                return;
            }
            MatchResult::None { .. } => {}
        }

        if let Some((prefix, partial)) = jail_stream.split_partial_tool_call_start(content) {
            self.prose_line_indent =
                super::code_spans::advance_line_indent(self.prose_line_indent, prefix);
            if !prefix.is_empty() {
                let prefix_lp = self.consume_pending_entries(prefix.chars().count());
                #[allow(deprecated)]
                let trailing_choice = create_choice_stream(
                    choice.index,
                    choice.delta.role,
                    prefix,
                    None,
                    None,
                    prefix_lp,
                );
                emissions.push(ChoiceEmission::Trailing(trailing_choice));
            }
            self.partial_match_buffer = partial.to_string();
        } else if jail_stream.should_start_jail(content) {
            let remaining = self.take_held_entries();
            self.begin_jail(content.to_string(), remaining);
        } else {
            self.prose_line_indent =
                super::code_spans::advance_line_indent(self.prose_line_indent, content);
            let all = self.take_held_entries();
            #[allow(deprecated)]
            let trailing_choice = create_choice_stream(
                choice.index,
                choice.delta.role,
                content,
                None,
                choice.finish_reason,
                all,
            );
            emissions.push(ChoiceEmission::Trailing(trailing_choice));
        }
    }

    /// Release any guided calls the cursor can now commit to.
    ///
    /// No-op outside `Immediate` mode: a marker-based stream has no grammar
    /// guaranteeing the payload's shape, so nothing can be committed early.
    ///
    /// The cursor records every byte it releases, so the completion path can emit
    /// only the remainder. A fragment cannot be unsaid, so the cursor is the single
    /// owner of what the client has already seen.
    fn emit_guided_progress(
        &mut self,
        choice: &ChatChoiceStream,
        emissions: &mut Vec<ChoiceEmission>,
    ) {
        let Some(cursor) = self.guided_cursor.as_mut() else {
            return;
        };
        let mut deltas: Vec<GuidedDelta> = Vec::new();
        cursor.advance(&self.accumulated_content, &mut deltas);
        if deltas.is_empty() {
            return;
        }

        let mut chunks: Vec<ChatCompletionMessageToolCallChunk> = Vec::new();
        for delta in deltas {
            let index = (self.emitted_tool_calls_count + delta.tool_index) as u32;
            // The cursor commits a call's opener and releases its first fragment in the
            // same advance. Two entries for one index in one chunk is not valid OpenAI
            // streaming, and a client keeping the last entry per index loses the name.
            if delta.name.is_none()
                && let Some(function) = chunks
                    .last_mut()
                    .filter(|chunk| chunk.index == index)
                    .and_then(|chunk| chunk.function.as_mut())
            {
                function
                    .arguments
                    .get_or_insert_with(String::new)
                    .push_str(&delta.arguments);
                continue;
            }
            let first = delta.name.is_some();
            chunks.push(ChatCompletionMessageToolCallChunk {
                custom: None,
                index,
                id: first.then(|| format!("call-{}", uuid::Uuid::new_v4())),
                r#type: first.then_some(FunctionType::Function),
                function: Some(FunctionCallStream {
                    name: delta.name,
                    arguments: Some(delta.arguments),
                }),
            });
        }

        emissions.push(ChoiceEmission::ToolCall(create_choice_stream(
            choice.index,
            choice.delta.role,
            "",
            Some(chunks),
            None,
            None,
        )));
    }

    /// Reconcile a rebuilt choice against what the cursor already streamed.
    ///
    /// Both completion paths - normal completion and EOF finalization - rebuild every
    /// call in full, so both must subtract the streamed bytes and both must advance the
    /// tool-index offset by the same rule. Keeping that in one place is why this is a
    /// method: when the two paths each carried their own copy, they disagreed.
    ///
    /// The offset advances by the highest LOCAL index reached, not by how many calls
    /// exist. The cursor advances its element index even for elements it refuses to
    /// commit - one with no name, or with a non-object argument value - so the indices
    /// on the wire can be sparse, and counting would leave the offset short enough for
    /// the next payload to reuse an index this one already used.
    fn reconcile_streamed_calls(&mut self, choice: &mut ChatChoiceStream) {
        let rebuilt = choice.delta.tool_calls.as_ref().map_or(0, |calls| {
            calls
                .iter()
                .map(|chunk| {
                    (chunk.index as usize).saturating_sub(self.emitted_tool_calls_count) + 1
                })
                .max()
                .unwrap_or(0)
        });
        let streamed = self
            .guided_cursor
            .as_ref()
            .and_then(|cursor| cursor.streamed().keys().next_back())
            .map_or(0, |index| index + 1);
        self.subtract_streamed_calls(choice);
        self.emitted_tool_calls_count += rebuilt.max(streamed);
    }

    /// Strip from a completed choice everything the cursor already put on the wire.
    ///
    /// The completion path rebuilds every call in full. For a call that was streamed,
    /// the client already has its id, name and the streamed argument prefix, so
    /// re-sending them would duplicate the arguments. Emit only the tail.
    fn subtract_streamed_calls(&self, unjailed: &mut ChatChoiceStream) {
        let Some(cursor) = self.guided_cursor.as_ref() else {
            return;
        };
        if cursor.streamed().is_empty() {
            return;
        }

        let had_rebuilt_calls = unjailed.delta.tool_calls.is_some();
        if let Some(tool_calls) = unjailed.delta.tool_calls.as_mut() {
            tool_calls.retain_mut(|chunk| {
                let Some(local) = (chunk.index as usize).checked_sub(self.emitted_tool_calls_count)
                else {
                    return true;
                };
                let Some(streamed) = cursor.streamed().get(&local) else {
                    return true;
                };
                let full = chunk
                    .function
                    .as_ref()
                    .and_then(|f| f.arguments.as_deref())
                    .unwrap_or("");
                let Some(remainder) = full.strip_prefix(&streamed.arguments) else {
                    tracing::warn!(
                        streamed_len = streamed.arguments.len(),
                        rebuilt_len = full.len(),
                        tool_index = local,
                        "guided streaming cursor disagrees with the rebuilt call; \
                         suppressing the rebuild because emitted bytes cannot be retracted"
                    );
                    return false;
                };
                if remainder.is_empty() {
                    return false;
                }
                chunk.id = None;
                chunk.r#type = None;
                chunk.function = Some(FunctionCallStream {
                    name: None,
                    arguments: Some(remainder.to_string()),
                });
                true
            });
            if tool_calls.is_empty() {
                unjailed.delta.tool_calls = None;
            }
        }

        if !had_rebuilt_calls {
            // The cursor streamed, so the buffer is guided JSON by construction. What
            // is left after the last released byte is call envelope - `},{"name":` on a
            // truncated array, a bare `}` on a truncated single call - and the rebuild
            // already failed to make calls of it. Emitting it as content leaks JSON
            // punctuation into the assistant message, so emit nothing.
            unjailed.delta.content = None;
        }
    }

    async fn emit_completed_jail(
        &mut self,
        completed: CompletedJail,
        choice: &ChatChoiceStream,
        jail_stream: &JailedStream,
        emissions: &mut Vec<ChoiceEmission>,
    ) {
        let split_pos = completed.split_pos.min(self.accumulated_content.len());
        let (jailed_part, trailing_part) = self.accumulated_content.split_at(split_pos);
        let jailed_owned = jailed_part.to_string();
        let trailing_owned = trailing_part.to_string();
        let jail_logprobs = self.take_accumulated_logprobs();

        let mut unjailed_choice = jail_stream
            .create_tool_call_choice(
                choice.index,
                &jailed_owned,
                choice,
                ToolCallChoiceOptions {
                    tool_call_offset: self.emitted_tool_calls_count,
                    is_finalize: false,
                    marker_parse_result: completed.marker_parse_result,
                    kimi_k3_call_opener_handoff: self.kimi_k3_call_opener_handoff,
                },
            )
            .await;
        unjailed_choice.logprobs = jail_logprobs;
        // Count what this payload REBUILT, not what survives subtraction. A fully
        // streamed call leaves no chunk behind, so counting survivors would leave the
        // offset at zero and the next payload would reuse this payload's tool indices.
        self.reconcile_streamed_calls(&mut unjailed_choice);

        if unjailed_choice.delta.tool_calls.is_some() {
            emissions.push(ChoiceEmission::ToolCall(unjailed_choice));
        } else {
            emissions.push(ChoiceEmission::Content(unjailed_choice));
        }

        self.end_jail();
        // An XML closing marker ends in a non-space character. The trailing
        // span may begin with a newline, which advances this context normally.
        self.prose_line_indent = 4;
        // The jail emission above already carries this chunk's logprob records.
        self.handle_trailing_content(&trailing_owned, choice, None, jail_stream, emissions);
    }

    fn harmony_visible_prefix_len(&mut self, content: &str, jail_stream: &JailedStream) -> usize {
        let limit = jail_stream
            .split_partial_tool_call_start(content)
            .map_or(content.len(), |(prefix, _)| prefix.len());
        let protected = self.harmony_visible.protected_prefix_len(&content[..limit]);
        if protected < limit || !self.harmony_visible.in_string() {
            return protected;
        }
        protected
            + self
                .harmony_visible
                .protected_prefix_len(&content[protected..])
    }

    fn emit_harmony_visible_prefix(
        &mut self,
        protected: &str,
        choice: &ChatChoiceStream,
        emissions: &mut Vec<ChoiceEmission>,
        emission: fn(ChatChoiceStream) -> ChoiceEmission,
    ) {
        if protected.is_empty() {
            return;
        }
        self.prose_line_indent =
            super::code_spans::advance_line_indent(self.prose_line_indent, protected);
        let logprobs = self.consume_pending_entries(protected.chars().count());
        emissions.push(emission(create_choice_stream(
            choice.index,
            choice.delta.role,
            protected,
            None,
            None,
            logprobs,
        )));
    }

    /// Process incoming content and return what should be emitted (if anything)
    async fn process_content(
        &mut self,
        choice: &ChatChoiceStream,
        content: &str,
        jail_stream: &JailedStream,
    ) -> Vec<ChoiceEmission> {
        let mut emissions = Vec::new();
        if !self.is_jailed {
            let harmony = is_harmony_parser(jail_stream.tool_call_parser.as_deref());
            let combined = if harmony && !self.partial_match_buffer.is_empty() {
                std::borrow::Cow::Owned(format!("{}{}", self.partial_match_buffer, content))
            } else {
                std::borrow::Cow::Borrowed(content)
            };
            let protected_len = if harmony {
                self.harmony_visible_prefix_len(&combined, jail_stream)
            } else {
                0
            };
            let (protected, content) = if protected_len > 0 {
                self.partial_match_buffer.clear();
                combined.split_at(protected_len)
            } else {
                ("", content)
            };
            // Use the marker matcher to detect complete/partial markers
            let match_result = jail_stream.marker_matcher.process_chunk_with_indent(
                content,
                &self.partial_match_buffer,
                self.prose_line_indent,
            );

            let unresolved_marker = !self.held_after_contentless.is_empty()
                && matches!(&match_result, MatchResult::Partial { prefix, partial, .. }
                    if prefix.is_empty()
                        && is_reserved_partial_marker(partial, jail_stream.terminal_marker_policy));
            if unresolved_marker {
                // A token limit may still drop this text, so its records stay held.
                self.held_after_contentless
                    .extend(choice.logprobs.clone().map(HeldRecords::Text));
            } else {
                if !self.held_after_contentless.is_empty() {
                    // Deferred contentless records precede this chunk's records.
                    let mut records = create_choice_stream(
                        choice.index,
                        None,
                        "",
                        None,
                        None,
                        self.release_held_entries(),
                    );
                    records.delta.content = None;
                    emissions.push(ChoiceEmission::PassThrough(records));
                }
                self.feed_entries(choice.logprobs.clone());
            }

            self.emit_harmony_visible_prefix(
                protected,
                choice,
                &mut emissions,
                ChoiceEmission::PassThrough,
            );

            match match_result {
                MatchResult::Complete {
                    prefix,
                    marker,
                    suffix,
                    ..
                } => {
                    let prefix_has_harmony_protocol =
                        is_harmony_parser(jail_stream.tool_call_parser.as_deref())
                            && contains_harmony_protocol(&prefix);

                    // Emit prefix if any
                    if !prefix.is_empty() && !prefix_has_harmony_protocol {
                        let prefix_lp = self.consume_pending_entries(prefix.chars().count());
                        #[allow(deprecated)]
                        let prefix_choice = create_choice_stream(
                            choice.index,
                            choice.delta.role,
                            &prefix,
                            None,
                            choice.finish_reason,
                            prefix_lp,
                        );
                        emissions.push(ChoiceEmission::PassThrough(prefix_choice));
                    }

                    // Build the potential full content
                    let full_content = if prefix_has_harmony_protocol {
                        format!("{}{}{}", prefix, marker, suffix)
                    } else {
                        format!("{}{}", marker, suffix)
                    };

                    let remaining = self.take_held_entries();
                    self.begin_jail(full_content, remaining);
                    let completion = jail_stream
                        .check_jail_completion(
                            &self.accumulated_content,
                            &mut self.completion_progress,
                            self.kimi_k3_call_opener_handoff,
                        )
                        .await;
                    self.partial_match_buffer.clear();

                    if let JailCompletion::Complete(completed) = completion {
                        self.emit_completed_jail(completed, choice, jail_stream, &mut emissions)
                            .await;
                    }
                }

                MatchResult::Partial {
                    prefix,
                    partial,
                    possible_patterns,
                } => {
                    self.prose_line_indent =
                        super::code_spans::advance_line_indent(self.prose_line_indent, &prefix);
                    if is_harmony_parser(jail_stream.tool_call_parser.as_deref())
                        && contains_harmony_protocol(&prefix)
                    {
                        let remaining = self.take_held_entries();
                        self.begin_jail(format!("{}{}", prefix, partial), remaining);
                        self.partial_match_buffer.clear();
                        return emissions;
                    }

                    // Emit the safe prefix
                    if !prefix.is_empty() {
                        let prefix_lp = self.consume_pending_entries(prefix.chars().count());
                        #[allow(deprecated)]
                        let prefix_choice = create_choice_stream(
                            choice.index,
                            choice.delta.role,
                            &prefix,
                            None,
                            choice.finish_reason,
                            prefix_lp,
                        );
                        emissions.push(ChoiceEmission::PassThrough(prefix_choice));
                    }

                    // Hold the partial for next chunk
                    self.partial_match_buffer = partial;

                    tracing::trace!(
                        "Choice {} holding partial '{}' for patterns: {:?}",
                        choice.index,
                        self.partial_match_buffer,
                        possible_patterns
                    );
                }

                MatchResult::None { content } => {
                    if let Some((prefix, partial)) =
                        jail_stream.split_partial_tool_call_start(&content)
                    {
                        self.prose_line_indent =
                            super::code_spans::advance_line_indent(self.prose_line_indent, prefix);
                        if !prefix.is_empty() {
                            let prefix_lp = self.consume_pending_entries(prefix.chars().count());
                            #[allow(deprecated)]
                            let prefix_choice = create_choice_stream(
                                choice.index,
                                choice.delta.role,
                                prefix,
                                None,
                                None,
                                prefix_lp,
                            );
                            emissions.push(ChoiceEmission::PassThrough(prefix_choice));
                        }
                        self.partial_match_buffer = partial.to_string();
                    } else if jail_stream.should_start_jail(&content) {
                        let remaining = self.take_held_entries();
                        self.begin_jail(content, remaining);
                        self.partial_match_buffer.clear();
                    } else {
                        // No markers - emit everything
                        self.prose_line_indent = super::code_spans::advance_line_indent(
                            self.prose_line_indent,
                            &content,
                        );
                        let all = self.take_held_entries();
                        if !content.is_empty()
                            || all.is_some()
                            || self.pending_reasoning_content.is_some()
                        {
                            #[allow(deprecated)]
                            let pass_through_choice = create_choice_stream(
                                choice.index,
                                choice.delta.role,
                                &content,
                                None,
                                choice.finish_reason,
                                all,
                            );
                            emissions.push(ChoiceEmission::PassThrough(pass_through_choice));
                        }
                        self.partial_match_buffer.clear();
                    }
                }
            }
        } else {
            // Already jailed - accumulate content AND logprobs, then check for unjail
            self.accumulate(content, choice.logprobs.as_ref());

            // Under a guided grammar the payload's shape is already fixed, so release
            // whatever the cursor can commit to BEFORE the completion check. Holding a
            // call until the closing brace is the latency defect this exists to fix.
            self.emit_guided_progress(choice, &mut emissions);

            let completion = jail_stream
                .check_jail_completion(
                    &self.accumulated_content,
                    &mut self.completion_progress,
                    self.kimi_k3_call_opener_handoff,
                )
                .await;

            if let JailCompletion::Complete(completed) = completion {
                self.emit_completed_jail(completed, choice, jail_stream, &mut emissions)
                    .await;
            }
            // If not unjailing, only the guided deltas above (if any) are emitted.
        }
        emissions
    }

    fn take_terminal_suffix_emission(&mut self, finish: Option<FinishReason>) -> ChoiceEmission {
        let text = std::mem::take(&mut self.terminal_suffix_buffer);
        let tokens = std::mem::take(&mut self.terminal_suffix_logprobs);
        let mut choice = create_choice_stream(
            self.index,
            None,
            &text,
            None,
            finish,
            (!tokens.is_empty()).then_some(ChatChoiceLogprobs {
                content: Some(tokens),
                refusal: None,
            }),
        );
        if text.is_empty() {
            choice.delta.content = None;
        }
        ChoiceEmission::Content(choice)
    }

    fn suffix_logprob_boundary(
        tokens: &[ChatCompletionTokenLogprob],
        suffix: &str,
    ) -> Option<usize> {
        let mut remaining = suffix.as_bytes();
        for (index, token) in tokens.iter().enumerate().rev() {
            let bytes = token.bytes.as_deref().unwrap_or(token.token.as_bytes());
            remaining = remaining.strip_suffix(bytes)?;
            if remaining.is_empty() {
                return Some(index);
            }
        }
        None
    }

    /// Hold a possible configured terminal suffix until more text disambiguates it.
    /// Tool arguments never enter this content-only filter.
    fn hold_terminal_suffix(
        &mut self,
        emissions: &mut Vec<ChoiceEmission>,
        policy: TerminalMarkerPolicy,
    ) {
        let suffixes = policy.orphan_end_suffixes;
        if suffixes.is_empty() {
            return;
        }
        let mut index = 0;
        while index < emissions.len() {
            let has_tool_calls = emissions[index]
                .choice()
                .delta
                .tool_calls
                .as_ref()
                .is_some_and(|calls| !calls.is_empty());
            if has_tool_calls {
                // Release preceding prose before the call, including contentless calls.
                if !self.terminal_suffix_buffer.is_empty() {
                    emissions.insert(index, self.take_terminal_suffix_emission(None));
                    index += 1;
                }
                self.terminal_suffix_after_tool_call = true;
                index += 1;
                continue;
            }
            let choice = emissions[index].choice_mut();
            let Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(text)) =
                choice.delta.content.as_mut()
            else {
                index += 1;
                continue;
            };
            if !self.terminal_suffix_buffer.is_empty() {
                text.insert_str(0, &std::mem::take(&mut self.terminal_suffix_buffer));
                if !self.terminal_suffix_logprobs.is_empty() {
                    let mut tokens = std::mem::take(&mut self.terminal_suffix_logprobs);
                    let logprobs = choice.logprobs.get_or_insert(ChatChoiceLogprobs {
                        content: None,
                        refusal: None,
                    });
                    tokens.extend(logprobs.content.take().unwrap_or_default());
                    logprobs.content = Some(tokens);
                }
            }
            let suffix_len = suffixes
                .iter()
                .filter_map(|suffix| {
                    (1..=suffix.len())
                        .rev()
                        .find(|&len| suffix.is_char_boundary(len) && text.ends_with(&suffix[..len]))
                })
                .max()
                .unwrap_or(0);
            if !text[..text.len() - suffix_len].trim().is_empty() {
                self.terminal_suffix_after_tool_call = false;
            }
            if suffix_len > 0
                && (!policy.orphan_suffix_after_tool_call_only
                    || self.terminal_suffix_after_tool_call)
            {
                if let Some(logprobs) = choice.logprobs.as_mut()
                    && let Some(tokens) = logprobs.content.as_mut()
                {
                    if !tokens.is_empty() {
                        // A token cannot be split into invented logprob entries. Preserve
                        // the text if the suffix boundary cuts a token or cannot be matched.
                        let Some(start) =
                            Self::suffix_logprob_boundary(tokens, &text[text.len() - suffix_len..])
                        else {
                            index += 1;
                            continue;
                        };
                        self.terminal_suffix_logprobs = tokens.split_off(start);
                    }
                    if tokens.is_empty() {
                        logprobs.content = None;
                    }
                    if logprobs.content.is_none() && logprobs.refusal.is_none() {
                        choice.logprobs = None;
                    }
                }
                self.terminal_suffix_buffer = text.split_off(text.len() - suffix_len);
                if text.is_empty() {
                    choice.delta.content = None;
                    let delta = &choice.delta;
                    if delta.role.is_none()
                        && delta.tool_calls.is_none()
                        && delta.function_call.is_none()
                        && delta.refusal.is_none()
                        && delta.reasoning_content.is_none()
                        && choice.finish_reason.is_none()
                        && choice.logprobs.is_none()
                    {
                        emissions.remove(index);
                        continue;
                    }
                }
            }
            index += 1;
        }
    }

    /// Finalize any remaining content when stream ends
    async fn finalize(&mut self, jail_stream: &JailedStream) -> Vec<ChoiceEmission> {
        if !self.is_jailed
            && jail_stream.marker_matcher.protect_code_examples
            && jail_stream.should_start_jail(&self.partial_match_buffer)
        {
            let remaining = std::mem::take(&mut self.partial_match_buffer);
            let logprobs = self.take_held_entries();
            self.begin_jail(remaining, logprobs);
        }
        let policy = jail_stream.terminal_marker_policy;
        let emission = if self.is_jailed && !self.accumulated_content.is_empty() {
            // Create a dummy choice for the method call
            #[allow(deprecated)]
            let dummy_choice = create_choice_stream(
                self.index,
                Some(Role::Assistant),
                &self.accumulated_content,
                None,
                self.stream_finish_reason, // For the accumulated content, assign the original stream finish reason, otherwise it will get lost
                self.accumulated_logprobs.clone(),
            );

            let mut final_choice = jail_stream
                .create_tool_call_choice(
                    self.index,
                    &self.accumulated_content,
                    &dummy_choice,
                    ToolCallChoiceOptions {
                        tool_call_offset: self.emitted_tool_calls_count,
                        is_finalize: true,
                        marker_parse_result: None,
                        kimi_k3_call_opener_handoff: self.kimi_k3_call_opener_handoff,
                    },
                )
                .await;
            // Attach the full accumulated logprobs to the final choice
            final_choice.logprobs = self.take_accumulated_logprobs();
            // Same rule as normal completion: a truncated payload still rebuilds every
            // call in full here, so anything the cursor already streamed must be
            // subtracted or its arguments are delivered twice.
            self.reconcile_streamed_calls(&mut final_choice);

            // Preserve any pending reasoning content collected while jailed.
            if let Some(pending_reasoning) = self.pending_reasoning_content.take() {
                if let Some(existing_reasoning) = final_choice.delta.reasoning_content.as_mut() {
                    existing_reasoning.push_str(&pending_reasoning);
                } else {
                    final_choice.delta.reasoning_content = Some(pending_reasoning);
                }
            }

            // End jailing
            self.end_jail();

            // Determine emission type
            if final_choice.delta.tool_calls.is_some() {
                Some(ChoiceEmission::ToolCall(final_choice))
            } else {
                Some(ChoiceEmission::Content(final_choice))
            }
        } else if !self.partial_match_buffer.is_empty() {
            let suppress_marker = self.stream_finish_reason == Some(FinishReason::Length)
                && self.has_reserved_partial_marker(policy);
            let mut content = std::mem::take(&mut self.partial_match_buffer);
            let logprobs = if suppress_marker {
                // The limit interrupted a reserved close marker, not prose.
                // Still emit its terminal chunk with the original finish reason.
                content.clear();
                self.take_contentless_entries()
            } else {
                self.take_held_entries()
            };
            let mut choice = create_choice_stream(
                self.index,
                Some(Role::Assistant),
                &content,
                None,
                self.stream_finish_reason,
                logprobs,
            );
            choice.delta.reasoning_content = self.pending_reasoning_content.take();
            Some(ChoiceEmission::Content(choice))
        } else {
            None
        };
        let mut emissions: Vec<_> = emission.into_iter().collect();
        if !policy.orphan_end_suffixes.is_empty() {
            self.hold_terminal_suffix(&mut emissions, policy);
            if !self.terminal_suffix_buffer.is_empty() {
                if self.stream_finish_reason == Some(FinishReason::Length)
                    && policy
                        .orphan_end_suffixes
                        .contains(&self.terminal_suffix_buffer.as_str())
                    && (!policy.orphan_suffix_after_tool_call_only
                        || self.terminal_suffix_after_tool_call)
                {
                    self.terminal_suffix_buffer.clear();
                    self.terminal_suffix_logprobs.clear();
                }
                if let Some(last) = emissions.last_mut() {
                    last.choice_mut().finish_reason = None;
                }
                emissions.push(self.take_terminal_suffix_emission(self.stream_finish_reason));
            }
        }
        // Hold only what will be dropped, so released text stays on its own delta.
        let drop_blank =
            drops_held_blank(self.stream_finish_reason, self.made_tool_call(&emissions));
        if drop_blank && jail_stream.holds_blank_content {
            let _ = self.hold_blank_content(&mut emissions, Absorb::All);
        }
        if !self.blank_content_buffer.is_empty() {
            let finish_owned = emissions
                .iter()
                .any(|emission| emission.choice().finish_reason.is_some());
            self.settle_blank_content(&mut emissions, drop_blank);
            if !finish_owned && let Some(last) = emissions.last_mut() {
                last.choice_mut().finish_reason = self.stream_finish_reason;
            }
        }
        emissions
    }
}

/// Collection of choice jail states with deterministic ordering
#[derive(Debug, Clone)]
struct ChoiceJailStateCollection {
    /// Vec of states, always kept sorted by choice index for deterministic iteration
    states: Vec<ChoiceJailState>,
}

impl ChoiceJailStateCollection {
    /// Create a new empty collection
    fn new() -> Self {
        Self { states: Vec::new() }
    }

    /// Get or create state for a choice index
    fn get_or_create_state(
        &mut self,
        index: u32,
        starts_jailed: bool,
        guided: Option<&ToolChoiceFormat>,
    ) -> &mut ChoiceJailState {
        // Find the position where this index should be
        match self.states.binary_search_by_key(&index, |s| s.index) {
            Ok(pos) => {
                // Found existing state
                &mut self.states[pos]
            }
            Err(insert_pos) => {
                // Need to create new state
                let new_state = ChoiceJailState::new(index, starts_jailed, guided);
                self.states.insert(insert_pos, new_state);
                &mut self.states[insert_pos]
            }
        }
    }
}

/// Emission mode for handling multiple choices
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EmissionMode {
    /// Pack multiple choices in the same chunk (default, matches original behavior)
    #[default]
    Packed,
    /// Emit one choice per chunk for OpenAI compatibility
    SingleChoicePerChunk,
}

/// Out-of-band content ownership. The annotated wire response is unchanged.
/// A listed choice's content is already literal and bypasses protocol parsing.
/// Duplicate indices are idempotent; indices absent from this response have no
/// effect. Empty responses retain their metadata unchanged. Ownership applies
/// only to content; existing tool calls, logprobs, and other metadata are retained.
/// Literal ownership applies to native marker-based output. In required/named
/// modes the configured JSON format owns interpretation, as for raw inputs.
pub struct ContextualChatResponse {
    pub response: Annotated<CreateChatCompletionStreamResponse>,
    pub literal_choices: Vec<u32>,
}

impl From<Annotated<CreateChatCompletionStreamResponse>> for ContextualChatResponse {
    fn from(response: Annotated<CreateChatCompletionStreamResponse>) -> Self {
        Self {
            response,
            literal_choices: Vec::new(),
        }
    }
}

/// A stream transformer that can "jail" tokens based on configurable start/end sequences.
/// Accumulated protocol content is parsed at its closing marker or stream completion.
pub struct JailedStream {
    jail_start_sequences: Vec<String>,
    jail_end_sequences: Vec<String>,
    completion_strategy: CompletionStrategy,
    terminal_marker_policy: TerminalMarkerPolicy,
    tool_call_parser: Option<String>,
    /// When set, only tool calls with this name are emitted (enforces tool_choice=named
    /// when a tool_call_parser is active and the parser-aware MarkerBased path is used).
    named_tool_name: Option<String>,
    tool_definitions: Option<Vec<crate::tool_calling::ToolDefinition>>,
    emission_mode: EmissionMode,
    marker_matcher: MarkerMatcher,
    jail_mode: JailMode,
    /// Whether whitespace-only content is held for the tool-only-turn rule (#406).
    /// See `holds_blank_tool_only_content`; false unless the caller names the
    /// Nemotron V3 reasoning parser.
    holds_blank_content: bool,
    /// Release guided calls as they arrive instead of at the closing brace.
    ///
    /// Off by default: turning it on changes the emission SHAPE for every consumer
    /// of this jail (one terminal delta becomes many), so the serving layer opts in
    /// per request rather than inheriting it. Mirrors `StreamBestEffort` in v2.
    guided_streaming: bool,
}

impl JailedStream {
    /// Create a new builder for configuring a JailedStream
    pub fn builder() -> JailedStreamBuilder {
        JailedStreamBuilder::new()
    }

    /// Whether the jail starts already-jailed (tool_choice=required/named path).
    fn is_immediate(&self) -> bool {
        matches!(self.jail_mode, JailMode::Immediate { .. })
    }

    /// The guided payload shape, when generation was constrained to JSON.
    ///
    /// `Some` means the grammar already fixed the payload's shape, so a cursor can
    /// release calls as they arrive instead of waiting for the closing brace.
    fn guided_format(&self) -> Option<&ToolChoiceFormat> {
        if !self.guided_streaming {
            return None;
        }
        match &self.jail_mode {
            JailMode::Immediate { format } => Some(format),
            JailMode::MarkerBased => None,
        }
    }

    /// Apply jail stream transformation with finish_reason fix
    /// This is a convenience method that applies both apply() and fix_finish_reason()
    pub fn apply_with_finish_reason<S>(
        self,
        stream: S,
    ) -> impl Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send
    where
        S: Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send + 'static,
    {
        let jail_mode = self.jail_mode.clone();
        let named_tool_active = self.named_tool_name.is_some();
        let jailed_stream = self.apply(stream);
        JailedStream::fix_finish_reason(jailed_stream, jail_mode, named_tool_active)
    }

    /// Apply the jail transformation to a stream of chat completion responses
    /// Consumes self and returns the transformed stream
    pub fn apply<S>(
        self,
        stream: S,
    ) -> impl Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send
    where
        S: Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send + 'static,
    {
        self.apply_with_context(stream.map(ContextualChatResponse::from))
    }

    pub fn apply_with_context_and_finish_reason<S>(
        self,
        stream: S,
    ) -> impl Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send
    where
        S: Stream<Item = ContextualChatResponse> + Send + 'static,
    {
        let jail_mode = self.jail_mode.clone();
        let named_tool_active = self.named_tool_name.is_some();
        let jailed_stream = self.apply_with_context(stream);
        JailedStream::fix_finish_reason(jailed_stream, jail_mode, named_tool_active)
    }

    /// Preserve ownership established upstream while using the same jail state
    /// and finish handling for actual protocol envelopes.
    pub fn apply_with_context<S>(
        self,
        stream: S,
    ) -> impl Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send
    where
        S: Stream<Item = ContextualChatResponse> + Send + 'static,
    {
        let separates_k3_reasoning = is_kimi_k3_parser(self.tool_call_parser.as_deref());
        // Use the stream! macro for cleaner async stream processing
        stream! {
            // State variables - clean architecture with choice state collection
            let mut choice_states = ChoiceJailStateCollection::new();
            // Track Annotated metadata for preservation
            let mut last_annotated_id: Option<String> = None;
            let mut last_annotated_event: Option<String> = None;
            let mut last_annotated_comment: Option<Vec<String>> = None;
            // Track stream response metadata so finalization chunks carry real values
            let mut last_stream_id = String::new();
            let mut last_stream_model = String::new();
            let mut last_stream_created: u32 = 0;

            // Pin the stream for iteration (stack pinning is more efficient)
            tokio::pin!(stream);


            // Process each item in the stream
            while let Some(ContextualChatResponse { response, literal_choices }) = stream.next().await {
                if let Some(chat_response) = response.data.as_ref() {
                    last_stream_id.clone_from(&chat_response.id);
                    last_stream_model.clone_from(&chat_response.model);
                    last_stream_created = chat_response.created;

                    let mut all_emissions = Vec::new();
                    let mut held_blank_choices = Vec::new();

                    if chat_response.choices.is_empty() {
                        // No choices processed (e.g., usage-only chunk)
                        // Pass through as-is to preserve usage and other metadata
                        yield response;
                        continue;
                    }

                    // Process each choice independently using the new architecture
                    for choice in &chat_response.choices {
                        let recovered_choice = separates_k3_reasoning
                            .then(|| recover_kimi_k3_reasoning_handoff(choice))
                            .flatten();
                        let reasoning_call_handoff = recovered_choice
                            .as_ref()
                            .is_some_and(|(_, is_call_handoff)| *is_call_handoff);
                        let choice = recovered_choice
                            .as_ref()
                            .map_or(choice, |(recovered, _)| recovered);

                        if literal_choices.contains(&choice.index) && !self.is_immediate()
                            && matches!(&choice.delta.content, Some(ChatCompletionMessageContent::Text(text)) if !text.is_empty())
                        {
                            let state = choice_states.get_or_create_state(choice.index, self.is_immediate(), self.guided_format());
                            // Settle the preceding protocol transaction before
                            // publishing this distinct literal-owned segment.
                            all_emissions.extend(state.finalize(&self).await);
                            // The following protocol segment cannot inherit an
                            // unfinished JSON string or code indentation from
                            // the transaction before this literal boundary.
                            state.harmony_visible = HarmonyVisible::default();
                            state.prose_line_indent = 0;
                            state.completion_progress.reset();
                            state.blank_hold_closed = true;
                            if matches!(&choice.delta.content, Some(ChatCompletionMessageContent::Text(text)) if !text.trim().is_empty()) {
                                state.terminal_suffix_after_tool_call = false;
                            }
                            if choice.finish_reason.is_some() {
                                state.stream_finish_reason = choice.finish_reason;
                            }
                            let mut literal = choice.clone();
                            if let Some(mut pending) = state.pending_reasoning_content.take() {
                                if let Some(reasoning) = literal.delta.reasoning_content.take() {
                                    pending.push_str(&reasoning);
                                }
                                literal.delta.reasoning_content = Some(pending);
                            }
                            all_emissions.push(ChoiceEmission::Trailing(literal));
                            continue;
                        }

                        if let Some(ref content) = choice.delta.content {
                            // Jailing only applies to text content
                            let text_content = match content {
                                dynamo_protocols::types::ChatCompletionMessageContent::Text(text) => Some(text.as_str()),
                                dynamo_protocols::types::ChatCompletionMessageContent::Parts(_) => None,
                            };

                            if let Some(text) = text_content {
                                let choice_state = choice_states
                                    .get_or_create_state(
                                        choice.index,
                                        self.is_immediate(),
                                        self.guided_format(),
                                    );
                                let has_reasoning_context = choice_state.kimi_k3_saw_reasoning
                                    || choice.delta.reasoning_content.is_some();
                                let starts_with_call_opener = joined_text_starts_with_marker(
                                    &choice_state.partial_match_buffer,
                                    text,
                                    "<|open|>call",
                                );
                                let partial_call_opener = joined_text_is_partial_marker(
                                    &choice_state.partial_match_buffer,
                                    text,
                                    "<|open|>call",
                                );
                                choice_state.kimi_k3_call_opener_handoff |=
                                    reasoning_call_handoff
                                        || (has_reasoning_context && starts_with_call_opener);
                                choice_state.kimi_k3_saw_reasoning =
                                    choice.delta.reasoning_content.is_some()
                                        || (has_reasoning_context && partial_call_opener);

                                if let Some(reasoning_content) = &choice.delta.reasoning_content {
                                    let pending = choice_state
                                        .pending_reasoning_content
                                        .get_or_insert_with(String::new);
                                    pending.push_str(reasoning_content);
                                }

                                // Store metadata when any choice becomes jailed (first time only)
                                if !choice_state.is_jailed && self.should_start_jail(text)
                                    && last_annotated_id.is_none() {
                                        last_annotated_id = response.id.clone();
                                        last_annotated_event = response.event.clone();
                                        last_annotated_comment = response.comment.clone();
                                    }

                                // Track actual stream finish reason in the choice state
                                choice_state.stream_finish_reason = choice.finish_reason;

                                // Process this choice and get emissions
                                let had_tool_calls_before = choice_state.emitted_tool_calls_count > 0;
                                let mut emissions = choice_state.process_content(choice, text, &self).await;
                                // In a terminal chunk, whitespace after a call is left to
                                // the terminal filter exactly as before; held text from
                                // earlier chunks settles in `normalize_terminal_emissions`.
                                let absorb = match choice.finish_reason {
                                    None => Absorb::All,
                                    Some(_) if had_tool_calls_before => Absorb::Nothing,
                                    Some(_) => Absorb::BeforeFirstCall,
                                };
                                let held_all = self.holds_blank_content
                                    && choice_state.hold_blank_content(&mut emissions, absorb);
                                if held_all {
                                    let mut held_choice = choice.clone();
                                    held_choice.delta.content = None;
                                    held_blank_choices.push(held_choice);
                                }
                                choice_state.hold_terminal_suffix(
                                    &mut emissions,
                                    self.terminal_marker_policy,
                                );
                                choice_state.normalize_terminal_emissions(
                                    choice,
                                    had_tool_calls_before,
                                    &mut emissions,
                                );
                                // Reasoning rides on the first emission; send it alone
                                // rather than strand it behind held whitespace.
                                if held_all
                                    && emissions.is_empty()
                                    && let Some(reasoning) =
                                        choice_state.take_pending_reasoning_emission()
                                {
                                    emissions.push(reasoning);
                                }
                                if !emissions.is_empty() {
                                    if separates_k3_reasoning {
                                        if let Some(reasoning_emission) =
                                            choice_state.take_pending_reasoning_emission()
                                        {
                                            all_emissions.push(reasoning_emission);
                                        }
                                    } else if let Some(reasoning) =
                                        choice_state.pending_reasoning_content.take()
                                        && let Some(first) = emissions.first_mut()
                                    {
                                        first.choice_mut().delta.reasoning_content =
                                            Some(reasoning);
                                    }
                                }
                                all_emissions.extend(emissions);
                            }
                            // For multimodal content, pass through unchanged (no jailing)
                        } else {
                            // Handle choices without content (final chunks with finish_reason,
                            // role-only chunks, or chunks where the upstream reasoning parser
                            // stripped all content into `reasoning_content`).
                            //
                            // `starts_jailed` must reflect the configured jail_mode: if Immediate
                            // mode is initialized via this branch (e.g., a reasoning-only first
                            // chunk), hardcoding `false` here silently disables it for the rest
                            // of the stream — `get_or_create_state` ignores the argument on
                            // subsequent calls.
                            let choice_state = choice_states
                                .get_or_create_state(
                                    choice.index,
                                    self.is_immediate(),
                                    self.guided_format(),
                                );
                            choice_state.kimi_k3_call_opener_handoff |= reasoning_call_handoff;
                            choice_state.kimi_k3_saw_reasoning |=
                                choice.delta.reasoning_content.is_some();
                            // Also track stream finish reason from content-less final chunks
                            // (e.g. finish_reason=Stop arriving in a chunk with content=None) so
                            // the Immediate-mode finalize path can emit the correct finish_reason.
                            if choice.finish_reason.is_some() {
                                choice_state.stream_finish_reason = choice.finish_reason;
                                if !choice_state.has_deferred_output() {
                                    let mut settled = Vec::new();
                                    let drop_blank = drops_held_blank(
                                        choice.finish_reason,
                                        choice_state.emitted_tool_calls_count > 0,
                                    );
                                    choice_state.settle_blank_content(&mut settled, drop_blank);
                                    all_emissions.extend(settled);
                                }
                            }
                            let has_pending_buffered_output =
                                !choice_state.partial_match_buffer.is_empty()
                                    || !choice_state.terminal_suffix_buffer.is_empty()
                                    || (choice_state.is_jailed && !choice_state.accumulated_content.is_empty());
                            let was_ever_jailed = !choice_state.accumulated_content.is_empty()
                                || choice_state.is_jailed
                                || has_pending_buffered_output;

                            // Reasoning-only chunks must pass through even when jailed; only
                            // `content` is subject to accumulation.
                            let should_emit = choice.delta.role.is_some()
                                || choice.delta.tool_calls.is_some()
                                || choice.delta.reasoning_content.is_some()
                                || !was_ever_jailed;

                            if should_emit {
                                let logprobs = choice_state.take_contentless_logprobs(
                                    choice.logprobs.clone(), self.terminal_marker_policy,
                                );
                                let mut pass_through_choice = ChatChoiceStream {
                                    index: choice.index,
                                    delta: choice.delta.clone(),
                                    // Finalization owns the terminal reason until buffered text drains.
                                    finish_reason: choice.finish_reason.filter(|_| !has_pending_buffered_output),
                                    logprobs,
                                    token_ids: None,
                                };
                                if separates_k3_reasoning {
                                    if let Some(reasoning_emission) = choice_state.take_pending_reasoning_emission() {
                                        all_emissions.push(reasoning_emission);
                                    }
                                } else if let Some(mut pending) = choice_state.pending_reasoning_content.take() {
                                    if let Some(reasoning) = pass_through_choice.delta.reasoning_content.take() {
                                        pending.push_str(&reasoning);
                                    }
                                    pass_through_choice.delta.reasoning_content = Some(pending);
                                }
                                all_emissions.push(ChoiceEmission::PassThrough(pass_through_choice));
                            } else if choice_state.is_jailed {
                                append_logprobs(&mut choice_state.accumulated_logprobs, choice.logprobs.clone());
                            } else {
                                choice_state.held_after_contentless.extend(choice.logprobs.clone().map(HeldRecords::Contentless));
                            }
                        }
                    }

                    // Holding blank text must not also swallow this frame's usage
                    // or SSE metadata. Keep empty per-choice deltas: an empty
                    // choices list would make fix_finish_reason end the turn.
                    if !held_blank_choices.is_empty() && all_emissions.is_empty()
                        && (chat_response.usage.is_some() || response.id.is_some()
                            || response.event.is_some() || response.comment.is_some()
                            || response.error.is_some() || chat_response.service_tier.is_some()
                            || chat_response.system_fingerprint.is_some())
                    {
                        let mut metadata = response.clone();
                        metadata.data.as_mut().unwrap().choices = held_blank_choices;
                        yield metadata;
                    }

                    // Emit all results based on emission mode
                    if !all_emissions.is_empty() {
                        // Group emissions by type for proper ordering and separation
                        let mut tool_content_emissions = Vec::new();
                        let mut trailing_emissions = Vec::new();
                        let mut passthrough_emissions = Vec::new();

                        for emission in all_emissions {
                            match emission {
                                ChoiceEmission::PassThrough(_) => passthrough_emissions.push(emission),
                                ChoiceEmission::ToolCall(_) | ChoiceEmission::Content(_) => {
                                    tool_content_emissions.push(emission);
                                }
                                ChoiceEmission::Trailing(_) => {
                                    trailing_emissions.push(emission);
                                }
                            }
                        }

                        // Ordering invariant: per choice, `process_content` emits only
                        // PassThrough prefix -> ToolCall/Content -> Trailing suffix. The terminal
                        // normalizer assigns `finish_reason` to the last emission, so this bucket
                        // order must stay aligned or terminal ownership must move after bucketing.
                        // Emit pass-through prefixes before parsed tool calls.
                        if !passthrough_emissions.is_empty() {
                            let current_metadata = (response.id.clone(), response.event.clone(), response.comment.clone());
                            let responses = self.emit_choice_emissions(passthrough_emissions, chat_response, current_metadata);
                            for emitted_response in responses {
                                yield emitted_response;
                            }
                        }

                        // Emit tool calls and content with preserved metadata.
                        if !tool_content_emissions.is_empty() {
                            let preserved_metadata = (
                                last_annotated_id.clone(),
                                last_annotated_event.clone(),
                                last_annotated_comment.clone(),
                            );
                            let responses = self.emit_choice_emissions(tool_content_emissions, chat_response, preserved_metadata);
                            for emitted_response in responses {
                                yield emitted_response;
                            }
                        }

                        // Emit trailing content after its parsed tool call.
                        if !trailing_emissions.is_empty() {
                            let preserved_metadata = (
                                last_annotated_id.clone(),
                                last_annotated_event.clone(),
                                last_annotated_comment.clone(),
                            );
                            let responses = self.emit_choice_emissions(trailing_emissions, chat_response, preserved_metadata);
                            for emitted_response in responses {
                                yield emitted_response;
                            }
                        }
                    }
                } else {
                    // No response data, pass through as-is
                    yield response;
                }
            }

            // Stream ended - finalize any remaining jailed choices
            let mut final_emissions = Vec::new();
            for state in choice_states.states.iter_mut() {
                if separates_k3_reasoning
                    && let Some(reasoning_emission) = state.take_pending_reasoning_emission()
                {
                    final_emissions.push(reasoning_emission);
                }
                final_emissions.extend(state.finalize(&self).await);
            }

            if !final_emissions.is_empty() {
                tracing::debug!("Stream ended while jailed, releasing accumulated content");
                // Create a finalization response carrying forward real stream metadata
                let dummy_response = CreateChatCompletionStreamResponse {
                    id: last_stream_id,
                    object: "chat.completion.chunk".to_string(),
                    created: last_stream_created,
                    model: last_stream_model,
                    choices: Vec::new(),
                    usage: None,
                    service_tier: None,
                    system_fingerprint: None,
                };

                let final_metadata = (last_annotated_id, last_annotated_event, last_annotated_comment);
                let responses = self.emit_choice_emissions(final_emissions, &dummy_response, final_metadata);
                for emitted_response in responses {
                    yield emitted_response;
                }
            }
        }
    }

    /// Emit choice emissions based on the configured emission mode
    fn emit_choice_emissions(
        &self,
        emissions: Vec<ChoiceEmission>,
        base_response: &CreateChatCompletionStreamResponse,
        annotated_metadata: (Option<String>, Option<String>, Option<Vec<String>>),
    ) -> Vec<Annotated<CreateChatCompletionStreamResponse>> {
        if emissions.is_empty() {
            return Vec::new();
        }

        let (id, event, comment) = annotated_metadata;

        match self.emission_mode {
            EmissionMode::Packed => {
                // Pack all choices into as few responses as possible. One pass can emit
                // several entries for one choice, and two for one index in one response
                // is not valid at n = 1; entries that must stay apart get their own.
                let frames = pack_choices(emissions);
                let last = frames.len() - 1;
                frames
                    .into_iter()
                    .enumerate()
                    .map(|(i, choices)| {
                        let mut response = base_response.clone();
                        response.choices = choices;
                        // Usage describes the whole chunk; count it once.
                        if i != last {
                            response.usage = None;
                        }
                        Annotated {
                            data: Some(response),
                            id: id.clone(),
                            event: event.clone(),
                            comment: comment.clone(),
                            error: None,
                        }
                    })
                    .collect()
            }
            EmissionMode::SingleChoicePerChunk => {
                // Emit each choice in a separate response
                emissions
                    .into_iter()
                    .map(|emission| {
                        let mut response = base_response.clone();
                        response.choices = vec![emission.into_choice()];

                        Annotated {
                            data: Some(response),
                            id: id.clone(),
                            event: event.clone(),
                            comment: comment.clone(),
                            error: None,
                        }
                    })
                    .collect()
            }
        }
    }

    /// Check if content matches any jail start patterns
    fn split_partial_tool_call_start<'a>(&self, content: &'a str) -> Option<(&'a str, &'a str)> {
        if self.tool_call_parser.as_deref() == Some("gemma4") {
            return split_partial_call_prefix_gemma4(content);
        }
        if is_harmony_parser(self.tool_call_parser.as_deref()) {
            // A `<` / `<|` tail is ambiguous between prose and the head of a
            // text-split marker. The stateless start detector cannot tell
            // them apart, so hold the tail and let the next chunk resolve it
            // through the marker matcher instead of jailing immediately.
            let trimmed = content.trim_end();
            for short in ["<|", "<"] {
                if trimmed.ends_with(short) {
                    let idx = content.rfind(short).expect("rfind after ends_with");
                    return Some((&content[..idx], &content[idx..]));
                }
            }
        }
        None
    }

    /// Whether this parser must never surface tool-call markup to the user, so
    /// finalize strips residual markers rather than releasing the raw buffer.
    ///
    /// The real source of truth is `dynamo-parsers`'
    /// `JsonParserConfig::discard_unparseable_wrapper`, set by that crate's
    /// `hermes()` / `qwen25()` / `jamba()` configs (ai-dynamo/frontend-crates,
    /// `parsers/src/tool_calling/config.rs`) and already honored by the batch
    /// parser. We allowlist by name here only because the pinned `dynamo-parsers`
    /// version predates that exported field, so it can't be read yet; extend the
    /// list when a new family opts into the never-leak contract.
    // TODO: read `discard_unparseable_wrapper` from the parser config and drop
    // this name allowlist (hermes/qwen25/jamba/inkling) once the `dynamo-parsers`
    // dependency is bumped to a version that exports the field.
    fn suppresses_tool_call_markup(&self) -> bool {
        matches!(
            self.tool_call_parser.as_deref(),
            Some("hermes") | Some("qwen25") | Some("jamba") | Some("inkling")
        )
    }

    fn should_start_jail(&self, content: &str) -> bool {
        if self.marker_matcher.protect_code_examples {
            return self
                .jail_start_sequences
                .iter()
                .any(|marker| super::code_spans::find_unquoted(content, marker).is_some())
                || detect_tool_call_start(content, self.tool_call_parser.as_deref())
                    .unwrap_or(false);
        }
        // Path 1: Check configured start sequences
        let sequence_match = !self.jail_start_sequences.is_empty()
            && self
                .jail_start_sequences
                .iter()
                .any(|seq| content.contains(seq));

        // Path 2: Check for tool call start pattern
        let tool_call_match = self.tool_call_parser.is_some()
            && detect_tool_call_start(content, self.tool_call_parser.as_deref()).unwrap_or(false);

        sequence_match || tool_call_match
    }

    fn prefix_before_first_tool_call_marker<'a>(&self, content: &'a str) -> Option<&'a str> {
        let mut first_marker: Option<usize> = None;

        for marker in &self.jail_start_sequences {
            if marker.is_empty() {
                continue;
            }
            if let Some(pos) = content.find(marker) {
                first_marker = Some(first_marker.map_or(pos, |current| current.min(pos)));
            }
        }

        first_marker.map(|pos| &content[..pos])
    }

    fn find_incremental_end_marker(
        &self,
        accumulated_content: &str,
        progress: &mut JailCompletionProgress,
        harmony_encoding: Option<&openai_harmony::HarmonyEncoding>,
    ) -> Option<usize> {
        if let Some(end_pos) = progress.pending_end_marker {
            return Some(end_pos);
        }

        if self.tool_call_parser.as_deref() == Some("minimax_m2") {
            let found = progress
                .minimax
                .end_marker(accumulated_content, &self.jail_end_sequences);
            progress.pending_end_marker = found;
            return found;
        }

        if is_harmony_parser(self.tool_call_parser.as_deref()) {
            // Filter quoted stops before invoking the full Harmony parser.
            let end_pos = progress.harmony_json.find_end_marker(
                accumulated_content,
                &self.jail_end_sequences,
                harmony_encoding,
            )?;
            progress.pending_end_marker = Some(end_pos);
            return Some(end_pos);
        }

        let max_marker_len = self
            .jail_end_sequences
            .iter()
            .filter(|seq| !seq.is_empty())
            .map(String::len)
            .max()?;
        let overlap = max_marker_len.saturating_sub(1);
        let mut search_start = progress
            .next_end_search_start
            .min(accumulated_content.len())
            .saturating_sub(overlap);

        while search_start > 0 && !accumulated_content.is_char_boundary(search_start) {
            search_start -= 1;
        }

        // Preserve the pre-incremental contract: configured sequence order has
        // priority over text position when more than one marker is present.
        let found = self
            .jail_end_sequences
            .iter()
            .filter(|seq| !seq.is_empty())
            .find_map(|seq| {
                let position = accumulated_content[search_start..].find(seq)? + search_start;
                Some(position + seq.len())
            })
            .inspect(|end_pos| progress.pending_end_marker = Some(*end_pos));

        if found.is_none() {
            progress.next_end_search_start = accumulated_content.len();
        }
        found
    }

    async fn parse_marker_tool_calls(
        &self,
        accumulated_content: &str,
        kimi_k3_call_opener_handoff: bool,
    ) -> MarkerParseResult {
        let mut parsed = try_tool_call_parse_aggregate(
            accumulated_content,
            self.tool_call_parser.as_deref(),
            self.tool_definitions.as_deref(),
        )
        .await?;
        if kimi_k3_call_opener_handoff && is_kimi_k3_parser(self.tool_call_parser.as_deref()) {
            parsed.1 = truncate_kimi_k3_call_opener_tail(parsed.1);
        }
        Ok(parsed)
    }

    async fn completion_from_parsed_tool_calls(
        &self,
        accumulated_content: &str,
        parsed: ParsedToolCalls,
        kimi_k3_call_opener_handoff: bool,
    ) -> ParsedCompletion {
        let Some(parser) = self.tool_call_parser.as_deref() else {
            return ParsedCompletion::Invalid;
        };
        // Until JSON closes, a literal Harmony stop can look like raw-argument
        // recovery. Keep that recovery for finalize, not an early jail release.
        if is_harmony_parser(Some(parser))
            && parsed.0.iter().any(|call| {
                let args = call.function.arguments.trim_start();
                matches!(args.as_bytes().first(), Some(b'{' | b'[' | b'"'))
                    && serde_json::from_str::<&RawValue>(args).is_err()
            })
        {
            return ParsedCompletion::Invalid;
        }
        let Some(split_pos) = find_tool_call_end_position(accumulated_content, Some(parser)) else {
            return ParsedCompletion::Pending(parsed);
        };
        let marker_parse_result = if split_pos < accumulated_content.len() {
            match self
                .parse_marker_tool_calls(
                    &accumulated_content[..split_pos],
                    kimi_k3_call_opener_handoff,
                )
                .await
            {
                Ok(reparsed) if !reparsed.0.is_empty() => Some(Ok(reparsed)),
                _ => return ParsedCompletion::Invalid,
            }
        } else {
            Some(Ok(parsed))
        };
        ParsedCompletion::Complete(CompletedJail {
            split_pos,
            marker_parse_result,
        })
    }

    /// Check completion only when incremental lexical state discovers a new
    /// marker or balanced JSON boundary. Parser results are cached only after
    /// successful validation and reused by the emission path.
    async fn check_jail_completion(
        &self,
        accumulated_content: &str,
        progress: &mut JailCompletionProgress,
        kimi_k3_call_opener_handoff: bool,
    ) -> JailCompletion {
        let harmony_encoding = if is_harmony_parser(self.tool_call_parser.as_deref()) {
            get_harmony_encoding().await.as_ref().ok()
        } else {
            None
        };
        match &self.jail_mode {
            JailMode::MarkerBased => {
                // Inkling's end token may legally appear inside a JSON string
                // argument, so the generic lexical marker scan cannot decide
                // completion for this family. Delegate the boundary to the
                // Inkling parser, which requires a complete JSON value followed
                // by the real outer fence. This also keeps a complete JSON body
                // without its fence jailed until finalize/EOF recovery.
                if self.tool_call_parser.as_deref() == Some("inkling") {
                    let Some(split_pos) =
                        find_tool_call_end_position(accumulated_content, Some("inkling"))
                    else {
                        return JailCompletion::Incomplete;
                    };
                    let marker_parse_result = match self
                        .parse_marker_tool_calls(
                            &accumulated_content[..split_pos],
                            kimi_k3_call_opener_handoff,
                        )
                        .await
                    {
                        Ok(parsed) if !parsed.0.is_empty() => Some(Ok(parsed)),
                        _ => None,
                    };
                    return JailCompletion::Complete(CompletedJail {
                        split_pos,
                        marker_parse_result,
                    });
                }

                if let Some(parsed) = progress.pending_parse.take() {
                    match self
                        .completion_from_parsed_tool_calls(
                            accumulated_content,
                            parsed,
                            kimi_k3_call_opener_handoff,
                        )
                        .await
                    {
                        ParsedCompletion::Complete(completed) => {
                            return JailCompletion::Complete(completed);
                        }
                        ParsedCompletion::Pending(parsed) => {
                            progress.pending_parse = Some(parsed);
                        }
                        ParsedCompletion::Invalid => {}
                    }
                }

                if let Some(end_pos) = self.find_incremental_end_marker(
                    accumulated_content,
                    progress,
                    harmony_encoding,
                ) {
                    if self.tool_call_parser.is_none() {
                        return JailCompletion::Complete(CompletedJail {
                            split_pos: end_pos,
                            marker_parse_result: None,
                        });
                    }

                    match self
                        .parse_marker_tool_calls(accumulated_content, kimi_k3_call_opener_handoff)
                        .await
                    {
                        Ok(parsed) if !parsed.0.is_empty() => {
                            match self
                                .completion_from_parsed_tool_calls(
                                    accumulated_content,
                                    parsed,
                                    kimi_k3_call_opener_handoff,
                                )
                                .await
                            {
                                ParsedCompletion::Complete(completed) => {
                                    return JailCompletion::Complete(completed);
                                }
                                ParsedCompletion::Pending(parsed) => {
                                    progress.pending_parse = Some(parsed);
                                    progress.pending_end_marker = None;
                                    progress.next_end_search_start = accumulated_content.len();
                                }
                                ParsedCompletion::Invalid => {
                                    if is_harmony_parser(self.tool_call_parser.as_deref()) {
                                        progress.pending_end_marker = None;
                                        progress.next_end_search_start = accumulated_content.len();
                                    }
                                }
                            }
                            return JailCompletion::Incomplete;
                        }
                        _ => {
                            let split_pos = if is_harmony_parser(self.tool_call_parser.as_deref()) {
                                let headers = harmony_encoding
                                    .map(|encoding| {
                                        let tools: Vec<_> =
                                            harmony_tool_headers(accumulated_content, encoding)
                                                .collect();
                                        harmony_header_spans(accumulated_content, encoding, &tools)
                                    })
                                    .unwrap_or_default();
                                let Some(stop) =
                                    harmony_body_action_markers(accumulated_content, &headers)
                                        .into_iter()
                                        .last()
                                else {
                                    progress.pending_end_marker = None;
                                    progress.next_end_search_start = accumulated_content.len();
                                    return JailCompletion::Incomplete;
                                };
                                stop.end()
                            } else {
                                // A response close can be inside an open K3 argument.
                                if is_kimi_k3_parser(self.tool_call_parser.as_deref())
                                    && matches!(
                                        self.completion_strategy,
                                        CompletionStrategy::ParserDriven
                                    )
                                    && [RESPONSE_CLOSE, SPACED_RESPONSE_CLOSE].iter().any(
                                        |marker| accumulated_content[..end_pos].ends_with(marker),
                                    )
                                    && find_tool_call_end_position(
                                        accumulated_content,
                                        self.tool_call_parser.as_deref(),
                                    )
                                    .is_none()
                                {
                                    progress.pending_end_marker = None;
                                    progress.next_end_search_start = accumulated_content.len();
                                    return JailCompletion::Incomplete;
                                }
                                end_pos
                            };
                            return JailCompletion::Complete(CompletedJail {
                                split_pos,
                                marker_parse_result: None,
                            });
                        }
                    }
                }

                let should_parse = match &self.completion_strategy {
                    CompletionStrategy::EndMarker => false,
                    CompletionStrategy::JsonBoundary { start_tokens } => progress
                        .json
                        .new_complete_end(accumulated_content, start_tokens)
                        .is_some(),
                    CompletionStrategy::ParserDriven => progress.pending_parse.is_none(),
                };

                if should_parse
                    && let Ok(parsed) = self
                        .parse_marker_tool_calls(accumulated_content, kimi_k3_call_opener_handoff)
                        .await
                    && !parsed.0.is_empty()
                {
                    match self
                        .completion_from_parsed_tool_calls(
                            accumulated_content,
                            parsed,
                            kimi_k3_call_opener_handoff,
                        )
                        .await
                    {
                        ParsedCompletion::Complete(completed) => {
                            return JailCompletion::Complete(completed);
                        }
                        ParsedCompletion::Pending(parsed) => {
                            progress.pending_parse = Some(parsed);
                        }
                        ParsedCompletion::Invalid => {}
                    }
                }

                JailCompletion::Incomplete
            }
            JailMode::Immediate { format } => {
                let Some(split_pos) = progress.json.new_complete_end(accumulated_content, &[])
                else {
                    return JailCompletion::Incomplete;
                };
                let Ok(value) =
                    serde_json::from_str::<serde_json::Value>(&accumulated_content[..split_pos])
                else {
                    return JailCompletion::Incomplete;
                };

                let is_complete = match format {
                    ToolChoiceFormat::SingleObject { .. } => value.is_object(),
                    ToolChoiceFormat::ArrayOfTools => {
                        value.as_array().is_some_and(|array| !array.is_empty())
                    }
                };

                if is_complete {
                    JailCompletion::Complete(CompletedJail {
                        split_pos,
                        marker_parse_result: None,
                    })
                } else {
                    JailCompletion::Incomplete
                }
            }
        }
    }

    /// Parse tool calls from accumulated content and create choice.
    ///
    /// `is_finalize` selects the recovery-enabled aggregator (missing
    /// outer end-token / truncated JSON). Streaming early-exit callers pass
    /// `false`; the stream-end finalize path passes `true`.
    async fn create_tool_call_choice(
        &self,
        choice_index: u32,
        accumulated_content: &str,
        base_choice: &ChatChoiceStream,
        options: ToolCallChoiceOptions,
    ) -> ChatChoiceStream {
        match &self.jail_mode {
            JailMode::MarkerBased => {
                // Traditional marker-based tool call parsing
                let parse_result = if let Some(parse_result) = options.marker_parse_result {
                    parse_result
                } else if options.is_finalize {
                    try_tool_call_parse_aggregate_finalize(
                        accumulated_content,
                        self.tool_call_parser.as_deref(),
                        self.tool_definitions.as_deref(),
                    )
                    .await
                } else {
                    self.parse_marker_tool_calls(
                        accumulated_content,
                        options.kimi_k3_call_opener_handoff,
                    )
                    .await
                };
                let parse_result = parse_result.map(|(calls, normal_text)| {
                    let normal_text = if calls.is_empty()
                        && is_kimi_k3_parser(self.tool_call_parser.as_deref())
                    {
                        preserve_unparsed_argument_suffix(accumulated_content, normal_text)
                    } else {
                        normal_text
                    };
                    if options.kimi_k3_call_opener_handoff
                        && is_kimi_k3_parser(self.tool_call_parser.as_deref())
                    {
                        (calls, truncate_kimi_k3_call_opener_tail(normal_text))
                    } else {
                        (calls, normal_text)
                    }
                });
                match parse_result {
                    Ok((tool_calls, normal_text)) if !tool_calls.is_empty() => {
                        // If a named tool filter is set (tool_choice=named + parser path), reject
                        // tool calls that don't match the required tool name.
                        let tool_calls = if let Some(ref required_name) = self.named_tool_name {
                            let filtered: Vec<_> = tool_calls
                                .into_iter()
                                .filter(|tc| tc.function.name == *required_name)
                                .collect();
                            if filtered.is_empty() {
                                tracing::warn!(
                                    required = %required_name,
                                    "tool_choice=named: parser emitted no matching tool calls; dropping jail output"
                                );
                            }
                            filtered
                        } else {
                            tool_calls
                        };

                        if tool_calls.is_empty() {
                            // All parsed calls were filtered out — emit the parser's stripped
                            // normal_text, not accumulated_content (which still contains the
                            // raw tool-call markers).
                            return create_choice_stream(
                                choice_index,
                                Some(Role::Assistant),
                                normal_text.as_deref().unwrap_or(""),
                                None,
                                base_choice.finish_reason,
                                base_choice.logprobs.clone(),
                            );
                        }

                        // Convert to streaming format
                        let tool_call_chunks: Vec<ChatCompletionMessageToolCallChunk> = tool_calls
                            .into_iter()
                            .enumerate()
                            .map(|(idx, tool_call)| ChatCompletionMessageToolCallChunk {
                                custom: None,
                                index: (options.tool_call_offset + idx) as u32,
                                id: Some(tool_call.id),
                                r#type: Some(FunctionType::Function),
                                function: Some(FunctionCallStream {
                                    name: Some(tool_call.function.name),
                                    arguments: Some(tool_call.function.arguments),
                                }),
                            })
                            .collect();
                        create_choice_stream(
                            choice_index,
                            Some(Role::Assistant),
                            normal_text.as_deref().unwrap_or(""),
                            Some(tool_call_chunks),
                            base_choice.finish_reason,
                            base_choice.logprobs.clone(),
                        )
                    }
                    Ok((_, normal_text)) => {
                        // Parser succeeded but extracted no structured tool calls. Most parsers
                        // signal which sub-case via normal_text:
                        //   - Some(""):  parser detected markers but couldn't form a complete
                        //                call (e.g. kimi truncated mid-arg, or start token with
                        //                no valid JSON). Drop the buffer — accumulated_content
                        //                still has the raw markers and would leak.
                        //   - otherwise: parser saw no markers (false positive entry, e.g.
                        //                mistral on a stray `{` in prose, or default `<tool_call>`
                        //                token when manual sequences are configured). Pass
                        //                accumulated_content through verbatim — it's regular text
                        //                and may carry leading/trailing whitespace the parser
                        //                would have trimmed.
                        //
                        // Harmony is different because its tool parser is also responsible for
                        // stripping Harmony envelopes when no reasoning parser is configured.
                        // In zero-call Harmony marker cases, emit the stripped normal_text rather
                        // than accumulated_content, which still contains raw protocol markers.
                        let content: String = if options.is_finalize
                            && self.tool_call_parser.as_deref() == Some("minimax_m2")
                            && self
                                .prefix_before_first_tool_call_marker(accumulated_content)
                                .is_some()
                        {
                            // MiniMax's reference parser is strict: missing paired fences means
                            // zero recovered calls. The raw `<minimax:tool_call>` envelope is
                            // still protocol markup, so keep only pre-call prose at stream end.
                            self.prefix_before_first_tool_call_marker(accumulated_content)
                                .unwrap_or("")
                                .to_string()
                        } else if normal_text.as_deref() == Some("") {
                            String::new()
                        } else if is_kimi_k3_parser(self.tool_call_parser.as_deref()) {
                            // K3's parser owns both response and tools
                            // channels. Its stripped response text is therefore
                            // authoritative even when no structured call is
                            // present in the jailed XTML span.
                            normal_text.unwrap_or_default()
                        } else if is_harmony_parser(self.tool_call_parser.as_deref())
                            && contains_harmony_protocol(accumulated_content)
                        {
                            normal_text.as_deref().unwrap_or("").to_string()
                        } else if self.suppresses_tool_call_markup() {
                            // No call parsed out of a jailed buffer: strip the markers rather
                            // than leak the raw text. Handled in the jail so it holds regardless
                            // of the installed parser version.
                            if let Some(prefix) =
                                self.prefix_before_first_tool_call_marker(accumulated_content)
                            {
                                // Truncated / unparseable wrapper: keep the prose before the
                                // opening marker, drop the rest.
                                prefix.trim_end().to_string()
                            } else if self.jail_end_sequences.iter().any(|seq| {
                                !seq.is_empty() && accumulated_content.contains(seq.as_str())
                            }) {
                                // Orphan close marker(s) with no opener: remove every occurrence
                                // (not just trailing) so a mid-buffer marker can't leak.
                                let mut cleaned = accumulated_content.to_string();
                                for seq in self.jail_end_sequences.iter().filter(|s| !s.is_empty())
                                {
                                    cleaned = cleaned.replace(seq.as_str(), "");
                                }
                                cleaned.trim().to_string()
                            } else {
                                // No markers: false-positive jail entry on prose, pass through.
                                accumulated_content.to_string()
                            }
                        } else {
                            // Other parsers / generic jails: release the buffer verbatim.
                            accumulated_content.to_string()
                        };
                        create_choice_stream(
                            choice_index,
                            Some(Role::Assistant),
                            &content,
                            None,
                            base_choice.finish_reason,
                            base_choice.logprobs.clone(),
                        )
                    }
                    Err(e) => {
                        // Parser errored — emit empty content rather than the raw buffer.
                        // accumulated_content may still contain tool-call markers, and
                        // surfacing those to the user is the leak we're guarding against.
                        // The warn! gives operators visibility into the failure.
                        tracing::warn!(
                            error = %e,
                            "tool-call parser errored; dropping buffered content to avoid marker leak"
                        );
                        create_choice_stream(
                            choice_index,
                            Some(Role::Assistant),
                            "",
                            None,
                            base_choice.finish_reason,
                            base_choice.logprobs.clone(),
                        )
                    }
                }
            }
            JailMode::Immediate { format } => {
                // tool_choice=required/named path (SGLang/vLLM-style).
                //
                // Primary parser is try_tool_call_parse_basic_json (the
                // base_json_parser) since guided decoding constrains output
                // to a bare JSON shape. Fallbacks cover two edge cases:
                //
                //   * Named tool_choice when the schema produces just the
                //     parameters object (no {name, parameters} wrapper) —
                //     handled by parse_tool_choice_json, which knows the
                //     target tool_name from ToolChoiceFormat::SingleObject.
                //
                //   * Backends that do not honor guided decoding and emit
                //     the model's native format instead (e.g. qwen3_coder
                //     XML). In that case try_tool_call_parse_aggregate with
                //     the configured tool_call_parser recovers the call.
                let mut tool_call_chunks: Vec<ChatCompletionMessageToolCallChunk> = Vec::new();
                let mut preserve_source_indices = false;

                // 1. Required-choice extraction preserves each array element's
                //    SOURCE index so it stays in the cursor's sparse index space.
                if self.guided_streaming
                    && matches!(format, ToolChoiceFormat::ArrayOfTools)
                    && let Ok(chunks) = self.parse_tool_choice_json(accumulated_content, format)
                    && !chunks.is_empty()
                {
                    tool_call_chunks = chunks;
                    preserve_source_indices = true;
                }

                // 2. Primary: bare-JSON extraction — handles
                //    `[{name,parameters}, ...]`, `{name,parameters}`,
                //    `{name,arguments}`, and arrays of either.
                let basic_json_cfg = JsonParserConfig {
                    bare_json_mode: true,
                    ..Default::default()
                };
                // This fallback has no malformed-entry gaps, so enumeration is its
                // local index space. The required streaming path above retains source
                // positions; both receive the cumulative payload offset below.
                if tool_call_chunks.is_empty()
                    && let Ok((parsed, _)) = try_tool_call_parse_basic_json(
                        accumulated_content,
                        &basic_json_cfg,
                        self.tool_definitions.as_deref(),
                    )
                    && !parsed.is_empty()
                {
                    tool_call_chunks.extend(parsed.into_iter().enumerate().map(|(idx, tc)| {
                        ChatCompletionMessageToolCallChunk {
                            custom: None,
                            index: idx as u32,
                            id: Some(tc.id),
                            r#type: Some(FunctionType::Function),
                            function: Some(FunctionCallStream {
                                name: Some(tc.function.name),
                                arguments: Some(tc.function.arguments),
                            }),
                        }
                    }));
                }

                // 3. Named-only fallback: output is just the parameters object
                //    (tool_name is supplied by SingleObject format).
                if tool_call_chunks.is_empty()
                    && let Ok(chunks) = self.parse_tool_choice_json(accumulated_content, format)
                {
                    tool_call_chunks = chunks;
                }

                // 4. Marker-based fallback for backends that did not enforce
                //    guided decoding and emitted the model's native format.
                if tool_call_chunks.is_empty()
                    && self.tool_call_parser.is_some()
                    && let Ok((tool_calls, _)) = try_tool_call_parse_aggregate(
                        accumulated_content,
                        self.tool_call_parser.as_deref(),
                        self.tool_definitions.as_deref(),
                    )
                    .await
                {
                    tool_call_chunks.extend(tool_calls.into_iter().enumerate().map(|(idx, tc)| {
                        ChatCompletionMessageToolCallChunk {
                            custom: None,
                            index: idx as u32,
                            id: Some(tc.id),
                            r#type: Some(FunctionType::Function),
                            function: Some(FunctionCallStream {
                                name: Some(tc.function.name),
                                arguments: Some(tc.function.arguments),
                            }),
                        }
                    }));
                }

                // Named filter: drop any parsed calls whose name doesn't match.
                // Track whether the filter drained a non-empty list so we can
                // suppress the content fallback below — otherwise the raw
                // wrong-tool JSON would leak to the client as assistant text.
                let mut filter_dropped_all = false;
                if let Some(ref required_name) = self.named_tool_name {
                    let pre_filter_len = tool_call_chunks.len();
                    tool_call_chunks.retain(|tc| {
                        tc.function.as_ref().and_then(|f| f.name.as_deref())
                            == Some(required_name.as_str())
                    });
                    if pre_filter_len > 0 && tool_call_chunks.is_empty() {
                        filter_dropped_all = true;
                        tracing::warn!(
                            required = %required_name,
                            "tool_choice=named: parsers emitted no matching tool calls; dropping jail output"
                        );
                    }
                }

                if preserve_source_indices {
                    // The guided required cursor uses source array positions, including
                    // gaps for malformed elements, so completion must keep that space.
                    for chunk in &mut tool_call_chunks {
                        chunk.index += options.tool_call_offset as u32;
                    }
                } else {
                    // Fallback parsers have no streamed source indices to reconcile.
                    // Compact after named filtering to keep the public index contract.
                    for (index, chunk) in tool_call_chunks.iter_mut().enumerate() {
                        chunk.index = (options.tool_call_offset + index) as u32;
                    }
                }

                if !tool_call_chunks.is_empty() {
                    create_choice_stream(
                        choice_index,
                        Some(Role::Assistant),
                        "",
                        Some(tool_call_chunks),
                        base_choice.finish_reason,
                        base_choice.logprobs.clone(),
                    )
                } else if filter_dropped_all {
                    // Named filter rejected every parsed call — do not leak
                    // the wrong-tool JSON back as content.
                    create_choice_stream(
                        choice_index,
                        Some(Role::Assistant),
                        "",
                        None,
                        base_choice.finish_reason,
                        base_choice.logprobs.clone(),
                    )
                } else {
                    // All parsing paths failed — return accumulated content as text.
                    create_choice_stream(
                        choice_index,
                        Some(Role::Assistant),
                        accumulated_content,
                        None,
                        base_choice.finish_reason,
                        base_choice.logprobs.clone(),
                    )
                }
            }
        }
    }

    /// Helper to create a ChatCompletionMessageToolCallChunk
    fn create_tool_call_chunk(
        index: u32,
        name: String,
        arguments: String,
    ) -> ChatCompletionMessageToolCallChunk {
        ChatCompletionMessageToolCallChunk {
            custom: None,
            index,
            id: Some(format!("call-{}", Uuid::new_v4())),
            r#type: Some(FunctionType::Function),
            function: Some(FunctionCallStream {
                name: Some(name),
                arguments: Some(arguments),
            }),
        }
    }

    /// Parse tool_choice JSON output into tool call chunks
    fn parse_tool_choice_json(
        &self,
        json_content: &str,
        format: &ToolChoiceFormat,
    ) -> anyhow::Result<Vec<ChatCompletionMessageToolCallChunk>> {
        let parsed = serde_json::from_str::<serde_json::Value>(json_content)?;

        match format {
            ToolChoiceFormat::SingleObject { tool_name } => {
                // For named tool choice: JSON is the parameters object
                if parsed.is_object()
                    && let Ok(raw) = serde_json::from_str::<Box<RawValue>>(json_content)
                {
                    Ok(vec![Self::create_tool_call_chunk(
                        0,
                        tool_name.clone(),
                        raw.get().to_string(),
                    )])
                } else {
                    Ok(vec![])
                }
            }
            ToolChoiceFormat::ArrayOfTools => {
                // Keep source array positions and raw argument bytes. The cursor
                // uses those same positions, including gaps for malformed entries.
                if parsed.is_array()
                    && let Some(calls) = parse_indexed_calls(json_content, false)?
                {
                    let chunks = calls
                        .into_iter()
                        .map(|(idx, call)| {
                            Self::create_tool_call_chunk(
                                idx as u32,
                                call.function.name,
                                call.function.arguments,
                            )
                        })
                        .collect();
                    Ok(chunks)
                } else {
                    Ok(vec![])
                }
            }
        }
    }

    /// Post-processor that sets finish_reason to ToolCalls when tool calls were emitted
    /// This should be called after apply() to fix the finish_reason for tool call chunks
    fn fix_finish_reason<S>(
        input_stream: S,
        jail_mode: JailMode,
        named_tool_active: bool,
    ) -> impl Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send
    where
        S: Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send + 'static,
    {
        let _ = named_tool_active;
        let _ = &jail_mode;
        stream! {
            tokio::pin!(input_stream);
            let mut has_tool_calls_per_choice: HashMap<u32, bool> = HashMap::new();
            // Choices that already received a finish_reason during the stream — used by
            // the backstop below to avoid synthesizing a duplicate.
            let mut terminated: HashSet<u32> = HashSet::new();
            // Last response, kept (with choices cleared) as a template for a synthesized
            // finish_reason chunk when the stream ended without one.
            let mut template: Option<CreateChatCompletionStreamResponse> = None;
            // Choices for which this post-processor has already emitted a synthetic
            // terminal chunk. Tracking this per choice allows a later tool-call choice
            // to terminate even if an earlier empty-choices chunk emitted nothing.
            let mut synthesized: HashSet<u32> = HashSet::new();

            while let Some(mut response) = input_stream.next().await {
                // Track if any choice emitted tool calls, and which already terminated.
                if let Some(ref data) = response.data {
                    for choice in &data.choices {
                        if choice.delta.tool_calls.is_some() {
                            has_tool_calls_per_choice.insert(choice.index, true);
                        }
                        if choice.finish_reason.is_some() {
                            terminated.insert(choice.index);
                        }
                    }
                    {
                        let mut t = data.clone();
                        t.choices.clear();
                        template = Some(t);
                    }
                }

                // Fix finish_reason based on jail mode and whether tool calls were emitted
                if let Some(ref mut data) = response.data {
                    for choice in &mut data.choices {
                        if let Some(finish) = choice.finish_reason {
                            // Only modify Stop finish reason, preserve Length/ContentFilter
                            if finish == FinishReason::Stop {
                                let has_tool_calls = has_tool_calls_per_choice.get(&choice.index).copied().unwrap_or(false);

                                // OpenAI spec: whenever tool_calls were emitted on this
                                // choice, finish_reason MUST be "tool_calls" — regardless of
                                // whether tool_choice was "auto", "required", or a named
                                // function.
                                match &jail_mode {
                                    JailMode::MarkerBased => {
                                        if has_tool_calls {
                                            choice.finish_reason = Some(FinishReason::ToolCalls);
                                        }
                                    }
                                    JailMode::Immediate { format: _ } => {
                                        if has_tool_calls {
                                            choice.finish_reason = Some(FinishReason::ToolCalls);
                                        }
                                    }
                                }
                            }
                            // Length and ContentFilter are preserved as-is
                        }
                    }
                }

                // OpenAI stream ordering: the terminal finish_reason chunk must precede
                // the usage-only chunk. When a chunk with no choices arrives (the
                // frontend's compliance usage chunk, or any other empty-choices chunk)
                // and tool-call choices are still missing a finish_reason, synthesize
                // their terminal `ToolCalls` chunks *before* yielding this one.
                let is_empty_choices = response
                    .data
                    .as_ref()
                    .is_some_and(|d| d.choices.is_empty());
                if is_empty_choices && let Some(template) = &template {
                    let mut indices: Vec<_> = has_tool_calls_per_choice
                        .iter()
                        .filter_map(|(index, has)| {
                            (*has && !terminated.contains(index) && !synthesized.contains(index))
                                .then_some(*index)
                        })
                        .collect();
                    indices.sort_unstable();
                    for index in indices {
                        yield stream_choice_chunk_from_template(
                            template,
                            index,
                            None,
                            None,
                            Some(FinishReason::ToolCalls),
                        );
                        synthesized.insert(index);
                    }
                }

                yield response;
            }

            // Backstop: the stream ended without a finish_reason AND without an
            // empty-choices/usage chunk to anchor the synthesized terminal chunks
            // before (e.g. the engine dropped the terminal signal and the frontend
            // never emitted a usage chunk). Emit one trailing `ToolCalls` chunk per
            // tool-call choice that never received a finish_reason. Strict OpenAI
            // clients wait for a non-null finish_reason before considering a tool call
            // complete; without this they hang until their client-side timeout.
            if let Some(template) = template {
                let mut indices: Vec<_> = has_tool_calls_per_choice
                    .iter()
                    .filter_map(|(index, has)| {
                        (*has && !terminated.contains(index) && !synthesized.contains(index))
                            .then_some(*index)
                    })
                    .collect();
                indices.sort_unstable();
                for index in indices {
                    yield stream_choice_chunk_from_template(
                        &template,
                        index,
                        None,
                        None,
                        Some(FinishReason::ToolCalls),
                    );
                    synthesized.insert(index);
                }
            }
        }
    }
}

/// Builder for configuring a JailedStream
pub struct JailedStreamBuilder {
    jail_start_sequences: Vec<String>,
    jail_end_sequences: Vec<String>,
    has_custom_end_sequences: bool,
    tool_call_parser: Option<String>,
    /// When set, only tool calls with this name are emitted (enforces tool_choice=named
    /// when a tool_call_parser is active and the parser-aware MarkerBased path is used).
    named_tool_name: Option<String>,
    tool_definitions: Option<Vec<crate::tool_calling::ToolDefinition>>,
    emission_mode: EmissionMode,
    jail_mode: JailMode,
    guided_streaming: bool,
    reasoning_parser: Option<String>,
}

impl JailedStreamBuilder {
    /// Create a new builder with default settings
    pub fn new() -> Self {
        Self {
            jail_start_sequences: Vec::new(),
            jail_end_sequences: Vec::new(),
            has_custom_end_sequences: false,
            guided_streaming: false,
            tool_call_parser: None,
            named_tool_name: None,
            tool_definitions: None,
            emission_mode: EmissionMode::default(),
            jail_mode: JailMode::MarkerBased,
            reasoning_parser: None,
        }
    }

    /// Add a sequence that triggers jailing when detected
    pub fn jail_start_sequence(mut self, sequence: impl Into<String>) -> Self {
        self.jail_start_sequences.push(sequence.into());
        self
    }

    /// Add multiple sequences that trigger jailing when detected
    pub fn jail_start_sequences(
        mut self,
        sequences: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        self.jail_start_sequences
            .extend(sequences.into_iter().map(Into::into));
        self
    }

    /// Add a sequence that ends jailing when detected
    pub fn jail_end_sequence(mut self, sequence: impl Into<String>) -> Self {
        self.has_custom_end_sequences = true;
        self.jail_end_sequences.push(sequence.into());
        self
    }

    /// Add multiple sequences that end jailing when detected
    pub fn jail_end_sequences(
        mut self,
        sequences: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        self.has_custom_end_sequences = true;
        self.jail_end_sequences
            .extend(sequences.into_iter().map(Into::into));
        self
    }

    /// Set the tool call parser to use for detection and parsing
    pub fn tool_call_parser(mut self, parser: impl Into<String>) -> Self {
        self.tool_call_parser = Some(parser.into());
        self
    }

    /// Name the request's reasoning parser.
    ///
    /// The jail does not parse reasoning; the name only selects parser-pair
    /// behavior. Today that is the Nemotron V3 tool-only-turn rule (#406): with
    /// `qwen3_coder` and `nemotron_v3` (or `nemotron3`, any case), whitespace-only
    /// content is dropped from a turn that completed a tool call, showed no visible
    /// text, and finished with `stop` or `tool_calls`. On any other finish it is
    /// kept, though it may arrive in a later chunk than it was generated in; its
    /// logprobs stay on their chunk. For every other pair the output is unchanged.
    pub fn reasoning_parser(mut self, parser: impl Into<String>) -> Self {
        self.reasoning_parser = Some(parser.into());
        self
    }

    /// Constrain parsed output to a single named tool (for tool_choice=named + parser path).
    /// When set, tool calls emitted by the parser that don't match `tool_name` are silently
    /// filtered out, enforcing the named-tool contract even when the model emits the wrong tool.
    pub fn named_tool_filter(mut self, tool_name: impl Into<String>) -> Self {
        self.named_tool_name = Some(tool_name.into());
        self
    }

    /// Set the tool definitions for runtime validation and parsing
    pub fn tool_definitions(mut self, tools: Vec<crate::tool_calling::ToolDefinition>) -> Self {
        self.tool_definitions = Some(tools);
        self
    }

    /// Set the emission mode for handling multiple choices
    pub fn emission_mode(mut self, mode: EmissionMode) -> Self {
        self.emission_mode = mode;
        self
    }

    /// Enable single choice per chunk emission for OpenAI compatibility
    pub fn single_choice_per_chunk(mut self) -> Self {
        self.emission_mode = EmissionMode::SingleChoicePerChunk;
        self
    }

    /// Enable packed emission mode (multiple choices per chunk)
    pub fn packed_emission(mut self) -> Self {
        self.emission_mode = EmissionMode::Packed;
        self
    }

    /// Enable immediate jail mode for tool_choice=named
    pub fn tool_choice_named(mut self, tool_name: String) -> Self {
        self.jail_mode = JailMode::Immediate {
            format: ToolChoiceFormat::SingleObject { tool_name },
        };
        self
    }

    /// Release guided tool calls incrementally instead of buffering to the closing brace.
    ///
    /// Only meaningful with `tool_choice_required` / `tool_choice_named`, where guided
    /// decoding already fixed the payload's shape. Off by default because it changes
    /// the emission shape: a single terminal tool-call delta becomes a name delta
    /// followed by argument fragments.
    pub fn guided_streaming(mut self, enabled: bool) -> Self {
        self.guided_streaming = enabled;
        self
    }

    /// Enable immediate jail mode for tool_choice=required.
    pub fn tool_choice_required(mut self) -> Self {
        self.jail_mode = JailMode::Immediate {
            format: ToolChoiceFormat::ArrayOfTools,
        };
        self
    }

    /// Build the configured JailedStream
    pub fn build(mut self) -> JailedStream {
        let mut parser_config = None;

        // Auto-populate jail sequences from parser config if not manually configured
        if let Some(ref parser_name) = self.tool_call_parser {
            let parser_map = get_tool_parser_map();
            if let Some(config) = parser_map.get(parser_name.as_str()) {
                parser_config = Some(&config.parser_config);
                // Auto-populate start sequences if none configured
                if self.jail_start_sequences.is_empty() {
                    self.jail_start_sequences = config.parser_config.tool_call_start_tokens();
                }

                // Auto-populate end sequences if none configured
                if self.jail_end_sequences.is_empty() {
                    self.jail_end_sequences = config
                        .parser_config
                        .tool_call_end_tokens()
                        .iter()
                        .filter(|&s| !s.is_empty())
                        .cloned()
                        .collect();
                }
            }
        }

        let holds_blank_content = holds_blank_tool_only_content(
            self.tool_call_parser.as_deref(),
            self.reasoning_parser.as_deref(),
        );

        let completion_strategy = if self.has_custom_end_sequences {
            CompletionStrategy::EndMarker
        } else {
            match parser_config {
                Some(ParserConfig::Json(config)) => match &config.parser_type {
                    JsonParserType::Basic => CompletionStrategy::JsonBoundary {
                        start_tokens: config.tool_call_start_tokens.clone(),
                    },
                    JsonParserType::DeepseekV3 | JsonParserType::DeepseekV31 => {
                        CompletionStrategy::ParserDriven
                    }
                },
                Some(ParserConfig::Pythonic | ParserConfig::Typescript) => {
                    CompletionStrategy::ParserDriven
                }
                Some(ParserConfig::Xml(config)) if config.backoff_when_no_wrapper => {
                    CompletionStrategy::ParserDriven
                }
                // A K3 call-close can occur inside an outer tools section. Let
                // the parser decide whether that closes a bare call or whether
                // the jail must remain held until the tools-close marker.
                Some(ParserConfig::KimiK3(_)) => CompletionStrategy::ParserDriven,
                _ => CompletionStrategy::EndMarker,
            }
        };

        let terminal_marker_policy = parser_config
            .map(ParserConfig::terminal_marker_policy)
            .unwrap_or_default();

        // Collect all possible marker patterns for the MarkerMatcher
        let mut all_patterns = Vec::new();

        // Add configured start sequences (now auto-populated if needed)
        all_patterns.extend(self.jail_start_sequences.clone());

        // Add patterns from tool call parser if configured (for redundancy)
        if let Some(ref parser_name) = self.tool_call_parser {
            let parser_map = get_tool_parser_map();
            if let Some(config) = parser_map.get(parser_name.as_str()) {
                // Add start tokens from the parser config
                all_patterns.extend(config.parser_config.tool_call_start_tokens());
                if parser_name == "inkling" {
                    // Catch an orphan `<|end_message|>` even though it is not a
                    // tool-call opener. Otherwise a split close token bypasses
                    // the jail and leaks as normal content. The Inkling parser
                    // strips the parser-owned token when the stream finalizes.
                    all_patterns.extend(config.parser_config.tool_call_end_tokens());
                }
                if let ParserConfig::Glm47(glm_config) = &config.parser_config
                    && let Some(tools) = self.tool_definitions.as_ref()
                {
                    for tool in tools {
                        if !tool.name.is_empty() {
                            all_patterns.push(format!("{}{}", tool.name, glm_config.arg_key_start));
                        }
                    }
                }
            }
        }

        // Add common tool call markers to ensure we detect all formats
        // Only include these when a specific parser is NOT configured,
        // to avoid unexpected false positives for explicit formats
        if self.tool_call_parser.is_none() {
            let common_markers = vec![
                "<TOOLCALL>".to_string(),     // nemotron_deci format
                "<tool_call>".to_string(),    // hermes format
                "[TOOL_CALLS]".to_string(),   // mistral format
                "<|python_tag|>".to_string(), // llama3_json format
                "functools[".to_string(),     // phi4 format
                // Add JSON start patterns for Mistral-style tool calls
                "[{".to_string(),
                "{".to_string(),
                // Note: Harmony parser uses JSON patterns, covered by "{" above
            ];
            for marker in common_markers {
                if !all_patterns.contains(&marker) {
                    all_patterns.push(marker);
                }
            }
        }

        // Create the marker matcher (fallback to empty patterns if none configured)
        let mut marker_matcher = if all_patterns.is_empty() {
            // If no patterns, create a dummy matcher that never matches
            MarkerMatcher::new(vec!["__NEVER_MATCH__".to_string()])
                .expect("Failed to create dummy MarkerMatcher")
        } else {
            tracing::debug!("Creating MarkerMatcher with patterns: {:?}", all_patterns);
            MarkerMatcher::new(all_patterns)
                .expect("Failed to create MarkerMatcher with configured patterns")
        };
        marker_matcher.protect_code_examples = matches!(
            parser_config, Some(ParserConfig::Xml(config)) if config.protect_code_examples
        );

        JailedStream {
            jail_start_sequences: self.jail_start_sequences,
            jail_end_sequences: self.jail_end_sequences,
            completion_strategy,
            terminal_marker_policy,
            tool_call_parser: self.tool_call_parser,
            named_tool_name: self.named_tool_name,
            tool_definitions: self.tool_definitions,
            emission_mode: self.emission_mode,
            marker_matcher,
            jail_mode: self.jail_mode,
            holds_blank_content,
            guided_streaming: self.guided_streaming,
        }
    }
}

impl Default for JailedStreamBuilder {
    fn default() -> Self {
        Self::new()
    }
}

/// Build and apply a [`JailedStream`] from an OpenAI `tool_choice` option.
///
/// This is the single mapping from `(parser, tool_choice, tools)` to a
/// configured jail, shared by the frontend preprocessor and the conformance
/// harness so both drive the jail identically. It moved here with the jail
/// (previously `OpenAIPreprocessor::apply_tool_calling_jail` in dynamo
/// `lib/llm`) so there is one definition, not a copy per caller.
pub fn apply_tool_calling_jail<S>(
    tool_call_parser: Option<String>,
    tool_choice: Option<dynamo_protocols::types::ChatCompletionToolChoiceOption>,
    tool_definitions: Option<Vec<crate::tool_calling::ToolDefinition>>,
    uses_tool_call_structural_tag: bool,
    stream: S,
) -> impl Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send
where
    S: Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send + 'static,
{
    apply_tool_calling_jail_configured(
        tool_call_parser,
        tool_choice,
        tool_definitions,
        uses_tool_call_structural_tag,
        false,
        None,
        stream,
    )
}

/// Like [`apply_tool_calling_jail`], but able to release guided tool calls as they
/// arrive instead of buffering to the payload's closing brace.
///
/// Separate entry point so the existing signature keeps working for published
/// consumers: incremental release changes the emission SHAPE (one terminal tool-call
/// delta becomes a name delta followed by argument fragments), so a caller opts in.
pub fn apply_tool_calling_jail_with_guided_streaming<S>(
    tool_call_parser: Option<String>,
    tool_choice: Option<dynamo_protocols::types::ChatCompletionToolChoiceOption>,
    tool_definitions: Option<Vec<crate::tool_calling::ToolDefinition>>,
    uses_tool_call_structural_tag: bool,
    stream: S,
) -> impl Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send
where
    S: Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send + 'static,
{
    apply_tool_calling_jail_configured(
        tool_call_parser,
        tool_choice,
        tool_definitions,
        uses_tool_call_structural_tag,
        true,
        None,
        stream,
    )
}

/// Like [`apply_tool_calling_jail`], but also told the request's reasoning parser,
/// with `guided_streaming` as in [`apply_tool_calling_jail_with_guided_streaming`].
///
/// The reasoning parser selects parser-pair behavior the tool parser name alone
/// cannot: with `qwen3_coder` and `nemotron_v3`, a turn that only calls tools
/// streams no whitespace-only content (#406). See
/// [`JailedStreamBuilder::reasoning_parser`]. Every other pair matches
/// [`apply_tool_calling_jail`] exactly. A separate entry point so existing
/// callers keep their output.
pub fn apply_tool_calling_jail_with_reasoning_parser<S>(
    tool_call_parser: Option<String>,
    reasoning_parser: Option<String>,
    tool_choice: Option<dynamo_protocols::types::ChatCompletionToolChoiceOption>,
    tool_definitions: Option<Vec<crate::tool_calling::ToolDefinition>>,
    uses_tool_call_structural_tag: bool,
    guided_streaming: bool,
    stream: S,
) -> impl Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send
where
    S: Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send + 'static,
{
    apply_tool_calling_jail_configured(
        tool_call_parser,
        tool_choice,
        tool_definitions,
        uses_tool_call_structural_tag,
        guided_streaming,
        reasoning_parser,
        stream,
    )
}

fn apply_tool_calling_jail_configured<S>(
    tool_call_parser: Option<String>,
    tool_choice: Option<dynamo_protocols::types::ChatCompletionToolChoiceOption>,
    tool_definitions: Option<Vec<crate::tool_calling::ToolDefinition>>,
    uses_tool_call_structural_tag: bool,
    guided_streaming: bool,
    reasoning_parser: Option<String>,
    stream: S,
) -> impl Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send
where
    S: Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send + 'static,
{
    use dynamo_protocols::types::ChatCompletionToolChoiceOption;

    let mut builder = JailedStream::builder().guided_streaming(guided_streaming);
    if let Some(reasoning_parser) = reasoning_parser {
        builder = builder.reasoning_parser(reasoning_parser);
    }

    let uses_native_forced_format = tool_call_parser
        .as_deref()
        .is_some_and(|parser| matches!(parser, "kimi_k3" | "kimi-k3"));

    // Set tool definitions if provided
    if let Some(tool_definitions) = tool_definitions
        && !tool_definitions.is_empty()
    {
        builder = builder.tool_definitions(tool_definitions);
    }

    // A named tool choice is an API constraint, regardless of which parsing
    // path handles the model output. Drop calls to any other tool.
    if let Some(ChatCompletionToolChoiceOption::Named(named)) = tool_choice.as_ref() {
        builder = builder.named_tool_filter(named.function.name.clone());
    }

    // When structural_tag is active, the model output is already constrained by
    // guided decoding into a model-specific format. Always use the marker-based
    // parser to extract tool calls from that format.
    if uses_tool_call_structural_tag {
        if let Some(parser) = tool_call_parser {
            builder = builder.tool_call_parser(parser);
        }
    } else if uses_native_forced_format {
        // K3's `tool_choice=required` is enforced by an XTML instruction in
        // the prompt, not by generic JSON guided decoding. Keep all choices on
        // the native marker-based parser so `<|open|>tools<|sep|>` remains the
        // expected wire format.
        if let Some(parser) = tool_call_parser {
            builder = builder.tool_call_parser(parser);
        }
    } else {
        // Configure jail based on tool_choice
        //
        // For tool_choice=required or named we mirror SGLang / vLLM: assume the
        // backend applied guided decoding and emit a bare JSON shape, so parse
        // via the JSON array parser (base_json_parser) rather than the model's
        // native-format parser. If a parser is also configured we still carry
        // it so the Immediate branch can fall back to marker-based parsing for
        // backends that do not honor guided decoding (e.g. XML-native models
        // like qwen3_coder).
        match tool_choice {
            Some(ChatCompletionToolChoiceOption::Named(named)) => {
                builder = builder.tool_choice_named(named.function.name.clone());
                if let Some(parser) = tool_call_parser {
                    builder = builder.tool_call_parser(parser);
                }
            }
            Some(ChatCompletionToolChoiceOption::Required) => {
                builder = builder.tool_choice_required();
                if let Some(parser) = tool_call_parser {
                    builder = builder.tool_call_parser(parser);
                }
            }
            Some(ChatCompletionToolChoiceOption::Auto)
            | Some(ChatCompletionToolChoiceOption::None)
            | None => {
                // Traditional marker-based jail for auto/none/unspecified
                if let Some(parser) = tool_call_parser {
                    builder = builder.tool_call_parser(parser);
                }
            }
        }
    }

    let jail = builder.build();
    jail.apply_with_finish_reason(stream)
}

#[cfg(test)]
mod tests {
    #[test]
    fn minimax_completion_keeps_incremental_parameter_progress() {
        let mut progress = super::MinimaxCompletionProgress::default();
        let markers = vec!["</invoke>".to_string()];
        let mut text = "<invoke name=\"echo\"><parameter name=\"text\">".to_string();
        for _ in 0..4096 {
            text.push_str("</invoke>");
            assert_eq!(progress.end_marker(&text, &markers), None);
            assert!(text.len() - progress.cursor <= "</parameter>".len());
        }
        for ch in "</parameter></invoke>".chars() {
            text.push(ch);
            let found = progress.end_marker(&text, &markers);
            assert_eq!(
                found,
                text.ends_with("</parameter></invoke>")
                    .then_some(text.len())
            );
        }
    }

    use super::*;
    use futures::stream;

    /// Helper: build a single-choice stream chunk with text content
    #[allow(deprecated)]
    fn text_chunk(text: &str) -> Annotated<CreateChatCompletionStreamResponse> {
        let choice = ChatChoiceStream {
            index: 0,
            delta: ChatCompletionStreamResponseDelta {
                role: Some(Role::Assistant),
                content: Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(
                    text.to_string(),
                )),
                tool_calls: None,
                function_call: None,
                refusal: None,
                reasoning_content: None,
            },
            finish_reason: None,
            logprobs: None,
            token_ids: None,
        };

        Annotated {
            data: Some(CreateChatCompletionStreamResponse {
                id: "id-42".to_string(),
                object: "chat.completion.chunk".to_string(),
                created: 0,
                model: "test-model".to_string(),
                choices: vec![choice],
                usage: None,
                service_tier: None,
                system_fingerprint: None,
            }),
            id: None,
            event: None,
            comment: None,
            error: None,
        }
    }

    /// Helper: build the post-reasoning-parser shape observed in the live
    /// stream-interval regression: K3 XTML was classified as reasoning and
    /// `content` was cleared before the jail saw the choice.
    #[allow(deprecated)]
    fn reasoning_chunk(reasoning: &str) -> Annotated<CreateChatCompletionStreamResponse> {
        let mut chunk = text_chunk("");
        let choice = &mut chunk.data.as_mut().expect("reasoning response").choices[0];
        choice.delta.content = None;
        choice.delta.reasoning_content = Some(reasoning.to_string());
        choice.delta.role.get_or_insert(Role::Assistant);
        chunk
    }

    /// Collect all emitted tool calls from the jailed stream output
    fn collect_tool_calls(
        responses: &[Annotated<CreateChatCompletionStreamResponse>],
    ) -> Vec<(String, String)> {
        let mut tool_calls = Vec::new();
        for resp in responses {
            if let Some(ref data) = resp.data {
                for choice in &data.choices {
                    if let Some(ref tcs) = choice.delta.tool_calls {
                        for tc in tcs {
                            if let Some(ref func) = tc.function {
                                let name = func.name.clone().unwrap_or_default();
                                let args = func.arguments.clone().unwrap_or_default();
                                tool_calls.push((name, args));
                            }
                        }
                    }
                }
            }
        }
        tool_calls
    }

    fn named_choice(name: &str) -> dynamo_protocols::types::ChatCompletionToolChoiceOption {
        dynamo_protocols::types::ChatCompletionToolChoiceOption::Named(
            dynamo_protocols::types::ChatCompletionNamedToolChoice {
                r#type: dynamo_protocols::types::ChatCompletionToolType::Function,
                function: dynamo_protocols::types::FunctionName {
                    name: name.to_string(),
                },
            },
        )
    }

    fn kimi_k3_tool_call(name: &str) -> String {
        format!(
            "<|open|>tools<|sep|>\
             <|open|>call tool=\"{name}\" index=\"1\"<|sep|>\
             <|open|>argument key=\"city\" type=\"string\"<|sep|>Berlin\
             <|close|>argument<|sep|>\
             <|close|>call<|sep|>\
             <|close|>tools<|sep|>"
        )
    }

    async fn apply_named_kimi_k3(
        tool_name: &str,
        uses_tool_call_structural_tag: bool,
    ) -> Vec<(String, String)> {
        let payload = kimi_k3_tool_call(tool_name);
        let split = payload.len() / 2;
        let chunks = vec![text_chunk(&payload[..split]), text_chunk(&payload[split..])];
        let responses: Vec<_> = apply_tool_calling_jail(
            Some("kimi_k3".to_string()),
            Some(named_choice("get_weather")),
            None,
            uses_tool_call_structural_tag,
            stream::iter(chunks),
        )
        .collect()
        .await;
        collect_tool_calls(&responses)
    }

    #[tokio::test]
    async fn kimi_k3_streamed_turns_do_not_reuse_tool_ids() {
        let payload = kimi_k3_tool_call("Bash");
        let mut turn_ids = Vec::new();
        for _ in 0..2 {
            let chunks: Vec<_> = payload
                .chars()
                .map(|ch| text_chunk(&ch.to_string()))
                .collect();
            let responses: Vec<_> = apply_tool_calling_jail(
                Some("kimi_k3".to_string()),
                None,
                None,
                false,
                stream::iter(chunks),
            )
            .collect()
            .await;
            let calls = collect_tool_calls(&responses);
            assert_eq!(
                calls,
                vec![("Bash".to_string(), r#"{"city":"Berlin"}"#.to_string())]
            );
            let ids: Vec<_> = responses
                .iter()
                .filter_map(|response| response.data.as_ref())
                .flat_map(|response| &response.choices)
                .filter_map(|choice| choice.delta.tool_calls.as_ref())
                .flatten()
                .filter_map(|call| call.id.clone())
                .collect();
            assert_eq!(ids.len(), 1, "a streamed call emits its ID once");
            turn_ids.push(ids[0].clone());
        }
        assert_ne!(turn_ids[0], turn_ids[1]);
    }

    #[tokio::test]
    async fn named_kimi_k3_structural_tag_path_keeps_matching_tool() {
        let calls = apply_named_kimi_k3("get_weather", true).await;

        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "get_weather");
        assert_eq!(calls[0].1, r#"{"city":"Berlin"}"#);
    }

    #[tokio::test]
    async fn named_kimi_k3_structural_tag_path_filters_wrong_tool() {
        let calls = apply_named_kimi_k3("search", true).await;

        assert!(
            calls.is_empty(),
            "a backend-emitted tool that violates named tool_choice must be dropped"
        );
    }

    #[tokio::test]
    async fn named_kimi_k3_native_path_keeps_matching_tool() {
        let calls = apply_named_kimi_k3("get_weather", false).await;

        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "get_weather");
        assert_eq!(calls[0].1, r#"{"city":"Berlin"}"#);
    }

    #[tokio::test]
    async fn named_kimi_k3_native_path_filters_wrong_tool() {
        let calls = apply_named_kimi_k3("search", false).await;

        assert!(
            calls.is_empty(),
            "a native K3 call that violates named tool_choice must be dropped"
        );
    }

    /// Collect all emitted text content from the jailed stream output
    fn collect_text_content(responses: &[Annotated<CreateChatCompletionStreamResponse>]) -> String {
        responses
            .iter()
            .flat_map(|r| r.data.iter())
            .flat_map(|d| d.choices.iter())
            .filter_map(|c| {
                if let Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(t)) =
                    &c.delta.content
                {
                    Some(t.as_str())
                } else {
                    None
                }
            })
            .collect()
    }

    /// Simulate the backend's final stream chunk.
    ///
    /// It has no text. It tells the jail to flush any buffered K3 data and
    /// preserve the final stop reason.
    fn terminal_chunk() -> Annotated<CreateChatCompletionStreamResponse> {
        let mut chunk = text_chunk("");
        let choice = &mut chunk.data.as_mut().expect("terminal response").choices[0];
        choice.delta.role = None;
        choice.delta.content = None;
        choice.finish_reason = Some(FinishReason::Stop);
        chunk
    }

    async fn apply_kimi_k3(
        mut chunks: Vec<Annotated<CreateChatCompletionStreamResponse>>,
    ) -> Vec<Annotated<CreateChatCompletionStreamResponse>> {
        chunks.push(terminal_chunk());
        apply_tool_calling_jail(
            Some("kimi_k3".to_string()),
            None,
            None,
            false,
            stream::iter(chunks),
        )
        .collect()
        .await
    }

    #[tokio::test]
    async fn kimi_k3_recovers_response_channel_misclassified_as_reasoning() {
        let leaked = concat!(
            "The user requested an exact integer.",
            "<|open|>response<|sep|>",
            "323",
            "<|close|>response<|sep|>",
            "<|close|>message<|sep|>",
            "<|end_of_msg|>"
        );

        let responses = apply_kimi_k3(vec![reasoning_chunk(leaked)]).await;
        let choices: Vec<_> = responses
            .iter()
            .flat_map(|response| response.data.iter())
            .flat_map(|response| response.choices.iter())
            .collect();

        assert_eq!(collect_text_content(&responses), "323");
        assert_eq!(
            choices
                .iter()
                .filter_map(|choice| choice.delta.reasoning_content.as_deref())
                .collect::<Vec<_>>(),
            vec!["The user requested an exact integer."]
        );
        assert!(choices.iter().all(|choice| {
            choice
                .delta
                .reasoning_content
                .as_deref()
                .is_none_or(|reasoning| !reasoning.contains("<|"))
        }));
    }

    #[tokio::test]
    async fn kimi_k3_reasoning_handoff_keeps_quoted_call_opener_structural() {
        let cases = [
            (
                "The literal \"<|open|>call",
                format!(
                    "\" marker is part of the explanation.{}",
                    kimi_k3_tool_call("echo")
                ),
                "The literal \"",
                "",
                vec![("echo".to_string(), r#"{"city":"Berlin"}"#.to_string())],
            ),
            (
                "The literal 'doesn't ",
                "<|open|>call marker' stays quoted.".to_string(),
                "The literal 'doesn't ",
                "",
                vec![],
            ),
            (
                "The syntax example follows.",
                "To show syntax, print `<|open|>call` as written.".to_string(),
                "The syntax example follows.",
                "To show syntax, print `",
                vec![],
            ),
        ];
        for (reasoning, continuation, expected_reasoning, expected_content, expected_calls) in cases
        {
            let one_char_chunks = continuation
                .char_indices()
                .map(|(start, ch)| &continuation[start..start + ch.len_utf8()])
                .collect();
            let split_chunks = continuation
                .char_indices()
                .skip(1)
                .map(|(split, _)| vec![&continuation[..split], &continuation[split..]]);
            for (index, chunks) in [vec![continuation.as_str()], one_char_chunks]
                .into_iter()
                .chain(split_chunks)
                .enumerate()
            {
                let chunks = std::iter::once(reasoning_chunk(reasoning))
                    .chain(chunks.into_iter().map(text_chunk))
                    .collect();
                let responses = apply_kimi_k3(chunks).await;
                let choices: Vec<_> = responses
                    .iter()
                    .flat_map(|response| response.data.iter())
                    .flat_map(|response| response.choices.iter())
                    .collect();

                assert_eq!(
                    collect_text_content(&responses),
                    expected_content,
                    "chunking {index}"
                );
                assert_eq!(
                    collect_tool_calls(&responses),
                    expected_calls,
                    "chunking {index}"
                );
                assert_eq!(
                    choices
                        .iter()
                        .filter_map(|choice| choice.delta.reasoning_content.as_deref())
                        .collect::<String>(),
                    expected_reasoning,
                    "chunking {index}"
                );
            }
        }
    }

    #[tokio::test]
    async fn kimi_k3_recovers_tool_channel_misclassified_as_reasoning() {
        let leaked = concat!(
            "Use the calculator.",
            "<|open|>tools<|sep|>",
            "<|open|>call tool=\"calc\" index=\"1\"<|sep|>",
            "<|open|>argument key=\"x\" type=\"number\"<|sep|>323",
            "<|close|>argument<|sep|>",
            "<|close|>call<|sep|>",
            "<|close|>tools<|sep|>",
            "<|close|>message<|sep|>",
            "<|end_of_msg|>"
        );

        let responses = apply_kimi_k3(vec![reasoning_chunk(leaked)]).await;
        let choices: Vec<_> = responses
            .iter()
            .flat_map(|response| response.data.iter())
            .flat_map(|response| response.choices.iter())
            .collect();

        assert_eq!(
            collect_tool_calls(&responses),
            vec![("calc".to_string(), r#"{"x":323}"#.to_string())]
        );
        assert_eq!(collect_text_content(&responses), "");
        assert_eq!(
            choices
                .iter()
                .filter_map(|choice| choice.delta.reasoning_content.as_deref())
                .collect::<Vec<_>>(),
            vec!["Use the calculator."]
        );
    }

    #[tokio::test]
    async fn kimi_k3_recovers_marker_from_reasoning_and_body_from_content() {
        let mut chunk = text_chunk(concat!(
            "323",
            "<|close|>response<|sep|>",
            "<|close|>message<|sep|>",
            "<|end_of_msg|>"
        ));
        chunk.data.as_mut().expect("response").choices[0]
            .delta
            .reasoning_content =
            Some("The user requested an exact integer.<|open|>response<|sep|>".to_string());

        let responses = apply_kimi_k3(vec![chunk]).await;

        assert_eq!(collect_text_content(&responses), "323");
        assert!(collect_tool_calls(&responses).is_empty());
    }

    #[tokio::test]
    async fn kimi_k3_does_not_reclassify_non_reserved_angle_pipe_reasoning() {
        let expected = "literal <|example|> value";
        let responses = apply_kimi_k3(vec![reasoning_chunk(expected)]).await;

        assert_eq!(collect_text_content(&responses), "");
        assert_eq!(
            responses
                .iter()
                .flat_map(|response| response.data.iter())
                .flat_map(|response| response.choices.iter())
                .filter_map(|choice| choice.delta.reasoning_content.as_deref())
                .collect::<String>(),
            expected
        );
    }

    #[tokio::test]
    async fn non_k3_jail_does_not_reclassify_k3_reasoning_handoff() {
        let expected = "reasoning<|open|>response<|sep|>323<|close|>response<|sep|>";
        let responses: Vec<_> = apply_tool_calling_jail(
            Some("hermes".to_string()),
            None,
            None,
            false,
            stream::iter(vec![reasoning_chunk(expected), terminal_chunk()]),
        )
        .collect()
        .await;

        assert_eq!(collect_text_content(&responses), "");
        assert_eq!(
            responses
                .iter()
                .flat_map(|response| response.data.iter())
                .flat_map(|response| response.choices.iter())
                .filter_map(|choice| choice.delta.reasoning_content.as_deref())
                .collect::<String>(),
            expected
        );
    }

    #[tokio::test]
    async fn kimi_k3_live_coalesced_reasoning_and_response_are_separate_events() {
        let coalesced = concat!(
            "<|open|>response<|sep|>",
            "42",
            "<|close|>response<|sep|>",
            "<|close|>message<|sep|>",
            "<|end_of_msg|>"
        );
        let mut chunk = text_chunk(coalesced);
        chunk.data.as_mut().expect("response").choices[0]
            .delta
            .reasoning_content = Some("Final exactly 42.".to_string());

        let responses = apply_kimi_k3(vec![chunk]).await;
        let choices: Vec<_> = responses
            .iter()
            .flat_map(|response| response.data.iter())
            .flat_map(|response| response.choices.iter())
            .collect();

        assert_eq!(collect_text_content(&responses), "42");
        assert!(collect_tool_calls(&responses).is_empty());
        assert_eq!(
            choices
                .iter()
                .filter_map(|choice| choice.delta.reasoning_content.as_deref())
                .collect::<Vec<_>>(),
            vec!["Final exactly 42."]
        );
        assert!(choices.iter().all(|choice| {
            choice.delta.reasoning_content.is_none()
                || choice.delta.content.is_none()
                    && choice.delta.tool_calls.as_ref().is_none_or(Vec::is_empty)
        }));
    }

    #[tokio::test]
    async fn kimi_k3_live_coalesced_reasoning_and_parallel_calls_are_separate_events() {
        let coalesced = concat!(
            "<|open|>tools<|sep|>",
            "<|open|>call tool=\"fetch_url\" index=\"1\"<|sep|>",
            "<|open|>argument key=\"url\" type=\"string\"<|sep|>https://a.example/x",
            "<|close|>argument<|sep|><|close|>call<|sep|>",
            "<|open|>call tool=\"fetch_url\" index=\"2\"<|sep|>",
            "<|open|>argument key=\"url\" type=\"string\"<|sep|>https://b.example/y",
            "<|close|>argument<|sep|><|close|>call<|sep|>",
            "<|close|>tools<|sep|>",
            "<|close|>message<|sep|><|end_of_msg|>"
        );
        let mut chunk = text_chunk(coalesced);
        chunk.data.as_mut().expect("response").choices[0]
            .delta
            .reasoning_content = Some("Fetch both URLs.".to_string());

        let responses = apply_kimi_k3(vec![chunk]).await;
        let choices: Vec<_> = responses
            .iter()
            .flat_map(|response| response.data.iter())
            .flat_map(|response| response.choices.iter())
            .collect();

        assert_eq!(
            collect_tool_calls(&responses),
            vec![
                (
                    "fetch_url".to_string(),
                    r#"{"url":"https://a.example/x"}"#.to_string()
                ),
                (
                    "fetch_url".to_string(),
                    r#"{"url":"https://b.example/y"}"#.to_string()
                )
            ]
        );
        assert_eq!(collect_text_content(&responses), "");
        assert_eq!(
            choices
                .iter()
                .filter_map(|choice| choice.delta.reasoning_content.as_deref())
                .collect::<Vec<_>>(),
            vec!["Fetch both URLs."]
        );
        assert!(choices.iter().all(|choice| {
            choice.delta.reasoning_content.is_none()
                || choice.delta.tool_calls.as_ref().is_none_or(Vec::is_empty)
        }));
    }

    #[tokio::test]
    async fn kimi_k3_response_jail_is_independent_of_backend_chunk_boundaries() {
        let completion = concat!(
            "<|open|>response<|sep|>",
            "42",
            "<|close|>response<|sep|>",
            "<|close|>message<|sep|>",
            "<|end_of_msg|>"
        );

        for (split, _) in completion
            .char_indices()
            .skip(1)
            .chain(std::iter::once((completion.len(), '\0')))
        {
            let responses = apply_kimi_k3(vec![
                text_chunk(&completion[..split]),
                text_chunk(&completion[split..]),
            ])
            .await;
            assert_eq!(
                collect_text_content(&responses),
                "42",
                "split at byte {split} leaked XTML"
            );
            assert!(collect_tool_calls(&responses).is_empty());
        }
    }

    #[tokio::test]
    async fn kimi_k3_spaced_tool_jail_is_independent_of_backend_chunk_boundaries() {
        let completion = concat!(
            "<|open|> tools <|sep|>",
            "<|open|> call tool=\"calc\" index=\"1\" <|sep|>",
            "<|open|> argument key=\"x\" type=\"number\" <|sep|>5",
            "<|close|> argument <|sep|><|close|> call <|sep|>",
            "<|close|> tools <|sep|>",
            "<|close|> message <|sep|><|end_of_msg|>"
        );

        for (split, _) in completion
            .char_indices()
            .skip(1)
            .chain(std::iter::once((completion.len(), '\0')))
        {
            let responses = apply_kimi_k3(vec![
                text_chunk(&completion[..split]),
                text_chunk(&completion[split..]),
            ])
            .await;
            assert_eq!(
                collect_text_content(&responses),
                "",
                "split at byte {split}"
            );
            assert_eq!(
                collect_tool_calls(&responses),
                vec![("calc".to_string(), r#"{"x":5}"#.to_string())],
                "split at byte {split}"
            );
        }
    }

    #[tokio::test]
    async fn kimi_k3_preserves_non_reserved_angle_pipe_literal() {
        let expected = "literal <|example|> value";
        let responses = apply_kimi_k3(vec![text_chunk(expected)]).await;

        assert_eq!(collect_text_content(&responses), expected);
        assert!(collect_tool_calls(&responses).is_empty());
    }

    #[tokio::test]
    async fn kimi_k3_abrupt_eof_preserves_incomplete_boundary_prefix() {
        let expected = "answer<|clo";
        let responses: Vec<_> = apply_tool_calling_jail(
            Some("kimi_k3".to_string()),
            None,
            None,
            false,
            stream::iter(vec![text_chunk(expected)]),
        )
        .collect()
        .await;

        assert_eq!(collect_text_content(&responses), expected);
        assert!(collect_tool_calls(&responses).is_empty());
    }

    #[rstest::rstest]
    #[case::truncated_marker(vec!["answer", "<stop>", "end"], FinishReason::Length, "answer")]
    #[case::short_prefix(vec!["answer", "<st"], FinishReason::Length, "answer<st")]
    #[case::orphan_suffix(vec!["answer", "done", "<end>"], FinishReason::Length, "answer")]
    #[case::unicode_suffix(vec!["answer", "終", "了", "<end>"], FinishReason::Length, "answer")]
    #[case::partial_suffix(vec!["answer", "終"], FinishReason::Length, "answer終")]
    #[case::normal_stop(vec!["answer", "done<end>"], FinishReason::Stop, "answerdone<end>")]
    #[tokio::test]
    async fn terminal_marker_policy_handles_configured_fragments(
        #[case] content_chunks: Vec<&str>,
        #[case] finish_reason: FinishReason,
        #[case] expected: &str,
    ) {
        let mut jail = JailedStream::builder()
            .jail_start_sequences(vec!["<stop>end<sep>".to_string()])
            .build();
        jail.terminal_marker_policy = TerminalMarkerPolicy {
            truncated_end_markers: &[("<stop>end<sep>", "<stop>")],
            orphan_end_suffixes: &["done<end>", "終了<end>"],
            orphan_suffix_after_tool_call_only: false,
        };
        let mut chunks: Vec<_> = content_chunks.iter().map(|text| text_chunk(text)).collect();
        let mut terminal = terminal_chunk();
        terminal.data.as_mut().unwrap().choices[0].finish_reason = Some(finish_reason);
        chunks.push(terminal);
        let responses: Vec<_> = jail.apply(stream::iter(chunks)).collect().await;

        assert_eq!(collect_text_content(&responses), expected);
        assert!(collect_tool_calls(&responses).is_empty());
        assert_eq!(
            responses.last().unwrap().data.as_ref().unwrap().choices[0].finish_reason,
            Some(finish_reason)
        );
    }

    #[tokio::test]
    async fn terminal_marker_policy_defaults_preserve_other_parsers_content() {
        let expected = "answer<|close|>message message<|sep|>";
        let mut terminal = terminal_chunk();
        terminal.data.as_mut().unwrap().choices[0].finish_reason = Some(FinishReason::Length);
        let responses: Vec<_> = JailedStream::builder()
            .tool_call_parser("hermes".to_string())
            .build()
            .apply(stream::iter(vec![text_chunk(expected), terminal]))
            .collect()
            .await;

        assert_eq!(collect_text_content(&responses), expected);
        assert!(collect_tool_calls(&responses).is_empty());
        assert_eq!(
            responses.last().unwrap().data.as_ref().unwrap().choices[0].finish_reason,
            Some(FinishReason::Length)
        );
    }

    #[rstest::rstest]
    #[case::text_only(vec!["Print this literal suffix: message<|sep|>"])]
    #[case::after_call(vec![KVV_K3_CALL, "Print this literal suffix: message<|sep|>"])]
    #[case::split_after_call(vec![KVV_K3_CALL, "Print this literal suffix: ", "message", "<|sep|>"])]
    #[tokio::test]
    async fn kimi_k3_length_preserves_literal_suffix_in_prose(#[case] content_chunks: Vec<&str>) {
        let mut chunks: Vec<_> = content_chunks.iter().map(|text| text_chunk(text)).collect();
        let mut terminal = terminal_chunk();
        terminal.data.as_mut().unwrap().choices[0].finish_reason = Some(FinishReason::Length);
        chunks.push(terminal);
        let responses: Vec<_> = JailedStream::builder()
            .tool_call_parser("kimi_k3".to_string())
            .build()
            .apply(stream::iter(chunks))
            .collect()
            .await;

        assert_eq!(
            collect_text_content(&responses),
            "Print this literal suffix: message<|sep|>"
        );
        if content_chunks.contains(&KVV_K3_CALL) {
            assert_eq!(
                collect_tool_calls(&responses),
                vec![("kvv_walle_case".to_string(), r#"{"value":{}}"#.to_string())]
            );
        } else {
            assert!(collect_tool_calls(&responses).is_empty());
        }
        assert_eq!(
            responses.last().unwrap().data.as_ref().unwrap().choices[0].finish_reason,
            Some(FinishReason::Length)
        );
    }

    #[tokio::test]
    async fn kimi_k3_length_preserves_literal_suffix_coalesced_with_call() {
        let body = "Print this literal suffix: message<|sep|>";
        let combined = format!("{KVV_K3_CALL}{body}");
        let responses = apply_kimi_k3_kvv_at_length(&[&combined]).await;

        assert_eq!(collect_text_content(&responses), body);
        assert_eq!(
            collect_tool_calls(&responses),
            vec![("kvv_walle_case".to_string(), r#"{"value":{}}"#.to_string())]
        );
    }

    async fn apply_kimi_k3_kvv_at_length(
        content_chunks: &[&str],
    ) -> Vec<Annotated<CreateChatCompletionStreamResponse>> {
        let mut chunks: Vec<_> = content_chunks.iter().map(|text| text_chunk(text)).collect();
        let mut terminal = terminal_chunk();
        terminal.data.as_mut().unwrap().choices[0].finish_reason = Some(FinishReason::Length);
        chunks.push(terminal);

        apply_tool_calling_jail(
            Some("kimi_k3".to_string()),
            Some(dynamo_protocols::types::ChatCompletionToolChoiceOption::Required),
            Some(vec![crate::tool_calling::ToolDefinition {
                name: "kvv_walle_case".to_string(),
                parameters: Some(serde_json::json!({
                    "type": "object",
                    "properties": {"value": {"type": "object"}},
                    "required": ["value"],
                    "additionalProperties": false
                })),
                strict: Some(true),
            }]),
            true,
            stream::iter(chunks),
        )
        .collect()
        .await
    }

    const KVV_K3_CALL: &str = concat!(
        "<|open|>tools<|sep|>",
        "<|open|>call tool=\"kvv_walle_case\" index=\"1\"<|sep|>",
        "<|open|>argument key=\"value\" type=\"object\"<|sep|>{}",
        "<|close|>argument<|sep|>",
        "<|close|>call<|sep|>",
        "<|close|>tools<|sep|>"
    );

    #[tokio::test]
    async fn kimi_k3_contentless_reasoning_keeps_pending_channel_order() {
        let opener = "<|open|>tools<|sep|>";
        let mut initial = text_chunk(opener);
        initial.data.as_mut().unwrap().choices[0]
            .delta
            .reasoning_content = Some("first".to_string());
        let responses = apply_kimi_k3(vec![
            initial,
            reasoning_chunk("second"),
            text_chunk(KVV_K3_CALL.strip_prefix(opener).unwrap()),
        ])
        .await;
        let choices: Vec<_> = responses
            .iter()
            .flat_map(|response| &response.data.as_ref().unwrap().choices)
            .collect();
        let reasoning: String = choices
            .iter()
            .filter_map(|choice| choice.delta.reasoning_content.as_deref())
            .collect();
        assert_eq!(reasoning, "firstsecond");
        assert_eq!(collect_tool_calls(&responses).len(), 1);
        assert!(
            choices
                .iter()
                .all(|choice| choice.delta.reasoning_content.is_none()
                    || choice.delta.tool_calls.is_none())
        );
        assert_eq!(
            choices.last().unwrap().finish_reason,
            Some(FinishReason::ToolCalls)
        );
    }

    #[tokio::test]
    async fn kimi_k3_kvv_length_suppresses_incomplete_message_close() {
        let responses = apply_kimi_k3_kvv_at_length(&[
            "{\"",
            "value",
            "\":",
            "{",
            "}}",
            "<|close|>",
            "message",
        ])
        .await;

        assert_eq!(
            responses.last().unwrap().data.as_ref().unwrap().choices[0].finish_reason,
            Some(FinishReason::Length)
        );
        assert!(collect_tool_calls(&responses).is_empty());
        assert_eq!(collect_text_content(&responses), r#"{"value":{}}"#);
    }

    #[tokio::test]
    async fn kimi_k3_kvv_length_after_valid_call_suppresses_incomplete_message_close() {
        let responses = apply_kimi_k3_kvv_at_length(&[KVV_K3_CALL, "<|close|>", "message"]).await;

        assert_eq!(
            responses.last().unwrap().data.as_ref().unwrap().choices[0].finish_reason,
            Some(FinishReason::Length)
        );
        assert_eq!(
            collect_tool_calls(&responses),
            vec![("kvv_walle_case".to_string(), r#"{"value":{}}"#.to_string())]
        );
        assert_eq!(collect_text_content(&responses), "");
    }

    #[rstest::rstest]
    #[case::batched(false)]
    #[case::split(true)]
    #[tokio::test]
    async fn kimi_k3_kvv_length_preserves_unattributed_message_suffix(#[case] split_suffix: bool) {
        // Without a parsed call, this suffix cannot be distinguished from text.
        let body = "{\n  \"value\": {\n    \"name\": \"\",\n    \"attr\": \"\"\n  }\n}";
        let chunks = if split_suffix {
            vec![body, "message", "<|sep|>"]
        } else {
            vec![body, "message<|sep|>"]
        };
        let responses = apply_kimi_k3_kvv_at_length(&chunks).await;

        assert_eq!(
            responses.last().unwrap().data.as_ref().unwrap().choices[0].finish_reason,
            Some(FinishReason::Length)
        );
        assert!(collect_tool_calls(&responses).is_empty());
        assert_eq!(
            collect_text_content(&responses),
            format!("{body}message<|sep|>")
        );
    }

    #[tokio::test]
    async fn kimi_k3_kvv_length_after_valid_call_suppresses_orphan_message_suffix() {
        let responses = apply_kimi_k3_kvv_at_length(&[KVV_K3_CALL, "message", "<|sep|>"]).await;

        assert_eq!(
            responses.last().unwrap().data.as_ref().unwrap().choices[0].finish_reason,
            Some(FinishReason::Length)
        );
        assert_eq!(
            collect_tool_calls(&responses),
            vec![("kvv_walle_case".to_string(), r#"{"value":{}}"#.to_string())]
        );
        assert_eq!(collect_text_content(&responses), "");
    }

    #[tokio::test]
    async fn kimi_k3_kvv_length_preserves_quoted_message_suffix_example() {
        // A repair must distinguish protocol residue from a quoted example
        // in legitimate assistant text, which required choice still permits.
        let body = "The wire suffix is `message<|sep|>`.";
        let responses = apply_kimi_k3_kvv_at_length(&[body, KVV_K3_CALL]).await;

        assert_eq!(
            collect_tool_calls(&responses),
            vec![("kvv_walle_case".to_string(), r#"{"value":{}}"#.to_string())]
        );
        assert_eq!(collect_text_content(&responses), body);
    }

    #[tokio::test]
    async fn kimi_k3_kvv_length_preserves_plain_message_word() {
        let responses = apply_kimi_k3_kvv_at_length(&["A normal message"]).await;

        assert_eq!(collect_text_content(&responses), "A normal message");
        assert_eq!(
            responses.last().unwrap().data.as_ref().unwrap().choices[0].finish_reason,
            Some(FinishReason::Length)
        );
    }

    #[tokio::test]
    async fn kimi_k3_kvv_length_keeps_message_word_before_tool_call() {
        let responses =
            apply_kimi_k3_kvv_at_length(&["A normal message", KVV_K3_CALL, "after."]).await;
        let choices: Vec<_> = responses
            .iter()
            .flat_map(|response| response.data.iter())
            .flat_map(|response| response.choices.iter())
            .collect();
        let call_position = choices
            .iter()
            .position(|choice| {
                choice
                    .delta
                    .tool_calls
                    .as_ref()
                    .is_some_and(|c| !c.is_empty())
            })
            .unwrap();
        let text_before_call: String = choices[..=call_position]
            .iter()
            .filter_map(|choice| match &choice.delta.content {
                Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(text)) => {
                    Some(text.as_str())
                }
                _ => None,
            })
            .collect();

        assert_eq!(text_before_call, "A normal message");
        assert_eq!(collect_text_content(&responses), "A normal messageafter.");
        assert_eq!(
            collect_tool_calls(&responses),
            vec![("kvv_walle_case".to_string(), r#"{"value":{}}"#.to_string())]
        );
    }

    #[tokio::test]
    async fn kimi_k3_terminal_suffix_keeps_prose_before_next_call() {
        let responses =
            apply_kimi_k3_kvv_at_length(&[KVV_K3_CALL, "message", KVV_K3_CALL, "tail"]).await;
        let choices: Vec<_> = responses
            .iter()
            .flat_map(|response| response.data.iter())
            .flat_map(|response| response.choices.iter())
            .collect();
        let second_call = choices
            .iter()
            .enumerate()
            .filter(|(_, choice)| {
                choice
                    .delta
                    .tool_calls
                    .as_ref()
                    .is_some_and(|c| !c.is_empty())
            })
            .nth(1)
            .unwrap()
            .0;
        let preceding_text: String = choices[..second_call]
            .iter()
            .filter_map(|choice| match &choice.delta.content {
                Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(text)) => {
                    Some(text.as_str())
                }
                _ => None,
            })
            .collect();

        assert_eq!(preceding_text, "message");
        assert_eq!(collect_text_content(&responses), "messagetail");
        assert_eq!(collect_tool_calls(&responses).len(), 2);
    }

    #[rstest::rstest]
    #[case::role_suffix("message", "message", false)]
    #[case::reasoning_suffix("message", "message", true)]
    #[case::role_partial_marker("<|clo", "<|clo", false)]
    #[case::reasoning_partial_marker("<|clo", "<|clo", true)]
    #[case::role_suppressed_suffix("message<|sep|>", "", false)]
    #[case::reasoning_suppressed_suffix("message<|sep|>", "", true)]
    #[case::role_without_buffer("ordinary prose.", "ordinary prose.", false)]
    #[case::reasoning_without_buffer("ordinary prose.", "ordinary prose.", true)]
    #[tokio::test]
    async fn kimi_k3_buffered_text_precedes_single_terminal_reason(
        #[case] suffix: &str,
        #[case] expected: &str,
        #[case] reasoning: bool,
    ) {
        let mut text = text_chunk(suffix);
        text.data.as_mut().unwrap().choices[0].delta.role = None;
        let mut terminal = terminal_chunk();
        let terminal_choice = &mut terminal.data.as_mut().unwrap().choices[0];
        terminal_choice.finish_reason = Some(FinishReason::Length);
        if reasoning {
            terminal_choice.delta.reasoning_content = Some("thinking".to_string());
        } else {
            terminal_choice.delta.role = Some(Role::Assistant);
        }
        let terminal_delta = terminal_choice.delta.clone();
        let responses: Vec<_> = JailedStream::builder()
            .tool_call_parser("kimi_k3")
            .build()
            .apply(stream::iter(vec![text_chunk(KVV_K3_CALL), text, terminal]))
            .collect()
            .await;
        let choices: Vec<_> = responses
            .iter()
            .flat_map(|response| response.data.iter())
            .flat_map(|response| &response.choices)
            .collect();

        assert_eq!(
            choices
                .iter()
                .filter(|choice| choice.finish_reason.is_some())
                .count(),
            1
        );
        assert_eq!(
            choices.last().unwrap().finish_reason,
            Some(FinishReason::Length)
        );
        assert!(choices.iter().any(|choice| choice.delta == terminal_delta));
        assert_eq!(collect_text_content(&responses), expected);
        assert_eq!(
            collect_tool_calls(&responses),
            vec![("kvv_walle_case".to_string(), r#"{"value":{}}"#.to_string())]
        );
    }

    #[test]
    fn held_whitespace_returns_before_prose_in_a_tool_call_emission() {
        let mut state = ChoiceJailState::new(0, false, None);
        let mut blank = vec![ChoiceEmission::Content(create_choice_stream(
            0, None, "\n\n", None, None, None,
        ))];
        assert!(state.hold_blank_content(&mut blank, Absorb::All));
        assert_eq!(state.blank_content_buffer, "\n\n");

        let call = ChatCompletionMessageToolCallChunk {
            index: 0,
            id: Some("call-1".to_string()),
            r#type: Some(FunctionType::Function),
            function: Some(FunctionCallStream {
                name: Some("search".to_string()),
                arguments: Some("{}".to_string()),
            }),
            custom: None,
        };
        let mut emissions = vec![ChoiceEmission::ToolCall(create_choice_stream(
            0,
            None,
            "Sure.",
            Some(vec![call]),
            None,
            None,
        ))];
        assert!(!state.hold_blank_content(&mut emissions, Absorb::All));

        assert_eq!(
            emissions[0].choice().delta.content,
            Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(
                "\n\nSure.".to_string()
            ))
        );
        assert!(state.blank_content_buffer.is_empty());
        assert!(state.blank_hold_closed);
    }

    #[rstest::rstest]
    #[case::text_present(true)]
    #[case::contentless(false)]
    #[test]
    fn terminal_suffix_releases_separately_before_call(#[case] text_present: bool) {
        let mut state = ChoiceJailState::new(0, false, None);
        state.terminal_suffix_after_tool_call = true;
        let policy = crate::tool_calling::xtml::TERMINAL_MARKER_POLICY;
        let mut held_choice = text_chunk_with_logprobs("message")
            .data
            .unwrap()
            .choices
            .remove(0);
        held_choice.delta.role = None;
        let held_logprobs = held_choice.logprobs.clone();
        let mut held = vec![ChoiceEmission::Content(held_choice)];
        state.hold_terminal_suffix(&mut held, policy);
        let mut call = create_choice_stream(
            0,
            None,
            "",
            Some(vec![ChatCompletionMessageToolCallChunk {
                custom: None,
                index: 1,
                id: Some("call-2".to_string()),
                r#type: Some(FunctionType::Function),
                function: Some(FunctionCallStream {
                    name: Some("get_server_time".to_string()),
                    arguments: Some("{}".to_string()),
                }),
            }]),
            None,
            None,
        );
        if !text_present {
            call.delta.content = None;
        }
        let mut emissions = vec![ChoiceEmission::ToolCall(call.clone())];
        state.hold_terminal_suffix(&mut emissions, policy);

        assert_eq!(emissions.len(), 2);
        assert_eq!(
            emissions[0].choice().delta.content,
            Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(
                "message".to_string()
            ))
        );
        assert!(emissions[0].choice().delta.tool_calls.is_none());
        assert_eq!(emissions[0].choice().logprobs, held_logprobs);
        assert_eq!(emissions[1].choice(), &call);
        assert!(state.terminal_suffix_buffer.is_empty());
    }

    #[tokio::test]
    async fn kimi_k3_terminal_suffix_drops_empty_delta() {
        let mut chunks: Vec<_> = [KVV_K3_CALL, "message", " received by me"]
            .into_iter()
            .map(text_chunk)
            .collect();
        for chunk in &mut chunks[1..] {
            chunk.data.as_mut().unwrap().choices[0].delta.role = None;
        }
        chunks.push(terminal_chunk());
        let responses: Vec<_> = JailedStream::builder()
            .tool_call_parser("kimi_k3")
            .build()
            .apply(stream::iter(chunks))
            .collect()
            .await;

        assert_eq!(collect_text_content(&responses), "message received by me");
        for choice in responses
            .iter()
            .flat_map(|r| r.data.iter())
            .flat_map(|r| &r.choices)
        {
            assert!(
                choice.finish_reason.is_some()
                    || !matches!(
                        &choice.delta.content,
                        Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(text)) if text.is_empty()
                    )
                    || choice.delta.tool_calls.is_some()
            );
            if choice.finish_reason.is_none() && choice.logprobs.is_none() {
                assert_ne!(
                    serde_json::to_value(&choice.delta).unwrap(),
                    serde_json::json!({})
                );
            }
        }
    }

    #[rstest::rstest]
    #[case::release(vec!["message", " reçu"], FinishReason::Length, "message reçu")]
    #[case::suppress(vec!["message", "<|sep|>"], FinishReason::Length, "")]
    #[case::stop(vec!["message", "<|sep|>"], FinishReason::Stop, "message<|sep|>")]
    #[case::partial(vec!["message"], FinishReason::Length, "message")]
    #[tokio::test]
    async fn kimi_k3_terminal_suffix_logprobs_follow_visible_text(
        #[case] text: Vec<&str>,
        #[case] finish: FinishReason,
        #[case] expected: &str,
        #[values(true, false)] include_bytes: bool,
    ) {
        let mut chunks = vec![text_chunk(KVV_K3_CALL)];
        let mut expected_logprobs = Vec::new();
        for text in text {
            let mut chunk = text_chunk_with_logprobs(text);
            let choice = &mut chunk.data.as_mut().unwrap().choices[0];
            choice.delta.role = None;
            let tokens = choice.logprobs.as_mut().unwrap().content.as_mut().unwrap();
            if !include_bytes {
                for token in tokens.iter_mut() {
                    token.bytes = None;
                }
            } else {
                tokens[0].token = "encoded-token".to_string();
                tokens[0].token_id = Some(42);
            }
            expected_logprobs.extend(tokens.iter().cloned());
            chunks.push(chunk);
        }
        let mut terminal = terminal_chunk();
        terminal.data.as_mut().unwrap().choices[0].finish_reason = Some(finish);
        chunks.push(terminal);
        let responses: Vec<_> = JailedStream::builder()
            .tool_call_parser("kimi_k3")
            .build()
            .apply(stream::iter(chunks))
            .collect()
            .await;
        let mut actual_logprobs = Vec::new();
        for choice in responses
            .iter()
            .flat_map(|r| r.data.iter())
            .flat_map(|r| &r.choices)
        {
            if let Some(tokens) = choice.logprobs.as_ref().and_then(|lp| lp.content.as_ref()) {
                let token_bytes: Vec<_> = tokens
                    .iter()
                    .flat_map(|token| {
                        token
                            .bytes
                            .as_deref()
                            .unwrap_or(token.token.as_bytes())
                            .iter()
                            .copied()
                    })
                    .collect();
                let token_text = String::from_utf8(token_bytes).unwrap();
                assert_eq!(
                    choice.delta.content,
                    Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(
                        token_text
                    ))
                );
                actual_logprobs.extend(tokens.iter().cloned());
            }
        }
        assert_eq!(collect_text_content(&responses), expected);
        if expected.is_empty() {
            expected_logprobs.clear();
        }
        assert_eq!(actual_logprobs, expected_logprobs);
        assert_eq!(
            responses.last().unwrap().data.as_ref().unwrap().choices[0].finish_reason,
            Some(finish)
        );
    }

    #[test]
    fn terminal_suffix_preserves_indivisible_logprob() {
        let mut state = ChoiceJailState::new(0, false, None);
        state.terminal_suffix_after_tool_call = true;
        let mut chunk = text_chunk_with_logprobs(" message");
        let choice = &mut chunk.data.as_mut().unwrap().choices[0];
        choice.delta.role = None;
        let token = &mut choice.logprobs.as_mut().unwrap().content.as_mut().unwrap()[0];
        token.token = " message".to_string();
        token.bytes = Some(b" message".to_vec());
        choice
            .logprobs
            .as_mut()
            .unwrap()
            .content
            .as_mut()
            .unwrap()
            .truncate(1);
        let original = choice.clone();
        let mut emissions = vec![ChoiceEmission::Content(original.clone())];
        state.hold_terminal_suffix(
            &mut emissions,
            crate::tool_calling::xtml::TERMINAL_MARKER_POLICY,
        );

        assert_eq!(emissions[0].choice(), &original);
        assert!(state.terminal_suffix_buffer.is_empty());
    }

    #[tokio::test]
    async fn kimi_k3_jail_strips_orphan_exact_think_close_split_across_chunks() {
        let responses = apply_kimi_k3(vec![
            text_chunk("<|close|>think"),
            text_chunk("<|sep|>"),
            text_chunk("answer"),
        ])
        .await;

        assert_eq!(collect_text_content(&responses), "answer");
        assert!(collect_tool_calls(&responses).is_empty());
    }

    /// Helper: build a single-choice stream chunk with text content and logprobs
    #[allow(deprecated)]
    fn text_chunk_with_logprobs(text: &str) -> Annotated<CreateChatCompletionStreamResponse> {
        let logprobs = ChatChoiceLogprobs {
            content: Some(
                text.chars()
                    .enumerate()
                    .map(
                        |(i, c)| dynamo_protocols::types::ChatCompletionTokenLogprob {
                            token: c.to_string(),
                            logprob: -(i as f32 + 1.0) * 0.1,
                            token_id: None,
                            bytes: Some(c.to_string().into_bytes()),
                            top_logprobs: vec![],
                        },
                    )
                    .collect(),
            ),
            refusal: None,
        };

        let choice = ChatChoiceStream {
            index: 0,
            delta: ChatCompletionStreamResponseDelta {
                role: Some(Role::Assistant),
                content: Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(
                    text.to_string(),
                )),
                tool_calls: None,
                function_call: None,
                refusal: None,
                reasoning_content: None,
            },
            finish_reason: None,
            logprobs: Some(logprobs),
            token_ids: None,
        };

        Annotated {
            data: Some(CreateChatCompletionStreamResponse {
                id: "id-42".to_string(),
                object: "chat.completion.chunk".to_string(),
                created: 0,
                model: "test-model".to_string(),
                choices: vec![choice],
                usage: None,
                service_tier: None,
                system_fingerprint: None,
            }),
            id: None,
            event: None,
            comment: None,
            error: None,
        }
    }

    /// Collect all logprobs from jailed stream output choices
    fn collect_logprobs(
        responses: &[Annotated<CreateChatCompletionStreamResponse>],
    ) -> Vec<Option<ChatChoiceLogprobs>> {
        responses
            .iter()
            .flat_map(|r| r.data.iter())
            .flat_map(|d| d.choices.iter())
            .map(|c| c.logprobs.clone())
            .collect()
    }

    fn collect_stream_content(
        responses: &[Annotated<CreateChatCompletionStreamResponse>],
    ) -> String {
        let mut content = String::new();
        for r in responses {
            let Some(resp) = r.data.as_ref() else {
                continue;
            };
            for choice in &resp.choices {
                if let Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(t)) =
                    choice.delta.content.as_ref()
                {
                    content.push_str(t);
                }
            }
        }
        content
    }

    #[tokio::test]
    async fn test_jailed_stream_keeps_prose_with_lt_operators() {
        // gpt-oss models emit prose containing '<' operators; chunked at
        // token boundaries, a chunk ending in '<' must be held only as a
        // potential marker prefix and released when no marker follows —
        // never dropped.
        let jail = JailedStream::builder().tool_call_parser("harmony").build();
        let chunks: Vec<_> = ["\\(2", " <", " x", " <", " 10", "\\)", "\nBANANA"]
            .into_iter()
            .map(text_chunk)
            .collect();

        let responses: Vec<_> = jail
            .apply_with_finish_reason(stream::iter(chunks))
            .collect()
            .await;
        let content = collect_stream_content(&responses);
        assert_eq!(content, "\\(2 < x < 10\\)\nBANANA");
    }

    #[tokio::test]
    async fn test_stream_end_flushes_held_partial_as_content() {
        let jail = JailedStream::builder().tool_call_parser("harmony").build();
        let chunks: Vec<_> = ["answer is x <"].into_iter().map(text_chunk).collect();

        let responses: Vec<_> = jail
            .apply_with_finish_reason(stream::iter(chunks))
            .collect()
            .await;
        let content = collect_stream_content(&responses);
        assert_eq!(content, "answer is x <");
    }

    #[tokio::test]
    async fn harmony_quoted_stop_keeps_partial_json_jailed() {
        let jail = JailedStream::builder().tool_call_parser("harmony").build();
        for literal in ["<|call|>", "<|return|>"] {
            for ending in ["<|call|>", "<|return|>"] {
                let mut progress = JailCompletionProgress::default();
                let partial = format!(
                    "<|channel|>commentary to=functions.lookup<|message|>{{\"x\":\"literal {literal}"
                );
                for text in [&partial, &format!("{partial}\"}}")] {
                    assert!(matches!(
                        jail.check_jail_completion(text, &mut progress, false).await,
                        JailCompletion::Incomplete
                    ));
                }
                let complete = format!("{partial}\"}}{ending}");
                assert!(matches!(
                    jail.check_jail_completion(&complete, &mut progress, false).await,
                    JailCompletion::Complete(completed) if completed.split_pos == complete.len()
                ));
            }
        }
    }

    #[test]
    fn harmony_end_marker_scan_skips_json_payloads() {
        let jail = JailedStream::builder().tool_call_parser("harmony").build();
        let literal = "escaped \" \\ 雪 <|call|> <|return|> <|message|> ".repeat(32);
        for args in [
            serde_json::json!({"x": literal}),
            serde_json::json!([literal]),
            serde_json::json!(literal),
        ] {
            for ending in ["<|call|>", "<|return|>"] {
                let text =
                    format!("<|channel|>commentary to=functions.lookup<|message|>{args}{ending}");
                let mut progress = JailCompletionProgress::default();
                for end in (1..=text.len()).filter(|&end| text.is_char_boundary(end)) {
                    assert_eq!(
                        jail.find_incremental_end_marker(&text[..end], &mut progress, None),
                        (end == text.len()).then_some(end),
                        "quoted markers must not trigger prefix parsing at {end}"
                    );
                }
            }
        }
    }

    fn contextual_text_chunks(output: crate::ReasoningOutput) -> Vec<ContextualChatResponse> {
        let mut chunks = Vec::new();
        if !output.reasoning_text.is_empty() {
            let mut response = text_chunk("");
            response.data.as_mut().unwrap().choices[0]
                .delta
                .reasoning_content = Some(output.reasoning_text);
            chunks.push(response.into());
        }
        for segment in output.normal_segments {
            let (text, literal) = match segment {
                crate::NormalTextSegment::Literal(text) => (text, true),
                crate::NormalTextSegment::Protocol(text) => (text, false),
            };
            chunks.push(ContextualChatResponse {
                response: text_chunk(&text),
                literal_choices: if literal { vec![0] } else { Vec::new() },
            });
        }
        chunks
    }

    #[tokio::test]
    async fn default_channel_visible_body_survives_context_jail_schedules() {
        for prefix in ["<|start|>assistant", "assistant", ""] {
            for (body, quoted_eof) in [
                ("Answer", false),
                (r#"{"q":"<|start|><|return|>"}"#, false),
                (r#"{"q":"unfinished <|start|>"#, true),
            ] {
                for ending in ["", "<|end|>", "<|call|>", "<|return|>"] {
                    let input = format!("{prefix}<|message|>{body}{ending}");
                    let expected = vec![(
                        String::new(),
                        if quoted_eof {
                            format!("{body}{ending}")
                        } else {
                            body.to_string()
                        },
                    )];
                    for finish in [FinishReason::Stop, FinishReason::Length] {
                        for split in 0..=input.len() {
                            assert_eq!(
                                harmony_reasoning_jail_events(
                                    vec![
                                        (input[..split].to_string(), Vec::new()),
                                        (input[split..].to_string(), Vec::new())
                                    ],
                                    finish
                                )
                                .await,
                                expected,
                                "text{split}: {input}"
                            );
                        }
                        let tokens =
                            crate::tool_calling::harmony::harmony_parser::get_harmony_encoding()
                                .await
                                .as_ref()
                                .unwrap()
                                .tokenizer()
                                .encode_with_special_tokens(&input);
                        for split in 0..=tokens.len() {
                            assert_eq!(
                                harmony_reasoning_jail_events(
                                    vec![
                                        (String::new(), tokens[..split].to_vec()),
                                        (String::new(), tokens[split..].to_vec())
                                    ],
                                    finish
                                )
                                .await,
                                expected,
                                "tokens{split}: {input}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn default_channel_context_jail_releases_visible_body_before_finish() {
        use crate::{GptOssReasoningParser, ReasoningParser};
        let output = GptOssReasoningParser::new()
            .unwrap()
            .parse_reasoning_streaming_with_context("<|start|>assistant<|message|>Answer", &[]);
        let upstream = stream::iter(contextual_text_chunks(output))
            .chain(stream::once(std::future::pending()));
        let output = JailedStream::builder()
            .tool_call_parser("harmony")
            .build()
            .apply_with_context_and_finish_reason(upstream);
        tokio::pin!(output);
        let response = tokio::time::timeout(std::time::Duration::from_secs(5), output.next())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            collect_text_content(std::slice::from_ref(&response)),
            "Answer"
        );
        assert!(collect_tool_calls(std::slice::from_ref(&response)).is_empty());
        assert!(response.data.unwrap().choices[0].finish_reason.is_none());
    }

    #[tokio::test]
    async fn optional_channel_calls_and_quoted_eof_survive_context_jail() {
        let quoted =
            r#"{"q":"<|call|><|start|>assistant<|channel|>final<|message|>literal<|return|>"}"#;
        let malformed = r#"{"q":"abc"#;
        for ending in ["<|call|>", "<|return|>"] {
            for (body, suffix, expected) in [
                (quoted, "", vec![("lookup".to_string(), quoted.to_string())]),
                (
                    malformed,
                    "<|start|>assistant<|channel|>final<|message|>Answer<|return|>",
                    vec![
                        ("lookup".to_string(), malformed.to_string()),
                        (String::new(), "Answer".to_string()),
                    ],
                ),
            ] {
                let input = format!(
                    "<|start|>assistant to=functions.lookup <|constrain|>json<|message|>{body}{ending}{suffix}"
                );
                for finish in [FinishReason::Stop, FinishReason::Length] {
                    for split in 0..=input.len() {
                        let chunks = vec![
                            (input[..split].to_string(), Vec::new()),
                            (input[split..].to_string(), Vec::new()),
                        ];
                        assert_eq!(
                            harmony_reasoning_jail_events(chunks, finish).await,
                            expected,
                            "text{split}: {input}"
                        );
                    }
                    let tokens =
                        crate::tool_calling::harmony::harmony_parser::get_harmony_encoding()
                            .await
                            .as_ref()
                            .unwrap()
                            .tokenizer()
                            .encode_with_special_tokens(&input);
                    for split in 0..=tokens.len() {
                        let chunks = vec![
                            (String::new(), tokens[..split].to_vec()),
                            (String::new(), tokens[split..].to_vec()),
                        ];
                        assert_eq!(
                            harmony_reasoning_jail_events(chunks, finish).await,
                            expected,
                            "tokens{split}: {input}"
                        );
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn context_literal_cannot_bypass_required_or_named_tool_choice() {
        use crate::{GptOssReasoningParser, ReasoningParser};
        let finishes = |responses: &[Annotated<CreateChatCompletionStreamResponse>]| {
            responses
                .iter()
                .flat_map(|response| response.data.iter())
                .flat_map(|data| &data.choices)
                .filter_map(|choice| choice.finish_reason)
                .collect::<Vec<_>>()
        };
        for (named, payload) in [
            (false, r#"[{"name":"real","parameters":{"x":1}}]"#),
            (true, r#"{"x":1}"#),
        ] {
            for guided in [false, true] {
                let build = || {
                    let builder = JailedStream::builder()
                        .tool_call_parser("harmony")
                        .guided_streaming(guided);
                    if named {
                        builder.tool_choice_named("real".to_string()).build()
                    } else {
                        builder.tool_choice_required().build()
                    }
                };
                let mut terminal = terminal_chunk();
                terminal.data.as_mut().unwrap().choices[0].finish_reason = Some(FinishReason::Stop);
                let raw: Vec<_> = build()
                    .apply_with_finish_reason(stream::iter(vec![
                        text_chunk(payload),
                        terminal.clone(),
                    ]))
                    .collect()
                    .await;
                let output = GptOssReasoningParser::new()
                    .unwrap()
                    .detect_and_parse_reasoning_with_context(payload, &[]);
                assert!(
                    output
                        .normal_segments
                        .iter()
                        .all(|segment| matches!(segment, crate::NormalTextSegment::Literal(_)))
                );
                let mut contextual = contextual_text_chunks(output.clone());
                contextual.push(terminal.clone().into());
                let actual: Vec<_> = build()
                    .apply_with_context_and_finish_reason(stream::iter(contextual))
                    .collect()
                    .await;
                assert!(
                    !collect_tool_calls(&raw).is_empty(),
                    "raw guided owner: named={named},guided={guided}"
                );
                assert_eq!(
                    collect_tool_calls(&actual),
                    collect_tool_calls(&raw),
                    "named={named},guided={guided}"
                );
                assert_eq!(collect_text_content(&actual), collect_text_content(&raw));
                assert_eq!(finishes(&actual), finishes(&raw));
                let native: Vec<_> = JailedStream::builder()
                    .tool_call_parser("harmony")
                    .build()
                    .apply_with_context(stream::iter(contextual_text_chunks(output)))
                    .collect()
                    .await;
                assert!(collect_tool_calls(&native).is_empty());
                assert_eq!(collect_text_content(&native), payload);
                let protocol: Vec<_> = build()
                    .apply_with_context_and_finish_reason(stream::iter(vec![
                        text_chunk(payload).into(),
                        terminal.into(),
                    ]))
                    .collect()
                    .await;
                assert_eq!(collect_tool_calls(&protocol), collect_tool_calls(&raw));
                assert_eq!(collect_text_content(&protocol), collect_text_content(&raw));
                assert_eq!(finishes(&protocol), finishes(&raw));
            }
        }
    }

    #[tokio::test]
    async fn context_protocol_recovery_never_reparses_visible_text() {
        let literal = "Before<|channel|>analysis<|message|>Done";
        for ending in ["<|return|>", ""] {
            let protocol = format!(
                "<|channel|>commentary to=functions.bad<|message|>{{\"x\":<|start|>assistant<|channel|>final<|message|>{literal}{ending}"
            );
            let direct =
                crate::tool_calling::harmony::harmony_parser::parse_tool_calls_harmony_complete(
                    &protocol,
                    &Default::default(),
                    None,
                )
                .await
                .unwrap();
            assert_eq!(direct.1.as_deref(), Some(literal), "direct: {protocol}");
            let mut terminal = terminal_chunk();
            terminal.data.as_mut().unwrap().choices[0].finish_reason = Some(FinishReason::Length);
            let responses: Vec<_> = JailedStream::builder()
                .tool_call_parser("harmony")
                .build()
                .apply_with_context_and_finish_reason(stream::iter(vec![
                    ContextualChatResponse::from(text_chunk(&protocol)),
                    ContextualChatResponse::from(terminal),
                ]))
                .collect()
                .await;
            assert_eq!(collect_text_content(&responses), literal, "{protocol}");
            assert!(collect_tool_calls(&responses).is_empty());
            assert_eq!(
                responses.last().unwrap().data.as_ref().unwrap().choices[0].finish_reason,
                Some(FinishReason::Length)
            );
        }
        let responses: Vec<_> = JailedStream::builder()
            .tool_call_parser("harmony")
            .build()
            .apply_with_context(stream::iter(vec![
                ContextualChatResponse::from(text_chunk(
                    "<|channel|>commentary to=functions.real<|message|>{}<|return|>",
                )),
                ContextualChatResponse {
                    response: text_chunk(" \n"),
                    literal_choices: vec![0],
                },
            ]))
            .collect()
            .await;
        assert_eq!(collect_text_content(&responses), " \n");
        assert_eq!(collect_tool_calls(&responses).len(), 1);
    }

    // Wire requests cannot encode the independent ownership segments accepted by
    // this public sidecar; this adapter test protects that additional boundary.
    #[tokio::test]
    async fn context_literal_settles_prior_protocol_lexical_state() {
        for prefix in [
            "Plain",
            "{\"x\":\"",
            "[\"",
            "{\"x\":\"\\",
            "\n{\"x\":\"",
            "    ",
        ] {
            for ending in ["<|return|>", "<|call|>"] {
                for finish in [FinishReason::Stop, FinishReason::Length] {
                    let protocol =
                        format!("<|channel|>commentary to=functions.real<|message|>{{}}{ending}");
                    let mut terminal = terminal_chunk();
                    terminal.data.as_mut().unwrap().choices[0].finish_reason = Some(finish);
                    let responses: Vec<_> = JailedStream::builder()
                        .tool_call_parser("harmony")
                        .build()
                        .apply_with_context_and_finish_reason(stream::iter(vec![
                            text_chunk(prefix).into(),
                            ContextualChatResponse {
                                response: text_chunk("LITERAL"),
                                literal_choices: vec![0],
                            },
                            text_chunk(&protocol).into(),
                            terminal.into(),
                        ]))
                        .collect()
                        .await;
                    let calls = collect_tool_calls(&responses);
                    assert_eq!(calls.len(), 1, "{prefix:?} {ending} {finish:?}");
                    assert_eq!(calls[0].0, "real");
                    assert_eq!(calls[0].1, "{}");
                    assert_eq!(collect_text_content(&responses), format!("{prefix}LITERAL"));
                    assert_eq!(
                        responses.last().unwrap().data.as_ref().unwrap().choices[0].finish_reason,
                        Some(if finish == FinishReason::Length {
                            FinishReason::Length
                        } else {
                            FinishReason::ToolCalls
                        })
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn context_literal_closes_tool_only_whitespace_policy() {
        for literal in ["VISIBLE", " \n"] {
            for trailing in [" ", "\n", " \n"] {
                let mut terminal = terminal_chunk();
                terminal.data.as_mut().unwrap().choices[0].finish_reason = Some(FinishReason::Stop);
                let responses: Vec<_> = JailedStream::builder()
                    .tool_call_parser("qwen3_coder")
                    .reasoning_parser("nemotron_v3")
                    .build()
                    .apply_with_context_and_finish_reason(stream::iter(vec![
                        text_chunk("<tool_call><function=f></function></tool_call>").into(),
                        ContextualChatResponse {
                            response: text_chunk(literal),
                            literal_choices: vec![0],
                        },
                        text_chunk(trailing).into(),
                        terminal.into(),
                    ]))
                    .collect()
                    .await;
                assert_eq!(collect_tool_calls(&responses).len(), 1);
                assert_eq!(
                    collect_text_content(&responses),
                    format!("{literal}{trailing}")
                );
            }
        }
    }

    #[tokio::test]
    async fn context_literal_updates_terminal_suffix_ownership() {
        for literal in ["VISIBLE", " \n"] {
            let mut terminal = terminal_chunk();
            terminal.data.as_mut().unwrap().choices[0].finish_reason = Some(FinishReason::Length);
            let responses: Vec<_> = JailedStream::builder()
                .tool_call_parser("kimi_k3")
                .build()
                .apply_with_context_and_finish_reason(stream::iter(vec![
                    text_chunk("<|open|>tools<|sep|><|open|>call tool=\"f\" index=\"1\"<|sep|><|close|>call<|sep|><|close|>tools<|sep|>").into(),
                    ContextualChatResponse { response: text_chunk(literal), literal_choices: vec![0] },
                    text_chunk("message<|sep|>").into(),
                    terminal.into(),
                ]))
                .collect()
                .await;
            assert_eq!(collect_tool_calls(&responses).len(), 1);
            let suffix = if literal.trim().is_empty() {
                ""
            } else {
                "message<|sep|>"
            };
            assert_eq!(
                collect_text_content(&responses),
                format!("{literal}{suffix}")
            );
        }
    }

    #[tokio::test]
    async fn context_metadata_does_not_settle_protocol() {
        for content in [None, Some("")] {
            for ending in ["<|return|>", "<|call|>"] {
                for finish in [FinishReason::Stop, FinishReason::Length] {
                    let mut metadata = text_chunk("");
                    let delta = &mut metadata.data.as_mut().unwrap().choices[0].delta;
                    delta.content =
                        content.map(|text| ChatCompletionMessageContent::Text(text.into()));
                    delta.reasoning_content = Some("REASON".into());
                    let mut terminal = terminal_chunk();
                    terminal.data.as_mut().unwrap().choices[0].finish_reason = Some(finish);
                    let responses: Vec<_> = JailedStream::builder()
                        .tool_call_parser("harmony")
                        .build()
                        .apply_with_context_and_finish_reason(stream::iter(vec![
                            text_chunk("<|channel|>commentary to=functions.real<|message|>{")
                                .into(),
                            ContextualChatResponse {
                                response: metadata,
                                literal_choices: vec![0],
                            },
                            text_chunk(&format!("}}{ending}")).into(),
                            terminal.into(),
                        ]))
                        .collect()
                        .await;
                    assert_eq!(
                        collect_tool_calls(&responses),
                        vec![("real".into(), "{}".into())]
                    );
                    assert_eq!(collect_text_content(&responses), "");
                    let reasoning: String = responses
                        .iter()
                        .flat_map(|r| r.data.iter())
                        .flat_map(|r| &r.choices)
                        .filter_map(|c| c.delta.reasoning_content.as_deref())
                        .collect();
                    assert_eq!(reasoning, "REASON");
                    assert_eq!(
                        responses.last().unwrap().data.as_ref().unwrap().choices[0].finish_reason,
                        Some(if finish == FinishReason::Length {
                            FinishReason::Length
                        } else {
                            FinishReason::ToolCalls
                        })
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn context_routes_choices_and_retains_literal_metadata() {
        let literal = " \nBefore<|channel|>analysis<|message|>Done<|return|> ";
        let mut response = text_chunk_with_logprobs(literal);
        response.id = Some("sse-id".to_string());
        response.event = Some("chunk".to_string());
        response.comment = Some(vec!["ownership".to_string()]);
        let expected_logprobs = response.data.as_ref().unwrap().choices[0].logprobs.clone();
        response.data.as_mut().unwrap().choices[0].finish_reason = Some(FinishReason::Length);
        let mut protocol =
            text_chunk("<|channel|>commentary to=functions.real<|message|>{}<|return|>")
                .data
                .unwrap()
                .choices
                .remove(0);
        protocol.index = 1;
        protocol.finish_reason = Some(FinishReason::Length);
        response.data.as_mut().unwrap().choices.push(protocol);
        let mut usage = usage_only_chunk();
        usage.id = Some("usage-id".to_string());
        let expected_usage = serde_json::to_value(&usage).unwrap();
        let responses: Vec<_> = JailedStream::builder()
            .tool_call_parser("harmony")
            .build()
            .apply_with_context(stream::iter(vec![
                ContextualChatResponse {
                    response,
                    literal_choices: vec![0, 0, 999],
                },
                ContextualChatResponse {
                    response: usage,
                    literal_choices: vec![999],
                },
            ]))
            .collect()
            .await;
        let literal_choices: Vec<_> = responses
            .iter()
            .flat_map(|response| response.data.iter())
            .flat_map(|data| &data.choices)
            .filter(|choice| choice.index == 0)
            .collect();
        assert_eq!(literal_choices.len(), 1);
        assert_eq!(
            literal_choices[0].delta.content,
            Some(ChatCompletionMessageContent::Text(literal.to_string()))
        );
        assert_eq!(
            serde_json::to_value(&literal_choices[0].logprobs).unwrap(),
            serde_json::to_value(&expected_logprobs).unwrap()
        );
        assert_eq!(literal_choices[0].finish_reason, Some(FinishReason::Length));
        assert_eq!(collect_tool_calls(&responses).len(), 1);
        let literal_response = responses
            .iter()
            .find(|response| {
                response
                    .data
                    .as_ref()
                    .is_some_and(|data| data.choices.iter().any(|choice| choice.index == 0))
            })
            .unwrap();
        assert_eq!(literal_response.id.as_deref(), Some("sse-id"));
        assert_eq!(literal_response.event.as_deref(), Some("chunk"));
        assert_eq!(literal_response.comment.as_ref().unwrap(), &["ownership"]);
        let actual_usage = responses
            .iter()
            .find(|response| {
                response
                    .data
                    .as_ref()
                    .is_some_and(|data| data.choices.is_empty())
            })
            .unwrap();
        assert_eq!(serde_json::to_value(actual_usage).unwrap(), expected_usage);
    }

    #[tokio::test]
    async fn harmony_context_keeps_literal_collisions_around_real_calls() {
        let literal = "Use <|channel|>commentary to=functions.lookup<|message|>{}";
        for (input, expected, call_count) in [
            ("<|channel|>commentary<|message|>Before<|channel|>analysis<|message|>Done<|return|>".to_string(), "Before<|channel|>analysis<|message|>Done".to_string(), 0),
            ("<|channel|>final<|message|>Before<|channel|>finalx<|message|>Done<|return|>".to_string(), "Before<|channel|>finalx<|message|>Done".to_string(), 0),
            (format!("<|channel|>final<|message|>{literal}<|call|>"), literal.to_string(), 0),
            (format!("<|channel|>final<|message|>{literal}<|call|><|start|>assistant<|channel|>commentary to=functions.real<|message|>{{\"x\":1}}<|return|><|start|>assistant<|channel|>final<|message|>Tail<|return|>"), format!("{literal}\nTail"), 1),
        ] {
            for split in 0..=input.len() {
                let events = harmony_reasoning_jail_events(vec![(input[..split].to_string(), Vec::new()), (input[split..].to_string(), Vec::new())], FinishReason::Stop).await;
                let text: String = events.iter().filter(|(kind, _)| kind.is_empty()).map(|(_, text)| text.as_str()).collect();
                assert_eq!(text, expected, "split{split}: {input}");
                let calls: Vec<_> = events.iter().filter(|(kind, _)| !kind.is_empty()).collect();
                assert_eq!(calls.len(), call_count, "split{split}: {events:?}");
                if call_count > 0 {
                    assert!(events.iter().position(|(kind, _)| !kind.is_empty()).unwrap() > 0);
                    assert!(events.last().unwrap().0.is_empty());
                }
            }
        }
    }

    async fn harmony_reasoning_jail_events(
        chunks: Vec<(String, Vec<u32>)>,
        finish_reason: FinishReason,
    ) -> Vec<(String, String)> {
        use crate::{GptOssReasoningParser, ReasoningParser};

        let mut reasoning = GptOssReasoningParser::new().unwrap();
        let mut upstream = Vec::new();
        for (text, tokens) in chunks {
            let delta = reasoning.parse_reasoning_streaming_with_context(&text, &tokens);
            upstream.extend(contextual_text_chunks(delta));
        }
        let final_delta = reasoning.finish_reasoning_stream_with_context();
        upstream.extend(contextual_text_chunks(final_delta));
        let repeated = reasoning.finish_reasoning_stream_with_context();
        assert!(repeated.normal_segments.is_empty());
        assert!(repeated.reasoning_text.is_empty());
        let mut finish = text_chunk("");
        finish.data.as_mut().unwrap().choices[0].finish_reason = Some(finish_reason);
        upstream.push(finish.into());
        let responses: Vec<_> = JailedStream::builder()
            .tool_call_parser("harmony")
            .reasoning_parser("gpt_oss")
            .build()
            .apply_with_context_and_finish_reason(stream::iter(upstream))
            .collect()
            .await;
        let mut events: Vec<(String, String)> = Vec::new();
        let mut finishes = Vec::new();
        for response in responses {
            assert!(response.error.is_none(), "jail returned an error");
            if let Some(data) = response.data {
                for choice in data.choices {
                    if let Some(finish) = choice.finish_reason {
                        finishes.push(finish);
                    }
                    for call in choice.delta.tool_calls.unwrap_or_default() {
                        let function = call.function.unwrap();
                        events.push((function.name.unwrap(), function.arguments.unwrap()));
                    }
                    if let Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(text)) =
                        choice.delta.content
                        && !text.is_empty()
                    {
                        if let Some((name, previous)) = events.last_mut()
                            && name.is_empty()
                        {
                            previous.push_str(&text);
                        } else {
                            events.push((String::new(), text.to_string()));
                        }
                    }
                }
            }
        }
        let expected_finish = if finish_reason == FinishReason::Stop
            && events.iter().any(|(name, _)| !name.is_empty())
        {
            FinishReason::ToolCalls
        } else {
            finish_reason
        };
        assert_eq!(finishes, vec![expected_finish]);
        events
    }

    #[tokio::test]
    async fn harmony_nonjson_replacement_delivers_answer_before_upstream_finish() {
        use crate::{GptOssReasoningParser, ReasoningParser};
        for channel in ["analysis", "commentary", "final", "finalx"] {
            let mut reasoning = GptOssReasoningParser::new().unwrap();
            let mut inputs = Vec::new();
            for text in [
                format!("<|channel|>{channel}<|message|>Before"),
                "<|start|>assistant<|channel|>final<|message|>".to_string(),
                "Done<|return|>".to_string(),
            ] {
                let delta = reasoning.parse_reasoning_streaming_incremental(&text, &[]);
                let mut input = text_chunk(&delta.normal_text);
                input.data.as_mut().unwrap().choices[0]
                    .delta
                    .reasoning_content = Some(delta.reasoning_text);
                inputs.push(input);
            }
            let upstream = stream::iter(inputs).chain(stream::once(std::future::pending()));
            let output = JailedStream::builder()
                .tool_call_parser("harmony")
                .build()
                .apply_with_finish_reason(upstream);
            tokio::pin!(output);
            let (normal, thought) =
                tokio::time::timeout(std::time::Duration::from_secs(5), async {
                    let mut normal = String::new();
                    let mut thought = String::new();
                    while let Some(response) = output.next().await {
                        assert!(response.error.is_none());
                        for choice in response.data.unwrap().choices {
                            assert!(choice.finish_reason.is_none());
                            assert!(choice.delta.tool_calls.is_none());
                            thought.push_str(
                                choice
                                    .delta
                                    .reasoning_content
                                    .as_deref()
                                    .unwrap_or_default(),
                            );
                            if let Some(ChatCompletionMessageContent::Text(text)) =
                                choice.delta.content
                            {
                                normal.push_str(&text);
                            }
                        }
                        if normal.ends_with("Done") {
                            return (normal, thought);
                        }
                    }
                    panic!("the unfinished upstream cannot terminate")
                })
                .await
                .expect("the answer must arrive before upstream finish");
            assert_eq!(
                normal,
                if channel == "analysis" {
                    "Done"
                } else {
                    "Before\nDone"
                }
            );
            assert_eq!(thought, if channel == "analysis" { "Before" } else { "" });
        }
    }

    #[tokio::test]
    async fn harmony_header_action_stops_keep_body_completion_and_progress() {
        use crate::{GptOssReasoningParser, ReasoningParser};

        let prefix = "<|channel|>commentary to=functions.unfinished<|message|>{}<|start|>assistant<|channel|>commentary to=functions.lookup <|return|>";
        let body = "<|message|>{\"city\":\"Paris\"}<|call|>";
        let input =
            format!("{prefix}{body}<|start|>assistant<|channel|>final<|message|>Done.<|return|>");
        let expected = vec![
            ("lookup".to_string(), "{\"city\":\"Paris\"}".to_string()),
            (String::new(), "Done.".to_string()),
        ];
        for split in 0..=input.len() {
            assert_eq!(
                harmony_reasoning_jail_events(
                    vec![
                        (input[..split].to_string(), vec![]),
                        (input[split..].to_string(), vec![])
                    ],
                    FinishReason::Stop,
                )
                .await,
                expected,
                "split {split}"
            );
        }
        for through_reasoning in [false, true] {
            let mut reasoning = GptOssReasoningParser::new().unwrap();
            let mut chunks = Vec::new();
            for text in [prefix, body] {
                let normal = if through_reasoning {
                    reasoning
                        .parse_reasoning_streaming_incremental(text, &[])
                        .normal_text
                } else {
                    text.to_string()
                };
                chunks.push(text_chunk(&normal));
            }
            let upstream = stream::iter(chunks).chain(stream::once(std::future::pending()));
            let output = JailedStream::builder()
                .tool_call_parser("harmony")
                .build()
                .apply_with_finish_reason(upstream);
            tokio::pin!(output);
            let calls = tokio::time::timeout(std::time::Duration::from_secs(5), async {
                while let Some(response) = output.next().await {
                    assert!(response.error.is_none());
                    if let Some(data) = response.data {
                        for choice in data.choices {
                            assert!(choice.finish_reason.is_none());
                            if let Some(calls) = choice.delta.tool_calls {
                                return calls;
                            }
                        }
                    }
                }
                panic!("the unfinished upstream cannot terminate")
            })
            .await
            .expect("the call must arrive before upstream finish");
            assert_eq!(calls.len(), 1);
            assert_eq!(
                calls[0].function.as_ref().unwrap().name.as_deref(),
                Some("lookup")
            );
            assert_eq!(
                calls[0].function.as_ref().unwrap().arguments.as_deref(),
                Some("{\"city\":\"Paris\"}")
            );
        }
        for ending in ["<|call|>", "<|return|>"] {
            let input = format!(
                "<|channel|>commentary to=functions.lookup<|message|>{{\"q\":1}}<|start|>assistant<|channel|>commentary to=functions.next {ending}"
            );
            assert_eq!(
                harmony_reasoning_jail_events(vec![(input, vec![])], FinishReason::Stop).await,
                vec![(
                    "lookup".to_string(),
                    "{\"q\":1}<|start|>assistant<|channel|>commentary to=functions.next"
                        .to_string()
                )],
            );
        }
    }

    #[tokio::test]
    async fn harmony_recipientless_json_preserves_public_stop_and_visible_order() {
        for (ending, expected) in [("<|call|>", "Done."), ("<|return|>", "{\"x\":1}\nDone.")] {
            let input = format!(
                "<|channel|>commentary <|constrain|>json<|message|>{{\"x\":1}}{ending}<|start|>assistant<|channel|>final<|message|>Done.<|return|>"
            );
            for finish in [FinishReason::Stop, FinishReason::Length] {
                for split in input.char_indices().map(|(i, _)| i).chain([input.len()]) {
                    let actual = harmony_reasoning_jail_events(
                        vec![
                            (input[..split].to_string(), vec![]),
                            (input[split..].to_string(), vec![]),
                        ],
                        finish,
                    )
                    .await;
                    assert_eq!(
                        actual,
                        vec![(String::new(), expected.to_string())],
                        "{ending}/{finish:?}/{split}"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn harmony_native_projection_preserves_header_domain() {
        use crate::tool_calling::parsers::detect_and_parse_tool_call_with_recovery;
        let names = [
            "f",
            "f/x",
            "f:x",
            "f+x",
            "@f",
            "f<x",
            "f\u{00a0}x",
            "f=x",
            "f|x",
            "f>x",
            "雪/☃",
            "f,x",
            "f[x]",
            "f\"x",
            "f\\x",
            "f{x}",
            "f#x",
            "🙂",
        ];
        for name in names {
            for channel in ["analysis", "commentary"] {
                for header in [
                    format!("<|channel|>{channel} to=functions.{name}"),
                    format!("<|channel|>{channel} functions.{name}"),
                    format!("<|start|>assistant to=functions.{name}<|channel|>{channel}"),
                    format!("<|start|>assistant functions.{name}<|channel|>{channel}"),
                ] {
                    let input = format!("{header}<|message|>{{\"q\":\"x\"}}<|return|>");
                    let (calls, text) =
                        detect_and_parse_tool_call_with_recovery(&input, Some("harmony"), None)
                            .await
                            .unwrap();
                    assert_eq!(calls.len(), 1);
                    assert_eq!(calls[0].function.name, name);
                    assert_eq!(calls[0].function.arguments, r#"{"q":"x"}"#);
                    assert_eq!(text.as_deref(), Some(""));
                    assert_eq!(
                        harmony_reasoning_jail_events(vec![(input, vec![])], FinishReason::Stop)
                            .await,
                        vec![(name.to_string(), r#"{"q":"x"}"#.to_string())]
                    );
                }
            }
        }
        for (header, prefix) in [
            (
                "<|start|>assistant to=functions.a/b<|channel|>commentary",
                "",
            ),
            ("<|channel|>commentary\u{00a0}to=functions.lookup", ""),
            ("<|start|>assistant functions.lookup<|channel|>analysis", ""),
            (
                "<|start|>assistant to=functions.lookup code<|channel|>commentary",
                "",
            ),
        ] {
            let name = if header.contains("a/b") {
                "a/b"
            } else {
                "lookup"
            };
            let arguments =
                r#"{"q":"<|channel|>commentary to=functions.fake<|message|>{}<|return|>雪"}"#;
            let input = format!("{header}<|message|>{arguments}<|return|>");
            let expected = vec![(name.to_string(), format!("{prefix}{arguments}"))];
            for split in (0..=input.len()).filter(|&i| input.is_char_boundary(i)) {
                assert_eq!(
                    harmony_reasoning_jail_events(
                        vec![
                            (input[..split].to_string(), vec![]),
                            (input[split..].to_string(), vec![])
                        ],
                        FinishReason::Length
                    )
                    .await,
                    expected,
                    "text split {split}: {input}"
                );
            }
        }
    }

    #[tokio::test]
    async fn harmony_native_header_whitespace_preserves_calls() {
        for channel in ["analysis", "commentary"] {
            for separator in [" ", "  ", "\t", "\n", "\r", "\x0b", "\x0c"] {
                for ending in ["<|call|>", "<|return|>"] {
                    let input = format!(
                        "<|channel|>{channel}{separator}to=functions.lookup<|message|>{{\"q\":\"x\"}}{ending}"
                    );
                    let expected = vec![("lookup".to_string(), r#"{"q":"x"}"#.to_string())];
                    for split in 0..=input.len() {
                        assert_eq!(
                            harmony_reasoning_jail_events(
                                vec![
                                    (input[..split].to_string(), vec![]),
                                    (input[split..].to_string(), vec![])
                                ],
                                FinishReason::Stop
                            )
                            .await,
                            expected,
                            "text split {split}: {input}"
                        );
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn harmony_recovered_recipient_keeps_malformed_argument_policy() {
        use crate::tool_calling::parsers::detect_and_parse_tool_call_with_recovery;
        use crate::{GptOssReasoningParser, ReasoningParser};

        let encoding = crate::tool_calling::harmony::harmony_parser::get_harmony_encoding()
            .await
            .as_ref()
            .unwrap();
        let arguments = r#"{"q":"oops 雪"#;
        let expected = vec![("lookup".to_string(), arguments.to_string())];
        for predecessor in [
            "",
            "<|channel|>commentary to=functions.bad<|message|>{\"x\":",
        ] {
            for channel in ["analysis", "commentary"] {
                for constraint in ["", "<|constrain|>json"] {
                    for ending in ["<|call|>", "<|return|>"] {
                        let input = format!(
                            "{predecessor}to=functions.lookup{constraint}<|channel|>{channel}<|message|>{arguments}{ending}"
                        );
                        let parsed = GptOssReasoningParser::new()
                            .unwrap()
                            .detect_and_parse_reasoning(&input, &[]);
                        assert_eq!(parsed.reasoning_text, "");
                        for raw in [&input, &parsed.normal_text] {
                            let (calls, visible) = detect_and_parse_tool_call_with_recovery(
                                raw,
                                Some("harmony"),
                                None,
                            )
                            .await
                            .unwrap();
                            let actual: Vec<_> = calls
                                .into_iter()
                                .map(|call| (call.function.name, call.function.arguments))
                                .collect();
                            assert_eq!(actual, expected, "direct/batch {input}");
                            assert_eq!(visible.as_deref(), Some(""));
                        }
                        for split in (0..=input.len()).filter(|&i| input.is_char_boundary(i)) {
                            assert_eq!(
                                harmony_reasoning_jail_events(
                                    vec![
                                        (input[..split].to_string(), vec![]),
                                        (input[split..].to_string(), vec![])
                                    ],
                                    FinishReason::Stop
                                )
                                .await,
                                expected,
                                "text split {split}: {input}"
                            );
                        }
                        let tokens = encoding.tokenizer().encode_with_special_tokens(&input);
                        for split in 0..=tokens.len() {
                            assert_eq!(
                                harmony_reasoning_jail_events(
                                    vec![
                                        (String::new(), tokens[..split].to_vec()),
                                        (String::new(), tokens[split..].to_vec())
                                    ],
                                    FinishReason::Length
                                )
                                .await,
                                expected,
                                "token split {split}: {input}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn harmony_interrupted_json_message_keeps_later_final() {
        let encoding = crate::tool_calling::harmony::harmony_parser::get_harmony_encoding()
            .await
            .as_ref()
            .unwrap();
        for arguments in [r#"{"q":"unfinished"}"#, r#"{"q":"to=browser 雪"}"#] {
            for final_prefix in ["<|start|>assistant", ""] {
                let chunks = vec![
                    "<|start|>",
                    "assistant to=functions.lookup",
                    "<|channel|>",
                    "commentary ",
                    "<|message|>",
                    arguments,
                    final_prefix,
                    "<|channel|>",
                    "final",
                    "<|message|>",
                    "recovered",
                    "<|return|>",
                ];
                let input = chunks.concat();
                let expected = vec![(String::new(), "recovered".to_string())];
                assert_eq!(
                    harmony_reasoning_jail_events(
                        chunks
                            .iter()
                            .map(|text| ((*text).to_string(), vec![]))
                            .collect(),
                        FinishReason::Stop
                    )
                    .await,
                    expected
                );
                for split in (0..=input.len()).filter(|&i| input.is_char_boundary(i)) {
                    assert_eq!(
                        harmony_reasoning_jail_events(
                            vec![
                                (input[..split].to_string(), vec![]),
                                (input[split..].to_string(), vec![])
                            ],
                            FinishReason::Length
                        )
                        .await,
                        expected,
                        "text split {split}: {input}"
                    );
                }
                let tokens = encoding.tokenizer().encode_with_special_tokens(&input);
                for split in 0..=tokens.len() {
                    assert_eq!(
                        harmony_reasoning_jail_events(
                            vec![
                                (String::new(), tokens[..split].to_vec()),
                                (String::new(), tokens[split..].to_vec())
                            ],
                            FinishReason::Stop
                        )
                        .await,
                        expected,
                        "token split {split}: {input}"
                    );
                }
            }
        }
    }

    async fn run_harmony_recovery_preserves_call_identity_and_wire_order_case(
        framing: &str,
        ending: &str,
        channel: &str,
        constraint: &str,
    ) {
        use crate::tool_calling::parsers::detect_and_parse_tool_call_with_recovery;
        use crate::{GptOssReasoningParser, ReasoningParser};

        let encoding = crate::tool_calling::harmony::harmony_parser::get_harmony_encoding()
            .await
            .as_ref()
            .unwrap();
        for malformed in [
            r#"{"x":"#,
            r#"{"q":"<|channel|>commentary to=functions.fake"}"#,
        ] {
            let prior =
                format!("{framing}<|channel|>commentary to=functions.first<|message|>{{}}{ending}");
            let next = format!(
                "to=functions.lookup{constraint}<|channel|>{channel}<|message|>{{\"path\":\"雪\"}}{ending}"
            );
            let input = format!(
                "{prior}<|start|>assistant<|channel|>commentary to=functions.bad<|message|>{malformed}{next}"
            );
            let expected = vec![
                ("first".to_string(), "{}".to_string()),
                ("lookup".to_string(), r#"{"path":"雪"}"#.to_string()),
            ];
            let reasoning = GptOssReasoningParser::new()
                .unwrap()
                .detect_and_parse_reasoning(&input, &[])
                .normal_text;
            for raw in [&input, &reasoning] {
                let (calls, visible) =
                    detect_and_parse_tool_call_with_recovery(raw, Some("harmony"), None)
                        .await
                        .unwrap();
                let actual: Vec<_> = calls
                    .into_iter()
                    .map(|call| (call.function.name, call.function.arguments))
                    .collect();
                assert_eq!(actual, expected, "direct/batch {input}");
                assert_eq!(visible.as_deref(), Some(""), "direct/batch {input}");
            }
            let tokens = encoding.tokenizer().encode_with_special_tokens(&input);
            for finish in [
                FinishReason::Stop,
                FinishReason::Length,
                FinishReason::ToolCalls,
            ] {
                for split in (0..=input.len()).filter(|&i| input.is_char_boundary(i)) {
                    assert_eq!(
                        harmony_reasoning_jail_events(
                            vec![
                                (input[..split].to_string(), vec![]),
                                (input[split..].to_string(), vec![])
                            ],
                            finish
                        )
                        .await,
                        expected,
                        "finish={finish:?}, text split {split}, framing={framing:?}, ending={ending:?}, channel={channel:?}, constraint={constraint:?}, malformed={malformed:?}"
                    );
                }
                for split in 0..=tokens.len() {
                    assert_eq!(
                        harmony_reasoning_jail_events(
                            vec![
                                (String::new(), tokens[..split].to_vec()),
                                (String::new(), tokens[split..].to_vec())
                            ],
                            finish
                        )
                        .await,
                        expected,
                        "finish={finish:?}, token split {split}, framing={framing:?}, ending={ending:?}, channel={channel:?}, constraint={constraint:?}, malformed={malformed:?}"
                    );
                }
            }
        }
    }

    macro_rules! harmony_recovery_case {
        ($name:ident, $framing:literal, $ending:literal, $channel:literal, $constraint:literal) => {
            #[tokio::test]
            async fn $name() {
                run_harmony_recovery_preserves_call_identity_and_wire_order_case(
                    $framing,
                    $ending,
                    $channel,
                    $constraint,
                )
                .await;
            }
        };
    }

    harmony_recovery_case!(
        harmony_recovery_preserves_call_identity_and_wire_order_unframed_call_analysis,
        "",
        "<|call|>",
        "analysis",
        ""
    );
    harmony_recovery_case!(
        harmony_recovery_preserves_call_identity_and_wire_order_unframed_call_analysis_json,
        "",
        "<|call|>",
        "analysis",
        "<|constrain|>json"
    );
    harmony_recovery_case!(
        harmony_recovery_preserves_call_identity_and_wire_order_unframed_call_commentary,
        "",
        "<|call|>",
        "commentary",
        ""
    );
    harmony_recovery_case!(
        harmony_recovery_preserves_call_identity_and_wire_order_unframed_call_commentary_json,
        "",
        "<|call|>",
        "commentary",
        "<|constrain|>json"
    );
    harmony_recovery_case!(
        harmony_recovery_preserves_call_identity_and_wire_order_unframed_return_analysis,
        "",
        "<|return|>",
        "analysis",
        ""
    );
    harmony_recovery_case!(
        harmony_recovery_preserves_call_identity_and_wire_order_unframed_return_analysis_json,
        "",
        "<|return|>",
        "analysis",
        "<|constrain|>json"
    );
    harmony_recovery_case!(
        harmony_recovery_preserves_call_identity_and_wire_order_unframed_return_commentary,
        "",
        "<|return|>",
        "commentary",
        ""
    );
    harmony_recovery_case!(
        harmony_recovery_preserves_call_identity_and_wire_order_unframed_return_commentary_json,
        "",
        "<|return|>",
        "commentary",
        "<|constrain|>json"
    );
    harmony_recovery_case!(
        harmony_recovery_preserves_call_identity_and_wire_order_framed_call_analysis,
        "<|start|>assistant",
        "<|call|>",
        "analysis",
        ""
    );
    harmony_recovery_case!(
        harmony_recovery_preserves_call_identity_and_wire_order_framed_call_analysis_json,
        "<|start|>assistant",
        "<|call|>",
        "analysis",
        "<|constrain|>json"
    );
    harmony_recovery_case!(
        harmony_recovery_preserves_call_identity_and_wire_order_framed_call_commentary,
        "<|start|>assistant",
        "<|call|>",
        "commentary",
        ""
    );
    harmony_recovery_case!(
        harmony_recovery_preserves_call_identity_and_wire_order_framed_call_commentary_json,
        "<|start|>assistant",
        "<|call|>",
        "commentary",
        "<|constrain|>json"
    );
    harmony_recovery_case!(
        harmony_recovery_preserves_call_identity_and_wire_order_framed_return_analysis,
        "<|start|>assistant",
        "<|return|>",
        "analysis",
        ""
    );
    harmony_recovery_case!(
        harmony_recovery_preserves_call_identity_and_wire_order_framed_return_analysis_json,
        "<|start|>assistant",
        "<|return|>",
        "analysis",
        "<|constrain|>json"
    );
    harmony_recovery_case!(
        harmony_recovery_preserves_call_identity_and_wire_order_framed_return_commentary,
        "<|start|>assistant",
        "<|return|>",
        "commentary",
        ""
    );
    harmony_recovery_case!(
        harmony_recovery_preserves_call_identity_and_wire_order_framed_return_commentary_json,
        "<|start|>assistant",
        "<|return|>",
        "commentary",
        "<|constrain|>json"
    );

    async fn check_harmony_reasoning_payload(arguments: serde_json::Value, channel: &str) {
        use crate::tool_calling::parsers::detect_and_parse_tool_call_with_recovery;
        use crate::{GptOssReasoningParser, ReasoningParser};

        let encoding = crate::tool_calling::harmony::harmony_parser::get_harmony_encoding()
            .await
            .as_ref()
            .unwrap();
        let arguments = arguments.to_string();
        for ending in ["<|call|>", "<|return|>"] {
            for framing in ["", "<|start|>assistant"] {
                let input = format!(
                    "{framing}<|channel|>{channel} to=functions.lookup<|message|>{arguments}{ending}<|start|>assistant<|channel|>commentary to=functions.second<|message|>{{}}{ending}<|start|>assistant<|channel|>final<|message|>Done.<|return|>"
                );
                let expected = vec![
                    ("lookup".to_string(), arguments.clone()),
                    ("second".to_string(), "{}".to_string()),
                    (String::new(), "Done.".to_string()),
                ];
                let tokens = encoding.tokenizer().encode_with_special_tokens(&input);
                for token_input in [false, true] {
                    let mut reasoning = GptOssReasoningParser::new().unwrap();
                    let parsed = if token_input {
                        reasoning.detect_and_parse_reasoning("", &tokens)
                    } else {
                        reasoning.detect_and_parse_reasoning(&input, &[])
                    };
                    assert!(parsed.reasoning_text.is_empty());
                    let (calls, normal) = detect_and_parse_tool_call_with_recovery(
                        &parsed.normal_text,
                        Some("harmony"),
                        None,
                    )
                    .await
                    .unwrap();
                    assert_eq!(calls.len(), 2, "{input}");
                    assert_eq!(calls[0].function.name, "lookup");
                    assert_eq!(calls[0].function.arguments, arguments);
                    assert_eq!(calls[1].function.name, "second");
                    assert_eq!(calls[1].function.arguments, "{}");
                    assert_eq!(normal.as_deref(), Some("Done."));
                }
                for finish_reason in [FinishReason::Stop, FinishReason::ToolCalls] {
                    for split in (0..=input.len()).filter(|&i| input.is_char_boundary(i)) {
                        let chunks = vec![
                            (input[..split].to_string(), vec![]),
                            (input[split..].to_string(), vec![]),
                        ];
                        assert_eq!(
                            harmony_reasoning_jail_events(chunks, finish_reason).await,
                            expected,
                            "text split {split}, {input}"
                        );
                    }
                    for split in 0..=tokens.len() {
                        let chunks = vec![
                            (String::new(), tokens[..split].to_vec()),
                            (String::new(), tokens[split..].to_vec()),
                        ];
                        assert_eq!(
                            harmony_reasoning_jail_events(chunks, finish_reason).await,
                            expected,
                            "token split {split}, {input}"
                        );
                    }
                }
            }
        }
    }

    const HARMONY_PAYLOAD_LITERAL: &str = "雪🌍 \\\" <|call|> <|return|> <|start|> <|end|> <|constrain|>json <|channel|>analysis<|message|>literal<|end|> <|channel|>commentary to=functions.fake<|message|>{}";

    macro_rules! harmony_reasoning_payload_cases {
        ($($name:ident: $channel:literal, $args:expr;)+) => {
            $(
                #[tokio::test]
                async fn $name() {
                    check_harmony_reasoning_payload($args, $channel).await;
                }
            )+
        };
    }

    harmony_reasoning_payload_cases! {
        harmony_reasoning_object_in_analysis: "analysis", serde_json::json!({"path": "a", "content": HARMONY_PAYLOAD_LITERAL});
        harmony_reasoning_array_in_analysis: "analysis", serde_json::json!([HARMONY_PAYLOAD_LITERAL]);
        harmony_reasoning_string_in_analysis: "analysis", serde_json::json!(HARMONY_PAYLOAD_LITERAL);
        harmony_reasoning_object_in_commentary: "commentary", serde_json::json!({"path": "a", "content": HARMONY_PAYLOAD_LITERAL});
        harmony_reasoning_array_in_commentary: "commentary", serde_json::json!([HARMONY_PAYLOAD_LITERAL]);
        harmony_reasoning_string_in_commentary: "commentary", serde_json::json!(HARMONY_PAYLOAD_LITERAL);
    }

    #[tokio::test]
    async fn harmony_reasoning_unclosed_strings_defer_raw_recovery_until_finish() {
        use crate::{GptOssReasoningParser, ReasoningParser};

        let encoding = crate::tool_calling::harmony::harmony_parser::get_harmony_encoding()
            .await
            .as_ref()
            .unwrap();
        for ending in ["<|call|>", "<|return|>"] {
            for suffix in [
                "",
                "<|start|>assistant<|channel|>final<|message|>Done.<|return|>",
            ] {
                let arguments = "{\"x\":\"雪 unfinished";
                let input = format!(
                    "<|channel|>commentary to=functions.raw<|message|>{arguments}{ending}{suffix}"
                );
                let mut expected = vec![("raw".to_string(), arguments.to_string())];
                if !suffix.is_empty() {
                    expected.push((String::new(), "Done.".to_string()));
                }
                let mut reasoning = GptOssReasoningParser::new().unwrap();
                assert!(
                    reasoning
                        .parse_reasoning_streaming_incremental(&input, &[])
                        .normal_text
                        .is_empty()
                );
                for split in (0..=input.len()).filter(|&i| input.is_char_boundary(i)) {
                    let chunks = vec![
                        (input[..split].to_string(), vec![]),
                        (input[split..].to_string(), vec![]),
                    ];
                    assert_eq!(
                        harmony_reasoning_jail_events(chunks, FinishReason::Stop).await,
                        expected,
                        "text split {split}, {input}"
                    );
                }
                let tokens = encoding.tokenizer().encode_with_special_tokens(&input);
                for split in 0..=tokens.len() {
                    let chunks = vec![
                        (String::new(), tokens[..split].to_vec()),
                        (String::new(), tokens[split..].to_vec()),
                    ];
                    assert_eq!(
                        harmony_reasoning_jail_events(chunks, FinishReason::ToolCalls).await,
                        expected,
                        "token split {split}, {input}"
                    );
                }
            }
        }
        for arguments in [
            "{\"x\":\"unfinished",
            "{\"x\":\"literal <|call|>\"}",
            "{\"x\":\"literal <|return|>\"}",
        ] {
            let input = format!("<|channel|>commentary to=functions.raw<|message|>{arguments}");
            let chunks = input.chars().map(|ch| (ch.to_string(), vec![])).collect();
            assert!(
                harmony_reasoning_jail_events(chunks, FinishReason::Stop)
                    .await
                    .is_empty()
            );
        }
    }

    #[tokio::test]
    async fn harmony_reasoning_role_first_recipient_keeps_argument_ownership() {
        use crate::tool_calling::parsers::detect_and_parse_tool_call_with_recovery;
        use crate::{GptOssReasoningParser, ReasoningParser};

        let encoding = crate::tool_calling::harmony::harmony_parser::get_harmony_encoding()
            .await
            .as_ref()
            .unwrap();
        let literal = "<|channel|>analysis<|message|>literal<|end|><|channel|>commentary to=functions.fake<|message|>{}<|call|>雪";
        for channel in ["analysis", "commentary"] {
            for ending in ["<|call|>", "<|return|>"] {
                for constraint in ["", "<|constrain|>json"] {
                    let arguments = serde_json::json!({"x": literal}).to_string();
                    let input = format!(
                        "<|start|>assistant to=functions.lookup{constraint}<|channel|>{channel}<|message|>{arguments}{ending}"
                    );
                    let expected = vec![("lookup".to_string(), arguments)];
                    let tokens = encoding.tokenizer().encode_with_special_tokens(&input);
                    for token_input in [false, true] {
                        let mut reasoning = GptOssReasoningParser::new().unwrap();
                        let parsed = if token_input {
                            reasoning.detect_and_parse_reasoning("", &tokens)
                        } else {
                            reasoning.detect_and_parse_reasoning(&input, &[])
                        };
                        let (calls, normal) = detect_and_parse_tool_call_with_recovery(
                            &parsed.normal_text,
                            Some("harmony"),
                            None,
                        )
                        .await
                        .unwrap();
                        assert_eq!(calls.len(), 1, "role-first batch token_input={token_input}");
                        assert_eq!(calls[0].function.name, expected[0].0);
                        assert_eq!(calls[0].function.arguments, expected[0].1);
                        assert_eq!(normal.as_deref(), Some(""));
                    }
                    for split in (0..=input.len()).filter(|&i| input.is_char_boundary(i)) {
                        assert_eq!(
                            harmony_reasoning_jail_events(
                                vec![
                                    (input[..split].to_string(), vec![]),
                                    (input[split..].to_string(), vec![])
                                ],
                                FinishReason::Stop
                            )
                            .await,
                            expected,
                            "role-first text split {split}"
                        );
                    }
                    for split in 0..=tokens.len() {
                        assert_eq!(
                            harmony_reasoning_jail_events(
                                vec![
                                    (String::new(), tokens[..split].to_vec()),
                                    (String::new(), tokens[split..].to_vec())
                                ],
                                FinishReason::ToolCalls
                            )
                            .await,
                            expected,
                            "role-first token split {split}"
                        );
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn harmony_reasoning_non_action_end_clears_directed_context() {
        let encoding = crate::tool_calling::harmony::harmony_parser::get_harmony_encoding()
            .await
            .as_ref()
            .unwrap();
        for channel in ["analysis", "commentary"] {
            let input = format!(
                "<|channel|>{channel} to=functions.unfinished<|message|>{{}}<|end|><|start|>assistant<|channel|>final<|message|>Done.<|return|>"
            );
            let expected = vec![(String::new(), "Done.".to_string())];
            for split in 0..=input.len() {
                assert_eq!(
                    harmony_reasoning_jail_events(
                        vec![
                            (input[..split].to_string(), vec![]),
                            (input[split..].to_string(), vec![])
                        ],
                        FinishReason::Stop
                    )
                    .await,
                    expected,
                    "non-action end text split {split}"
                );
            }
            let tokens = encoding.tokenizer().encode_with_special_tokens(&input);
            for split in 0..=tokens.len() {
                assert_eq!(
                    harmony_reasoning_jail_events(
                        vec![
                            (String::new(), tokens[..split].to_vec()),
                            (String::new(), tokens[split..].to_vec())
                        ],
                        FinishReason::ToolCalls
                    )
                    .await,
                    expected,
                    "non-action end token split {split}"
                );
            }
        }
    }

    #[test]
    fn test_split_partial_tool_call_start_harmony_short_suffix() {
        let jail = JailedStream::builder().tool_call_parser("harmony").build();

        assert_eq!(jail.split_partial_tool_call_start("< "), Some(("", "< ")));
        assert_eq!(jail.split_partial_tool_call_start("<|"), Some(("", "<|")));
        assert_eq!(
            jail.split_partial_tool_call_start("Django >= 4.2, <"),
            Some(("Django >= 4.2, ", "<"))
        );
        assert_eq!(jail.split_partial_tool_call_start("10"), None);
        assert_eq!(jail.split_partial_tool_call_start("<|channel|>comm"), None);
        assert_eq!(jail.split_partial_tool_call_start("a < b"), None);
    }

    #[test]
    fn test_merge_held_logprobs_then_resplit_keeps_entries() {
        let entry = |token: &str| dynamo_protocols::types::ChatCompletionTokenLogprob {
            token: token.to_string(),
            logprob: 0.0,
            token_id: None,
            bytes: None,
            top_logprobs: vec![],
        };
        let held = ChatChoiceLogprobs {
            content: Some(vec![entry("< ")]),
            refusal: None,
        };
        let current = ChatChoiceLogprobs {
            content: Some(vec![entry("x "), entry("< ")]),
            refusal: None,
        };
        let mut held_buf = Some(held);
        let combined = merge_held_logprobs(&mut held_buf, Some(current));
        let (prefix, suffix) = split_logprobs_at_chars(&combined, 3);
        let tokens = |lp: &Option<ChatChoiceLogprobs>| {
            lp.as_ref()
                .and_then(|l| l.content.clone())
                .map(|c| c.iter().map(|e| e.token.clone()).collect::<Vec<_>>())
                .unwrap_or_default()
        };
        // "x " crosses the 3-char boundary, so it rides with the suffix
        assert_eq!(tokens(&prefix), vec!["< "]);
        assert_eq!(tokens(&suffix), vec!["x ", "< "]);
        assert!(held_buf.is_none());
    }

    #[test]
    fn test_merge_held_logprobs_fills_missing_channels() {
        let entry = |token: &str| dynamo_protocols::types::ChatCompletionTokenLogprob {
            token: token.to_string(),
            logprob: 0.0,
            token_id: None,
            bytes: None,
            top_logprobs: vec![],
        };
        let held = ChatChoiceLogprobs {
            content: None,
            refusal: Some(vec![entry("no")]),
        };
        let current = ChatChoiceLogprobs {
            content: Some(vec![entry("x ")]),
            refusal: Some(vec![entry("go")]),
        };
        let mut held_buf = Some(held);
        let combined = merge_held_logprobs(&mut held_buf, Some(current));
        let combined = combined.expect("merge keeps the combined logprobs");
        let tok = |v: Option<Vec<dynamo_protocols::types::ChatCompletionTokenLogprob>>| {
            v.map(|c| c.iter().map(|e| e.token.clone()).collect::<Vec<_>>())
                .unwrap_or_default()
        };
        assert_eq!(tok(combined.content), vec!["x "]);
        assert_eq!(tok(combined.refusal), vec!["no", "go"]);
    }

    #[test]
    fn test_trailing_double_hold_keeps_first_hold_text_and_logprobs() {
        let jail_stream = JailedStream::builder().tool_call_parser("harmony").build();
        let mut state = ChoiceJailState::new(0, false, None);

        let entry = |token: &str| dynamo_protocols::types::ChatCompletionTokenLogprob {
            token: token.to_string(),
            logprob: 0.0,
            token_id: None,
            bytes: None,
            top_logprobs: vec![],
        };
        let lp = |tokens: &[&str]| {
            Some(ChatChoiceLogprobs {
                content: Some(tokens.iter().map(|t| entry(t)).collect::<Vec<_>>()),
                refusal: None,
            })
        };
        let choice = |tokens: &[&str]| ChatChoiceStream {
            index: 0,
            delta: dynamo_protocols::types::ChatCompletionStreamResponseDelta {
                role: None,
                content: None,
                tool_calls: None,
                function_call: None,
                refusal: None,
                reasoning_content: None,
            },
            logprobs: lp(tokens),
            finish_reason: None,
            token_ids: None,
        };

        let mut emissions = Vec::new();
        state.handle_trailing_content(
            "answer < ",
            &choice(&["answer", " ", "<", " "]),
            lp(&["answer", " ", "<", " "]),
            &jail_stream,
            &mut emissions,
        );
        state.handle_trailing_content(
            "more < ",
            &choice(&["more", " ", "<", " "]),
            lp(&["more", " ", "<", " "]),
            &jail_stream,
            &mut emissions,
        );

        // The first hold's text survives the second split: the second prefix
        // emission covers "< more " and only the final "< " stays held.
        assert_eq!(state.partial_match_buffer, "< ");
        // The held entries are the second chunk's tail; the first hold's
        // entries merged into the second prefix emission, not discarded.
        let held_tokens: Vec<String> = state
            .partial_logprobs_buffer
            .as_ref()
            .and_then(|l| l.content.clone())
            .map(|c| c.iter().map(|e| e.token.clone()).collect())
            .unwrap_or_default();
        assert_eq!(held_tokens, vec!["<", " "]);
    }

    #[test]
    fn test_split_logprobs_at_chars_partitions_token_entries() {
        let entry = |token: &str| dynamo_protocols::types::ChatCompletionTokenLogprob {
            token: token.to_string(),
            logprob: 0.0,
            token_id: None,
            bytes: None,
            top_logprobs: vec![],
        };
        let logprobs = ChatChoiceLogprobs {
            content: Some(vec![entry("x "), entry("< "), entry("10")]),
            refusal: None,
        };
        let (prefix, suffix) = split_logprobs_at_chars(&Some(logprobs.clone()), 2);
        let tokens = |lp: &Option<ChatChoiceLogprobs>| {
            lp.as_ref()
                .and_then(|l| l.content.clone())
                .map(|c| c.iter().map(|e| e.token.clone()).collect::<Vec<_>>())
                .unwrap_or_default()
        };
        assert_eq!(tokens(&prefix), vec!["x "]);
        assert_eq!(tokens(&suffix), vec!["< ", "10"]);

        let crossing = ChatChoiceLogprobs {
            content: Some(vec![entry("x<")]),
            refusal: Some(vec![entry("refused")]),
        };
        let (cross_pre, cross_suf) = split_logprobs_at_chars(&Some(crossing), 1);
        assert_eq!(tokens(&cross_pre), Vec::<String>::new());
        assert_eq!(tokens(&cross_suf), vec!["x<"]);
        assert_eq!(
            cross_pre
                .as_ref()
                .and_then(|l| l.refusal.as_ref().map(|r| r.len())),
            Some(1)
        );
        assert!(
            cross_suf
                .as_ref()
                .and_then(|l| l.refusal.as_ref())
                .is_none()
        );
    }

    #[tokio::test]
    async fn kimi_k3_partial_terminal_marker_logprobs_obey_policy() {
        let marker = "<|close|>mes";
        for finish in [FinishReason::Length, FinishReason::Stop] {
            let mut chunk = text_chunk_with_logprobs(marker);
            chunk.data.as_mut().unwrap().choices[0].finish_reason = Some(finish);
            let responses: Vec<_> = JailedStream::builder()
                .tool_call_parser("kimi_k3")
                .build()
                .apply(stream::iter([chunk]))
                .collect()
                .await;
            let expected = if finish == FinishReason::Length {
                ""
            } else {
                marker
            };
            assert_eq!(collect_text_content(&responses), expected);
            let tokens: String = collect_logprobs(&responses)
                .into_iter()
                .flatten()
                .flat_map(|lp| lp.content.into_iter().flatten())
                .map(|token| token.token)
                .collect();
            assert_eq!(tokens, expected);
            assert_eq!(
                responses.last().unwrap().data.as_ref().unwrap().choices[0].finish_reason,
                Some(finish)
            );
        }
    }

    #[tokio::test]
    async fn eof_tool_recovery_preserves_held_logprobs() {
        let input = "`<tool_call><function=f></function></tool_call>";
        for alias in ["qwen3_coder", "nemotron_nano"] {
            for split in [0, 1, input.len() / 2] {
                let jail = JailedStream::builder().tool_call_parser(alias).build();
                let responses: Vec<_> = jail
                    .apply_with_finish_reason(stream::iter([
                        text_chunk_with_logprobs(&input[..split]),
                        text_chunk_with_logprobs(&input[split..]),
                    ]))
                    .collect()
                    .await;
                assert_eq!(collect_tool_calls(&responses).len(), 1, "{alias}: {split}");
                let tokens: String = collect_logprobs(&responses)
                    .into_iter()
                    .flatten()
                    .flat_map(|logprobs| logprobs.content.unwrap_or_default())
                    .map(|entry| entry.token)
                    .collect();
                assert_eq!(tokens, input, "{alias}: {split}");
            }
        }
    }

    #[tokio::test]
    async fn test_tool_call_preserves_logprobs_single_chunk() {
        let jail = JailedStream::builder().tool_call_parser("hermes").build();

        let chunks = vec![text_chunk_with_logprobs(
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\": \"SF\"}}\n</tool_call>",
        )];

        let input_stream = Box::pin(stream::iter(chunks));
        let output_stream = jail.apply_with_finish_reason(input_stream);

        let responses: Vec<_> = output_stream.collect().await;
        let tool_calls = collect_tool_calls(&responses);
        assert_eq!(
            tool_calls.len(),
            1,
            "Expected 1 tool call, got {:?}",
            tool_calls
        );
        assert_eq!(tool_calls[0].0, "get_weather");

        // Logprobs must be preserved even though the entire output is a tool call
        let all_logprobs = collect_logprobs(&responses);
        let has_some_logprobs = all_logprobs.iter().any(|lp| lp.is_some());
        assert!(
            has_some_logprobs,
            "Logprobs should be preserved for tool call responses, got all None: {:?}",
            all_logprobs
        );
    }

    #[tokio::test]
    async fn test_tool_call_preserves_logprobs_multiple_chunks() {
        let jail = JailedStream::builder().tool_call_parser("hermes").build();

        let chunks = vec![
            text_chunk_with_logprobs("<tool_call>\n{\"name\": \"get_weather\", \"arguments\""),
            text_chunk_with_logprobs(": {\"location\": \"SF\"}}\n</tool_call>"),
        ];

        let input_stream = Box::pin(stream::iter(chunks));
        let output_stream = jail.apply_with_finish_reason(input_stream);

        let responses: Vec<_> = output_stream.collect().await;
        let tool_calls = collect_tool_calls(&responses);
        assert!(!tool_calls.is_empty(), "Expected tool calls, got none");

        let all_logprobs = collect_logprobs(&responses);
        let has_some_logprobs = all_logprobs.iter().any(|lp| lp.is_some());
        assert!(
            has_some_logprobs,
            "Logprobs should be preserved for tool call responses across chunks, got all None",
        );
    }

    #[tokio::test]
    async fn test_tool_call_with_text_preserves_logprobs() {
        let jail = JailedStream::builder().tool_call_parser("hermes").build();

        let chunks = vec![text_chunk_with_logprobs(
            "Let me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\": \"SF\"}}\n</tool_call>",
        )];

        let input_stream = Box::pin(stream::iter(chunks));
        let output_stream = jail.apply_with_finish_reason(input_stream);

        let responses: Vec<_> = output_stream.collect().await;
        let tool_calls = collect_tool_calls(&responses);
        assert_eq!(tool_calls.len(), 1);

        let all_logprobs = collect_logprobs(&responses);
        let has_some_logprobs = all_logprobs.iter().any(|lp| lp.is_some());
        assert!(
            has_some_logprobs,
            "Logprobs should be preserved for mixed text+tool_call responses",
        );

        // Verify the logprobs content is non-empty
        let logprob_entries: Vec<_> = all_logprobs
            .iter()
            .filter_map(|lp| lp.as_ref())
            .filter_map(|lp| lp.content.as_ref())
            .collect();
        assert!(
            logprob_entries.iter().any(|entries| !entries.is_empty()),
            "Logprobs content should have entries",
        );
    }

    #[tokio::test]
    async fn test_multi_tool_call_single_chunk() {
        let jail = JailedStream::builder().tool_call_parser("hermes").build();

        let chunks = vec![text_chunk(
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\": \"SF\"}}\n</tool_call>\n<tool_call>\n{\"name\": \"get_time\", \"arguments\": {\"timezone\": \"PST\"}}\n</tool_call>",
        )];

        let input_stream = Box::pin(stream::iter(chunks));
        let output_stream = jail.apply_with_finish_reason(input_stream);

        let responses: Vec<_> = output_stream.collect().await;
        let tool_calls = collect_tool_calls(&responses);

        assert!(
            tool_calls.len() >= 2,
            "Expected at least 2 tool calls, got {}: {:?}",
            tool_calls.len(),
            tool_calls
        );

        let names: Vec<&str> = tool_calls.iter().map(|(n, _)| n.as_str()).collect();
        assert!(
            names.contains(&"get_weather"),
            "Missing get_weather tool call. Got: {:?}",
            names
        );
        assert!(
            names.contains(&"get_time"),
            "Missing get_time tool call. Got: {:?}",
            names
        );
    }

    #[tokio::test]
    async fn test_multi_tool_call_multiple_chunks() {
        let jail = JailedStream::builder().tool_call_parser("hermes").build();

        let chunks = vec![
            text_chunk("<tool_call>\n{\"name\": \"get_weather\", \"arguments\""),
            text_chunk(
                ": {\"location\": \"SF\"}}\n</tool_call>\n<tool_call>\n{\"name\": \"get_time\"",
            ),
            text_chunk(", \"arguments\": {\"timezone\": \"PST\"}}\n</tool_call>"),
        ];

        let input_stream = Box::pin(stream::iter(chunks));
        let output_stream = jail.apply_with_finish_reason(input_stream);

        let responses: Vec<_> = output_stream.collect().await;
        let tool_calls = collect_tool_calls(&responses);

        assert!(
            tool_calls.len() >= 2,
            "Expected at least 2 tool calls, got {}: {:?}",
            tool_calls.len(),
            tool_calls
        );

        let names: Vec<&str> = tool_calls.iter().map(|(n, _)| n.as_str()).collect();
        assert!(
            names.contains(&"get_weather"),
            "Missing get_weather tool call. Got: {:?}",
            names
        );
        assert!(
            names.contains(&"get_time"),
            "Missing get_time tool call. Got: {:?}",
            names
        );
    }

    #[tokio::test]
    async fn test_trailing_text_not_re_jailed() {
        let jail = JailedStream::builder().tool_call_parser("hermes").build();

        let chunks = vec![text_chunk(
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\": \"SF\"}}\n</tool_call>\nDone!",
        )];

        let input_stream = Box::pin(stream::iter(chunks));
        let output_stream = jail.apply_with_finish_reason(input_stream);

        let responses: Vec<_> = output_stream.collect().await;
        let tool_calls = collect_tool_calls(&responses);

        assert_eq!(
            tool_calls.len(),
            1,
            "Expected exactly 1 tool call, got {}: {:?}",
            tool_calls.len(),
            tool_calls
        );
        assert_eq!(tool_calls[0].0, "get_weather");

        let all_text = collect_text_content(&responses);
        assert!(
            all_text.contains("Done!"),
            "Trailing text 'Done!' should appear in output. Got text: {:?}",
            all_text
        );
    }

    // --- #11045: synthesize tool_calls finish_reason when the stream lacks one ---
    // (ported from dynamo; adapted to the shared `Create` type — no `llm_metrics`)

    fn usage_only_chunk() -> Annotated<CreateChatCompletionStreamResponse> {
        Annotated {
            data: Some(CreateChatCompletionStreamResponse {
                id: "id-42".to_string(),
                object: "chat.completion.chunk".to_string(),
                created: 0,
                model: "test-model".to_string(),
                choices: vec![],
                usage: Some(dynamo_protocols::types::CompletionUsage {
                    prompt_tokens: 10,
                    completion_tokens: 5,
                    total_tokens: 15,
                    prompt_tokens_details: None,
                    completion_tokens_details: None,
                }),
                service_tier: None,
                system_fingerprint: None,
            }),
            id: None,
            event: None,
            comment: None,
            error: None,
        }
    }

    /// Build one data chunk whose choices have already emitted tool-call deltas.
    fn tool_call_choices_chunk(indices: &[u32]) -> Annotated<CreateChatCompletionStreamResponse> {
        let mut chunk = text_chunk("");
        let data = chunk.data.as_mut().expect("tool-call response data");
        #[allow(deprecated)]
        {
            data.choices = indices
                .iter()
                .map(|index| ChatChoiceStream {
                    index: *index,
                    delta: ChatCompletionStreamResponseDelta {
                        role: Some(Role::Assistant),
                        content: None,
                        tool_calls: Some(vec![ChatCompletionMessageToolCallChunk {
                            custom: None,
                            index: 0,
                            id: Some(format!("call-{index}")),
                            r#type: Some(FunctionType::Function),
                            function: Some(FunctionCallStream {
                                name: Some(format!("tool_{index}")),
                                arguments: Some("{}".to_string()),
                            }),
                        }]),
                        function_call: None,
                        refusal: None,
                        reasoning_content: None,
                    },
                    finish_reason: None,
                    logprobs: None,
                    token_ids: None,
                })
                .collect();
        }
        chunk
    }

    fn heartbeat() -> Annotated<CreateChatCompletionStreamResponse> {
        Annotated {
            data: None,
            id: None,
            event: None,
            comment: Some(vec!["heartbeat".to_string()]),
            error: None,
        }
    }

    fn final_finish_reason(
        responses: &[Annotated<CreateChatCompletionStreamResponse>],
    ) -> Option<FinishReason> {
        responses
            .iter()
            .filter_map(|r| r.data.as_ref())
            .flat_map(|d| d.choices.iter())
            .filter_map(|c| c.finish_reason)
            .next_back()
    }

    #[tokio::test]
    async fn jail_synthesizes_tool_calls_finish_reason_when_stream_lacks_one() {
        let jail = JailedStream::builder().tool_call_parser("hermes").build();
        let chunks = vec![text_chunk(
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\": \"SF\"}}\n</tool_call>",
        )];
        let output_stream = jail.apply_with_finish_reason(Box::pin(stream::iter(chunks)));
        let responses: Vec<_> = output_stream.collect().await;
        let tool_calls = collect_tool_calls(&responses);
        assert!(
            !tool_calls.is_empty(),
            "expected the hermes tool call to be parsed: {tool_calls:?}"
        );
        assert_eq!(tool_calls[0].0, "get_weather");
        assert_eq!(
            final_finish_reason(&responses),
            Some(FinishReason::ToolCalls),
            "backstop must synthesize ToolCalls when the stream ended without a finish_reason"
        );
    }

    #[tokio::test]
    async fn jail_does_not_synthesize_finish_reason_for_text_only_stream() {
        let jail = JailedStream::builder().tool_call_parser("hermes").build();
        let chunks = vec![text_chunk("hello world"), text_chunk("")];
        let output_stream = jail.apply_with_finish_reason(Box::pin(stream::iter(chunks)));
        let responses: Vec<_> = output_stream.collect().await;
        assert!(
            collect_tool_calls(&responses).is_empty(),
            "no tool calls expected"
        );
        assert_eq!(
            final_finish_reason(&responses),
            None,
            "text-only stream with no upstream finish_reason must not get a synthetic one"
        );
    }

    #[tokio::test]
    async fn jail_synthesizes_tool_calls_before_usage_only_chunk() {
        let jail = JailedStream::builder().tool_call_parser("hermes").build();
        let chunks = vec![
            heartbeat(),
            text_chunk(
                "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\": \"SF\"}}\n</tool_call>",
            ),
            usage_only_chunk(),
        ];
        let output_stream = jail.apply_with_finish_reason(Box::pin(stream::iter(chunks)));
        let responses: Vec<_> = output_stream.collect().await;
        assert_eq!(
            responses
                .first()
                .and_then(|response| response.comment.clone()),
            Some(vec!["heartbeat".to_string()]),
            "leading non-data annotations must pass through unchanged"
        );
        assert!(
            !collect_tool_calls(&responses).is_empty(),
            "expected the hermes tool call"
        );
        assert_eq!(
            final_finish_reason(&responses),
            Some(FinishReason::ToolCalls)
        );
        // The ToolCalls terminal chunk must precede the usage-only chunk.
        let finish_pos = responses.iter().position(|r| {
            r.data.as_ref().is_some_and(|d| {
                d.choices
                    .iter()
                    .any(|c| c.finish_reason == Some(FinishReason::ToolCalls))
            })
        });
        let usage_pos = responses.iter().position(|r| {
            r.data
                .as_ref()
                .is_some_and(|d| d.usage.is_some() && d.choices.is_empty())
        });
        let finish_pos = finish_pos.expect("no ToolCalls chunk emitted");
        let usage_pos = usage_pos.expect("no usage-only chunk in output");
        assert!(
            finish_pos < usage_pos,
            "ToolCalls chunk at {finish_pos} must precede the usage chunk at {usage_pos}"
        );
        let finish_data = responses[finish_pos].data.as_ref().unwrap();
        assert!(
            finish_data.usage.is_none(),
            "synthesized ToolCalls chunk must not repeat usage data"
        );
    }

    #[tokio::test]
    async fn jail_synthesizes_late_tool_choices_in_index_order() {
        let chunks = vec![
            usage_only_chunk(),
            tool_call_choices_chunk(&[2, 0, 1]),
            usage_only_chunk(),
        ];
        let responses: Vec<_> =
            JailedStream::fix_finish_reason(stream::iter(chunks), JailMode::MarkerBased, false)
                .collect()
                .await;
        let usage_positions: Vec<_> = responses
            .iter()
            .enumerate()
            .filter_map(|(position, response)| {
                response
                    .data
                    .as_ref()
                    .is_some_and(|data| data.choices.is_empty() && data.usage.is_some())
                    .then_some(position)
            })
            .collect();
        assert_eq!(
            usage_positions.len(),
            2,
            "both empty-choices chunks must pass through"
        );
        let terminals: Vec<_> = responses
            .iter()
            .enumerate()
            .flat_map(|(position, response)| {
                response.data.iter().flat_map(move |data| {
                    data.choices.iter().filter_map(move |choice| {
                        (choice.finish_reason == Some(FinishReason::ToolCalls))
                            .then_some((position, choice.index))
                    })
                })
            })
            .collect();
        assert_eq!(
            terminals
                .iter()
                .map(|(_, index)| *index)
                .collect::<Vec<_>>(),
            vec![0, 1, 2],
            "synthetic terminal chunks must be deterministic"
        );
        assert!(
            terminals.iter().all(|(position, _)| {
                usage_positions[0] < *position && *position < usage_positions[1]
            }),
            "terminal chunks must follow the early empty response and precede the final usage response"
        );
    }

    fn packed_call(
        index: u32,
        name: Option<&str>,
        args: &str,
    ) -> ChatCompletionMessageToolCallChunk {
        ChatCompletionMessageToolCallChunk {
            custom: None,
            index,
            id: name.map(|_| "call-1".to_string()),
            r#type: name.map(|_| FunctionType::Function),
            function: Some(FunctionCallStream {
                name: name.map(str::to_string),
                arguments: Some(args.to_string()),
            }),
        }
    }

    fn logprobs_of(tokens: &[&str]) -> Option<ChatChoiceLogprobs> {
        Some(ChatChoiceLogprobs {
            content: Some(
                tokens
                    .iter()
                    .map(
                        |token| dynamo_protocols::types::ChatCompletionTokenLogprob {
                            token: token.to_string(),
                            logprob: -0.5,
                            token_id: None,
                            bytes: None,
                            top_logprobs: Vec::new(),
                        },
                    )
                    .collect(),
            ),
            refusal: None,
        })
    }

    /// A completed jail's non-empty remainder beside this pass's guided fragment
    /// for the same call: one entry, the arguments in order, nothing dropped.
    #[test]
    fn pack_choices_folds_a_remainder_into_the_same_choice() {
        let fragment = create_choice_stream(
            0,
            Some(Role::Assistant),
            "",
            Some(vec![packed_call(0, None, "{\"a\": ")]),
            None,
            logprobs_of(&["t0"]),
        );
        let remainder = create_choice_stream(
            0,
            Some(Role::Assistant),
            "",
            Some(vec![packed_call(0, None, "1}")]),
            Some(FinishReason::ToolCalls),
            logprobs_of(&["t1"]),
        );

        let frames = pack_choices(vec![
            ChoiceEmission::ToolCall(fragment),
            ChoiceEmission::ToolCall(remainder),
        ]);

        assert_eq!(frames.len(), 1);
        let packed = &frames[0];
        assert_eq!(packed.len(), 1);
        let calls = packed[0].delta.tool_calls.as_ref().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0].function.as_ref().unwrap().arguments.as_deref(),
            Some("{\"a\": 1}")
        );
        assert_eq!(packed[0].delta.role, Some(Role::Assistant));
        assert_eq!(packed[0].finish_reason, Some(FinishReason::ToolCalls));
        let tokens: Vec<_> = packed[0]
            .logprobs
            .as_ref()
            .unwrap()
            .content
            .as_ref()
            .unwrap()
            .iter()
            .map(|t| t.token.as_str())
            .collect();
        assert_eq!(tokens, ["t0", "t1"]);
    }

    /// A second call opening at the same choice stays its own tool-call entry.
    #[test]
    fn pack_choices_keeps_distinct_calls_apart() {
        let first = create_choice_stream(
            0,
            None,
            "",
            Some(vec![packed_call(0, Some("a"), "{}")]),
            None,
            None,
        );
        let second = create_choice_stream(
            0,
            None,
            "",
            Some(vec![packed_call(1, Some("b"), "{}")]),
            None,
            None,
        );

        let frames = pack_choices(vec![
            ChoiceEmission::ToolCall(first),
            ChoiceEmission::ToolCall(second),
        ]);

        assert_eq!(frames.len(), 1);
        let packed = &frames[0];
        assert_eq!(packed.len(), 1);
        let names: Vec<_> = packed[0]
            .delta
            .tool_calls
            .as_ref()
            .unwrap()
            .iter()
            .map(|c| (c.index, c.function.as_ref().unwrap().name.clone().unwrap()))
            .collect();
        assert_eq!(names, [(0, "a".to_string()), (1, "b".to_string())]);
    }

    /// An entry that cannot fold without losing data opens the next frame, so no
    /// frame carries one index twice; other choices are untouched.
    #[test]
    fn pack_choices_moves_unmergeable_entries_to_the_next_frame() {
        let mut parts = create_choice_stream(0, None, "", None, None, None);
        parts.delta.content = Some(ChatCompletionMessageContent::Parts(Vec::new()));
        let text = create_choice_stream(0, None, "after", None, None, None);
        let other = create_choice_stream(1, None, "other", None, None, None);

        let frames = pack_choices(vec![
            ChoiceEmission::PassThrough(parts),
            ChoiceEmission::PassThrough(other),
            ChoiceEmission::PassThrough(text),
        ]);

        let indices: Vec<Vec<u32>> = frames
            .iter()
            .map(|frame| frame.iter().map(|c| c.index).collect())
            .collect();
        assert_eq!(indices, [vec![0, 1], vec![0]]);
        assert!(matches!(
            frames[0][0].delta.content,
            Some(ChatCompletionMessageContent::Parts(_))
        ));
    }

    /// Pending reasoning and a call finalized at EOF for the same choice arrive as
    /// separate, ordered frames, each holding the choice index once. Kimi K3 is
    /// the parser that emits the reasoning as its own entry, so it drives this.
    #[tokio::test]
    async fn reasoning_and_tool_call_are_separate_frames_at_eof() {
        let mut chunk = text_chunk(concat!(
            "<|open|>tools<|sep|>",
            "<|open|>call tool=\"calc\" index=\"1\"<|sep|>",
            "<|open|>argument key=\"x\" type=\"number\"<|sep|>323",
            "<|close|>argument<|sep|><|close|>call<|sep|>",
        ));
        chunk.data.as_mut().expect("response").choices[0]
            .delta
            .reasoning_content = Some("Compute it.".to_string());

        let responses = apply_kimi_k3(vec![chunk]).await;
        let frames: Vec<&Vec<ChatChoiceStream>> = responses
            .iter()
            .filter_map(|response| response.data.as_ref())
            .map(|response| &response.choices)
            .filter(|choices| !choices.is_empty())
            .collect();

        assert_eq!(
            collect_tool_calls(&responses),
            vec![("calc".to_string(), r#"{"x":323}"#.to_string())]
        );
        for frame in &frames {
            let indices: Vec<u32> = frame.iter().map(|c| c.index).collect();
            assert!(
                indices
                    .iter()
                    .enumerate()
                    .all(|(i, x)| !indices[..i].contains(x)),
                "duplicate choice index in {indices:?}"
            );
        }
        let choices: Vec<&ChatChoiceStream> = frames.iter().flat_map(|f| f.iter()).collect();
        assert!(choices.iter().all(|c| {
            c.delta.reasoning_content.is_none()
                || c.delta.tool_calls.as_ref().is_none_or(Vec::is_empty)
        }));
        let reasoning_at = choices
            .iter()
            .position(|c| c.delta.reasoning_content.is_some())
            .expect("reasoning emitted");
        let call_at = choices
            .iter()
            .position(|c| c.delta.tool_calls.as_ref().is_some_and(|t| !t.is_empty()))
            .expect("call emitted");
        assert!(reasoning_at < call_at, "reasoning must precede the call");
    }

    #[tokio::test]
    async fn harmony_visible_json_keeps_quoted_headers_across_public_stream_splits() {
        use crate::tool_calling::parsers::detect_and_parse_tool_call_with_recovery;
        use crate::{GptOssReasoningParser, ReasoningParser};

        let encoding = crate::tool_calling::harmony::harmony_parser::get_harmony_encoding()
            .await
            .as_ref()
            .unwrap();
        let literal = "escaped \" \\ 雪 <|channel|>analysis<|message|>literal<|end|><|channel|>commentary to=functions.fake<|message|>{}<|call|><|return|>";
        let call = "<|start|>assistant<|channel|>commentary to=functions.real<|message|>{}<|call|>";
        for body in [
            serde_json::json!(literal),
            serde_json::json!({"example": literal}),
            serde_json::json!([literal]),
        ] {
            let body = body.to_string();
            let final_message =
                format!("<|start|>assistant<|channel|>final<|message|>{body}<|return|>");
            for (input, expected) in [
                (final_message.clone(), vec![(String::new(), body.clone())]),
                (
                    format!("{final_message}{call}"),
                    vec![
                        (String::new(), body.clone()),
                        ("real".to_string(), "{}".to_string()),
                    ],
                ),
                (
                    format!("{call}{final_message}"),
                    vec![
                        ("real".to_string(), "{}".to_string()),
                        (String::new(), body.clone()),
                    ],
                ),
            ] {
                let mut reasoning = GptOssReasoningParser::new().unwrap();
                let parsed = reasoning.detect_and_parse_reasoning(&input, &[]);
                let (calls, normal) = detect_and_parse_tool_call_with_recovery(
                    &parsed.normal_text,
                    Some("harmony"),
                    None,
                )
                .await
                .unwrap();
                assert_eq!(
                    calls
                        .iter()
                        .map(|call| (call.function.name.clone(), call.function.arguments.clone()))
                        .collect::<Vec<_>>(),
                    expected
                        .iter()
                        .filter(|(name, _)| !name.is_empty())
                        .cloned()
                        .collect::<Vec<_>>(),
                    "{input}"
                );
                assert_eq!(normal.as_deref(), Some(body.as_str()), "{input}");
                for split in (0..=input.len()).filter(|&index| input.is_char_boundary(index)) {
                    let chunks = vec![
                        (input[..split].to_string(), vec![]),
                        (input[split..].to_string(), vec![]),
                    ];
                    assert_eq!(
                        harmony_reasoning_jail_events(chunks, FinishReason::Stop).await,
                        expected,
                        "text split {split}, {input}"
                    );
                }
                let tokens = encoding.tokenizer().encode_with_special_tokens(&input);
                for split in 0..=tokens.len() {
                    let chunks = vec![
                        (String::new(), tokens[..split].to_vec()),
                        (String::new(), tokens[split..].to_vec()),
                    ];
                    assert_eq!(
                        harmony_reasoning_jail_events(chunks, FinishReason::Stop).await,
                        expected,
                        "token split {split}, {input}"
                    );
                }
            }
        }
    }

    #[test]
    fn harmony_visible_json_progress_tracks_message_lines_and_choice_lifecycle() {
        let jail = JailedStream::builder().tool_call_parser("harmony").build();
        let mut state = ChoiceJailState::new(0, false, None);
        assert_eq!(
            state.harmony_visible_prefix_len("  {\"x\":\"<|chan", &jail),
            "  {\"x\":\"<|chan".len()
        );
        assert!(state.harmony_visible.in_json());
        let close = "nel|>\"}<|channel|>commentary";
        assert_eq!(
            state.harmony_visible_prefix_len(close, &jail),
            "nel|>\"}".len()
        );
        assert!(!state.harmony_visible.in_json());
        assert_eq!(
            state.harmony_visible_prefix_len("Preamble\n\"<|chan", &jail),
            "Preamble\n\"<|chan".len()
        );
        assert!(state.harmony_visible.in_string());
        state.end_jail();
        assert!(!state.harmony_visible.in_json());
        assert_eq!(
            state.harmony_visible_prefix_len("\"<|call|>\"", &jail),
            "\"<|call|>\"".len()
        );
        let mut other = ChoiceJailState::new(1, false, None);
        assert_eq!(
            other.harmony_visible_prefix_len("ordinary prose", &jail),
            "ordinary prose".len()
        );
        assert!(!other.harmony_visible.in_json());
        assert_eq!(
            other.harmony_visible_prefix_len(" {\"x\":\"<|chan", &jail),
            " {\"x\":\"<|chan".len()
        );
        assert!(other.harmony_visible.in_string());
        for suffix in ["<", "< ", "<|", "<| \t"] {
            let mut state = ChoiceJailState::new(0, false, None);
            let text = format!("{{\"x\":\"tail {suffix}");
            assert_eq!(state.harmony_visible_prefix_len(&text, &jail), text.len());
            assert!(state.harmony_visible.in_string());
            let mut state = ChoiceJailState::new(0, false, None);
            let text = format!("tail {suffix}");
            assert_eq!(
                state.harmony_visible_prefix_len(&text, &jail),
                "tail ".len()
            );
            assert!(!state.harmony_visible.in_string());
        }
    }

    #[tokio::test]
    async fn harmony_visible_json_preserves_logprobs_and_terminal_ownership() {
        let body = serde_json::json!({"example": "雪 <|channel|>commentary to=functions.fake<|message|>{}<|call|>"}).to_string();
        let input =
            format!("{body}<|channel|>commentary to=functions.real<|message|>{{}}<|return|>");
        for split in (0..=input.len()).filter(|&index| input.is_char_boundary(index)) {
            let mut chunks = vec![
                text_chunk_with_logprobs(&input[..split]),
                text_chunk_with_logprobs(&input[split..]),
            ];
            let expected_records: Vec<_> = chunks
                .iter()
                .flat_map(|chunk| chunk.data.as_ref().unwrap().choices.iter())
                .flat_map(|choice| choice.logprobs.as_ref().unwrap().content.clone().unwrap())
                .collect();
            let mut finish = text_chunk("");
            finish.data.as_mut().unwrap().choices[0].finish_reason = Some(FinishReason::Stop);
            chunks.push(finish);
            let responses: Vec<_> = JailedStream::builder()
                .tool_call_parser("harmony")
                .build()
                .apply_with_finish_reason(stream::iter(chunks))
                .collect()
                .await;
            assert_eq!(collect_stream_content(&responses), body, "split {split}");
            assert_eq!(
                collect_tool_calls(&responses),
                vec![("real".to_string(), "{}".to_string())],
                "split {split}"
            );
            let choices: Vec<_> = responses
                .iter()
                .flat_map(|response| response.data.iter())
                .flat_map(|response| &response.choices)
                .collect();
            let actual_records: Vec<_> = choices
                .iter()
                .flat_map(|choice| choice.logprobs.iter())
                .flat_map(|logprobs| logprobs.content.clone().unwrap_or_default())
                .collect();
            assert_eq!(actual_records, expected_records, "split {split}");
            assert_eq!(
                choices
                    .iter()
                    .filter_map(|choice| choice.finish_reason)
                    .collect::<Vec<_>>(),
                vec![FinishReason::ToolCalls],
                "split {split}"
            );
        }
    }

    #[tokio::test]
    async fn harmony_visible_json_survives_visible_message_boundaries_and_inline_prose() {
        use crate::tool_calling::parsers::detect_and_parse_tool_call_with_recovery;
        use crate::{GptOssReasoningParser, ReasoningParser};

        let encoding = crate::tool_calling::harmony::harmony_parser::get_harmony_encoding()
            .await
            .as_ref()
            .unwrap();
        let literal = "雪 <|channel|>commentary to=functions.fake<|message|>{}<|return|>";
        for body in [
            serde_json::json!(literal),
            serde_json::json!({"example": literal}),
            serde_json::json!([literal]),
        ] {
            let body = body.to_string();
            let mut cases = vec![
                (
                    format!(
                        "<|channel|>final<|message|>{{}}<|end|><|start|>assistant<|channel|>final<|message|>{body}<|return|>"
                    ),
                    format!("{{}}\n{body}"),
                ),
                (
                    format!(
                        "<|channel|>commentary<|message|>Preamble<|end|><|start|>assistant<|channel|>final<|message|>{body}<|return|>"
                    ),
                    format!("Preamble\n{body}"),
                ),
            ];
            if matches!(body.as_bytes().first(), Some(b'{' | b'[')) {
                cases.push((
                    format!("<|channel|>final<|message|>Example: {body}<|return|>"),
                    format!("Example: {body}"),
                ));
            }
            for (input, visible) in cases {
                let mut reasoning = GptOssReasoningParser::new().unwrap();
                let parsed = reasoning.detect_and_parse_reasoning(&input, &[]);
                let (calls, normal) = detect_and_parse_tool_call_with_recovery(
                    &parsed.normal_text,
                    Some("harmony"),
                    None,
                )
                .await
                .unwrap();
                assert!(calls.is_empty(), "{input}");
                assert_eq!(normal.as_deref(), Some(visible.as_str()), "{input}");
                let expected = vec![(String::new(), visible)];
                for split in (0..=input.len()).filter(|&index| input.is_char_boundary(index)) {
                    let chunks = vec![
                        (input[..split].to_string(), vec![]),
                        (input[split..].to_string(), vec![]),
                    ];
                    assert_eq!(
                        harmony_reasoning_jail_events(chunks, FinishReason::Stop).await,
                        expected,
                        "text split {split}, {input}"
                    );
                }
                let tokens = encoding.tokenizer().encode_with_special_tokens(&input);
                for split in 0..=tokens.len() {
                    let chunks = vec![
                        (String::new(), tokens[..split].to_vec()),
                        (String::new(), tokens[split..].to_vec()),
                    ];
                    assert_eq!(
                        harmony_reasoning_jail_events(chunks, FinishReason::Stop).await,
                        expected,
                        "token split {split}, {input}"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn harmony_unclosed_visible_json_never_becomes_a_call_in_the_pipeline() {
        use crate::tool_calling::parsers::detect_and_parse_tool_call_with_recovery;
        use crate::{GptOssReasoningParser, ReasoningParser};

        for ending in ["<|call|>", "<|return|>"] {
            for prefix in ["", "Example: "] {
                let body = format!(
                    "{prefix}{{\"example\":\"<|channel|>commentary to=functions.fake<|message|>{{}}{ending}"
                );
                let input = format!("<|channel|>final<|message|>{body}<|return|>");
                let mut reasoning = GptOssReasoningParser::new().unwrap();
                let parsed = reasoning.detect_and_parse_reasoning(&input, &[]);
                let (calls, normal) = detect_and_parse_tool_call_with_recovery(
                    &parsed.normal_text,
                    Some("harmony"),
                    None,
                )
                .await
                .unwrap();
                assert!(calls.is_empty(), "{input}");
                assert!(
                    normal.as_deref().unwrap().starts_with(&body),
                    "{input}: {normal:?}"
                );
                for split in (0..=input.len()).filter(|&index| input.is_char_boundary(index)) {
                    let chunks = vec![
                        (input[..split].to_string(), vec![]),
                        (input[split..].to_string(), vec![]),
                    ];
                    let events = harmony_reasoning_jail_events(chunks, FinishReason::Stop).await;
                    assert!(
                        events.iter().all(|(name, _)| name.is_empty()),
                        "split {split}, {input}: {events:?}"
                    );
                    let visible: String = events.into_iter().map(|(_, text)| text).collect();
                    assert!(
                        visible.starts_with(&body),
                        "split {split}, {input}: {visible}"
                    );
                }
            }
        }
    }
}
