// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unified GPT-OSS parser over the incremental Harmony message reader.

mod encoding;
mod reader;

use super::shared_input::SharedInput;
use reader::DeltaReader;
use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::panic::{RefUnwindSafe, UnwindSafe};

use encoding::harmony_gpt_oss_encoding;
use openai_harmony::HarmonyEncoding;
use openai_harmony::chat::Role;

use crate::tool_calling::arguments::{parsed_json_literal, raw_json_literal, valid_json_reader};
use crate::tool_calling::traits::{Result, Tool, ToolCallDelta};
use crate::unified::{
    GuidedChannel, GuidedGrammar, GuidedReasoning, GuidedRouted, NativeUnified, ResponseFraming,
    UnifiedParser, UnifiedParserInit, UnifiedParserInputCapabilities, UnifiedParserOutput,
    UnifiedParserStartingState, UnifiedToolOutputMode,
};

const START: &str = "<|start|>";
const CHANNEL: &str = "<|channel|>";
const FORMAT: &str = "<|constrain|>";
const MESSAGE: &str = "<|message|>";
const MESSAGE_END: &str = "<|end|>";
pub(crate) const TURN_END: &str = "<|return|>";
const HANDOFF: &str = "<|call|>";
const CONTROL_MARKERS: &[&str] = &[
    START,
    CHANNEL,
    FORMAT,
    MESSAGE,
    MESSAGE_END,
    TURN_END,
    HANDOFF,
];
const GUIDED_LITERAL_ESCAPE: char = '\u{e000}';

// Distinct suffixes keep adjacent '<' and literal escape characters reversible.
fn shield_guided_literals(text: &str) -> String {
    let mut shielded = String::with_capacity(text.len());
    for ch in text.chars() {
        if ch == GUIDED_LITERAL_ESCAPE {
            shielded.push(GUIDED_LITERAL_ESCAPE);
            shielded.push('e');
        } else if ch == '<' {
            shielded.push(GUIDED_LITERAL_ESCAPE);
            shielded.push('l');
        } else {
            shielded.push(ch);
        }
    }
    shielded
}

fn restore_guided_literals(text: &str) -> String {
    let mut restored = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == GUIDED_LITERAL_ESCAPE {
            match chars.peek() {
                Some('e') => {
                    chars.next();
                    restored.push(GUIDED_LITERAL_ESCAPE);
                }
                Some('l') => {
                    chars.next();
                    restored.push('<');
                }
                _ => restored.push(ch),
            }
        } else {
            restored.push(ch);
        }
    }
    restored
}

fn harmony_encoding() -> Result<&'static HarmonyEncoding> {
    harmony_gpt_oss_encoding()
        .as_ref()
        .map_err(encoding_unavailable)
}

/// The load result is cached, so its error is only borrowed and cannot become this
/// error's source. Format it with `{:#}` to keep its whole chain in the message: the
/// outermost context alone ("loading GPT-OSS Harmony encoding") hides why the load
/// failed, for example the DNS or HTTP error behind a failed vocabulary download.
fn encoding_unavailable(error: &anyhow::Error) -> anyhow::Error {
    anyhow::anyhow!("Harmony encoding unavailable: {error:#}")
}

/// Collected once: `CoreBPE::encode_with_special_tokens` rebuilds this set (~1,090 strings) per call.
static GLOBAL_HARMONY_SPECIAL_TOKENS: std::sync::OnceLock<HashSet<&'static str>> =
    std::sync::OnceLock::new();

pub(crate) const TOKEN_PROMPT_PREFIX: super::TokenPromptPrefix = super::TokenPromptPrefix {
    encode: encode_harmony,
    empty_assistant_prefix: "<|start|>assistant",
    batch_prefix: |output| {
        output
            .trim_start()
            .starts_with("to=")
            .then_some("<|start|>assistant")
    },
};

pub fn encode_harmony(text: &str) -> anyhow::Result<Vec<u32>> {
    let encoding = harmony_encoding()?;
    let special =
        GLOBAL_HARMONY_SPECIAL_TOKENS.get_or_init(|| encoding.tokenizer().special_tokens());
    Ok(encoding.tokenizer().encode(text, special).0)
}

pub fn decode_harmony(token_ids: &[u32]) -> anyhow::Result<String> {
    Ok(harmony_encoding()?.tokenizer().decode_utf8(token_ids)?)
}

fn token_id(marker: &str) -> Result<u32> {
    let ids = encode_harmony(marker)?;
    match ids.as_slice() {
        [id] => Ok(*id),
        _ => anyhow::bail!("Harmony marker {marker:?} encoded as {} tokens", ids.len()),
    }
}

fn take_utf8_prefix(pending: &mut Vec<u8>, incoming: &[u8]) -> (String, Option<usize>) {
    pending.extend_from_slice(incoming);
    match std::str::from_utf8(pending) {
        Ok(text) => {
            let text = text.to_string();
            pending.clear();
            (text, None)
        }
        Err(error) if error.error_len().is_none() => {
            let valid_up_to = error.valid_up_to();
            let text = std::str::from_utf8(&pending[..valid_up_to])
                .expect("UTF-8 decoder marked this prefix valid")
                .to_string();
            *pending = pending[valid_up_to..].to_vec();
            (text, None)
        }
        Err(error) => {
            let replaced_bytes = pending.len() - error.valid_up_to();
            let text = String::from_utf8_lossy(pending).into_owned();
            pending.clear();
            (text, Some(replaced_bytes))
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Route {
    Reasoning,
    Text,
    Tool { name: String, raw_python: bool },
    Suppress,
}

fn implicit_recipient_prefix(text: &str) -> Option<&str> {
    let trimmed = text.trim_start();
    if "assistant".starts_with(trimmed) {
        return Some("");
    }
    let trimmed = if let Some(rest) = trimmed.strip_prefix("assistant") {
        let recipient = rest.trim_start_matches(|ch: char| ch.is_ascii() && ch.is_whitespace());
        if recipient.len() == rest.len() {
            return None;
        }
        recipient
    } else {
        trimmed
    };
    ("to=".starts_with(trimmed)
        || trimmed.strip_prefix("to=").is_some_and(|recipient| {
            recipient
                .trim_end_matches(|ch: char| ch.is_ascii_whitespace())
                .chars()
                .all(|ch| !ch.is_ascii_whitespace())
        }))
    .then_some(trimmed)
}

#[derive(Clone)]
struct QuotedControlTail {
    tokens: SharedInput<[u32]>,
    content: SharedInput<str>,
    utf8: Vec<u8>,
    boundary: crate::tool_calling::scan::JsonValueBoundary,
    pending_visible_json: bool,
}

struct HarmonyRuntime {
    encoding: HarmonyEncoding,
    allow_implicit_channel_header: bool,
    legacy_tool_compatibility: bool,
    raw_python: bool,
    parser: DeltaReader,
    marker_ids: HashMap<u32, &'static str>,
    start_id: u32,
    message_id: u32,
    handoff_id: u32,
    inside_message: bool,
    in_body: bool,
    replaced_channel_header: bool,
    route: Option<Route>,
    call_content: SharedInput<str>,
    call_cursor: Option<super::GuidedJsonCursor>,
    active_call_index: usize,
    call_json: crate::tool_calling::scan::JsonValueBoundary,
    quoted_control_tail: Option<QuotedControlTail>,
    next_call_index: usize,
    text_pending: String,
    outside_pending: Vec<u32>,
    finished: bool,
}

impl HarmonyRuntime {
    fn checkpoint(&mut self) {
        self.call_content.checkpoint();
        if let Some(tail) = &mut self.quoted_control_tail {
            tail.tokens.checkpoint();
            tail.content.checkpoint();
        }
    }

    fn fork_continuation(&self) -> Self {
        Self {
            encoding: self.encoding.clone(),
            allow_implicit_channel_header: self.allow_implicit_channel_header,
            legacy_tool_compatibility: self.legacy_tool_compatibility,
            raw_python: self.raw_python,
            parser: self.parser.fork_continuation(),
            marker_ids: self.marker_ids.clone(),
            start_id: self.start_id,
            message_id: self.message_id,
            handoff_id: self.handoff_id,
            inside_message: self.inside_message,
            in_body: self.in_body,
            replaced_channel_header: self.replaced_channel_header,
            route: self.route.clone(),
            call_content: self.call_content.clone(),
            call_cursor: self.call_cursor.clone(),
            active_call_index: self.active_call_index,
            call_json: self.call_json.clone(),
            quoted_control_tail: self.quoted_control_tail.clone(),
            next_call_index: self.next_call_index,
            text_pending: self.text_pending.clone(),
            outside_pending: self.outside_pending.clone(),
            finished: self.finished,
        }
    }
    fn new(
        encoding: HarmonyEncoding,
        allow_implicit_channel_header: bool,
        legacy_tool_compatibility: bool,
    ) -> Result<Self> {
        let mut marker_ids = HashMap::new();
        for marker in CONTROL_MARKERS {
            marker_ids.insert(token_id(marker)?, *marker);
        }
        Ok(Self {
            parser: DeltaReader::new(encoding.clone())?,
            allow_implicit_channel_header,
            legacy_tool_compatibility,
            raw_python: false,
            start_id: token_id(START)?,
            message_id: token_id(MESSAGE)?,
            handoff_id: token_id(HANDOFF)?,
            encoding,
            marker_ids,
            inside_message: false,
            in_body: false,
            replaced_channel_header: false,
            route: None,
            call_content: SharedInput::default(),
            call_cursor: None,
            active_call_index: 0,
            call_json: Default::default(),
            quoted_control_tail: None,
            next_call_index: 0,
            text_pending: String::new(),
            outside_pending: Vec::new(),
            finished: false,
        })
    }

    fn route_current_message(&self) -> Route {
        if self.parser.current_role() != Some(Role::Assistant) {
            return Route::Suppress;
        }
        if let Some(recipient) = self.parser.current_recipient() {
            if !self.legacy_tool_compatibility && !recipient.starts_with(FORMAT) {
                let name = recipient.strip_prefix("functions.").unwrap_or(recipient);
                if name.is_empty() {
                    return Route::Suppress;
                }
                if recipient != "all" {
                    return Route::Tool {
                        name: name.to_string(),
                        raw_python: self.raw_python && recipient == "python",
                    };
                }
            }
            if let Some(name) = recipient.strip_prefix("functions.")
                && !name.is_empty()
                && name
                    .chars()
                    .all(|ch| ch.is_alphanumeric() || matches!(ch, '_' | '.' | '-'))
            {
                // The legacy tool API only recognizes commentary calls. The
                // native Unified parser accepts recipient routing on any channel.
                return if self.legacy_tool_compatibility
                    && self.parser.current_channel() != Some("commentary")
                {
                    Route::Suppress
                } else {
                    Route::Tool {
                        name: name.to_string(),
                        raw_python: false,
                    }
                };
            }
            // openai-harmony 0.0.8 reports a lone content-type field as a
            // recipient. It must not suppress a response_format final message.
            if !recipient.starts_with(FORMAT)
                && (self.legacy_tool_compatibility || recipient != "all")
            {
                return Route::Suppress;
            }
        }
        match self.parser.current_channel() {
            Some("analysis") => Route::Reasoning,
            Some("commentary") if self.legacy_tool_compatibility => Route::Suppress,
            _ => Route::Text,
        }
    }

    fn begin_prefilled_message(
        &mut self,
        starting_state: UnifiedParserStartingState,
    ) -> Result<()> {
        let channel = match starting_state {
            UnifiedParserStartingState::None => return Ok(()),
            UnifiedParserStartingState::Reasoning => "analysis",
            UnifiedParserStartingState::Response => "final",
        };
        let prefix = format!("{START}assistant{CHANNEL}{channel}{MESSAGE}");
        let ids = encode_harmony(&prefix)?;
        for id in ids {
            self.process_token(id, &mut UnifiedParserOutput::default())?;
        }
        Ok(())
    }

    fn feed_text(&mut self, delta: &str, output: &mut UnifiedParserOutput) -> Result<()> {
        if self.finished {
            anyhow::bail!("cannot push to a finished Harmony parser");
        }
        self.text_pending.push_str(delta);
        let held =
            super::marker_prefix_suffix_len(&self.text_pending, CONTROL_MARKERS.iter().copied());
        let safe_len = self.text_pending.len().saturating_sub(held);
        if safe_len == 0 {
            return Ok(());
        }
        let safe = self.text_pending[..safe_len].to_string();
        self.text_pending.drain(..safe_len);
        let ids = encode_harmony(&safe)?;
        for id in ids {
            self.process_token(id, output)?;
        }
        Ok(())
    }

    fn feed_token_ids(
        &mut self,
        token_ids: &[u32],
        output: &mut UnifiedParserOutput,
    ) -> Result<()> {
        if self.finished {
            anyhow::bail!("cannot push to a finished Harmony parser");
        }
        for &id in token_ids {
            self.process_token(id, output)?;
        }
        Ok(())
    }

    fn decode_token_ids_for_guided(
        &self,
        token_ids: &[u32],
        pending_token_bytes: &mut Vec<u8>,
    ) -> Result<String> {
        let mut output = String::new();
        let mut ordinary = Vec::new();
        let flush_ordinary = |ordinary: &mut Vec<u32>,
                              output: &mut String,
                              pending: &mut Vec<u8>,
                              encoding: &HarmonyEncoding|
         -> Result<()> {
            if ordinary.is_empty() {
                return Ok(());
            }
            let bytes = encoding.tokenizer().decode_bytes(ordinary.as_slice())?;
            ordinary.clear();
            let (text, invalid_bytes) = take_utf8_prefix(pending, &bytes);
            if let Some(replaced_bytes) = invalid_bytes {
                tracing::warn!(
                    why = "invalid_harmony_token_utf8",
                    replaced_bytes,
                    "replaced an invalid Harmony token fragment"
                );
            }
            output.push_str(&shield_guided_literals(&text));
            Ok(())
        };
        let encoding = &self.encoding;
        for &id in token_ids {
            if let Some(marker) = self.marker_ids.get(&id) {
                flush_ordinary(&mut ordinary, &mut output, pending_token_bytes, encoding)?;
                if !pending_token_bytes.is_empty() {
                    tracing::warn!(
                        why = "incomplete_harmony_token_utf8",
                        skipped_bytes = pending_token_bytes.len(),
                        "discarded an incomplete Harmony token fragment before a control token"
                    );
                    pending_token_bytes.clear();
                }
                output.push_str(marker);
            } else {
                ordinary.push(id);
            }
        }
        flush_ordinary(&mut ordinary, &mut output, pending_token_bytes, encoding)?;
        Ok(output)
    }

    fn flush_outside_pending(&mut self, output: &mut UnifiedParserOutput) {
        if !self.outside_pending.is_empty() {
            match self.encoding.tokenizer().decode_utf8(&self.outside_pending) {
                Ok(text) => {
                    self.advance_call_json(&text);
                    self.call_content.append(&text);
                    output.push_text(text);
                }
                Err(_) => tracing::warn!(
                    why = "incomplete_harmony_utf8",
                    skipped_tokens = self.outside_pending.len(),
                    "discarded an incomplete UTF-8 fragment"
                ),
            }
            self.outside_pending.clear();
        }
    }

    fn process_token(&mut self, id: u32, output: &mut UnifiedParserOutput) -> Result<()> {
        if self.quoted_control_tail.is_some() {
            return self.buffer_quoted_control(id, output);
        }
        if !self.inside_message {
            let marker = self.marker_ids.get(&id).copied();
            if !self.legacy_tool_compatibility
                && marker.is_some()
                && self.visible_json_prefix_is_valid()
            {
                self.begin_quoted_control_tail();
                return self.buffer_quoted_control(id, output);
            }
            let implicit_header = (self.allow_implicit_channel_header
                && matches!(marker, Some(CHANNEL | MESSAGE | FORMAT)))
            .then(|| {
                self.encoding
                    .tokenizer()
                    .decode_utf8(&self.outside_pending)
                    .ok()
            })
            .flatten()
            .and_then(|text| {
                let header = implicit_recipient_prefix(&text)?;
                (text.trim() == "assistant"
                    || header
                        .trim()
                        .strip_prefix("to=")
                        .is_some_and(|recipient| !recipient.is_empty()))
                .then(|| header.trim().to_string())
            });
            if id == self.start_id || (marker == Some(CHANNEL) && implicit_header.is_none()) {
                self.flush_outside_pending(output);
            }
            if id == self.start_id {
                self.inside_message = true;
                self.replaced_channel_header = false;
                self.call_content.clear();
                self.call_json = Default::default();
                self.process_parser_token(id, output)?;
            } else if self.allow_implicit_channel_header
                && (marker == Some(CHANNEL)
                    || (implicit_header.is_some() && matches!(marker, Some(MESSAGE | FORMAT))))
            {
                self.outside_pending.clear();
                let header = implicit_header
                    .filter(|header| !header.is_empty())
                    .map(|header| format!(" {header}"))
                    .unwrap_or_default();
                // The header separator is grammar, independent of how BPE split its whitespace.
                let prefix = encode_harmony(&format!("{START}assistant{header}"))?;
                for prefix_id in prefix {
                    self.process_token(prefix_id, output)?;
                }
                self.process_token(id, output)?;
            } else if self.marker_ids.contains_key(&id) {
                // An orphan control ends the pending prefix: bytes on its two
                // sides must never combine into a synthetic recipient header.
                self.flush_outside_pending(output);
                tracing::warn!(
                    why = "orphan_harmony_control",
                    skipped_tokens = 1,
                    "discarded an orphan Harmony control token"
                );
            } else {
                self.outside_pending.push(id);
                if let Ok(text) = self.encoding.tokenizer().decode_utf8(&self.outside_pending) {
                    if self.allow_implicit_channel_header
                        && implicit_recipient_prefix(&text).is_some()
                    {
                        return Ok(());
                    }
                    self.outside_pending.clear();
                    self.advance_call_json(&text);
                    self.call_content.append(&text);
                    output.push_text(text);
                }
            }
            return Ok(());
        }

        let marker_text = self.marker_ids.get(&id).copied();
        if !self.legacy_tool_compatibility && !self.in_body && marker_text == Some(CHANNEL) {
            let skipped_tokens = self.parser.restart_channel_header(id)?;
            if skipped_tokens > 0 {
                self.replaced_channel_header = true;
                tracing::warn!(
                    why = "harmony_replaced_unfinished_channel",
                    skipped_tokens,
                    "discarded unfinished channel metadata"
                );
            }
        }
        if !self.legacy_tool_compatibility
            && self.in_body
            && matches!(self.route, Some(Route::Tool { .. }))
            && marker_text == Some(CHANNEL)
            && !matches!(
                &self.route,
                Some(Route::Tool {
                    raw_python: true,
                    ..
                })
            )
            && !self.call_json.inside_string()
        {
            let content = self.call_content.view();
            let raw = content.slice(0..content.len());
            let mut values = serde_json::Deserializer::from_str(&raw)
                .into_iter::<Box<serde_json::value::RawValue>>();
            let recipient = values.next().filter(|result| result.is_ok()).and_then(|_| {
                let suffix = &raw[values.byte_offset()..];
                let header = implicit_recipient_prefix(suffix)?;
                header
                    .strip_prefix("to=")
                    .filter(|name| !name.is_empty())
                    .map(|_| header.trim().to_string())
            });
            if let Some(recipient) = recipient {
                tracing::warn!(
                    why = "harmony_recipient_after_unterminated_call",
                    skipped_bytes = content.len(),
                    "resumed at an explicit recipient after a complete JSON body"
                );
                let prefix = encode_harmony(&format!("{START}assistant {recipient}"))?;
                for token in prefix {
                    self.process_token(token, output)?;
                }
                return self.process_parser_token(id, output);
            }
        }
        if !self.legacy_tool_compatibility
            && self.in_body
            && matches!(self.route, Some(Route::Text))
            && marker_text.is_some()
            && self.visible_json_prefix_is_valid()
        {
            self.begin_quoted_control_tail();
            return self.buffer_quoted_control(id, output);
        }
        if !self.legacy_tool_compatibility
            && self.in_body
            && matches!(self.route, Some(Route::Tool { .. }))
            && self.call_json.inside_string()
            && matches!(marker_text, Some(START | MESSAGE_END | TURN_END | HANDOFF))
        {
            // A control token can be quoted data or a boundary after malformed
            // JSON. Keep only that ambiguous tail until valid JSON or EOF settles it.
            self.begin_quoted_control_tail();
            return self.buffer_quoted_control(id, output);
        }

        // The legacy API treated a real handoff token as the call boundary even
        // when malformed JSON left its string unterminated.
        if self.in_body
            && matches!(self.route, Some(Route::Tool { .. }))
            && self.call_json.inside_string()
            && !(self.legacy_tool_compatibility && id == self.handoff_id)
            && let Some(marker) = marker_text
        {
            for ordinary_id in self.encoding.tokenizer().encode_ordinary(marker) {
                self.process_parser_token(ordinary_id, output)?;
            }
            return Ok(());
        }

        if id == self.start_id {
            // Preserve text held by an incomplete header before resynchronizing.
            // Recovery keeps analysis out of visible text and rejects recipients.
            if !self.in_body {
                self.recover_header(output)?;
            }
            tracing::warn!(
                why = "harmony_resync_at_start",
                recovered_tokens = 1,
                "restarted Harmony parsing at a new message boundary"
            );
            self.parser = DeltaReader::new(self.encoding.clone())?;
            self.inside_message = true;
            self.replaced_channel_header = false;
            self.in_body = false;
            self.route = None;
            self.call_content.clear();
            self.call_json = Default::default();
            self.process_parser_token(id, output)?;
            return Ok(());
        }

        self.process_parser_token(id, output)
    }

    fn process_parser_token(&mut self, id: u32, output: &mut UnifiedParserOutput) -> Result<()> {
        let prior_messages = self.parser.message_count();
        if let Err(error) = self.parser.process(id) {
            if self.legacy_tool_compatibility
                && id == self.handoff_id
                && let Some(Route::Tool { name, raw_python }) = self.route.clone()
            {
                self.finish_tool_call(&name, raw_python, output);
            }
            tracing::warn!(why = "malformed_harmony_message", skipped_tokens = 1, error = %error, "discarded malformed Harmony input and resumed at the next message");
            self.parser = DeltaReader::new(self.encoding.clone())?;
            self.inside_message = false;
            self.in_body = false;
            self.route = None;
            self.call_content.clear();
            self.call_json = Default::default();
            if id == self.message_id && !self.legacy_tool_compatibility {
                self.parser.suppress_body();
                self.inside_message = true;
                self.replaced_channel_header = false;
                self.in_body = true;
                self.route = Some(Route::Suppress);
            }
            return Ok(());
        }

        if id == self.message_id && self.inside_message && !self.in_body {
            self.in_body = true;
            self.route = Some(self.route_current_message());
            self.call_cursor = None;
            if !self.legacy_tool_compatibility
                && let Some(Route::Tool { name, raw_python }) = &self.route
            {
                self.active_call_index = self.next_call_index;
                self.next_call_index += 1;
                if !raw_python {
                    self.call_cursor = Some(super::GuidedJsonCursor::named(name));
                }
            }
            self.call_content.clear();
            self.call_json = Default::default();
        }

        let skipped_items = self.parser.take_skipped_pending();
        if skipped_items > 0 {
            tracing::warn!(
                why = "incomplete_harmony_utf8",
                skipped_items,
                "discarded undecoded Harmony token or byte fragments at a message boundary"
            );
        }
        if self.in_body
            && let Some(delta) = self.parser.last_content_delta().map(str::to_owned)
        {
            match self.route.as_ref().unwrap_or(&Route::Suppress) {
                Route::Reasoning => output.push_reasoning(delta),
                Route::Text => {
                    self.advance_call_json(&delta);
                    self.call_content.append(&delta);
                    output.push_text(delta);
                }
                Route::Tool { .. } => {
                    self.advance_call_json(&delta);
                    self.call_content.append(&delta);
                    if let Some(cursor) = &mut self.call_cursor {
                        let mut calls = Vec::new();
                        cursor.advance_view(self.call_content.view(), &mut calls);
                        for mut call in calls {
                            call.tool_index = self.active_call_index;
                            output.push_call(call);
                        }
                    }
                }
                Route::Suppress => {}
            }
        }

        let messages = self.parser.message_count();
        if messages > prior_messages {
            if let Some(Route::Tool { name, raw_python }) = self.route.clone() {
                if id == self.handoff_id
                    || (!self.legacy_tool_compatibility
                        && matches!(
                            self.marker_ids.get(&id).copied(),
                            Some(MESSAGE_END | TURN_END)
                        ))
                {
                    self.finish_tool_call(&name, raw_python, output);
                } else {
                    tracing::warn!(
                        why = "tool_message_without_handoff",
                        skipped_bytes = self.call_content.len(),
                        "discarded an unterminated Harmony tool call"
                    );
                }
            }
            self.inside_message = false;
            self.in_body = false;
            self.route = None;
            self.call_content.clear();
            self.call_json = Default::default();
        }
        Ok(())
    }

    fn advance_call_json(&mut self, text: &str) {
        if matches!(
            &self.route,
            Some(Route::Tool {
                raw_python: true,
                ..
            })
        ) {
            return;
        }
        for character in text.chars() {
            self.call_json.advance(character);
        }
    }

    fn visible_json_prefix_is_valid(&mut self) -> bool {
        if !self.call_json.inside_json_string() {
            return false;
        }
        match serde_json::from_reader::<_, serde::de::IgnoredAny>(self.call_content.view().reader())
        {
            Err(error) if error.is_eof() => true,
            _ => {
                self.call_json.invalidate();
                false
            }
        }
    }

    fn begin_quoted_control_tail(&mut self) {
        self.quoted_control_tail = Some(QuotedControlTail {
            tokens: SharedInput::default(),
            content: SharedInput::default(),
            utf8: Vec::new(),
            boundary: self.call_json.clone(),
            pending_visible_json: false,
        });
    }

    fn buffer_quoted_control(&mut self, id: u32, output: &mut UnifiedParserOutput) -> Result<()> {
        if self
            .quoted_control_tail
            .as_ref()
            .is_some_and(|tail| tail.pending_visible_json && tail.utf8.is_empty())
            && self.marker_ids.contains_key(&id)
        {
            self.flush_quoted_control(output)?;
            return self.process_token(id, output);
        }
        let visible = !self.inside_message || matches!(self.route, Some(Route::Text));
        let tail = self
            .quoted_control_tail
            .as_mut()
            .expect("quoted tail exists");
        tail.tokens.push(id);
        let bytes = self.encoding.tokenizer().decode_bytes([id])?;
        let (text, invalid) = take_utf8_prefix(&mut tail.utf8, &bytes);
        if let Some(replaced_bytes) = invalid {
            tracing::warn!(
                why = "invalid_harmony_token_utf8",
                replaced_bytes,
                "replaced an invalid Harmony token fragment"
            );
        }
        let prior_tail_len = tail.content.len();
        let mut completed_at = None;
        let mut invalid_control = false;
        for (at, character) in text.char_indices() {
            invalid_control |= tail.boundary.inside_json_string() && character < ' ';
            if tail.boundary.advance(character) {
                completed_at = Some(at + character.len_utf8());
            }
        }
        tail.content.append(&text);
        if visible
            && (invalid_control
                || (tail.pending_visible_json
                    && text
                        .chars()
                        .any(|ch| !matches!(ch, ' ' | '\t' | '\r' | '\n'))))
        {
            tail.pending_visible_json = false;
            return self.recover_quoted_control(output);
        }
        if let Some(completed_at) = completed_at {
            let scalar = std::io::BufReader::new(self.call_content.view().reader())
                .bytes()
                .find(|byte| !matches!(byte, Ok(b' ' | b'\t' | b'\r' | b'\n')))
                .is_some_and(|byte| matches!(byte, Ok(b'"')));
            let mut started = false;
            let mut ended = false;
            let contains_header = scalar
                && tail.tokens.iter().copied().any(|token| {
                    started |= ended && token == self.start_id;
                    ended =
                        match self.marker_ids.get(&token) {
                            Some(marker) => matches!(*marker, MESSAGE_END | TURN_END | HANDOFF),
                            None => {
                                ended
                                    && self.encoding.tokenizer().decode_bytes([token]).is_ok_and(
                                        |bytes| bytes.iter().all(u8::is_ascii_whitespace),
                                    )
                            }
                        };
                    started && token == self.message_id
                });
            let bytes = if visible && !contains_header {
                self.call_content.len() + prior_tail_len + completed_at
            } else {
                self.call_content.len() + tail.content.len()
            };
            let valid = tail.utf8.is_empty()
                && valid_json_reader(
                    self.call_content
                        .view()
                        .reader()
                        .chain(tail.content.view().reader())
                        .take(bytes as u64),
                );
            if visible && contains_header {
                if !valid {
                    return self.recover_quoted_control(output);
                }
                // A quote in the next message can close this candidate prefix.
                tail.pending_visible_json = true;
            } else if valid {
                self.flush_quoted_control(output)?;
            }
        }
        Ok(())
    }

    fn flush_quoted_control(&mut self, output: &mut UnifiedParserOutput) -> Result<()> {
        let tail = self.quoted_control_tail.take().expect("quoted tail exists");
        if !self.inside_message {
            let content = tail.content.view();
            let text = content.slice(0..content.len());
            self.advance_call_json(&text);
            self.call_content.append(&text);
            output.push_text(text.into_owned());
            return Ok(());
        }
        for token in tail.tokens.iter().copied() {
            if let Some(marker) = self.marker_ids.get(&token) {
                for ordinary in self.encoding.tokenizer().encode_ordinary(marker) {
                    self.process_parser_token(ordinary, output)?;
                }
            } else {
                self.process_parser_token(token, output)?;
            }
        }
        Ok(())
    }

    fn recover_quoted_control(&mut self, output: &mut UnifiedParserOutput) -> Result<()> {
        if let Some(tail) = self.quoted_control_tail.as_ref()
            && !tail.utf8.is_empty()
        {
            tracing::warn!(
                why = "incomplete_harmony_quoted_utf8",
                pending_bytes = tail.utf8.len(),
                "replayed an undecodable quoted suffix through message recovery"
            );
        }
        if self
            .quoted_control_tail
            .as_ref()
            .is_some_and(|tail| tail.pending_visible_json && tail.utf8.is_empty())
        {
            return self.flush_quoted_control(output);
        }
        let Some(tail) = self.quoted_control_tail.take() else {
            return Ok(());
        };
        if !self.inside_message || matches!(self.route, Some(Route::Text)) {
            tracing::warn!(
                why = "malformed_harmony_visible_json",
                recovered_tokens = tail.tokens.len(),
                "replayed ambiguous visible JSON through message recovery"
            );
            self.call_json = Default::default();
            self.call_content.clear();
            if !self.inside_message {
                self.begin_prefilled_message(UnifiedParserStartingState::Response)?;
            }
            for id in tail.tokens.iter().copied() {
                self.process_token(id, output)?;
            }
            return Ok(());
        }
        let mut candidate = None;
        let mut start = None;
        for (at, &token) in tail.tokens.iter().enumerate() {
            if token == self.start_id {
                candidate = Some(at);
            } else if token == self.message_id
                && let Some(header_start) = candidate.take()
                && let Ok(header) = self
                    .encoding
                    .tokenizer()
                    .decode_utf8(tail.tokens.view().slice(header_start + 1..at).as_ref())
                && header
                    .split(|ch: char| ch.is_whitespace() || ch == '<')
                    .next()
                    == Some("assistant")
            {
                start = Some(header_start);
                break;
            }
        }
        tracing::warn!(
            why = "malformed_harmony_quoted_control",
            skipped_bytes = self.call_content.len(),
            recovered_tokens = start.map_or(0, |at| tail.tokens.len() - at),
            "settled an ambiguous Harmony boundary after malformed JSON"
        );
        self.parser = DeltaReader::new(self.encoding.clone())?;
        self.inside_message = false;
        self.in_body = false;
        self.route = None;
        self.call_content.clear();
        self.call_cursor = None;
        self.call_json = Default::default();
        if let Some(start) = start {
            for id in tail.tokens.iter().skip(start).copied() {
                self.process_token(id, output)?;
            }
        }
        Ok(())
    }

    fn finish_tool_call(&mut self, name: &str, raw_python: bool, output: &mut UnifiedParserOutput) {
        let content = self.call_content.view();
        if raw_python {
            output.push_call(ToolCallDelta {
                tool_index: self.active_call_index,
                name: Some(name.to_string()),
                arguments: serde_json::to_string(&content.slice(0..content.len()))
                    .expect("string JSON encoding"),
                complete: true,
            });
            return;
        }
        let empty = content.is_whitespace();
        if !empty && !valid_json_reader(content.reader()) && !self.legacy_tool_compatibility {
            tracing::warn!(
                why = "invalid_harmony_tool_arguments",
                skipped_bytes = content.len(),
                "discarded malformed Harmony tool arguments"
            );
            return;
        }
        if let Some(cursor) = &self.call_cursor {
            let committed = cursor.committed().first();
            // Previously released bytes belong to the caller. Do not copy the
            // shared prefix just to discard it again on the completion path.
            let arguments = if committed.is_some() {
                content
                    .slice(cursor.released_end()..content.len())
                    .into_owned()
            } else if empty {
                "{}".to_string()
            } else {
                content.slice(0..content.len()).into_owned()
            };
            output.push_call(ToolCallDelta {
                tool_index: self.active_call_index,
                name: committed.is_none().then(|| name.to_string()),
                arguments,
                complete: true,
            });
        } else {
            let arguments = if empty {
                "{}".to_string()
            } else {
                let raw = content.slice(0..content.len());
                if self.legacy_tool_compatibility && raw_json_literal(&raw).is_some() {
                    parsed_json_literal(&raw)
                        .and_then(|value| value.json_text().ok())
                        .unwrap_or_else(|| raw.trim().to_string())
                } else if self.legacy_tool_compatibility {
                    raw.trim().to_string()
                } else {
                    raw.into_owned()
                }
            };
            output.push_call(ToolCallDelta {
                tool_index: self.next_call_index,
                name: Some(name.to_string()),
                arguments,
                complete: true,
            });
            self.next_call_index += 1;
        }
    }

    fn finish(&mut self, output: &mut UnifiedParserOutput) -> Result<()> {
        if self.finished {
            anyhow::bail!("cannot finish a Harmony parser twice");
        }
        if !self.text_pending.is_empty() {
            let pending = std::mem::take(&mut self.text_pending);
            let ids = encode_harmony(&pending)?;
            for id in ids {
                self.process_token(id, output)?;
            }
        }
        while self.quoted_control_tail.is_some() {
            self.recover_quoted_control(output)?;
        }
        self.flush_outside_pending(output);
        if self.in_body && matches!(self.route, Some(Route::Tool { .. })) {
            tracing::warn!(
                why = "truncated_harmony_tool_call",
                skipped_bytes = self.call_content.len(),
                "discarded a truncated Harmony tool call"
            );
        }
        if self.inside_message
            && !self.in_body
            && let Err(error) = self.parser.process_eos()
        {
            self.recover_header(output)?;
            tracing::warn!(why = "unterminated_harmony_header", error = %error,
                "finalized Harmony input with an incomplete header");
        }
        let skipped_items = self.parser.discard_pending();
        if skipped_items > 0 {
            tracing::warn!(
                why = "incomplete_harmony_utf8",
                skipped_items,
                "discarded undecoded Harmony token or byte fragments at EOF"
            );
        }
        self.finished = true;
        Ok(())
    }

    fn recover_header(&self, output: &mut UnifiedParserOutput) -> Result<()> {
        let Some(header_tokens) = self.parser.header_tokens() else {
            return Ok(());
        };
        let mut header_bytes = self.encoding.tokenizer().decode_bytes(header_tokens)?;
        let (header, _) = take_utf8_prefix(&mut header_bytes, &[]);
        // Recover only recognized, undirected assistant channels. Analysis stays
        // reasoning; it must never be promoted to visible response text.
        let (mut text, reasoning) =
            if let Some(text) = header.strip_prefix("assistant<|channel|>analysis") {
                (text, true)
            } else if let Some(text) = header.strip_prefix("assistant<|channel|>final") {
                (text, false)
            } else {
                return Ok(());
            };
        if text.starts_with(|ch: char| ch.is_alphanumeric() || ch == '_')
            || text.trim_start().starts_with("to=")
        {
            return Ok(());
        }
        while let Some(prefix) = [TURN_END, MESSAGE_END, HANDOFF]
            .iter()
            .find_map(|marker| text.strip_suffix(marker))
        {
            text = prefix;
        }
        // Embedded controls make an unfinished header unsafe to recover as visible text.
        if CONTROL_MARKERS.iter().any(|marker| text.contains(marker)) {
            return Ok(());
        }
        if reasoning {
            // A newer channel may replace unfinished metadata in the reader.
            // That rewrite must not make an ambiguous header recoverable.
            if self.replaced_channel_header {
                return Ok(());
            }
            output.push_reasoning(text);
        } else {
            output.push_text(text);
        }
        Ok(())
    }

    fn take_pending_text(&mut self) -> String {
        let mut recovered = std::mem::take(&mut self.text_pending);
        if !self.outside_pending.is_empty()
            && let Ok(text) = self.encoding.tokenizer().decode_utf8(&self.outside_pending)
        {
            recovered.push_str(&text);
        }
        recovered
    }
}

struct HarmonyNative {
    encoding: Option<HarmonyEncoding>,
    init_error: Option<String>,
    runtime: Option<HarmonyRuntime>,
    reset_seed: Option<HarmonyRuntime>,
    init: UnifiedParserInit,
    pending_token_bytes: Vec<u8>,
    allow_implicit_channel_header: bool,
    legacy_tool_compatibility: bool,
    raw_python: bool,
}

impl HarmonyNative {
    fn new(allow_implicit_channel_header: bool, legacy_tool_compatibility: bool) -> Self {
        let (encoding, init_error) = match harmony_encoding() {
            Ok(encoding) => (Some(encoding.clone()), None),
            Err(error) => (None, Some(error.to_string())),
        };
        Self {
            encoding,
            init_error,
            runtime: None,
            reset_seed: None,
            init: UnifiedParserInit::default(),
            pending_token_bytes: Vec::new(),
            allow_implicit_channel_header,
            legacy_tool_compatibility,
            raw_python: false,
        }
    }

    fn make_runtime(&self, init: &UnifiedParserInit) -> Result<HarmonyRuntime> {
        let encoding = self.encoding.as_ref().ok_or_else(|| {
            anyhow::anyhow!(
                "Harmony parser initialization failed: {}",
                self.init_error.as_deref().unwrap_or("encoding unavailable")
            )
        })?;
        let mut runtime = HarmonyRuntime::new(
            encoding.clone(),
            self.allow_implicit_channel_header,
            self.legacy_tool_compatibility,
        )?;
        runtime.raw_python = self.raw_python;
        if init.prompt_token_ids.is_empty() {
            runtime.begin_prefilled_message(init.starting_state)?;
        } else {
            let mut ignored = UnifiedParserOutput::default();
            for id in &init.prompt_token_ids {
                runtime.process_token(*id, &mut ignored)?;
            }
            // Prompt calls were discarded. Reserve index zero only when generation
            // will continue an open native call.
            runtime.active_call_index = 0;
            runtime.next_call_index = usize::from(
                !runtime.legacy_tool_compatibility
                    && matches!(runtime.route, Some(Route::Tool { .. })),
            );
        }
        Ok(runtime)
    }

    fn guided_prompt_prefill(&self, init: &UnifiedParserInit) -> Result<Option<String>> {
        if init.prompt_token_ids.is_empty() {
            return Ok(None);
        }
        let encoding = self.encoding.as_ref().ok_or_else(|| {
            anyhow::anyhow!(
                "Harmony token decoding unavailable: {}",
                self.init_error.as_deref().unwrap_or("encoding unavailable")
            )
        })?;
        let mut marker_ids = HashMap::new();
        for marker in CONTROL_MARKERS {
            marker_ids.insert(token_id(marker)?, *marker);
        }

        let mut tail = String::new();
        let mut tail_open = false;
        let mut header_open = false;
        let mut pending_bytes = Vec::new();
        for id in &init.prompt_token_ids {
            if let Some(marker) = marker_ids.get(id) {
                pending_bytes.clear();
                match *marker {
                    START => {
                        tail.clear();
                        tail.push_str(START);
                        tail_open = true;
                        header_open = true;
                    }
                    MESSAGE_END | TURN_END | HANDOFF => {
                        tail.clear();
                        tail_open = false;
                        header_open = false;
                    }
                    MESSAGE if tail_open && header_open => {
                        tail.push_str(MESSAGE);
                        header_open = false;
                    }
                    _ if tail_open && header_open => tail.push_str(marker),
                    _ => {}
                }
                continue;
            }

            let bytes = encoding
                .tokenizer()
                .decode_bytes(std::slice::from_ref(id))?;
            let (text, _) = take_utf8_prefix(&mut pending_bytes, &bytes);
            if tail_open && header_open {
                tail.push_str(&shield_guided_literals(&text));
            }
        }

        let is_assistant = tail
            .strip_prefix(START)
            .is_some_and(|header| header.trim_start().starts_with("assistant"));
        Ok((tail_open && is_assistant).then_some(tail))
    }

    fn guided_prefilled_header(&self, prefill: &str) -> Option<super::GuidedPrefilledHeader> {
        let Some((start, body_start, _)) = find_header(prefill) else {
            return Some(super::GuidedPrefilledHeader::Pending);
        };
        Some(super::GuidedPrefilledHeader::Complete {
            tool_name: tool_recipient(prefill, start, body_start),
            body_start,
        })
    }

    fn clear_pending_token_bytes_at_eof(&mut self) {
        if !self.pending_token_bytes.is_empty() {
            tracing::warn!(
                why = "incomplete_harmony_token_utf8_at_eof",
                skipped_bytes = self.pending_token_bytes.len(),
                "discarded an incomplete Harmony token fragment at end of stream"
            );
            self.pending_token_bytes.clear();
        }
    }
}

impl NativeUnified for HarmonyNative {
    fn checkpoint_native(&mut self) {
        if let Some(runtime) = &mut self.runtime {
            runtime.checkpoint();
        }
    }

    fn fork_native(&self) -> Result<Option<Self>> {
        let Some(runtime) = &self.runtime else {
            return Ok(None);
        };
        Ok(Some(Self {
            encoding: self.encoding.clone(),
            init_error: self.init_error.clone(),
            runtime: Some(runtime.fork_continuation()),
            reset_seed: self
                .reset_seed
                .as_ref()
                .map(HarmonyRuntime::fork_continuation),
            init: self.init.clone(),
            pending_token_bytes: self.pending_token_bytes.clone(),
            allow_implicit_channel_header: self.allow_implicit_channel_header,
            legacy_tool_compatibility: self.legacy_tool_compatibility,
            raw_python: self.raw_python,
        }))
    }

    fn preserve_special_tokens(&self) -> bool {
        true
    }

    /// Accepted without a change: a Harmony message body that is a JSON document
    /// already keeps the control markers inside its strings, whatever the request.
    fn set_response_framing(&mut self, _framing: ResponseFraming) {}

    fn input_capabilities(&self) -> UnifiedParserInputCapabilities {
        UnifiedParserInputCapabilities {
            text: true,
            token_ids: true,
        }
    }

    fn decode_token_ids(&mut self, token_ids: &[u32]) -> Result<String> {
        let encoding = self.encoding.as_ref().ok_or_else(|| {
            anyhow::anyhow!(
                "Harmony token decoding unavailable: {}",
                self.init_error.as_deref().unwrap_or("encoding unavailable")
            )
        })?;
        let incoming = encoding.tokenizer().decode_bytes(token_ids)?;
        let (text, invalid_bytes) = take_utf8_prefix(&mut self.pending_token_bytes, &incoming);
        if let Some(replaced_bytes) = invalid_bytes {
            tracing::warn!(
                why = "invalid_harmony_token_utf8",
                replaced_bytes,
                "replaced an invalid Harmony token fragment"
            );
        }
        Ok(text)
    }

    fn guided_reasoning(&self) -> Option<GuidedReasoning> {
        Some(GuidedReasoning::Channel(GuidedChannel {
            find_open: guided_reasoning_open,
            find_close: |haystack, _, state| guided_reasoning_close(haystack, state),
            find_turn_end: |haystack, _, _| guided_turn_end(haystack),
            find_stray: guided_stray_header,
            find_routing: guided_routing_header,
            find_transition: guided_content_header,
            holdback: guided_header_holdback,
            strip_text: guided_strip_text,
            reasoning_filter: None,
            competitors: CONTROL_MARKERS,
            close_markers: &[MESSAGE_END, TURN_END],
            response_literal_markers: CONTROL_MARKERS,
            header_pending: Some(guided_header_pending),
            envelope_owned: false,
        }))
    }

    fn guided_grammar(&self) -> GuidedGrammar {
        GuidedGrammar {
            control_markers: CONTROL_MARKERS
                .iter()
                .map(|marker| marker.to_string())
                .collect(),
            invoke_start: format!("{START}assistant{CHANNEL}commentary to=functions."),
            invoke_start_alternates: vec![format!("{START}assistant to=functions.")],
            invoke_end: HANDOFF.to_string(),
            native_body_start: Some((MESSAGE.to_string(), true)),
            invoke_boundary_factory: None,
            guided_prefix_policy: Some(guided_invoke_prefix),
            guided_prefix_factory: None,
        }
    }

    fn apply_native_init(&mut self, init: &UnifiedParserInit) -> Result<()> {
        let mut runtime = self.make_runtime(init)?;
        runtime.checkpoint();
        self.reset_seed = Some(runtime.fork_continuation());
        self.runtime = Some(runtime);
        self.init = UnifiedParserInit {
            prompt_token_ids: Vec::new(),
            starting_state: init.starting_state,
            tool_output_mode: init.tool_output_mode.clone(),
            invalid_guided_payload: init.invalid_guided_payload,
        };
        self.pending_token_bytes.clear();
        Ok(())
    }

    fn restore_native_state(&mut self, _starting_state: UnifiedParserStartingState) {}

    fn push_native(&mut self, delta: &str, output: &mut UnifiedParserOutput) -> Result<()> {
        self.runtime
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("Harmony parser is not initialized"))?
            .feed_text(delta, output)
    }

    fn push_token_ids_native(
        &mut self,
        token_ids: &[u32],
        output: &mut UnifiedParserOutput,
    ) -> Result<()> {
        self.runtime
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("Harmony parser is not initialized"))?
            .feed_token_ids(token_ids, output)
    }

    fn decode_token_ids_for_guided(&mut self, token_ids: &[u32]) -> Result<String> {
        self.runtime
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("Harmony parser is not initialized"))?
            .decode_token_ids_for_guided(token_ids, &mut self.pending_token_bytes)
    }

    fn guided_prompt_prefill(&self, init: &UnifiedParserInit) -> Result<Option<String>> {
        HarmonyNative::guided_prompt_prefill(self, init)
    }

    fn guided_prefilled_header(&self, prefill: &str) -> Option<super::GuidedPrefilledHeader> {
        HarmonyNative::guided_prefilled_header(self, prefill)
    }

    fn finish_guided_input(&mut self) -> Result<()> {
        self.clear_pending_token_bytes_at_eof();
        Ok(())
    }

    fn restore_guided_token_literals(&self, output: &mut UnifiedParserOutput) {
        for event in &mut output.events {
            match event {
                crate::unified::UnifiedParserEvent::Text(text)
                | crate::unified::UnifiedParserEvent::Reasoning(text) => {
                    *text = restore_guided_literals(text);
                }
                crate::unified::UnifiedParserEvent::ToolCall(call) => {
                    call.arguments = restore_guided_literals(&call.arguments);
                }
                crate::unified::UnifiedParserEvent::MessageStart(_)
                | crate::unified::UnifiedParserEvent::MessageEnd
                | crate::unified::UnifiedParserEvent::ToolCallAbandoned { .. } => {}
            }
        }
    }

    fn finish_native(&mut self, output: &mut UnifiedParserOutput) -> Result<()> {
        self.clear_pending_token_bytes_at_eof();
        self.runtime
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("Harmony parser is not initialized"))?
            .finish(output)
    }

    fn reset_native(&mut self) -> String {
        self.pending_token_bytes.clear();
        match self
            .reset_seed
            .as_ref()
            .map(|seed| Ok(seed.fork_continuation()))
            .unwrap_or_else(|| self.make_runtime(&self.init))
        {
            Ok(runtime) => {
                let recovered = self
                    .runtime
                    .as_mut()
                    .map(HarmonyRuntime::take_pending_text)
                    .unwrap_or_default();
                self.runtime = Some(runtime);
                recovered
            }
            Err(error) => {
                tracing::warn!(why = "harmony_reset_failed", error = %error, "could not rebuild Harmony parser during reset");
                self.runtime = None;
                String::new()
            }
        }
    }
}

pub(crate) fn gpt_oss_unified(tools: &[Tool]) -> Box<dyn UnifiedParser> {
    // Published GPT-OSS fixtures use channel-first headers without an explicit role.
    let mut native = HarmonyNative::new(true, false);
    native.raw_python = tools.iter().any(|tool| {
        tool.name == "python"
            && tool
                .parameters
                .get("type")
                .and_then(serde_json::Value::as_str)
                == Some("string")
    });
    Box::new(GuidedRouted::new(native))
}

// Native-only lifecycle keeps unrelated guided state out of the legacy auto-trait contract.
struct LegacyHarmonyUnified {
    native: HarmonyNative,
    started: bool,
    finished: bool,
}

impl UnifiedParser for LegacyHarmonyUnified {
    fn input_capabilities(&self) -> UnifiedParserInputCapabilities {
        self.native.input_capabilities()
    }

    fn preserve_special_tokens(&self) -> bool {
        self.native.preserve_special_tokens()
    }

    fn initialize_request(&mut self, init: UnifiedParserInit) -> Result<()> {
        if self.started || self.finished {
            anyhow::bail!("cannot initialize a unified parser after parsing has started");
        }
        if init.tool_output_mode != UnifiedToolOutputMode::Native {
            anyhow::bail!("legacy Harmony tool parsing does not support guided tool output");
        }
        self.native.apply_native_init(&init)
    }

    fn parse_into(&mut self, delta: &str, output: &mut UnifiedParserOutput) -> Result<()> {
        if self.finished {
            anyhow::bail!("cannot push to a finished unified parser");
        }
        self.started = true;
        self.native.push_native(delta, output)
    }

    fn parse_token_ids_into(
        &mut self,
        token_ids: &[u32],
        output: &mut UnifiedParserOutput,
    ) -> Result<()> {
        if self.finished {
            anyhow::bail!("cannot push to a finished unified parser");
        }
        self.started = true;
        self.native.push_token_ids_native(token_ids, output)
    }

    fn finish(&mut self) -> Result<UnifiedParserOutput> {
        if self.finished {
            anyhow::bail!("cannot finish a unified parser twice");
        }
        self.started = true;
        self.finished = true;
        let mut output = UnifiedParserOutput::default();
        self.native.finish_native(&mut output)?;
        Ok(output)
    }

    fn reset(&mut self) -> String {
        let recovered = self.native.reset_native();
        self.started = false;
        self.finished = false;
        recovered
    }
}

pub(crate) fn gpt_oss_legacy_tool_adapter()
-> Box<dyn UnifiedParser + Sync + UnwindSafe + RefUnwindSafe> {
    Box::new(LegacyHarmonyUnified {
        native: HarmonyNative::new(true, true),
        started: false,
        finished: false,
    })
}

fn find_header(haystack: &str) -> Option<(usize, usize, Option<String>)> {
    let start = haystack.find(START);
    let channel = haystack.find(CHANNEL);
    let mut header_start = start.into_iter().chain(channel).min()?;
    // A stripped role marker may leave the role word before a channel header;
    // unrelated visible prose before a bare channel must remain visible.
    if channel == Some(header_start)
        && haystack[..header_start]
            .trim_start()
            .starts_with("assistant")
    {
        header_start = 0;
    }
    let message_at = haystack[header_start..].find(MESSAGE)? + header_start;
    let header = &haystack[header_start..message_at];
    let channel = header.find(CHANNEL).map(|at| {
        let rest = &header[at + CHANNEL.len()..];
        rest.split(|ch: char| ch.is_whitespace() || ch == '<')
            .next()
            .unwrap_or_default()
            .to_string()
    });
    Some((header_start, message_at + MESSAGE.len(), channel))
}

fn tool_recipient(haystack: &str, start: usize, end: usize) -> Option<String> {
    haystack[start..end]
        .split(|ch: char| ch.is_whitespace() || ch == '<')
        .filter_map(|part| part.strip_prefix("to="))
        .find_map(|name| {
            let function = name.strip_prefix("functions.")?;
            (!function.is_empty()
                && function
                    .chars()
                    .all(|ch| ch.is_alphanumeric() || matches!(ch, '_' | '.' | '-')))
            .then(|| function.to_string())
        })
}

fn is_tool_header(haystack: &str, start: usize, end: usize) -> bool {
    tool_recipient(haystack, start, end).is_some()
}

fn guided_header(
    haystack: &str,
    state: super::GuidedChannelState,
) -> Option<(usize, usize, Option<String>)> {
    let offset = if state.scope.allows_bare_header() {
        0
    } else if state.scope == super::GuidedTurnScope::ResponsePrefill {
        return None;
    } else {
        // Closing reasoning spends the bare-header scope, not later framed messages.
        haystack.find(START)?
    };
    let (start, end, channel) = find_header(&haystack[offset..])?;
    if matches!(
        partial_invoke_prefix(&haystack[offset + start..]),
        super::GuidedPrefix::Match | super::GuidedPrefix::Strip(_)
    ) {
        return None;
    }
    Some((start + offset, end + offset, channel))
}

fn guided_reasoning_open(
    haystack: &str,
    _flush: bool,
    state: super::GuidedChannelState,
) -> Option<(usize, usize)> {
    guided_header(haystack, state).and_then(|(start, end, channel)| {
        (channel.as_deref() == Some("analysis")).then_some((start, end - start))
    })
}

fn guided_content_header(
    haystack: &str,
    _flush: bool,
    state: super::GuidedChannelState,
) -> Option<(usize, usize)> {
    let (start, end, channel) = guided_header(haystack, state)?;
    // Guided tool JSON can be the final message body, rather than visible prose.
    (!matches!(channel.as_deref(), Some("analysis" | "final"))
        && !is_tool_header(haystack, start, end))
    .then_some((start, end - start))
}

fn guided_routing_header(
    haystack: &str,
    flush: bool,
    state: super::GuidedChannelState,
) -> Option<(usize, usize)> {
    guided_reasoning_open(haystack, flush, state)
        .or_else(|| guided_content_header(haystack, flush, state))
}

fn guided_stray_header(
    haystack: &str,
    flush: bool,
    state: super::GuidedChannelState,
) -> Option<(usize, usize)> {
    if state.scope == super::GuidedTurnScope::ResponsePrefill {
        return None;
    }
    let Some(header) = guided_header(haystack, state) else {
        return flush
            .then(|| haystack.find(START).map(|at| (at, START.len())))
            .flatten();
    };
    if header.2.as_deref() == Some("analysis") || is_tool_header(haystack, header.0, header.1) {
        return None;
    }
    Some((header.0, header.1 - header.0))
}

fn guided_reasoning_close(
    haystack: &str,
    state: super::GuidedChannelState,
) -> Option<(usize, usize)> {
    // A final header ends reasoning without deciding whether its body is tool JSON.
    let final_header = (state.scope == super::GuidedTurnScope::InReasoning)
        .then(|| guided_header(haystack, state))
        .flatten()
        .filter(|(start, end, channel)| {
            channel.as_deref() == Some("final") && !is_tool_header(haystack, *start, *end)
        })
        .map(|(start, end, _)| (start, end - start));
    [MESSAGE_END, TURN_END]
        .iter()
        .filter_map(|marker| haystack.find(marker).map(|at| (at, marker.len())))
        .chain(final_header)
        .min_by_key(|(at, _)| *at)
}

fn guided_turn_end(haystack: &str) -> Option<(usize, usize)> {
    haystack.find(TURN_END).map(|at| (at, TURN_END.len()))
}

// A JSON opener or a new channel settles an unterminated tool header. Never
// borrow a later message delimiter to turn the following reasoning into its body.
fn partial_invoke_prefix(text: &str) -> super::GuidedPrefix {
    let starts = [
        "<|start|>assistant<|channel|>commentary to=functions.",
        "<|start|>assistant to=functions.",
    ];
    let Some(prefix) = starts.iter().find(|prefix| text.starts_with(**prefix)) else {
        return super::GuidedPrefix::NoMatch;
    };
    let rest = &text[prefix.len()..];
    let mut channel_seen = prefix.contains(CHANNEL);
    for (at, ch) in rest.char_indices() {
        let tail = &rest[at..];
        if tail.starts_with(MESSAGE) {
            return super::GuidedPrefix::NoMatch;
        }
        if matches!(ch, '{' | '[') {
            return super::GuidedPrefix::Match;
        }
        if [START, MESSAGE_END, TURN_END, HANDOFF]
            .iter()
            .any(|marker| tail.starts_with(marker))
        {
            return super::GuidedPrefix::Strip(prefix.len());
        }
        if tail.starts_with(CHANNEL) {
            if channel_seen {
                return super::GuidedPrefix::Strip(prefix.len());
            }
            channel_seen = true;
        }
    }
    super::GuidedPrefix::Pending
}

fn guided_invoke_prefix(context: super::GuidedPrefixContext<'_>) -> super::GuidedPrefix {
    partial_invoke_prefix(&context.text[context.at..])
}

fn resolved_partial_header(haystack: &str) -> bool {
    haystack.rfind(START).is_some_and(|at| {
        matches!(
            partial_invoke_prefix(&haystack[at..]),
            super::GuidedPrefix::Match | super::GuidedPrefix::Strip(_)
        )
    })
}

fn guided_header_holdback(haystack: &str, _state: super::GuidedChannelState) -> usize {
    if !resolved_partial_header(haystack)
        && let Some(at) = [START, CHANNEL]
            .iter()
            .filter_map(|marker| haystack.rfind(marker))
            .min()
        && !haystack[at..].contains(MESSAGE)
    {
        return haystack.len() - at;
    }
    super::marker_prefix_suffix_len(haystack, CONTROL_MARKERS.iter().copied())
}

fn guided_header_pending(haystack: &str, flush: bool) -> bool {
    !flush
        && !resolved_partial_header(haystack)
        && [START, CHANNEL].iter().any(|marker| {
            haystack
                .rfind(marker)
                .is_some_and(|at| !haystack[at..].contains(MESSAGE))
        })
}

fn guided_strip_text(text: &str) -> String {
    text.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unified::{UnifiedEvent, UnifiedParserEvent, UnifiedParserExt};

    #[test]
    fn encoding_unavailable_keeps_the_cause() {
        let cause = anyhow::anyhow!("dns error: failed to lookup address information")
            .context("error downloading or loading vocab file")
            .context("loading GPT-OSS Harmony encoding");
        assert_eq!(
            encoding_unavailable(&cause).to_string(),
            "Harmony encoding unavailable: loading GPT-OSS Harmony encoding: \
             error downloading or loading vocab file: \
             dns error: failed to lookup address information"
        );
    }

    #[test]
    fn incomplete_utf8_at_boundary_keeps_completed_tool_arguments() {
        let encoding = harmony_encoding().unwrap();
        let incomplete = (0..256u32)
            .find(|id| encoding.tokenizer().decode_bytes([*id]).unwrap() == [0xf0])
            .expect("the byte fallback vocabulary must contain a UTF-8 lead byte");
        for legacy in [false, true] {
            for marker in [HANDOFF, MESSAGE_END, TURN_END, ""] {
                let mut parser = if legacy {
                    gpt_oss_legacy_tool_adapter()
                } else {
                    gpt_oss_unified(&[])
                };
                parser.initialize(&[]).unwrap();
                let mut input = encode_harmony(&format!(
                    "{START}assistant to=functions.lookup{CHANNEL}commentary{MESSAGE}{{\"q\":\"ok\"}}"
                ))
                .unwrap();
                input.push(incomplete);
                input.extend(encode_harmony(marker).unwrap());
                let mut events = parser.push_tokens(&input).unwrap();
                events.extend(parser.finish().unwrap().events);
                let completed = events.iter().filter(|event| {
                    matches!(event, UnifiedParserEvent::ToolCall(call) if call.complete)
                }).count();
                assert_eq!(
                    completed,
                    usize::from(!marker.is_empty() && (!legacy || marker == HANDOFF)),
                    "legacy={legacy}, marker={marker}"
                );
            }
        }
    }

    #[test]
    fn continuation_boundary_matches_released_utf8_text_and_reasoning() {
        let encoding = harmony_encoding().unwrap();
        let tokens = encode_harmony("𐍈🙂").unwrap();
        for starting_state in [
            UnifiedParserStartingState::Reasoning,
            UnifiedParserStartingState::Response,
        ] {
            for split in 0..=tokens.len() {
                for marker in [MESSAGE_END, TURN_END, HANDOFF, ""] {
                    let mut parser = gpt_oss_unified(&[]);
                    parser
                        .initialize_request(UnifiedParserInit {
                            starting_state,
                            ..Default::default()
                        })
                        .unwrap();
                    let channel = if starting_state == UnifiedParserStartingState::Reasoning {
                        "analysis"
                    } else {
                        "final"
                    };
                    let mut oracle =
                        openai_harmony::StreamableParser::new(encoding.clone(), None).unwrap();
                    let header =
                        encode_harmony(&format!("{START}assistant{CHANNEL}{channel}{MESSAGE}"))
                            .unwrap();
                    let mut expected = String::new();
                    for id in header
                        .iter()
                        .chain(&tokens[..split])
                        .chain(encode_harmony(marker).unwrap().iter())
                    {
                        oracle.process(*id).unwrap();
                        if let Some(delta) = oracle.last_content_delta().unwrap() {
                            expected.push_str(&delta);
                        }
                    }
                    let before = parser.push_tokens(&tokens[..split]).unwrap();
                    let seed = parser.continuation().unwrap().unwrap();
                    for mut current in [parser, seed.fork().unwrap()] {
                        let mut events = before.clone();
                        events.extend(
                            current
                                .push_tokens(&encode_harmony(marker).unwrap())
                                .unwrap(),
                        );
                        events.extend(current.finish().unwrap().events);
                        let actual = events
                            .into_iter()
                            .map(|event| match event {
                                UnifiedParserEvent::Text(text)
                                    if starting_state == UnifiedParserStartingState::Response =>
                                {
                                    text
                                }
                                UnifiedParserEvent::Reasoning(text)
                                    if starting_state == UnifiedParserStartingState::Reasoning =>
                                {
                                    text
                                }
                                _ => panic!("boundary recovery changed the output channel"),
                            })
                            .collect::<String>();
                        assert_eq!(actual, expected, "split={split}, marker={marker}");
                    }
                }
            }
        }
    }

    #[test]
    fn continuation_request_modes_preserve_initialization_and_fallback() {
        for starting_state in [
            UnifiedParserStartingState::None,
            UnifiedParserStartingState::Reasoning,
            UnifiedParserStartingState::Response,
        ] {
            for tool_output_mode in [
                UnifiedToolOutputMode::Native,
                UnifiedToolOutputMode::GuidedJson { named_tool: None },
                UnifiedToolOutputMode::GuidedJson {
                    named_tool: Some("lookup".into()),
                },
            ] {
                let init = UnifiedParserInit {
                    starting_state,
                    tool_output_mode: tool_output_mode.clone(),
                    ..Default::default()
                };
                let mut source = gpt_oss_unified(&[]);
                let mut baseline = gpt_oss_unified(&[]);
                source.initialize_request(init.clone()).unwrap();
                baseline.initialize_request(init).unwrap();
                let snapshot = source.continuation().unwrap();
                let native = tool_output_mode == UnifiedToolOutputMode::Native;
                assert_eq!(snapshot.is_some(), native);
                let mut actual = snapshot.map_or(source, |seed| seed.fork().unwrap());
                let opening = match starting_state {
                    UnifiedParserStartingState::None => {
                        format!("{START}assistant{CHANNEL}final{MESSAGE}")
                    }
                    UnifiedParserStartingState::Reasoning => {
                        format!("thinking{MESSAGE_END}{START}assistant{CHANNEL}final{MESSAGE}")
                    }
                    UnifiedParserStartingState::Response => String::new(),
                };
                let payload = match tool_output_mode {
                    UnifiedToolOutputMode::Native => "done",
                    UnifiedToolOutputMode::GuidedJson { named_tool: None } => {
                        r#"[{"name":"lookup","arguments":{"q":"漢🙂"}}]"#
                    }
                    UnifiedToolOutputMode::GuidedJson {
                        named_tool: Some(_),
                    } => r#"{"q":"漢🙂"}"#,
                };
                for id in encode_harmony(&format!("{opening}{payload}{TURN_END}")).unwrap() {
                    assert_eq!(
                        actual.push_tokens(&[id]).unwrap(),
                        baseline.push_tokens(&[id]).unwrap()
                    );
                }
                assert_eq!(
                    actual.finish().unwrap().events,
                    baseline.finish().unwrap().events
                );
            }
        }
    }

    #[test]
    fn debug_continuation_preserves_capabilities_and_generated_event_timing() {
        let prefix = format!("{START}assistant to=functions.lookup{MESSAGE}{{\"q\":\"漢");
        let mut wrapped: Box<dyn UnifiedParser> = Box::new(super::super::DebugUnifiedParser {
            family: "gpt_oss".into(),
            inner: gpt_oss_unified(&[]),
        });
        let mut plain = gpt_oss_unified(&[]);
        for parser in [&mut wrapped, &mut plain] {
            parser.initialize(&[]).unwrap();
            parser.push(&prefix).unwrap();
        }
        let wrapped_seed = wrapped.continuation().unwrap().unwrap();
        let plain_seed = plain.continuation().unwrap().unwrap();
        let mut wrapped = wrapped_seed.fork().unwrap();
        let mut plain = plain_seed.fork().unwrap();
        assert_eq!(wrapped.input_capabilities(), plain.input_capabilities());
        assert_eq!(
            wrapped.preserve_special_tokens(),
            plain.preserve_special_tokens()
        );
        for id in encode_harmony(&format!("🙂tail\"}}{HANDOFF}")).unwrap() {
            assert_eq!(
                wrapped.push_tokens(&[id]).unwrap(),
                plain.push_tokens(&[id]).unwrap()
            );
        }
        assert_eq!(
            wrapped.finish().unwrap().events,
            plain.finish().unwrap().events
        );
    }

    #[test]
    fn continuation_matches_every_token_boundary_and_divergent_choices() {
        let inputs = [
            format!(
                "{START}assistant to=functions.lookup{CHANNEL}commentary{MESSAGE}{{\"q\":\"漢🙂tail\"}}{HANDOFF}"
            ),
            format!(
                "{START}assistant{CHANNEL}analysis{MESSAGE}think{MESSAGE_END}{START}assistant{CHANNEL}final{MESSAGE}answer{TURN_END}"
            ),
            format!(
                "{START}assistant to=functions.lookup{MESSAGE}{{\"q\":\"{START}assistant{MESSAGE}literal\"}}{HANDOFF}"
            ),
            format!(
                "{START}assistant to=functions.lookup{MESSAGE}{{\"q\":\"bad{START}assistant{CHANNEL}final{MESSAGE}recovered{TURN_END}"
            ),
        ];
        for input in inputs {
            let ids = encode_harmony(&input).unwrap();
            for split in 0..=ids.len() {
                let mut source = gpt_oss_unified(&[]);
                source.initialize(&[]).unwrap();
                let before = source.push_tokens(&ids[..split]).unwrap();
                let continuation = source.continuation().unwrap().unwrap();
                // Corpus records cannot encode independent forks or checkpoint EOF.
                let mut eof_baseline = gpt_oss_unified(&[]);
                eof_baseline.initialize(&[]).unwrap();
                eof_baseline.push_tokens(&ids[..split]).unwrap();
                assert_eq!(
                    continuation.fork().unwrap().finish().unwrap().events,
                    eof_baseline.finish().unwrap().events,
                    "checkpoint EOF split={split}"
                );
                for _ in 0..2 {
                    let mut fork = continuation.fork().unwrap();
                    let mut token_baseline = gpt_oss_unified(&[]);
                    token_baseline.initialize(&[]).unwrap();
                    token_baseline.push_tokens(&ids[..split]).unwrap();
                    let mut token_fork = continuation.fork().unwrap();
                    for &id in &ids[split..] {
                        assert_eq!(
                            token_fork.push_tokens(&[id]).unwrap(),
                            token_baseline.push_tokens(&[id]).unwrap(),
                            "generated checkpoint split={split}"
                        );
                    }
                    assert_eq!(
                        token_fork.finish().unwrap().events,
                        token_baseline.finish().unwrap().events
                    );
                    let mut expected = before.clone();
                    let mut baseline = gpt_oss_unified(&[]);
                    baseline.initialize(&[]).unwrap();
                    let mut all = baseline.push_tokens(&ids).unwrap();
                    all.extend(baseline.finish().unwrap().events);
                    expected.extend(fork.push_tokens(&ids[split..]).unwrap());
                    expected.extend(fork.finish().unwrap().events);
                    assert_eq!(
                        crate::unified::assemble(&expected),
                        crate::unified::assemble(&all),
                        "split={split}"
                    );
                    assert!(fork.continuation().is_err());
                }
            }
            for split in input.char_indices().map(|(at, _)| at).chain([input.len()]) {
                let mut source = gpt_oss_unified(&[]);
                source.initialize(&[]).unwrap();
                source.push(&input[..split]).unwrap();
                let seed = source.continuation().unwrap().unwrap();
                let mut eof_baseline = gpt_oss_unified(&[]);
                eof_baseline.initialize(&[]).unwrap();
                eof_baseline.push(&input[..split]).unwrap();
                assert_eq!(
                    seed.fork().unwrap().finish().unwrap().events,
                    eof_baseline.finish().unwrap().events,
                    "text checkpoint EOF split={split}"
                );
                let mut fork = seed.fork().unwrap();
                for ch in input[split..].chars() {
                    let text = ch.to_string();
                    assert_eq!(
                        fork.push(&text).unwrap(),
                        source.push(&text).unwrap(),
                        "text generated checkpoint split={split}"
                    );
                }
                assert_eq!(
                    fork.finish().unwrap().events,
                    source.finish().unwrap().events
                );
            }
        }
        let prefix = format!("{START}assistant to=functions.lookup{MESSAGE}{{\"q\":\"");
        let mut source = gpt_oss_unified(&[]);
        source.initialize(&[]).unwrap();
        let before = source.push(&prefix).unwrap();
        let continuation = source.continuation().unwrap().unwrap();
        for suffix in ["left", "right"] {
            let mut fork = continuation.fork().unwrap();
            let mut output = before.clone();
            output.extend(fork.push(&format!("{suffix}\"}}{HANDOFF}")).unwrap());
            output.extend(fork.finish().unwrap().events);
            let mut baseline = gpt_oss_unified(&[]);
            baseline.initialize(&[]).unwrap();
            let mut expected = baseline
                .push(&format!("{prefix}{suffix}\"}}{HANDOFF}"))
                .unwrap();
            expected.extend(baseline.finish().unwrap().events);
            assert_eq!(
                crate::unified::assemble(&output),
                crate::unified::assemble(&expected)
            );
        }
    }

    #[test]
    fn continuation_reset_restores_prompt_seed_and_guided_is_unsupported() {
        let prefix = format!("{START}assistant{CHANNEL}final{MESSAGE}");
        let mut parser = gpt_oss_unified(&[]);
        parser
            .initialize(&encode_harmony(&prefix).unwrap())
            .unwrap();
        let continuation = parser.continuation().unwrap().unwrap();
        let mut fork = continuation.fork().unwrap();
        fork.push("old").unwrap();
        fork.reset();
        let events = fork.push("new").unwrap();
        assert_eq!(events, vec![UnifiedParserEvent::Text("new".into())]);
        let mut guided = gpt_oss_unified(&[]);
        guided
            .initialize_request(UnifiedParserInit {
                tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
                ..Default::default()
            })
            .unwrap();
        assert!(guided.continuation().unwrap().is_none());
    }

    #[test]
    fn encode_harmony_matches_encode_with_special_tokens() {
        let text = "<|start|>assistant<|channel|>analysis<|message|>plan<|reserved_200500|><|end|>";
        assert_eq!(
            encode_harmony(text).unwrap(),
            harmony_encoding()
                .unwrap()
                .tokenizer()
                .encode_with_special_tokens(text)
        );
    }

    #[test]
    fn legacy_adapter_matches_routed_native_lifecycle() {
        let input = concat!(
            "<|start|>assistant to=functions.lookup<|channel|>commentary<|message|>",
            r#"{"q":"x"}<|call|>"#
        );
        let ids = encode_harmony(input).unwrap();
        for tokens in [false, true] {
            let mut legacy = gpt_oss_legacy_tool_adapter();
            let mut routed = GuidedRouted::new(HarmonyNative::new(true, true));
            for _ in 0..2 {
                legacy.initialize(&[]).unwrap();
                routed.initialize(&[]).unwrap();
                let (actual, expected) = if tokens {
                    (
                        legacy.push_tokens(&ids).unwrap(),
                        routed.push_tokens(&ids).unwrap(),
                    )
                } else {
                    (legacy.push(input).unwrap(), routed.push(input).unwrap())
                };
                assert_eq!(actual, expected);
                assert_eq!(
                    legacy.initialize(&[]).unwrap_err().to_string(),
                    routed.initialize(&[]).unwrap_err().to_string()
                );
                assert_eq!(legacy.finish().unwrap(), routed.finish().unwrap());
                assert_eq!(
                    legacy.finish().unwrap_err().to_string(),
                    routed.finish().unwrap_err().to_string()
                );
                assert_eq!(
                    legacy.push("").unwrap_err().to_string(),
                    routed.push("").unwrap_err().to_string()
                );
                assert_eq!(legacy.reset(), routed.reset());
            }
        }
    }

    #[test]
    fn legacy_adapter_preserves_exact_nested_number_tokens() {
        let body = r#"{"z":{"b":1e-400,"a":9007199254740992.5},"a":[4.2e1]}"#;
        let input = format!(
            "<|start|>assistant to=functions.lookup<|channel|>commentary<|message|>{body}<|call|>"
        );
        let expected = serde_json::to_string(
            &serde_json::from_str::<serde_json::Value>(
                r#"{"z":{"b":"TINY","a":"FRACTION"},"a":["EXP"]}"#,
            )
            .unwrap(),
        )
        .unwrap()
        .replace("\"TINY\"", "1e-400")
        .replace("\"FRACTION\"", "9007199254740992.5")
        .replace("\"EXP\"", "4.2e1");
        let token_ids = encode_harmony(&input).unwrap();

        for use_tokens in [false, true] {
            let mut parser = gpt_oss_legacy_tool_adapter();
            parser.initialize(&[]).unwrap();
            let mut events = if use_tokens {
                parser.push_tokens(&token_ids).unwrap()
            } else {
                parser.push(&input).unwrap()
            };
            events.extend(parser.finish().unwrap().events);
            assert!(matches!(
                events.as_slice(),
                [UnifiedParserEvent::ToolCall(call)] if call.arguments == expected
            ));
        }
    }
    fn parse_text(
        input: &str,
        starting_state: UnifiedParserStartingState,
    ) -> Vec<UnifiedParserEvent> {
        let mut parser = gpt_oss_unified(&[]);
        parser
            .initialize_request(UnifiedParserInit {
                starting_state,
                ..UnifiedParserInit::default()
            })
            .unwrap();
        let mut events = parser.push(input).unwrap();
        let finish = parser.finish();
        assert!(
            finish.is_ok(),
            "finish failed after events {events:?}: {finish:?}"
        );
        events.extend(finish.unwrap().events);
        events
    }

    fn parse_guided(
        chunks: &[&str],
        starting_state: UnifiedParserStartingState,
    ) -> Vec<UnifiedEvent> {
        let mut parser = gpt_oss_unified(&[]);
        parser
            .initialize_request(UnifiedParserInit {
                starting_state,
                tool_output_mode: crate::unified::UnifiedToolOutputMode::GuidedJson {
                    named_tool: None,
                },
                ..UnifiedParserInit::default()
            })
            .unwrap();
        let mut events = Vec::new();
        for chunk in chunks {
            let pushed = parser.push(chunk);
            assert!(
                pushed.is_ok(),
                "push failed after events {events:?}: {pushed:?}"
            );
            events.extend(pushed.unwrap());
        }
        let finish = parser.finish();
        assert!(
            finish.is_ok(),
            "finish failed after events {events:?}: {finish:?}"
        );
        events.extend(finish.unwrap().events);
        crate::unified::assemble(&events)
    }

    fn every_char_chunk(input: &str) -> Vec<&str> {
        input
            .char_indices()
            .map(|(start, _)| start)
            .chain(std::iter::once(input.len()))
            .collect::<Vec<_>>()
            .windows(2)
            .map(|pair| &input[pair[0]..pair[1]])
            .collect()
    }

    #[test]
    fn recovery_headers_retain_roles_and_complete_later_calls() {
        for author in ["assistant", "user", "python"] {
            for terminator in ["", TURN_END, MESSAGE_END, HANDOFF] {
                let input = format!(
                    "{START}{author}{CHANNEL}commentary to=functions.bad{CHANNEL}final {terminator}{MESSAGE}Done{TURN_END}"
                );
                let expected = if author == "assistant" {
                    vec![UnifiedEvent::Text {
                        text: "Done".into(),
                    }]
                } else {
                    vec![]
                };
                assert_native_splits(&input, &expected);
            }
        }
        let input = format!(
            "{CHANNEL}commentary to=functions.bad{MESSAGE}{{\"q\":\"{CHANNEL}commentary to=functions.fake\"}}to=functions.lookup{CHANNEL}commentary{MESSAGE}{{\"path\":\"ok\"}}{TURN_END}"
        );
        assert_native_splits(
            &input,
            &[UnifiedEvent::ToolCall {
                name: "lookup".into(),
                arguments: serde_json::json!({"path":"ok"}),
            }],
        );
    }

    #[test]
    fn broadcast_recipient_keeps_its_channel() {
        for (channel, expected) in [
            (
                "analysis",
                UnifiedEvent::Reasoning {
                    text: "body".into(),
                },
            ),
            (
                "final",
                UnifiedEvent::Text {
                    text: "body".into(),
                },
            ),
            (
                "commentary",
                UnifiedEvent::Text {
                    text: "body".into(),
                },
            ),
        ] {
            let input = format!("{START}assistant to=all{CHANNEL}{channel}{MESSAGE}body{TURN_END}");
            assert_native_splits(&input, &[expected]);
        }
    }

    #[test]
    fn native_recipients_are_not_restricted_to_identifier_functions() {
        for recipient in ["python", "browser", "functions.f/x", "functions.@f"] {
            let name = recipient.strip_prefix("functions.").unwrap_or(recipient);
            let input = format!(
                "{START}assistant to={recipient}{CHANNEL}commentary{MESSAGE}{{\"q\":\"雪\"}}{HANDOFF}"
            );
            assert_native_splits(
                &input,
                &[UnifiedEvent::ToolCall {
                    name: name.into(),
                    arguments: serde_json::json!({"q":"雪"}),
                }],
            );
        }
    }

    #[test]
    fn truncated_visible_json_retains_nonterminal_control_and_following_text() {
        for marker in [CHANNEL, MESSAGE, FORMAT] {
            let body = format!("{{\"x\":\"prefix{marker}tail");
            let input = format!("{START}assistant{CHANNEL}final{MESSAGE}{body}");
            assert_native_splits(&input, &[UnifiedEvent::Text { text: body }]);
        }
    }

    #[test]
    fn malformed_visible_json_does_not_swallow_complete_later_messages() {
        for framed in [false, true] {
            let prefix = if framed {
                format!("{START}assistant{CHANNEL}final{MESSAGE}")
            } else {
                String::new()
            };
            let input = format!(
                "{prefix}{{\"x\":\"unfinished{START}assistant to=functions.lookup{MESSAGE}{{}}{HANDOFF}"
            );
            assert_native_splits(
                &input,
                &[
                    UnifiedEvent::Text {
                        text: r#"{"x":"unfinished"#.into(),
                    },
                    UnifiedEvent::ToolCall {
                        name: "lookup".into(),
                        arguments: serde_json::json!({}),
                    },
                ],
            );
        }
    }

    #[test]
    fn visible_json_strings_own_quoted_control_markers() {
        for prefix in ["", " \n", "    "] {
            for marker in CONTROL_MARKERS {
                for body in [
                    serde_json::json!({"value":format!("é{marker}끝")}).to_string(),
                    serde_json::json!(format!("é{marker}끝")).to_string(),
                ] {
                    for framed in [false, true] {
                        let input = if framed {
                            format!(
                                "{START}assistant{CHANNEL}final{MESSAGE}{prefix}{body}{TURN_END}"
                            )
                        } else {
                            format!(
                                "{prefix}{body}{START}assistant{CHANNEL}final{MESSAGE}Done{TURN_END}"
                            )
                        };
                        assert_native_splits(
                            &input,
                            &[UnifiedEvent::Text {
                                text: if framed {
                                    format!("{prefix}{body}")
                                } else {
                                    format!("{prefix}{body}Done")
                                },
                            }],
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn invalid_visible_json_prefix_stays_rejected_until_message_reset() {
        let mut runtime =
            HarmonyRuntime::new(harmony_encoding().unwrap().clone(), true, false).unwrap();
        for prefix in ["\"raw\nquote", "{\"key\" \"value", "\"valid prefix"] {
            runtime.call_content.clear();
            runtime.call_json = Default::default();
            runtime.call_content.append(prefix);
            runtime.advance_call_json(prefix);
            assert!(runtime.call_json.inside_json_string());
            let valid = prefix == "\"valid prefix";
            assert_eq!(runtime.visible_json_prefix_is_valid(), valid);
            assert_eq!(runtime.call_json.inside_json_string(), valid);
            assert_eq!(runtime.visible_json_prefix_is_valid(), valid);
        }
    }

    #[test]
    fn quoted_commentary_cannot_claim_quotes_in_later_messages() {
        for ending in [MESSAGE_END, TURN_END, HANDOFF] {
            for gap in ["", " ", " \t", "\r\n"] {
                for prefix in ["\"Looking", " \t\"Looking", "\"é\\\"Looking", "\"Looking\n"] {
                    for answer in ["He said \"yes\".", "\"\"", "\"quoted\"", "prefix\n\"yes\""] {
                        let input = format!(
                            "{START}assistant{CHANNEL}commentary{MESSAGE}{prefix}{ending}{gap}{START}assistant{CHANNEL}final{MESSAGE}{answer}{TURN_END}"
                        );
                        assert_native_splits(
                            &input,
                            &[UnifiedEvent::Text {
                                text: format!("{prefix}{gap}{answer}"),
                            }],
                        );
                    }
                }
            }
        }
        for author in ["user", "python", "assistant<g"] {
            let input = format!(
                "{START}assistant{CHANNEL}commentary{MESSAGE}\"Looking{MESSAGE_END}{START}{author}{CHANNEL}final{MESSAGE}\"UNTRUSTED\"{MESSAGE_END}{START}assistant{CHANNEL}final{MESSAGE}Done{TURN_END}"
            );
            assert_native_splits(
                &input,
                &[UnifiedEvent::Text {
                    text: "\"LookingDone".into(),
                }],
            );
        }
        let body = format!("\"This marker {MESSAGE_END} means the end\"...");
        let input = format!("{START}assistant{CHANNEL}commentary{MESSAGE}{body}{TURN_END}");
        assert_native_splits(&input, &[UnifiedEvent::Text { text: body }]);

        let literal = format!("\"prefix{START}assistant{CHANNEL}final{MESSAGE}payload\"");
        let input = format!("{START}assistant{CHANNEL}commentary{MESSAGE}{literal}{TURN_END}");
        assert_native_splits(
            &input,
            &[UnifiedEvent::Text {
                text: literal.clone(),
            }],
        );
        let input =
            format!("{START}assistant{CHANNEL}commentary{MESSAGE}{literal} trailing{TURN_END}");
        assert_native_splits(
            &input,
            &[UnifiedEvent::Text {
                text: format!("{literal} trailing"),
            }],
        );
        let header = format!(
            "{START}assistant to=functions.lookup{CHANNEL}commentary{MESSAGE}{{}}{HANDOFF}"
        );
        for literal in [
            serde_json::json!(header).to_string(),
            serde_json::json!({"example": header}).to_string(),
            serde_json::json!([header]).to_string(),
        ] {
            for suffix in ["", " trailing"] {
                let body = format!("{literal}{suffix}");
                let input = format!("{START}assistant{CHANNEL}commentary{MESSAGE}{body}{TURN_END}");
                assert_native_splits(&input, &[UnifiedEvent::Text { text: body }]);
            }
        }
    }

    #[test]
    fn repeated_channel_recovery_does_not_trust_invalid_utf8_authors() {
        // Authored conformance stores text, which cannot represent these invalid token bytes.
        let encoding = harmony_encoding().unwrap();
        let incomplete = encoding.tokenizer().encode_ordinary("👨")[0];
        assert!(encoding.tokenizer().decode_utf8([incomplete]).is_err());
        for author in [
            "assistant",
            "assistant ",
            "user",
            "python",
            "assistant to=functions.",
        ] {
            let mut input = encode_harmony(&format!("{START}{author}")).unwrap();
            input.push(incomplete);
            input.extend(encode_harmony(&format!(
                "{CHANNEL}commentary{CHANNEL}final{MESSAGE}UNTRUSTED{TURN_END}{START}assistant{CHANNEL}final{MESSAGE}Done{TURN_END}"
            )).unwrap());
            let mut parser = gpt_oss_unified(&[]);
            for split in 0..=input.len() {
                parser.reset();
                parser.initialize(&[]).unwrap();
                let mut events = parser.push_tokens(&input[..split]).unwrap();
                events.extend(parser.push_tokens(&input[split..]).unwrap());
                events.extend(parser.finish().unwrap().events);
                assert_eq!(
                    crate::unified::assemble(&events),
                    [UnifiedEvent::Text {
                        text: "Done".into()
                    }]
                );
            }
        }
    }

    #[test]
    fn quoted_visible_json_does_not_hide_an_undecoded_suffix() {
        let encoding = harmony_encoding().unwrap();
        let incomplete = encoding.tokenizer().encode_ordinary("👨")[0];
        for framed in [false, true] {
            for terminated in [false, true] {
                let prefix = if framed {
                    format!("{START}assistant{CHANNEL}commentary{MESSAGE}")
                } else {
                    String::new()
                };
                let mut input = encode_harmony(&format!(
                    "{prefix}\"prefix{MESSAGE_END}{START}user{CHANNEL}final{MESSAGE}UNTRUSTED\""
                ))
                .unwrap();
                input.push(incomplete);
                if terminated {
                    input.extend(
                        encode_harmony(&format!(
                            "{TURN_END}{START}assistant{CHANNEL}final{MESSAGE}Done{TURN_END}"
                        ))
                        .unwrap(),
                    );
                }
                let expected = [UnifiedEvent::Text {
                    text: if terminated {
                        "\"prefixDone"
                    } else {
                        "\"prefix"
                    }
                    .into(),
                }];
                let mut parser = gpt_oss_unified(&[]);
                for split in 0..=input.len() {
                    parser.reset();
                    parser.initialize(&[]).unwrap();
                    let mut events = parser.push_tokens(&input[..split]).unwrap();
                    events.extend(parser.push_tokens(&input[split..]).unwrap());
                    events.extend(parser.finish().unwrap().events);
                    assert_eq!(crate::unified::assemble(&events), expected);
                }
            }
        }
    }

    #[test]
    fn visible_json_ownership_ends_before_later_prose() {
        // The assembled corpus cannot assert that a later message arrives before finish.
        for body in [
            r#"Example: "unfinished"#,
            r#""valid" trailing "unfinished"#,
            r#"{} trailing "unfinished"#,
            r#"[] trailing "unfinished"#,
        ] {
            let input = format!(
                "{START}assistant{CHANNEL}final{MESSAGE}{body}{START}assistant{CHANNEL}final{MESSAGE}Done{TURN_END}"
            );
            let expected = [UnifiedEvent::Text {
                text: format!("{body}Done"),
            }];
            let mut parser = gpt_oss_unified(&[]);
            for tokens in [false, true] {
                parser.reset();
                parser.initialize(&[]).unwrap();
                let mut events = Vec::new();
                if tokens {
                    for id in encode_harmony(&input).unwrap() {
                        events.extend(parser.push_tokens(&[id]).unwrap());
                    }
                } else {
                    for character in input.chars() {
                        events.extend(parser.push(&character.to_string()).unwrap());
                    }
                }
                assert_eq!(crate::unified::assemble(&events), expected);
                assert!(parser.finish().unwrap().events.is_empty());
                assert!(parser.finish().is_err());
            }
            assert_native_splits(&input, &expected);
        }
    }

    #[test]
    fn rejected_header_bodies_cannot_become_assistant_text() {
        for author in ["python", "assistant<g", "assistant\u{a0}user"] {
            let input = format!(
                "{START}{author}{CHANNEL}final{MESSAGE}UNTRUSTED{TURN_END}{START}assistant{CHANNEL}final{MESSAGE}Done{TURN_END}"
            );
            assert_native_splits(
                &input,
                &[UnifiedEvent::Text {
                    text: "Done".into(),
                }],
            );
        }
    }

    #[test]
    fn routes_ordered_reasoning_tool_and_content() {
        let events = parse_text(
            concat!(
                "<|start|>assistant<|channel|>analysis<|message|>think<|end|>",
                "<|start|>assistant<|channel|>commentary to=functions.lookup<|constrain|>json<|message|>{\"q\":\"x\"}<|call|>",
                "<|start|>assistant<|channel|>analysis<|message|>after<|end|>",
                "<|start|>assistant<|channel|>final<|message|>done<|return|>"
            ),
            UnifiedParserStartingState::None,
        );
        assert_eq!(
            crate::unified::assemble(&events),
            vec![
                crate::unified::UnifiedEvent::Reasoning {
                    text: "think".into()
                },
                crate::unified::UnifiedEvent::ToolCall {
                    name: "lookup".into(),
                    arguments: serde_json::json!({"q":"x"})
                },
                crate::unified::UnifiedEvent::Reasoning {
                    text: "after".into()
                },
                crate::unified::UnifiedEvent::Text {
                    text: "done".into()
                },
            ]
        );
    }

    #[test]
    fn implicit_assistant_channel_header_routes_reasoning() {
        let events = parse_text(
            "<|channel|>analysis<|message|>legacy thought<|end|>",
            UnifiedParserStartingState::None,
        );
        assert!(
            matches!(events.as_slice(), [UnifiedParserEvent::Reasoning(text)] if text == "legacy thought")
        );
    }

    #[test]
    fn malformed_analysis_header_recovers_reasoning_without_tool_leaks() {
        for (input, reasoning, text) in [
            (
                "<|channel|>analysis\":\"Checking the result.",
                "\":\"Checking the result.",
                "",
            ),
            (
                "<|start|>assistant<|channel|>analysis}: checking hé🙂<|return|>",
                "}: checking hé🙂",
                "",
            ),
            (
                "<|channel|>analysis: first<|end|><|start|>assistant<|channel|>final<|message|>done<|return|>",
                ": first",
                "done",
            ),
            (
                "<|channel|>analysis: first<|end|><|start|>assistant<|channel|>commentary to=container.exec code<|message|>{\"cmd\":\"test\"}",
                ": first",
                "",
            ),
            (
                "<|channel|>analysis<|message|>healthy<|end|><|start|>assistant<|channel|>final<|message|>done<|return|>",
                "healthy",
                "done",
            ),
            ("<|channel|>analysis", "", ""),
            ("<|channel|>analysisx: unknown", "", ""),
            ("<|channel|>final<|channel|>analysis private", "", ""),
            ("<|channel|>analysis<|channel|>analysis private", "", ""),
            (
                "<|channel|>analysis to=functions.lookup {\"q\":\"private\"}",
                "",
                "",
            ),
            (
                "<|start|>assistant to=functions.lookup<|channel|>analysis: private",
                "",
                "",
            ),
            ("<|start|>user<|channel|>analysis: private", "", ""),
            ("<|channel|>analysis<|constrain|>json private", "", ""),
            ("<|channel|>analysis: safe<|end|>private", "", ""),
        ] {
            let mut expected = Vec::new();
            if !reasoning.is_empty() {
                expected.push(UnifiedEvent::Reasoning {
                    text: reasoning.into(),
                });
            }
            if !text.is_empty() {
                expected.push(UnifiedEvent::Text { text: text.into() });
            }
            for seeded in [false, true] {
                let init = UnifiedParserInit {
                    prompt_token_ids: if seeded {
                        encode_harmony("<|start|>assistant").unwrap()
                    } else {
                        vec![]
                    },
                    ..Default::default()
                };
                for split in input.char_indices().map(|(at, _)| at).chain([input.len()]) {
                    let mut parser = gpt_oss_unified(&[]);
                    parser.initialize_request(init.clone()).unwrap();
                    let mut events = parser.push(&input[..split]).unwrap();
                    events.extend(parser.push(&input[split..]).unwrap());
                    events.extend(parser.finish().unwrap().events);
                    assert_eq!(
                        crate::unified::assemble(&events),
                        expected,
                        "text split={split} seeded={seeded} input={input}"
                    );
                }
                let ids = encode_harmony(input).unwrap();
                for split in 0..=ids.len() {
                    let mut parser = gpt_oss_unified(&[]);
                    parser.initialize_request(init.clone()).unwrap();
                    let mut events = parser.push_tokens(&ids[..split]).unwrap();
                    events.extend(parser.push_tokens(&ids[split..]).unwrap());
                    events.extend(parser.finish().unwrap().events);
                    assert_eq!(
                        crate::unified::assemble(&events),
                        expected,
                        "tokens split={split} seeded={seeded} input={input}"
                    );
                }
            }
        }
    }

    #[test]
    fn malformed_final_header_recovers_only_unemitted_final_text() {
        let reasoning = "<|channel|>analysis<|message|>thought<|end|>";
        for (tail, text) in [
            ("<|start|>assistant<|channel|>final*)__Hello!", "*)__Hello!"),
            (
                "<|start|>assistant<|channel|>final*)__hé🙂<|return|>",
                "*)__hé🙂",
            ),
            (
                "<|start|>assistant<|channel|>finalx<|message|>Hello!",
                "Hello!",
            ),
            (
                "<|start|>assistant to=functions.lookup<|channel|>final*)__private",
                "",
            ),
            ("<|start|>assistant<|channel|>final to=functions.lookup", ""),
            ("<|start|>assistant<|channel|>final<|constrain|>json", ""),
            ("<|start|>assistant<|channel|>final <|constrain|>json", ""),
            ("<|start|>assistant<|channel|>final\t<|constrain|>json", ""),
            ("<|start|>assistant<|channel|>final\n<|constrain|>json", ""),
            ("<|start|>assistant<|channel|>final  <|constrain|>json", ""),
            (
                "<|start|>assistant<|channel|>final<|channel|>analysis private",
                "",
            ),
            ("<|start|>assistant<|channel|>final safe<|end|>private", ""),
            (
                "<|start|>assistant<|channel|>final safe<|return|>private",
                "",
            ),
            ("<|start|>assistant<|channel|>final safe<|call|>private", ""),
        ] {
            let input = format!("{reasoning}{tail}");
            let mut expected = vec![UnifiedEvent::Reasoning {
                text: "thought".into(),
            }];
            if !text.is_empty() {
                expected.push(UnifiedEvent::Text { text: text.into() });
            }
            for seed in [false, true] {
                let mut parser = gpt_oss_unified(&[]);
                let init = UnifiedParserInit {
                    prompt_token_ids: if seed {
                        encode_harmony("<|start|>assistant").unwrap()
                    } else {
                        vec![]
                    },
                    ..Default::default()
                };
                for split in input.char_indices().map(|(at, _)| at).chain([input.len()]) {
                    parser.reset();
                    parser.initialize_request(init.clone()).unwrap();
                    let mut events = parser.push(&input[..split]).unwrap();
                    events.extend(parser.push(&input[split..]).unwrap());
                    events.extend(parser.finish().unwrap().events);
                    assert_eq!(
                        crate::unified::assemble(&events),
                        expected,
                        "text split={split} seed={seed} tail={tail}"
                    );
                }
                let ids = encode_harmony(&input).unwrap();
                for split in 0..=ids.len() {
                    parser.reset();
                    parser.initialize_request(init.clone()).unwrap();
                    let mut events = parser.push_tokens(&ids[..split]).unwrap();
                    events.extend(parser.push_tokens(&ids[split..]).unwrap());
                    events.extend(parser.finish().unwrap().events);
                    assert_eq!(
                        crate::unified::assemble(&events),
                        expected,
                        "token split={split} seed={seed} tail={tail}"
                    );
                }
            }
        }
    }

    #[test]
    fn malformed_final_header_preserves_text_before_partial_utf8_at_eof() {
        let mut ids = encode_harmony("<|start|>assistant<|channel|>final Hello ").unwrap();
        let character = encode_harmony("\u{1f468}").unwrap();
        assert!(character.len() > 1);
        ids.push(character[0]);
        assert!(decode_harmony(&ids).is_err());
        for chunk_size in [ids.len(), 1] {
            let mut parser = gpt_oss_unified(&[]);
            parser.initialize(&[]).unwrap();
            let mut events = Vec::new();
            for chunk in ids.chunks(chunk_size) {
                events.extend(parser.push_tokens(chunk).unwrap());
            }
            events.extend(parser.finish().unwrap().events);
            assert_eq!(
                crate::unified::assemble(&events),
                vec![UnifiedEvent::Text {
                    text: " Hello ".into()
                }]
            );
        }
    }

    #[test]
    fn truncated_tool_message_drops_prose_at_eof() {
        let events = parse_text(
            "<|start|>assistant to=functions.lookup<|channel|>commentary <|message|>still thinking about it",
            UnifiedParserStartingState::None,
        );
        assert!(
            events.is_empty(),
            "truncated tool body leaked as text: {events:?}"
        );
    }

    #[test]
    fn token_and_text_inputs_match_with_utf8_fragments() {
        let input = "<|start|>assistant<|channel|>analysis<|message|>hé🙂<|end|><|start|>assistant<|channel|>final<|message|>ok<|return|>";
        let mut text_parser = gpt_oss_unified(&[]);
        let mut token_parser = gpt_oss_unified(&[]);
        text_parser.initialize(&[]).unwrap();
        token_parser.initialize(&[]).unwrap();
        let expected = text_parser.parse_complete(input).unwrap();
        let ids = crate::tool_calling::harmony::encode_harmony(input).unwrap();
        let mut actual = Vec::new();
        for chunk in ids.chunks(1) {
            actual.extend(token_parser.push_tokens(chunk).unwrap());
        }
        actual.extend(token_parser.finish().unwrap().events);
        assert_eq!(expected, crate::unified::assemble(&actual));
    }

    #[test]
    fn ordinary_token_ids_cannot_create_harmony_tool_calls() {
        let prefix = "<|start|>assistant<|channel|>final<|message|>before ";
        let marker_like =
            "<|start|>assistant to=functions.fake<|channel|>commentary<|message|>{\"x\":1}<|call|>";
        let suffix = " after<|return|>";
        let encoding = harmony_encoding().unwrap();
        let mut ids = encoding.tokenizer().encode_with_special_tokens(prefix);
        ids.extend(encoding.tokenizer().encode_ordinary(marker_like));
        ids.extend(encoding.tokenizer().encode_with_special_tokens(suffix));

        let mut parser = gpt_oss_unified(&[]);
        parser.initialize(&[]).unwrap();
        let mut actual = Vec::new();
        for chunk in ids.chunks(1) {
            actual.extend(parser.push_tokens(chunk).unwrap());
        }
        actual.extend(parser.finish().unwrap().events);
        assert_eq!(
            crate::unified::assemble(&actual),
            vec![crate::unified::UnifiedEvent::Text {
                text: format!("before {marker_like} after"),
            }]
        );

        let mut guided = gpt_oss_unified(&[]);
        guided
            .initialize_request(UnifiedParserInit {
                tool_output_mode: crate::unified::UnifiedToolOutputMode::GuidedJson {
                    named_tool: None,
                },
                invalid_guided_payload: super::super::InvalidGuidedPayloadPolicy::RecoverAsText,
                ..UnifiedParserInit::default()
            })
            .unwrap();
        let mut guided_events = Vec::new();
        for chunk in ids.chunks(1) {
            guided_events.extend(guided.push_tokens(chunk).unwrap());
        }
        guided_events.extend(guided.finish().unwrap().events);
        assert_eq!(
            crate::unified::assemble(&guided_events),
            vec![crate::unified::UnifiedEvent::Text {
                text: format!("before {marker_like} after"),
            }]
        );
    }

    #[test]
    fn guided_literal_shielding_is_reversible_for_adjacent_escape_characters() {
        let alphabet = ['<', GUIDED_LITERAL_ESCAPE, 'e', 'l'];
        for length in 0..=4 {
            for mut pattern in 0..4usize.pow(length) {
                let input: String = (0..length)
                    .map(|_| {
                        let ch = alphabet[pattern % 4];
                        pattern /= 4;
                        ch
                    })
                    .collect();
                assert_eq!(
                    restore_guided_literals(&shield_guided_literals(&input)),
                    input
                );
            }
        }
    }

    #[test]
    fn guided_recovery_preserves_private_use_characters_for_text_and_tokens() {
        let input = format!(
            r#"[{{"name":"lookup","arguments":{{"value":"<{}"#,
            GUIDED_LITERAL_ESCAPE
        );
        let encoding = harmony_encoding().unwrap();
        let ids = encoding.tokenizer().encode_ordinary(&input);
        for tokens in [false, true] {
            let mut parser = gpt_oss_unified(&[]);
            let length = if tokens { ids.len() } else { input.len() };
            for at in 0..=length {
                if !tokens && !input.is_char_boundary(at) {
                    continue;
                }
                parser.reset();
                parser
                    .initialize_request(UnifiedParserInit {
                        tool_output_mode: crate::unified::UnifiedToolOutputMode::GuidedJson {
                            named_tool: None,
                        },
                        invalid_guided_payload:
                            super::super::InvalidGuidedPayloadPolicy::RecoverAsText,
                        ..Default::default()
                    })
                    .unwrap();
                let mut events = Vec::new();
                if tokens {
                    events.extend(parser.push_tokens(&ids[..at]).unwrap());
                    events.extend(parser.push_tokens(&ids[at..]).unwrap());
                } else {
                    events.extend(parser.push(&input[..at]).unwrap());
                    events.extend(parser.push(&input[at..]).unwrap());
                }
                events.extend(parser.finish().unwrap().events);
                assert_eq!(
                    crate::unified::assemble(&events),
                    vec![UnifiedEvent::Text {
                        text: input.clone()
                    }],
                    "tokens={tokens} split={at}"
                );
            }
        }
    }

    #[test]
    fn guided_token_ids_preserve_literal_private_use_escape_character() {
        for value in [
            format!("<{GUIDED_LITERAL_ESCAPE}"),
            format!("{GUIDED_LITERAL_ESCAPE}<"),
            format!("{GUIDED_LITERAL_ESCAPE}{GUIDED_LITERAL_ESCAPE}<<"),
        ] {
            let input = format!(r#"[{{"name":"lookup","arguments":{{"value":"{value}"}}}}]"#);
            let ids = harmony_encoding()
                .unwrap()
                .tokenizer()
                .encode_ordinary(&input);
            for policy in [
                super::super::InvalidGuidedPayloadPolicy::Reject,
                super::super::InvalidGuidedPayloadPolicy::RecoverAsText,
                super::super::InvalidGuidedPayloadPolicy::StreamBestEffort,
            ] {
                for tokens in [false, true] {
                    let mut parser = gpt_oss_unified(&[]);
                    parser
                        .initialize_request(UnifiedParserInit {
                            starting_state: UnifiedParserStartingState::Response,
                            tool_output_mode: crate::unified::UnifiedToolOutputMode::GuidedJson {
                                named_tool: None,
                            },
                            invalid_guided_payload: policy,
                            ..Default::default()
                        })
                        .unwrap();
                    let mut events = Vec::new();
                    if tokens {
                        for chunk in ids.chunks(1) {
                            events.extend(parser.push_tokens(chunk).unwrap());
                        }
                    } else {
                        for chunk in every_char_chunk(&input) {
                            events.extend(parser.push(chunk).unwrap());
                        }
                    }
                    let expected = vec![UnifiedEvent::ToolCall {
                        name: "lookup".into(),
                        arguments: serde_json::json!({"value": value}),
                    }];
                    assert_eq!(
                        crate::unified::assemble(&events),
                        expected,
                        "before finish tokens={tokens} policy={policy:?}"
                    );
                    events.extend(parser.finish().unwrap().events);
                    assert_eq!(crate::unified::assemble(&events), expected);
                }
            }
        }
    }

    #[test]
    fn guided_token_restoration_does_not_rewrite_prior_accumulated_events() {
        let first = format!(
            "{START}assistant{CHANNEL}analysis{MESSAGE}private {}{MESSAGE_END}",
            GUIDED_LITERAL_ESCAPE
        );
        let second = format!("{START}assistant{CHANNEL}final{MESSAGE}done{TURN_END}");
        let mut parser = gpt_oss_unified(&[]);
        parser
            .initialize_request(UnifiedParserInit {
                tool_output_mode: crate::unified::UnifiedToolOutputMode::GuidedJson {
                    named_tool: None,
                },
                ..UnifiedParserInit::default()
            })
            .unwrap();

        let mut output = UnifiedParserOutput::default();
        let first_ids = crate::tool_calling::harmony::encode_harmony(&first).unwrap();
        parser
            .parse_token_ids_into(&first_ids, &mut output)
            .unwrap();
        assert!(output.events.iter().any(
            |event| matches!(event, UnifiedParserEvent::Reasoning(text) if text.ends_with(GUIDED_LITERAL_ESCAPE))
        ));

        let second_ids = crate::tool_calling::harmony::encode_harmony(&second).unwrap();
        parser
            .parse_token_ids_into(&second_ids, &mut output)
            .unwrap();
        assert!(output.events.iter().any(
            |event| matches!(event, UnifiedParserEvent::Reasoning(text) if text == &format!("private {}", GUIDED_LITERAL_ESCAPE))
        ));
        assert!(!output.events.iter().any(
            |event| matches!(event, UnifiedParserEvent::Reasoning(text) if text == "private <")
        ));
    }

    #[test]
    fn prompt_prefilled_tool_headers_match_native_for_every_suffix_token_split() {
        let body = "{\"q\":\"x\"}<|call|>";
        for (prefix, suffix) in [
            (
                "<|start|>assistant<|channel|>commentary to=functions.lookup<|message|>",
                body,
            ),
            (
                "<|start|>assistant to=functions.lookup<|channel|>commentary<|message|>",
                body,
            ),
            (
                "<|start|>assistant",
                " to=functions.lookup<|channel|>commentary<|message|>{\"q\":\"x\"}<|call|>",
            ),
            (
                "<|start|>assistant to=functions.lookup",
                "<|channel|>commentary<|message|>{\"q\":\"x\"}<|call|>",
            ),
            (
                "<|start|>assistant<|channel|>commentary to=functions.lookup",
                "<|message|>{\"q\":\"x\"}<|call|>",
            ),
        ] {
            let prompt_token_ids = crate::tool_calling::harmony::encode_harmony(prefix).unwrap();
            let native_owner = HarmonyNative::new(true, false);
            let prefill = native_owner
                .guided_prompt_prefill(&UnifiedParserInit {
                    prompt_token_ids: prompt_token_ids.clone(),
                    ..UnifiedParserInit::default()
                })
                .unwrap();
            assert_eq!(prefill.as_deref(), Some(prefix));
            let suffix_ids = crate::tool_calling::harmony::encode_harmony(suffix).unwrap();
            let mut native = gpt_oss_unified(&[]);
            native
                .initialize_request(UnifiedParserInit {
                    prompt_token_ids: prompt_token_ids.clone(),
                    ..UnifiedParserInit::default()
                })
                .unwrap();
            let mut expected = native.push(suffix).unwrap();
            expected.extend(native.finish().unwrap().events);
            let expected = crate::unified::assemble(&expected);

            for split in 0..=suffix_ids.len() {
                let mut guided = GuidedRouted::new(HarmonyNative::new(true, false));
                guided
                    .initialize_request(UnifiedParserInit {
                        prompt_token_ids: prompt_token_ids.clone(),
                        tool_output_mode: crate::unified::UnifiedToolOutputMode::GuidedJson {
                            named_tool: None,
                        },
                        ..UnifiedParserInit::default()
                    })
                    .unwrap();
                assert_eq!(guided.guided_prefill.as_deref(), Some(prefix));
                let header_is_complete = prefix.ends_with(MESSAGE);
                assert_eq!(
                    guided.guided.as_ref().unwrap().named_tool.as_deref(),
                    header_is_complete.then_some("lookup")
                );
                assert_eq!(guided.guided_prefill_pending, !header_is_complete);
                let mut actual = Vec::new();
                actual.extend(guided.push_tokens(&suffix_ids[..split]).unwrap());
                actual.extend(guided.push_tokens(&suffix_ids[split..]).unwrap());
                actual.extend(guided.finish().unwrap().events);
                let state = guided.guided.as_ref().unwrap();
                assert_eq!(
                    crate::unified::assemble(&actual),
                    expected,
                    "prefill={prefix:?}, suffix token split={split}, input={:?}, json={:?}, native={:?}, emitted={}",
                    state.input,
                    state.json,
                    state.native_header.native,
                    state.payload_emitted
                );
            }

            for split in 0..=suffix.len() {
                let mut guided = GuidedRouted::new(HarmonyNative::new(true, false));
                guided
                    .initialize_request(UnifiedParserInit {
                        prompt_token_ids: prompt_token_ids.clone(),
                        tool_output_mode: crate::unified::UnifiedToolOutputMode::GuidedJson {
                            named_tool: None,
                        },
                        ..UnifiedParserInit::default()
                    })
                    .unwrap();
                let mut actual = guided.push(&suffix[..split]).unwrap();
                actual.extend(guided.push(&suffix[split..]).unwrap());
                actual.extend(guided.finish().unwrap().events);
                assert_eq!(
                    crate::unified::assemble(&actual),
                    expected,
                    "text prefill={prefix:?}, suffix byte split={split}"
                );
            }
        }
    }

    #[test]
    fn reset_recovers_generated_text_held_by_an_incomplete_prefilled_header() {
        let prefix = "<|start|>assistant to=functions.lookup";
        let generated = "<|channel|>commentary";
        let prompt_token_ids = crate::tool_calling::harmony::encode_harmony(prefix).unwrap();
        let init = || UnifiedParserInit {
            prompt_token_ids: prompt_token_ids.clone(),
            tool_output_mode: crate::unified::UnifiedToolOutputMode::GuidedJson {
                named_tool: None,
            },
            ..UnifiedParserInit::default()
        };

        for split in 0..=generated.len() {
            let mut text = GuidedRouted::new(HarmonyNative::new(true, false));
            text.initialize_request(init()).unwrap();
            assert!(text.push(&generated[..split]).unwrap().is_empty());
            assert!(text.push(&generated[split..]).unwrap().is_empty());
            assert_eq!(text.reset(), generated, "text split={split}");
        }

        let generated_token_ids = crate::tool_calling::harmony::encode_harmony(generated).unwrap();
        for split in 0..=generated_token_ids.len() {
            let mut tokens = GuidedRouted::new(HarmonyNative::new(true, false));
            tokens.initialize_request(init()).unwrap();
            assert!(
                tokens
                    .push_tokens(&generated_token_ids[..split])
                    .unwrap()
                    .is_empty()
            );
            assert!(
                tokens
                    .push_tokens(&generated_token_ids[split..])
                    .unwrap()
                    .is_empty()
            );
            assert_eq!(tokens.reset(), generated, "token split={split}");
        }
    }

    #[test]
    fn prefilled_tool_header_reset_reuses_selected_tool() {
        let prefix = "<|start|>assistant to=functions.lookup";
        let prompt_token_ids = crate::tool_calling::harmony::encode_harmony(prefix).unwrap();
        let suffix_ids = crate::tool_calling::harmony::encode_harmony(
            "<|channel|>commentary<|message|>{\"q\":\"x\"}<|call|>",
        )
        .unwrap();
        let mut parser = GuidedRouted::new(HarmonyNative::new(true, false));
        parser
            .initialize_request(UnifiedParserInit {
                prompt_token_ids,
                tool_output_mode: crate::unified::UnifiedToolOutputMode::GuidedJson {
                    named_tool: None,
                },
                ..UnifiedParserInit::default()
            })
            .unwrap();
        assert_eq!(parser.guided.as_ref().unwrap().named_tool, None);
        assert!(parser.guided_prefill_pending);

        let parse_suffix = |parser: &mut GuidedRouted<HarmonyNative>| {
            let mut events = parser.push_tokens(&suffix_ids).unwrap();
            events.extend(parser.finish().unwrap().events);
            crate::unified::assemble(&events)
        };
        let first = parse_suffix(&mut parser);
        let recovered = parser.reset();
        assert!(recovered.is_empty());
        assert_eq!(parser.guided.as_ref().unwrap().named_tool, None);
        assert!(parser.guided_prefill_pending);
        let second = parse_suffix(&mut parser);
        assert_eq!(second, first);
        assert_eq!(
            first,
            vec![UnifiedEvent::ToolCall {
                name: "lookup".to_string(),
                arguments: serde_json::json!({"q": "x"}),
            }]
        );
    }

    #[test]
    fn guided_token_reset_restores_shielded_bytes_before_reuse() {
        let partial = format!(r#"{{"value":"{}<"#, GUIDED_LITERAL_ESCAPE);
        let ids = harmony_encoding()
            .unwrap()
            .tokenizer()
            .encode_ordinary(&partial);
        let mut parser = gpt_oss_unified(&[]);
        parser
            .initialize_request(UnifiedParserInit {
                starting_state: UnifiedParserStartingState::Response,
                tool_output_mode: crate::unified::UnifiedToolOutputMode::GuidedJson {
                    named_tool: None,
                },
                ..UnifiedParserInit::default()
            })
            .unwrap();
        for chunk in ids.chunks(1) {
            parser.push_tokens(chunk).unwrap();
        }

        assert_eq!(parser.reset(), partial);
        let reuse = r#"[{"name":"lookup","arguments":{"q":"x"}}]"#;
        let reuse_ids = harmony_encoding()
            .unwrap()
            .tokenizer()
            .encode_ordinary(reuse);
        let mut events = Vec::new();
        for chunk in reuse_ids.chunks(1) {
            events.extend(parser.push_tokens(chunk).unwrap());
        }
        events.extend(parser.finish().unwrap().events);
        assert!(matches!(
            crate::unified::assemble(&events).as_slice(),
            [crate::unified::UnifiedEvent::ToolCall { .. }]
        ));
    }

    #[test]
    fn guided_token_finish_clears_incomplete_utf8_decoder_state() {
        let mut parser = GuidedRouted::new(HarmonyNative::new(true, false));
        parser
            .initialize_request(UnifiedParserInit {
                starting_state: UnifiedParserStartingState::Response,
                tool_output_mode: crate::unified::UnifiedToolOutputMode::GuidedJson {
                    named_tool: None,
                },
                invalid_guided_payload: crate::unified::InvalidGuidedPayloadPolicy::RecoverAsText,
                ..UnifiedParserInit::default()
            })
            .unwrap();
        let mut output = UnifiedParserOutput::default();
        parser.parse_token_ids_into(&[126], &mut output).unwrap();
        assert!(!parser.native.pending_token_bytes.is_empty());

        parser.finish().unwrap();
        assert!(parser.native.pending_token_bytes.is_empty());
    }

    #[test]
    fn guided_token_error_preserves_events_committed_before_rejection() {
        let input = concat!(
            "<|start|>assistant<|channel|>analysis<|message|>why<|end|>",
            r#"{"bad":1}"#
        );
        let init = UnifiedParserInit {
            tool_output_mode: crate::unified::UnifiedToolOutputMode::GuidedJson {
                named_tool: None,
            },
            invalid_guided_payload: crate::unified::InvalidGuidedPayloadPolicy::Reject,
            ..UnifiedParserInit::default()
        };
        let mut text_parser = gpt_oss_unified(&[]);
        text_parser.initialize_request(init.clone()).unwrap();
        let mut text_output = UnifiedParserOutput::default();
        let text_result = text_parser.parse_into(input, &mut text_output);

        let mut token_parser = gpt_oss_unified(&[]);
        token_parser.initialize_request(init).unwrap();
        let token_ids = crate::tool_calling::harmony::encode_harmony(input).unwrap();
        let mut token_output = UnifiedParserOutput::default();
        let token_result = token_parser.parse_token_ids_into(&token_ids, &mut token_output);

        assert!(text_result.is_err());
        assert!(token_result.is_err());
        assert_eq!(token_output.events, text_output.events);
    }

    #[test]
    fn token_input_emits_valid_prefix_before_a_split_utf8_character() {
        let mut pending = Vec::new();
        let (prefix, invalid) = take_utf8_prefix(&mut pending, b"prefix\xf0\x9f");
        assert_eq!(prefix, "prefix");
        assert_eq!(invalid, None);
        assert_eq!(pending, b"\xf0\x9f");

        let (suffix, invalid) = take_utf8_prefix(&mut pending, b"\x99\x82");
        assert_eq!(suffix, "🙂");
        assert_eq!(invalid, None);
        assert!(pending.is_empty());
    }

    #[test]
    fn every_text_split_matches_the_unsplit_ordered_stream() {
        let input = concat!(
            "<|start|>assistant<|channel|>analysis<|message|>check🙂<|end|>",
            "<|start|>assistant<|channel|>commentary to=functions.lookup<|message|>",
            r#"{"marker":"<|call|>","q":"hé"}"#,
            "<|call|><|start|>assistant<|channel|>final<|message|>done<|return|>"
        );
        let expected = parse_text(input, UnifiedParserStartingState::None);
        for split in input
            .char_indices()
            .map(|(index, _)| index)
            .chain(std::iter::once(input.len()))
        {
            let mut parser = gpt_oss_unified(&[]);
            parser.initialize(&[]).unwrap();
            let mut actual = parser.push(&input[..split]).unwrap();
            actual.extend(parser.push(&input[split..]).unwrap());
            actual.extend(parser.finish().unwrap().events);
            assert_eq!(
                crate::unified::assemble(&actual),
                crate::unified::assemble(&expected),
                "text split at byte {split} changed the ordered output"
            );
        }
    }

    #[test]
    fn unknown_tool_and_empty_arguments_are_preserved() {
        let events = parse_text(
            "<|start|>assistant<|channel|>commentary to=functions.not_offered<|message|><|call|>",
            UnifiedParserStartingState::None,
        );
        assert!(matches!(
            events.as_slice(),
            [UnifiedParserEvent::ToolCall(call)]
                if call.name.as_deref() == Some("not_offered") && call.arguments == "{}"
        ));
    }

    #[test]
    fn response_prefill_routes_content_without_a_redundant_header() {
        let events = parse_text("ready", UnifiedParserStartingState::Response);
        assert!(matches!(
            events.as_slice(),
            [UnifiedParserEvent::Text(text)] if text == "ready"
        ));
    }

    #[test]
    fn guided_json_routes_harmony_reasoning_before_bare_payload() {
        let input = concat!(
            "<|start|>assistant<|channel|>analysis<|message|>checking<|end|>",
            r#"[{"name":"get_weather","arguments":{"city":"Paris"}}]"#
        );
        let mut parser = gpt_oss_unified(&[]);
        parser
            .initialize_request(UnifiedParserInit {
                tool_output_mode: crate::unified::UnifiedToolOutputMode::GuidedJson {
                    named_tool: None,
                },
                ..UnifiedParserInit::default()
            })
            .unwrap();
        let mut events = parser.push(input).unwrap();
        events.extend(parser.finish().unwrap().events);
        assert!(matches!(
            events.as_slice(),
            [
                UnifiedParserEvent::Reasoning(reasoning),
                UnifiedParserEvent::ToolCall(call)
            ] if reasoning == "checking"
                && call.name.as_deref() == Some("get_weather")
                && call.arguments == r#"{"city":"Paris"}"#
        ));

        let mut token_parser = gpt_oss_unified(&[]);
        token_parser
            .initialize_request(UnifiedParserInit {
                tool_output_mode: crate::unified::UnifiedToolOutputMode::GuidedJson {
                    named_tool: None,
                },
                ..UnifiedParserInit::default()
            })
            .unwrap();
        let token_ids = crate::tool_calling::harmony::encode_harmony(input).unwrap();
        let mut token_events = Vec::new();
        for chunk in token_ids.chunks(1) {
            token_events.extend(token_parser.push_tokens(chunk).unwrap());
        }
        token_events.extend(token_parser.finish().unwrap().events);
        assert_eq!(token_events, events);
    }

    #[test]
    fn guided_json_holds_split_harmony_headers_until_routed() {
        let chunks = [
            START,
            "assistant",
            CHANNEL,
            "analysis",
            MESSAGE,
            "checking",
            MESSAGE_END,
            r#"[{"name":"get_weather","arguments":{"city":"Paris"}}]"#,
        ];
        let mut parser = gpt_oss_unified(&[]);
        parser
            .initialize_request(UnifiedParserInit {
                tool_output_mode: crate::unified::UnifiedToolOutputMode::GuidedJson {
                    named_tool: None,
                },
                ..UnifiedParserInit::default()
            })
            .unwrap();
        let mut events = Vec::new();
        for chunk in chunks {
            events.extend(parser.push(chunk).unwrap());
        }
        events.extend(parser.finish().unwrap().events);
        assert!(matches!(
            events.as_slice(),
            [UnifiedParserEvent::Reasoning(reasoning), UnifiedParserEvent::ToolCall(call)]
                if reasoning == "checking"
                    && call.name.as_deref() == Some("get_weather")
                    && call.arguments == r#"{"city":"Paris"}"#
        ));
    }

    #[test]
    fn guided_final_header_wraps_json_after_optional_reasoning() {
        let arguments = serde_json::json!({"literal_text":"assistantfinal"});
        for reasoning in [
            "",
            "<|channel|>analysis<|message|>checking<|end|>",
            "<|channel|>analysis<|message|>checking",
        ] {
            for named in [false, true] {
                let payload = if named {
                    arguments.clone()
                } else {
                    serde_json::json!([{"name":"record_literal","parameters":arguments}])
                };
                let input = format!(
                    "{reasoning}<|start|>assistant<|channel|>final<|message|>{payload}<|return|>"
                );
                let mut expected = Vec::new();
                if !reasoning.is_empty() {
                    expected.push(UnifiedEvent::Reasoning {
                        text: "checking".into(),
                    });
                }
                expected.push(UnifiedEvent::ToolCall {
                    name: "record_literal".into(),
                    arguments: arguments.clone(),
                });
                let ids = encode_harmony(&input).unwrap();
                for tokens in [false, true] {
                    let splits: Vec<_> = if tokens {
                        (0..=ids.len()).collect()
                    } else {
                        input
                            .char_indices()
                            .map(|(at, _)| at)
                            .chain([input.len()])
                            .collect()
                    };
                    let end = if tokens { ids.len() } else { input.len() };
                    let mut schedules: Vec<_> = splits.iter().map(|at| vec![0, *at, end]).collect();
                    schedules.push(splits);
                    for boundaries in schedules {
                        let mut parser = gpt_oss_unified(&[]);
                        parser
                            .initialize_request(UnifiedParserInit {
                                tool_output_mode: UnifiedToolOutputMode::GuidedJson {
                                    named_tool: named.then(|| "record_literal".into()),
                                },
                                invalid_guided_payload:
                                    crate::unified::InvalidGuidedPayloadPolicy::StreamBestEffort,
                                ..Default::default()
                            })
                            .unwrap();
                        let mut events = Vec::new();
                        for pair in boundaries.windows(2) {
                            events.extend(if tokens {
                                parser.push_tokens(&ids[pair[0]..pair[1]]).unwrap()
                            } else {
                                parser.push(&input[pair[0]..pair[1]]).unwrap()
                            });
                        }
                        events.extend(parser.finish().unwrap().events);
                        assert_eq!(
                            crate::unified::assemble(&events),
                            expected,
                            "tokens={tokens}, boundaries={boundaries:?}, named={named}, reasoning={reasoning:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn guided_final_header_ends_unterminated_reasoning_before_prose() {
        for header in [
            "<|start|>assistant<|channel|>final<|message|>",
            "<|channel|>final<|message|>",
        ] {
            let input = format!("<|channel|>analysis<|message|>thought{header}Hello!<|return|>");
            for chunks in [vec![input.as_str()], every_char_chunk(&input)] {
                let mut parser = gpt_oss_unified(&[]);
                parser
                    .initialize_request(UnifiedParserInit {
                        tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
                        invalid_guided_payload:
                            crate::unified::InvalidGuidedPayloadPolicy::StreamBestEffort,
                        ..Default::default()
                    })
                    .unwrap();
                let mut events = Vec::new();
                for chunk in chunks {
                    events.extend(parser.push(chunk).unwrap());
                }
                events.extend(parser.finish().unwrap().events);
                assert_eq!(
                    crate::unified::assemble(&events),
                    vec![
                        UnifiedEvent::Reasoning {
                            text: "thought".into()
                        },
                        UnifiedEvent::Text {
                            text: "Hello!".into()
                        },
                    ]
                );
            }
        }
    }

    #[test]
    fn guided_native_harmony_envelope_is_suppressed_as_one_span() {
        let input = concat!(
            "<|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>",
            r#"{"city": "Paris"}"#,
            "<|call|>"
        );
        for policy in [
            super::super::InvalidGuidedPayloadPolicy::Reject,
            super::super::InvalidGuidedPayloadPolicy::RecoverAsText,
            super::super::InvalidGuidedPayloadPolicy::StreamBestEffort,
        ] {
            for named in [false, true] {
                let mut schedules = vec![vec![input], every_char_chunk(input)];
                schedules.extend(
                    input
                        .char_indices()
                        .map(|(at, _)| vec![&input[..at], &input[at..]]),
                );
                let mut parser = gpt_oss_unified(&[]);
                for chunks in schedules {
                    parser.reset();
                    parser
                        .initialize_request(UnifiedParserInit {
                            tool_output_mode: crate::unified::UnifiedToolOutputMode::GuidedJson {
                                named_tool: named.then(|| "get_weather".into()),
                            },
                            invalid_guided_payload: policy,
                            ..Default::default()
                        })
                        .unwrap();
                    for chunk in chunks {
                        assert!(parser.push(chunk).unwrap().is_empty());
                    }
                    let finish = parser.finish();
                    if policy == super::super::InvalidGuidedPayloadPolicy::Reject {
                        assert!(finish.unwrap_err().to_string().contains("Missing"));
                    } else {
                        assert!(finish.unwrap().events.is_empty());
                    }
                }
            }
        }
    }

    fn check_guided_response_envelope_deliveries(
        input: &str,
        named: bool,
        policy: crate::unified::InvalidGuidedPayloadPolicy,
        expected: &[UnifiedEvent],
        expected_error: Option<crate::unified::InvalidGuidedPayloadKind>,
    ) {
        use crate::unified::{InvalidGuidedPayload, InvalidGuidedPayloadPolicy};

        let prefix = "The literal \"";
        let ids = encode_harmony(input).unwrap();
        let prefix_ids = encode_harmony(prefix).unwrap();
        assert!(ids.starts_with(&prefix_ids));
        let expected_error = expected_error.map(|kind| InvalidGuidedPayload {
            kind,
            choice: if named { "named" } else { "required" },
        });
        let mut parser = gpt_oss_unified(&[]);
        for tokens in [false, true] {
            let length = if tokens { ids.len() } else { input.len() };
            let prefix_len = if tokens {
                prefix_ids.len()
            } else {
                prefix.len()
            };
            let boundaries = (0..=length)
                .filter(|at| tokens || input.is_char_boundary(*at))
                .collect::<Vec<_>>();
            let mut schedules = vec![vec![(0, length)]];
            schedules.push(
                boundaries
                    .windows(2)
                    .map(|pair| (pair[0], pair[1]))
                    .collect(),
            );
            schedules.extend(boundaries.into_iter().map(|at| vec![(0, at), (at, length)]));
            for schedule in schedules {
                // Reuse after both successful finish and transactional failure.
                for reuse in 0..2 {
                    parser.reset();
                    parser
                        .initialize_request(UnifiedParserInit {
                            starting_state: UnifiedParserStartingState::Response,
                            tool_output_mode: UnifiedToolOutputMode::GuidedJson {
                                named_tool: named.then(|| "get_weather".into()),
                            },
                            invalid_guided_payload: policy,
                            ..Default::default()
                        })
                        .unwrap();
                    let mut output = UnifiedParserOutput::default();
                    let mut error = None;
                    for &(start, end) in &schedule {
                        let result = if tokens {
                            parser.parse_token_ids_into(&ids[start..end], &mut output)
                        } else {
                            parser.parse_into(&input[start..end], &mut output)
                        };
                        if start == 0 && end == prefix_len {
                            let progress = if policy == InvalidGuidedPayloadPolicy::Reject {
                                Vec::new()
                            } else {
                                vec![UnifiedEvent::Text {
                                    text: prefix.into(),
                                }]
                            };
                            assert_eq!(
                                crate::unified::assemble(&output.events),
                                progress,
                                "definite prefix progress: tokens={tokens} named={named} {policy:?}"
                            );
                        }
                        if let Err(failure) = result {
                            error = Some(*failure.downcast_ref::<InvalidGuidedPayload>().unwrap());
                            break;
                        }
                    }
                    if error.is_none() {
                        match parser.finish() {
                            Ok(mut finished) => output.append(&mut finished),
                            Err(failure) => {
                                error =
                                    Some(*failure.downcast_ref::<InvalidGuidedPayload>().unwrap());
                            }
                        }
                    }
                    assert_eq!(
                        (crate::unified::assemble(&output.events), error),
                        (expected.to_vec(), expected_error),
                        "tokens={tokens} named={named} {policy:?} reuse={reuse} {schedule:?}: {input}"
                    );
                }
            }
        }
    }

    #[test]
    fn guided_native_unterminated_envelope_preserves_only_preceding_response_prose() {
        use crate::unified::{InvalidGuidedPayloadKind, InvalidGuidedPayloadPolicy};

        let prefix = "The literal \"";
        let header = concat!(
            "<|start|>assistant<|channel|>commentary to=functions.get_weather ",
            "<|constrain|>json<|message|>"
        );
        for named in [false, true] {
            let payload = if named {
                r#"{"city": "Paris"}"#
            } else {
                r#"{"name": "get_weather", "arguments": {"city": "Paris"}}"#
            };
            let input = format!("{prefix}{header} {{ example }}\" stays visible. {payload}");
            for policy in [
                InvalidGuidedPayloadPolicy::RecoverAsText,
                InvalidGuidedPayloadPolicy::StreamBestEffort,
                InvalidGuidedPayloadPolicy::Reject,
            ] {
                let quoted = crate::quote_aware_parsing();
                let rejected = !quoted && policy == InvalidGuidedPayloadPolicy::Reject;
                let expected = if quoted {
                    vec![
                        UnifiedEvent::Text {
                            text: input.strip_suffix(payload).unwrap().into(),
                        },
                        UnifiedEvent::ToolCall {
                            name: "get_weather".into(),
                            arguments: serde_json::json!({"city":"Paris"}),
                        },
                    ]
                } else if rejected {
                    Vec::new()
                } else {
                    vec![UnifiedEvent::Text {
                        text: prefix.into(),
                    }]
                };
                check_guided_response_envelope_deliveries(
                    &input,
                    named,
                    policy,
                    &expected,
                    rejected.then_some(InvalidGuidedPayloadKind::InvalidJson),
                );
            }
        }
    }

    #[test]
    fn guided_native_completed_envelope_preserves_argument_marker_ownership() {
        use crate::unified::InvalidGuidedPayloadPolicy;

        let body = r#"{"city":"café <|call|> <|start|>assistant<|channel|>analysis<|message|>inner<|end|>"}"#;
        for named in [false, true] {
            let payload = if named {
                r#"{"city": "Paris"}"#
            } else {
                r#"{"name": "get_weather", "arguments": {"city": "Paris"}}"#
            };
            let input = format!(
                "The literal \"{START}assistant{CHANNEL}commentary to=functions.get_weather {FORMAT}json{MESSAGE}{body}{HANDOFF}{payload}"
            );
            for policy in [
                InvalidGuidedPayloadPolicy::RecoverAsText,
                InvalidGuidedPayloadPolicy::StreamBestEffort,
                InvalidGuidedPayloadPolicy::Reject,
            ] {
                check_guided_response_envelope_deliveries(
                    &input,
                    named,
                    policy,
                    &[
                        UnifiedEvent::Text {
                            text: if crate::quote_aware_parsing() {
                                input.strip_suffix(payload).unwrap().into()
                            } else {
                                "The literal \"".into()
                            },
                        },
                        UnifiedEvent::ToolCall {
                            name: "get_weather".into(),
                            arguments: serde_json::json!({"city":"Paris"}),
                        },
                    ],
                    None,
                );
            }
        }
    }

    #[test]
    fn guided_native_json_owns_reasoning_markers_until_handoff() {
        let input = concat!(
            "<|start|>assistant<|channel|>analysis<|message|>before<|end|>",
            "<|start|>assistant<|channel|>commentary to=functions.f <|constrain|>json<|message|>",
            r#"{"x": "<|start|>assistant<|channel|>analysis<|message|>quoted<|end|>"}"#,
            "<|call|>",
            r#"[{"name": "get_weather", "arguments": {"city": "Paris"}}]"#
        );
        let chunks = every_char_chunk(input);
        let events = parse_guided(&chunks, UnifiedParserStartingState::None);
        assert!(
            matches!(
                events.as_slice(),
                [UnifiedEvent::Reasoning { text: reasoning }, UnifiedEvent::ToolCall { name, arguments }]
                    if reasoning == "before"
                        && name == "get_weather"
                        && *arguments == serde_json::json!({"city":"Paris"})
            ),
            "unexpected guided events: {events:?}"
        );
    }

    #[test]
    fn guided_reasoning_holds_recipient_first_harmony_headers_until_complete() {
        let input = concat!(
            "<|start|>assistant<|channel|>analysis<|message|>before<|end|>",
            "<|start|>assistant to=functions.f<|channel|>commentary <|constrain|>json<|message|>",
            r#"{"x": "<|start|>assistant<|channel|>redacted<|message|>quoted<|end|>"}"#,
            "<|call|>",
            r#"[{"name": "get_weather", "arguments": {"city": "Paris"}}]"#
        );
        let chunks = every_char_chunk(input);
        let events = parse_guided(&chunks, UnifiedParserStartingState::None);
        assert!(
            matches!(
                events.as_slice(),
                [UnifiedEvent::Reasoning { text: reasoning }, UnifiedEvent::ToolCall { name, arguments }]
                    if reasoning == "before"
                        && name == "get_weather"
                        && *arguments == serde_json::json!({"city":"Paris"})
            ),
            "unexpected guided events: {events:?}"
        );
    }

    #[test]
    fn guided_response_keeps_quoted_harmony_markers_literal() {
        let before = concat!(
            "I mean ",
            "<|start|>assistant<|channel|>redacted<|message|>self literal<|end|>",
            r#"[{"name": "get_weather", "arguments": {"city": "Paris"}}]"#
        );
        let after = concat!(
            r#"[{"name": "get_weather", "arguments": {"city": "Paris"}}]"#,
            "I mean ",
            "<|start|>assistant<|channel|>redacted<|message|>self literal<|end|>"
        );
        let response = UnifiedParserStartingState::Response;
        for input in [before, after] {
            let chunks = every_char_chunk(input);
            let events = parse_guided(&chunks, response);
            assert!(
                matches!(
                    events.as_slice(),
                    [UnifiedEvent::Text { text }, UnifiedEvent::ToolCall { name, .. }]
                        if input == before
                            && text == "I mean <|start|>assistant<|channel|>redacted<|message|>self literal<|end|>"
                            && name == "get_weather"
                ) || matches!(
                    events.as_slice(),
                    [UnifiedEvent::ToolCall { name, .. }, UnifiedEvent::Text { text }]
                        if input == after
                            && text == "I mean <|start|>assistant<|channel|>redacted<|message|>self literal<|end|>"
                            && name == "get_weather"
                ),
                "unexpected guided events for response input: {events:?}"
            );
        }
    }

    #[test]
    fn prefilled_reasoning_and_reset_reuse() {
        let mut parser = gpt_oss_unified(&[]);
        parser
            .initialize_request(UnifiedParserInit {
                starting_state: UnifiedParserStartingState::Reasoning,
                ..UnifiedParserInit::default()
            })
            .unwrap();
        assert!(
            matches!(parser.push("still").unwrap().as_slice(), [UnifiedParserEvent::Reasoning(text)] if text == "still")
        );
        parser.finish().unwrap();
        parser.reset();
        assert!(
            matches!(parser.push("again").unwrap().as_slice(), [UnifiedParserEvent::Reasoning(text)] if text == "again")
        );
    }

    #[test]
    fn orphan_handoff_preserves_prose_but_truncated_tool_body_does_not() {
        let orphan = format!("{HANDOFF}still thinking about it");
        let truncated = format!(
            "{START}assistant to=functions.lookup{CHANNEL}commentary{MESSAGE}{{\"q\":still thinking about it"
        );
        let mut parser = gpt_oss_unified(&[]);
        for (input, expected) in [
            (
                &orphan,
                vec![UnifiedEvent::Text {
                    text: "still thinking about it".into(),
                }],
            ),
            (&truncated, Vec::new()),
        ] {
            for split in input.char_indices().map(|(at, _)| at).chain([input.len()]) {
                parser.reset();
                parser.initialize(&[]).unwrap();
                let mut events = parser.push(&input[..split]).unwrap();
                events.extend(parser.push(&input[split..]).unwrap());
                events.extend(parser.finish().unwrap().events);
                assert_eq!(crate::unified::assemble(&events), expected, "split={split}");
            }
            let ids = crate::tool_calling::harmony::encode_harmony(input).unwrap();
            for split in 0..=ids.len() {
                parser.reset();
                parser.initialize(&[]).unwrap();
                let mut events = parser.push_tokens(&ids[..split]).unwrap();
                events.extend(parser.push_tokens(&ids[split..]).unwrap());
                events.extend(parser.finish().unwrap().events);
                assert_eq!(
                    crate::unified::assemble(&events),
                    expected,
                    "token split={split}"
                );
            }
        }
    }

    #[test]
    fn native_arguments_stream_before_handoff_and_complete_once() {
        let mut parser = gpt_oss_unified(&[]);
        parser.initialize(&[]).unwrap();
        let mut events = parser
            .push(concat!(
                "<|channel|>analysis to=functions.echo<|message|>",
                "{\"value\":\"first"
            ))
            .unwrap();
        assert!(events.iter().any(|event| matches!(event,
            UnifiedParserEvent::ToolCall(call) if call.name.as_deref() == Some("echo")
        )));
        assert!(events.iter().any(|event| matches!(event,
            UnifiedParserEvent::ToolCall(call) if call.arguments.contains("first") && !call.complete
        )));
        let second = parser.push(" second\"}").unwrap();
        assert!(second.iter().any(|event| matches!(event,
            UnifiedParserEvent::ToolCall(call) if call.arguments.contains("second") && !call.complete
        )));
        events.extend(second);
        events.extend(parser.push("<|call|>").unwrap());
        events.extend(parser.finish().unwrap().events);
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event,
                    UnifiedParserEvent::ToolCall(call) if call.complete
                ))
                .count(),
            1
        );
        assert_eq!(
            crate::unified::assemble(&events),
            vec![crate::unified::UnifiedEvent::ToolCall {
                name: "echo".into(),
                arguments: serde_json::json!({"value":"first second"}),
            }]
        );
    }

    #[test]
    fn tool_marker_inside_json_string_is_payload() {
        let events = parse_text(
            concat!(
                "<|start|>assistant<|channel|>commentary to=functions.lookup<|message|>",
                r#"{"marker":"<|call|>"}"#,
                "<|call|>"
            ),
            UnifiedParserStartingState::None,
        );
        assert_eq!(
            crate::unified::assemble(&events),
            vec![crate::unified::UnifiedEvent::ToolCall {
                name: "lookup".into(),
                arguments: serde_json::json!({"marker":"<|call|>"}),
            }]
        );
    }

    #[test]
    fn every_harmony_control_marker_inside_json_string_is_payload() {
        let markers = CONTROL_MARKERS.join("");
        let arguments = serde_json::json!({"markers": markers}).to_string();
        let input = format!(
            "<|start|>assistant to=functions.lookup<|channel|>commentary <|message|>{arguments}<|call|>"
        );
        let events = parse_text(&input, UnifiedParserStartingState::None);
        assert_eq!(
            crate::unified::assemble(&events),
            vec![crate::unified::UnifiedEvent::ToolCall {
                name: "lookup".into(),
                arguments: serde_json::from_str(&arguments).unwrap(),
            }]
        );
    }

    fn assert_native_splits(input: &str, expected: &[UnifiedEvent]) {
        assert_parser_splits(gpt_oss_unified(&[]), input, expected);
    }

    fn assert_parser_splits(
        mut parser: Box<dyn crate::unified::UnifiedParser>,
        input: &str,
        expected: &[UnifiedEvent],
    ) {
        for split in input.char_indices().map(|(at, _)| at).chain([input.len()]) {
            parser.reset();
            parser.initialize(&[]).unwrap();
            let mut events = parser.push(&input[..split]).unwrap();
            events.extend(parser.push(&input[split..]).unwrap());
            events.extend(parser.finish().unwrap().events);
            assert_eq!(
                crate::unified::assemble(&events),
                expected,
                "text split={split}"
            );
        }
        let ids = encode_harmony(input).unwrap();
        for split in 0..=ids.len() {
            parser.reset();
            parser.initialize(&[]).unwrap();
            let mut events = parser.push_tokens(&ids[..split]).unwrap();
            events.extend(parser.push_tokens(&ids[split..]).unwrap());
            events.extend(parser.finish().unwrap().events);
            assert_eq!(
                crate::unified::assemble(&events),
                expected,
                "token split={split}"
            );
        }
    }

    #[test]
    fn string_schema_functions_keep_json_argument_semantics() {
        for name in ["foo", "python"] {
            let tools = [Tool {
                name: name.into(),
                description: None,
                parameters: serde_json::json!({"type":"string"}),
                strict: None,
            }];
            let input = format!(
                "{START}assistant to=functions.{name}{CHANNEL}commentary{MESSAGE}\"hello\"{HANDOFF}"
            );
            assert_parser_splits(
                gpt_oss_unified(&tools),
                &input,
                &[UnifiedEvent::ToolCall {
                    name: name.into(),
                    arguments: serde_json::json!("hello"),
                }],
            );
        }
    }

    #[test]
    fn prompt_prefilled_native_calls_keep_distinct_generated_indices() {
        let tools = [Tool {
            name: "python".into(),
            description: None,
            parameters: serde_json::json!({"type":"string"}),
            strict: None,
        }];
        let history = format!(
            "{START}assistant to=functions.history{CHANNEL}commentary{MESSAGE}{{}}{HANDOFF}"
        );
        let next = format!(
            "{START}assistant to=functions.lookup{CHANNEL}commentary{MESSAGE}{{\"q\":1}}{HANDOFF}"
        );
        for (recipient, channel, body, name, arguments) in [
            (
                "python",
                "analysis",
                "print('雪')",
                "python",
                serde_json::json!("print('雪')"),
            ),
            (
                "functions.first",
                "commentary",
                "{\"q\":0}",
                "first",
                serde_json::json!({"q":0}),
            ),
        ] {
            let header = format!("{START}assistant to={recipient}{CHANNEL}{channel}");
            let expected = [
                UnifiedEvent::ToolCall {
                    name: name.into(),
                    arguments,
                },
                UnifiedEvent::ToolCall {
                    name: "lookup".into(),
                    arguments: serde_json::json!({"q":1}),
                },
            ];
            for prior in ["", history.as_str()] {
                for (prefill, opening) in [("", MESSAGE), (MESSAGE, "")] {
                    let seed = format!("{prior}{header}{prefill}");
                    let suffix = format!("{opening}{body}{HANDOFF}{next}");
                    let mut parser = gpt_oss_unified(&tools);
                    parser.initialize(&encode_harmony(&seed).unwrap()).unwrap();
                    let assert_calls = |mut events: Vec<UnifiedParserEvent>| {
                        assert_eq!(crate::unified::assemble(&events), expected, "seed={seed:?}");
                        events.retain(|event| matches!(event, UnifiedParserEvent::ToolCall(call) if call.complete));
                        let indices: Vec<_> = events
                            .iter()
                            .filter_map(|event| match event {
                                UnifiedParserEvent::ToolCall(call) => Some(call.tool_index),
                                _ => None,
                            })
                            .collect();
                        assert_eq!(indices, [0, 1], "seed={seed:?}");
                    };
                    for (split, _) in suffix.char_indices().chain([(suffix.len(), '\0')]) {
                        let mut events = parser.push(&suffix[..split]).unwrap();
                        events.extend(parser.push(&suffix[split..]).unwrap());
                        events.extend(parser.finish().unwrap().events);
                        assert_calls(events);
                        assert!(parser.reset().is_empty());
                    }
                    let tokens = encode_harmony(&suffix).unwrap();
                    for split in 0..=tokens.len() {
                        let mut events = parser.push_tokens(&tokens[..split]).unwrap();
                        events.extend(parser.push_tokens(&tokens[split..]).unwrap());
                        events.extend(parser.finish().unwrap().events);
                        assert_calls(events);
                        assert!(parser.reset().is_empty());
                    }
                }
            }
        }
    }

    #[test]
    fn string_schema_raw_bodies_preserve_bytes_and_message_lifecycle() {
        let tools = [Tool {
            name: "python".into(),
            description: None,
            parameters: serde_json::json!({"type":"string"}),
            strict: None,
        }];
        for body in [
            "",
            " \n\t",
            "print(1)",
            "雪 = 'é'\n",
            "\"unterminated",
            "{\"key\":",
            "[1, 2]",
            "\"json string\"",
        ] {
            for ending in [HANDOFF, MESSAGE_END, TURN_END] {
                let input = format!(
                    "{START}assistant to=python{CHANNEL}analysis{MESSAGE}{body}{ending}{START}assistant to=functions.lookup{CHANNEL}commentary{MESSAGE}{{\"q\":1}}{HANDOFF}{START}assistant{CHANNEL}final{MESSAGE}done{TURN_END}"
                );
                let expected = [
                    UnifiedEvent::ToolCall {
                        name: "python".into(),
                        arguments: serde_json::json!(body),
                    },
                    UnifiedEvent::ToolCall {
                        name: "lookup".into(),
                        arguments: serde_json::json!({"q":1}),
                    },
                    UnifiedEvent::Text {
                        text: "done".into(),
                    },
                ];
                assert_parser_splits(gpt_oss_unified(&tools), &input, &expected);
                let mut parser = gpt_oss_unified(&tools);
                parser.initialize(&[]).unwrap();
                let mut events = Vec::new();
                for ch in input.chars() {
                    events.extend(parser.push(&ch.to_string()).unwrap());
                }
                events.extend(parser.finish().unwrap().events);
                assert_eq!(crate::unified::assemble(&events), expected);
            }
            let prefix = format!("{START}assistant to=python{CHANNEL}analysis{MESSAGE}{body}");
            let mut parser = gpt_oss_unified(&tools);
            parser.initialize(&[]).unwrap();
            assert!(parser.push(&prefix).unwrap().is_empty());
            assert!(parser.finish().unwrap().events.is_empty());
        }
        let mut native = HarmonyNative::new(true, false);
        native.raw_python = true;
        let mut runtime = native.make_runtime(&UnifiedParserInit::default()).unwrap();
        let mut ignored = UnifiedParserOutput::default();
        runtime
            .feed_text(
                &format!("{START}assistant to=python{CHANNEL}analysis{MESSAGE}\"雪"),
                &mut ignored,
            )
            .unwrap();
        runtime.checkpoint();
        let mut fork = runtime.fork_continuation();
        for runtime in [&mut runtime, &mut fork] {
            let mut output = UnifiedParserOutput::default();
            runtime.feed_text(HANDOFF, &mut output).unwrap();
            assert_eq!(
                output.assembled(),
                [UnifiedEvent::ToolCall {
                    name: "python".into(),
                    arguments: serde_json::json!("\"雪")
                }]
            );
        }
    }

    #[test]
    fn implicit_channel_headers_preserve_visible_separator_bytes() {
        for whitespace in [" ", "\t", "\r\n", " \n\t", "\u{2003}"] {
            for (header, body, end, event) in [
                (
                    "analysis",
                    "think",
                    MESSAGE_END,
                    UnifiedEvent::Reasoning {
                        text: "think".into(),
                    },
                ),
                (
                    "commentary to=functions.lookup",
                    r#"{"q":"x"}"#,
                    HANDOFF,
                    UnifiedEvent::ToolCall {
                        name: "lookup".into(),
                        arguments: serde_json::json!({"q":"x"}),
                    },
                ),
            ] {
                let input = format!("before{whitespace}{CHANNEL}{header}{MESSAGE}{body}{end}after");
                let expected = [
                    UnifiedEvent::Text {
                        text: format!("before{whitespace}"),
                    },
                    event,
                    UnifiedEvent::Text {
                        text: "after".into(),
                    },
                ];
                assert_native_splits(&input, &expected);
                assert_parser_splits(gpt_oss_legacy_tool_adapter(), &input, &expected);
            }
        }
    }

    #[test]
    fn orphan_controls_preserve_pending_text_and_break_recipient_prefixes() {
        for prefix in [" ", "\t", "\r\n", "t", "to", "to=", "to= "] {
            let channel_input = format!("{prefix}{CHANNEL}analysis{MESSAGE}think{MESSAGE_END}");
            assert_native_splits(
                &channel_input,
                &[
                    UnifiedEvent::Text {
                        text: prefix.into(),
                    },
                    UnifiedEvent::Reasoning {
                        text: "think".into(),
                    },
                ],
            );
            for marker in [MESSAGE, FORMAT, HANDOFF, MESSAGE_END, TURN_END] {
                let input = format!("{prefix}{marker}answer");
                assert_native_splits(
                    &input,
                    &[UnifiedEvent::Text {
                        text: format!("{prefix}answer"),
                    }],
                );
            }
        }
        let input = format!("to={HANDOFF}functions.lookup{MESSAGE}answer");
        assert_native_splits(
            &input,
            &[UnifiedEvent::Text {
                text: "to=functions.lookupanswer".into(),
            }],
        );
    }

    #[test]
    fn legacy_and_native_recipient_channel_routing() {
        for channel in [None, Some("commentary"), Some("analysis"), Some("final")] {
            for recipient in [
                None,
                Some("functions.lookup"),
                Some("browser"),
                Some("functions."),
            ] {
                for format in ["", " <|constrain|>json"] {
                    for legacy in [false, true] {
                        let recipient_header =
                            recipient.map(|r| format!(" to={r}")).unwrap_or_default();
                        let channel_header =
                            channel.map(|c| format!("{CHANNEL}{c}")).unwrap_or_default();
                        let input = format!(
                            "{START}assistant{recipient_header}{channel_header}{format}{MESSAGE}{{\"q\":\"x\"}}{HANDOFF}"
                        );
                        let expected = match recipient {
                            Some("functions.lookup")
                                if !legacy || channel == Some("commentary") =>
                            {
                                vec![UnifiedEvent::ToolCall {
                                    name: "lookup".into(),
                                    arguments: serde_json::json!({"q": "x"}),
                                }]
                            }
                            Some("browser") if !legacy => vec![UnifiedEvent::ToolCall {
                                name: "browser".into(),
                                arguments: serde_json::json!({"q": "x"}),
                            }],
                            Some(_) => vec![],
                            None if channel == Some("analysis") => vec![UnifiedEvent::Reasoning {
                                text: r#"{"q":"x"}"#.into(),
                            }],
                            None if legacy && channel == Some("commentary") => vec![],
                            None => vec![UnifiedEvent::Text {
                                text: r#"{"q":"x"}"#.into(),
                            }],
                        };
                        let parser = if legacy {
                            gpt_oss_legacy_tool_adapter()
                        } else {
                            gpt_oss_unified(&[])
                        };
                        assert_parser_splits(parser, &input, &expected);
                    }
                }
            }
        }
    }

    #[test]
    fn legacy_commentary_without_recipient_stays_suppressed() {
        for content_type in [String::new(), format!(" {FORMAT}json")] {
            for end in [HANDOFF, MESSAGE_END, TURN_END] {
                let input = format!(
                    "{START}assistant{CHANNEL}commentary{content_type}{MESSAGE}{{\"location\":\"NYC\"}}{end}{START}assistant{CHANNEL}final{MESSAGE}answer{TURN_END}"
                );
                assert_parser_splits(
                    gpt_oss_legacy_tool_adapter(),
                    &input,
                    &[UnifiedEvent::Text {
                        text: "answer".into(),
                    }],
                );
            }
        }
    }

    #[test]
    fn native_argument_offsets_include_leading_whitespace() {
        for whitespace in ["", " ", "\t", "\r\n", "  \n\t"] {
            let input = format!(
                "{START}assistant{CHANNEL}commentary to=functions.lookup {FORMAT}json{MESSAGE}{whitespace}{{\"q\":\"x\"}}{HANDOFF}"
            );
            assert_native_splits(
                &input,
                &[UnifiedEvent::ToolCall {
                    name: "lookup".into(),
                    arguments: serde_json::json!({"q":"x"}),
                }],
            );
        }
    }

    #[test]
    fn content_type_header_retains_final_content() {
        let input =
            format!("{START}assistant{CHANNEL}final {FORMAT}json{MESSAGE}{{\"a\":1}}{TURN_END}");
        assert_native_splits(
            &input,
            &[UnifiedEvent::Text {
                text: "{\"a\":1}".into(),
            }],
        );
    }

    #[test]
    fn implicit_recipient_header_whitespace_is_chunk_invariant() {
        for whitespace in [" ", "\t", "\r", "\n", "\x0b", "\x0c"] {
            for role in ["", "assistant"] {
                for ending in [HANDOFF, TURN_END] {
                    let input = format!(
                        "{role}{whitespace}to=functions.lookup{CHANNEL}commentary{MESSAGE}{{\"q\":\"雪 \\t x\"}}{ending}"
                    );
                    for legacy in [false, true] {
                        let expected = if !legacy || ending == HANDOFF {
                            vec![UnifiedEvent::ToolCall {
                                name: "lookup".into(),
                                arguments: serde_json::json!({"q":"雪 \t x"}),
                            }]
                        } else {
                            vec![]
                        };
                        let mut parser: Box<dyn UnifiedParser> = if legacy {
                            gpt_oss_legacy_tool_adapter()
                        } else {
                            gpt_oss_unified(&[])
                        };
                        parser.initialize(&[]).unwrap();
                        let mut events = Vec::new();
                        for ch in input.chars() {
                            events.extend(parser.push(ch.encode_utf8(&mut [0; 4])).unwrap());
                        }
                        events.extend(parser.finish().unwrap().events);
                        assert_eq!(
                            crate::unified::assemble(&events),
                            expected,
                            "character whitespace={whitespace:?} role={role:?} legacy={legacy} ending={ending}"
                        );
                        assert_parser_splits(parser, &input, &expected);
                    }
                }
            }
        }
    }

    #[test]
    fn implicit_assistant_prefixes_preserve_unconfirmed_visible_bytes() {
        for input in [
            "a",
            "ass",
            "assistant",
            "assistant ",
            "assistant\t",
            "assistantx",
            "assistant<",
            "assistant\u{a0}",
            "t\t",
        ] {
            let expected = [UnifiedEvent::Text { text: input.into() }];
            assert_native_splits(input, &expected);
            assert_parser_splits(gpt_oss_legacy_tool_adapter(), input, &expected);
        }
        let input = format!("assistant{CHANNEL}final{MESSAGE}Done{TURN_END}");
        let expected = [UnifiedEvent::Text {
            text: "Done".into(),
        }];
        assert_native_splits(&input, &expected);
        assert_parser_splits(gpt_oss_legacy_tool_adapter(), &input, &expected);
    }

    #[test]
    fn implicit_assistant_recipient_owns_message_and_format_boundaries() {
        for header in [MESSAGE.to_string(), format!("{FORMAT}json{MESSAGE}")] {
            let input = format!("assistant\tto=functions.lookup{header}{{\"q\":\"雪\"}}{HANDOFF}");
            let expected = [UnifiedEvent::ToolCall {
                name: "lookup".into(),
                arguments: serde_json::json!({"q":"雪"}),
            }];
            assert_native_splits(&input, &expected);
            assert_parser_splits(gpt_oss_legacy_tool_adapter(), &input, &[]);
        }
    }

    #[test]
    fn implicit_recipient_first_header_is_not_visible_text() {
        let input = format!(
            " to=functions.lookup{CHANNEL}commentary {FORMAT}json{MESSAGE}{{\"q\":\"x\"}}{HANDOFF}"
        );
        assert_native_splits(
            &input,
            &[UnifiedEvent::ToolCall {
                name: "lookup".into(),
                arguments: serde_json::json!({"q":"x"}),
            }],
        );
    }

    #[test]
    fn malformed_string_does_not_erase_following_message() {
        let input = format!(
            "{START}assistant to=functions.lookup {FORMAT}json{MESSAGE}{{\"q\":\"abc{HANDOFF}{START}assistant{CHANNEL}final{MESSAGE}Answer{TURN_END}"
        );
        assert_native_splits(
            &input,
            &[UnifiedEvent::Text {
                text: "Answer".into(),
            }],
        );
    }

    #[test]
    fn quoted_complete_headers_remain_argument_data() {
        for boundary in [START, MESSAGE_END, TURN_END, HANDOFF] {
            for prefix in ["", "escaped \\\"", "backslash \\\\"] {
                let value = format!(
                    "{prefix}é{boundary}{START}assistant{CHANNEL}final{MESSAGE}literal{TURN_END}끝"
                );
                let args = serde_json::json!({"before":"", "q":value, "after":true});
                let input = format!(
                    "{START}assistant to=functions.lookup{CHANNEL}commentary{MESSAGE}{args}{HANDOFF}"
                );
                assert_native_splits(
                    &input,
                    &[UnifiedEvent::ToolCall {
                        name: "lookup".into(),
                        arguments: args,
                    }],
                );
            }
        }
    }

    #[test]
    fn malformed_quoted_boundaries_preserve_later_assistant_channels() {
        for boundary in [START, MESSAGE_END, TURN_END, HANDOFF] {
            let next = if boundary == START { "" } else { START };
            let input = format!(
                "{START}assistant to=functions.lookup{MESSAGE}{{\"q\":\"abc{boundary}{next}assistant{CHANNEL}analysis{MESSAGE}checking{MESSAGE_END}{START}assistant{CHANNEL}final {FORMAT}json{MESSAGE}{{\"a\":1}}{TURN_END}"
            );
            assert_native_splits(
                &input,
                &[
                    UnifiedEvent::Reasoning {
                        text: "checking".into(),
                    },
                    UnifiedEvent::Text {
                        text: "{\"a\":1}".into(),
                    },
                ],
            );
        }
    }

    #[test]
    fn native_complete_message_boundaries_and_invalid_provisional_calls() {
        for end in [HANDOFF, MESSAGE_END, TURN_END] {
            let header = format!("{START}assistant to=functions.lookup{MESSAGE}");
            let mut parser = gpt_oss_unified(&[]);
            parser.initialize(&[]).unwrap();
            let first = parser.push(&format!("{header}{{\"q\":\"first")).unwrap();
            assert!(first.iter().any(|event| matches!(event, UnifiedParserEvent::ToolCall(call) if !call.complete && call.arguments.contains("first"))));
            let mut events = first;
            events.extend(parser.push(&format!(" second\"}}{end}")).unwrap());
            events.extend(parser.finish().unwrap().events);
            assert_eq!(
                crate::unified::assemble(&events),
                vec![UnifiedEvent::ToolCall {
                    name: "lookup".into(),
                    arguments: serde_json::json!({"q":"first second"})
                }]
            );
            assert_eq!(
                events
                    .iter()
                    .filter(
                        |event| matches!(event, UnifiedParserEvent::ToolCall(call) if call.complete)
                    )
                    .count(),
                1
            );
            let input = format!(
                "{header}{{\"q\":\"x\"}} oops{end}{START}assistant{CHANNEL}final{MESSAGE}done{TURN_END}"
            );
            assert_native_splits(
                &input,
                &[UnifiedEvent::Text {
                    text: "done".into(),
                }],
            );
            let invalid = parse_text(&input, UnifiedParserStartingState::None);
            assert!(invalid.iter().any(
                |event| matches!(event, UnifiedParserEvent::ToolCall(call) if !call.complete)
            ));
            assert!(invalid.iter().all(
                |event| !matches!(event, UnifiedParserEvent::ToolCall(call) if call.complete)
            ));
        }
    }

    #[test]
    fn quoted_argument_tail_handles_short_chunks_long_fields_and_reuse() {
        let marker = format!("{HANDOFF}{START}assistant{CHANNEL}final{MESSAGE}quoted{TURN_END}");
        let long = "quote \\\" slash \\\\ é🙂 ".repeat(128);
        for position in 0..3 {
            let mut fields = vec![
                serde_json::json!(marker).to_string(),
                "\"\"".into(),
                "true".into(),
            ];
            fields.insert(position, serde_json::json!(long).to_string());
            let body = format!(
                "{{{}}}",
                fields
                    .iter()
                    .enumerate()
                    .map(|(i, v)| format!("\"k{i}\":{v}"))
                    .collect::<Vec<_>>()
                    .join(",")
            );
            let input = format!("{START}assistant to=functions.lookup{MESSAGE}{body}{HANDOFF}");
            let expected = vec![UnifiedEvent::ToolCall {
                name: "lookup".into(),
                arguments: serde_json::from_str(&body).unwrap(),
            }];
            let mut parser = gpt_oss_unified(&[]);
            for chunk_size in [1, 17, 128] {
                parser.reset();
                parser.initialize(&[]).unwrap();
                let mut events = Vec::new();
                let chars = input
                    .char_indices()
                    .map(|(at, _)| at)
                    .chain([input.len()])
                    .collect::<Vec<_>>();
                for indexes in chars.windows(chunk_size + 1).step_by(chunk_size) {
                    events.extend(
                        parser
                            .push(&input[indexes[0]..*indexes.last().unwrap()])
                            .unwrap(),
                    );
                }
                let consumed = ((chars.len() - 1) / chunk_size) * chunk_size;
                if consumed < chars.len() - 1 {
                    events.extend(parser.push(&input[chars[consumed]..]).unwrap());
                }
                events.extend(parser.finish().unwrap().events);
                assert_eq!(
                    crate::unified::assemble(&events),
                    expected,
                    "position={position}, chars={chunk_size}"
                );
                parser.reset();
                parser.initialize(&[]).unwrap();
                let mut events = Vec::new();
                for ids in encode_harmony(&input).unwrap().chunks(chunk_size) {
                    events.extend(parser.push_tokens(ids).unwrap());
                }
                events.extend(parser.finish().unwrap().events);
                assert_eq!(
                    crate::unified::assemble(&events),
                    expected,
                    "position={position}, tokens={chunk_size}"
                );
            }
            let scalar = serde_json::json!(marker).to_string();
            assert_native_splits(
                &format!("{START}assistant to=functions.lookup{MESSAGE}{scalar}{HANDOFF}"),
                &[UnifiedEvent::ToolCall {
                    name: "lookup".into(),
                    arguments: serde_json::json!(marker),
                }],
            );
        }
    }

    #[test]
    fn recipient_looking_plaintext_resumes_before_finish() {
        // Assembled corpus GOLDEN cannot express this pre-finish progress deadline.
        for prose in [
            "today is clear",
            "to=functions.lookup ordinary prose",
            "to=functions.bad/name prose",
            " to=functions.lookup\nnow prose",
        ] {
            let mut parser = gpt_oss_unified(&[]);
            parser.initialize(&[]).unwrap();
            let mut events = Vec::new();
            for character in prose.chars() {
                events.extend(parser.push(&character.to_string()).unwrap());
            }
            assert_eq!(
                crate::unified::assemble(&events),
                vec![UnifiedEvent::Text { text: prose.into() }]
            );
            assert!(parser.finish().unwrap().events.is_empty());
        }
    }

    #[test]
    fn repeated_ambiguous_starts_recover_only_the_complete_following_header() {
        for count in [1, 64, 2048] {
            let input = format!(
                "{START}assistant to=functions.lookup{MESSAGE}{{\"q\":\"abc{}{START}assistant{CHANNEL}final{MESSAGE}Answer{TURN_END}",
                START.repeat(count)
            );
            assert_eq!(
                crate::unified::assemble(&parse_text(&input, UnifiedParserStartingState::None)),
                vec![UnifiedEvent::Text {
                    text: "Answer".into()
                }]
            );
        }
    }
}
