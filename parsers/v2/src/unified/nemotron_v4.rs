// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unified parser for Nemotron Shortcut: a `<think>` reasoning channel the prompt opens,
//! then content with Qwen3-Coder XML tool calls.
//!
//! ```text
//! prompt:  ...<|im_start|>assistant\n<think>       (thinking off: <think></think>)
//! output:  REASONING</think>CONTENT<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>
//! ```
//!
//! The grammar is Qwen3's, but the chat template writes exactly one thought per turn
//! and always closes it before a call, so the turn has two phases and the rules
//! differ from the shared scanner's (`nemotron_v3`) where that scanner would lose
//! text or run a call the model did not make:
//!
//! - `<think>`, `</think>`, `<tool_call>` and `</tool_call>` are single tokens. Fed
//!   through [`UnifiedParser::parse_token_texts_into`], a marker counts only where one
//!   token wrote it; the same spelling from ordinary tokens (prose quoting the markup)
//!   is text. Fed text, every spelling counts.
//! - Reasoning ends at the first `</think>`. Later `<think>` / `</think>` are text.
//!   A `<think>` that opens the output (a replayed opener) is dropped with one newline.
//! - A `<tool_call>` inside the thought ends it only when complete calls (with only
//!   whitespace around them) finish the output: the model skipped `</think>`. A call
//!   followed by more reasoning is a draft and stays reasoning, verbatim; so does a
//!   `<tool_call>` not followed by `<function=`. A `</think>` inside a parameter value
//!   of such a call is data; one outside a value ends the thought. Such runs are held
//!   until decided, and each push reads only their new bytes.
//! - In content, only `<tool_call>` opens a call, and only when `<function=NAME>`
//!   follows and is itself followed by `<parameter=` or `</function>`. Anything else
//!   (a mention of the markup in prose, a bare `<function=`) is text, verbatim.
//! - A parameter value ends at a `</parameter>` followed by the next `<parameter=`,
//!   `</function>`, a block marker or the end of the output; any other `</parameter>`
//!   is value data. Without a counted `</parameter>` the value ends at a line-start
//!   `<parameter=`, at a `</function>` that ends the call, or at a `<tool_call>` /
//!   `</tool_call>` token. A block marker also ends a call missing its `</function>`.
//!   A repeated parameter keeps its first value.
//! - A call cut off by the end of the output is dropped and reported incomplete,
//!   unless the stream ended on the model's own stop token (`finish_at_eos`), where
//!   it keeps the parameters it has.
//! - After `</function>`, whitespace then `</tool_call>`, another `<function=` of the
//!   same block, the next block or the end is framing; text there ends the block,
//!   and the whitespace before it is content.
//! - Content whitespace follows the non-streamed output of the reference parser
//!   shipped with the model: the content before the first call, and all content
//!   after it, are each kept only when they hold visible text (a turn without calls
//!   keeps all of it). Whitespace is held until that is decided, up to
//!   `MAX_HELD_BLANK_BYTES`; past it, a whitespace run is visible content (after
//!   `</function>` too), and so is a `<tool_call>` followed by such a run. So a
//!   longer blank run is kept where the reference parser drops it. The reference
//!   parser's streamed output differs, and depends on its delta boundaries.
//!
//! Where the reference parser differs on malformed calls, this parser does not
//! follow it: after a call missing its closers, it keeps a following complete call
//! (the reference parser drops it, or reads it into the first call's value), and an
//! unclosed `<parameter=` header ends at a block marker or a newline (the reference
//! parser reads the rest into the key, as `city</tool_call>`).
//!
//! Calls parse whether or not the request offers their tool. Values are typed by the
//! shared Qwen typing (`type_qwen_arguments`). In content, a call streams once its header is
//! confirmed: the name, each parameter when it ends, and a `string` parameter's value
//! as its bytes are decided; the last delta completes it at `</function>`. A call in
//! the thought is held until the run is decided, and then emitted whole.
//! For structural-tag generation, apply the registry's argument framing policy
//! so an open parameter keeps the tool boundary tokens as value data.

use std::collections::{BTreeMap, HashSet, VecDeque};

use serde_json::Value;

use crate::tool_calling::arguments::schema::scope::RefScope;
use crate::tool_calling::qwen3_coder::Qwen3Emitter;
use crate::tool_calling::scan::{JsonAnswer, JsonAnswerScan, marker_prefix_suffix_len};
use crate::tool_calling::traits::{Result, Tool, ToolCallDelta};
use crate::tool_calling::v1core::{QwenToolTypes, qwen_value_is_raw_string, type_qwen_arguments};
use crate::unified::blank_tool_turn::MAX_HELD_BLANK_BYTES;
use crate::unified::guided_channel::GuidedReasoning;
use crate::unified::guided_payload::GuidedGrammar;
use crate::unified::native::NativeUnified;
use crate::unified::qwen3::qwen3_think_scanner;
use crate::unified::{
    ArgumentFraming, GuidedRouted, MalformedToolCallPolicy, NativeToolCompletion, ResponseFraming,
    ScannerUnified, ToolCallPolicy, UnifiedParser, UnifiedParserInit, UnifiedParserOutput,
    UnifiedParserStartingState,
};

const THINK: &str = "<think>";
const END: &str = "</think>";
const CALL: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";
const FUNC: &str = "<function=";
const FUNC_END: &str = "</function>";
const PARAM: &str = "<parameter=";
const PARAM_END: &str = "</parameter>";
/// The markers the tokenizer writes as single tokens.
const TOKEN_MARKERS: [&str; 4] = [THINK, END, CALL, CLOSE];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Reasoning,
    Content,
}

/// What a `<tool_call>` run inside the thought turned out to be.
#[derive(Debug, PartialEq, Eq)]
enum Run {
    /// Undecided until more bytes (or the end) arrive.
    Pending,
    /// Not calls that finish the output: the first `n` bytes are reasoning text.
    Draft(usize),
    /// Complete calls finish the output: the thought ended where the run starts.
    Calls,
}

/// One `<tool_call>` block read from the start of the content buffer.
#[derive(Debug, PartialEq, Eq)]
enum Block {
    /// Undecided; `true` once `<function=NAME>` is confirmed as a call, its decided
    /// part then being in the [`CallCursor`].
    Pending(bool),
    /// Not a call: the opener is text.
    Text,
    /// A call cut off by the end of the output.
    Cut {
        name: String,
        params: Vec<(String, String)>,
    },
    /// A complete call; `consumed` bytes end at `</function>`, or before the block
    /// marker that closed a call missing it.
    Call {
        name: String,
        params: Vec<(String, String)>,
        consumed: usize,
    },
}

/// The decided part of the call in progress, so each push reads only new bytes.
/// Offsets are in the buffer, whose start does not move while the call is open.
#[derive(Debug, Default)]
struct CallCursor {
    /// Once the header is confirmed: the call's name, and where reading resumes.
    name: String,
    at: usize,
    params: Vec<(String, String)>,
    open: Option<OpenValue>,
    /// The first counted `</think>` skipped outside a value (read by the thought's runs).
    thought_end: Option<usize>,
}

#[derive(Debug)]
struct OpenValue {
    key: String,
    /// Where the value starts, where its scan resumes, and the decided end.
    start: usize,
    from: usize,
    decided: usize,
    /// Where to resume scanning whitespace after a possible closer.
    after_closer: usize,
    #[cfg(test)]
    whitespace_scanned: usize,
}

impl OpenValue {
    /// The decided range of the value's final text: framing newlines excluded.
    fn framed(&self, s: &str) -> (usize, usize) {
        let a = self.start + usize::from(s[self.start..self.decided].starts_with('\n'));
        let b = self.decided - usize::from(s[a..self.decided].ends_with('\n'));
        (a, b)
    }
}

/// Which marker spellings in the buffer are tokens, by buffer position.
struct Provenance<'a> {
    base: usize,
    /// Absolute starts of markers one token wrote.
    tokens: &'a VecDeque<usize>,
    /// Absolute ranges fed as text: any spelling there counts.
    text: &'a VecDeque<(usize, usize)>,
}

impl Provenance<'_> {
    /// A marker at `pos` was certainly written by one token.
    fn token(&self, pos: usize) -> bool {
        self.tokens.binary_search(&(self.base + pos)).is_ok()
    }

    /// A marker spelled at `pos` counts as one (a token, or input without boundaries).
    fn counts(&self, pos: usize) -> bool {
        let abs = self.base + pos;
        self.token(pos) || self.text.iter().any(|&(a, b)| a <= abs && abs < b)
    }

    /// First counted `marker` in `s[from..]`.
    fn find(&self, s: &str, from: usize, marker: &str) -> Option<usize> {
        s[from..]
            .match_indices(marker)
            .map(|(p, _)| from + p)
            .find(|&p| self.counts(p))
    }

    /// Like [`expect`], for a token marker.
    fn expect(&self, s: &str, i: usize, marker: &str, eof: bool) -> Option<bool> {
        match expect(s, i, marker, eof) {
            Some(true) => Some(self.counts(i)),
            None if i < s.len() && !self.counts(i) => Some(false),
            other => other,
        }
    }

    /// How many trailing bytes of `s` may still become a counted marker.
    fn holdback(&self, s: &str, markers: &[&str]) -> usize {
        let keep = marker_prefix_suffix_len(s, markers.iter().copied());
        if keep > 0 && self.counts(s.len() - keep) {
            keep
        } else {
            0
        }
    }
}

pub(crate) struct NemotronV4Native {
    tools: Vec<QwenToolTypes>,
    /// The Qwen3 scanner this family's guided decoding and prefill inspection share.
    guided: ScannerUnified<Qwen3Emitter>,
    phase: Phase,
    buf: String,
    /// Absolute offset of `buf[0]` in the output.
    base: usize,
    token_markers: VecDeque<usize>,
    text_ranges: VecDeque<(usize, usize)>,
    /// Nothing of the thought consumed yet: a `<think>` here is a replayed opener.
    fresh: bool,
    strip_newline: bool,
    /// A call just closed: whitespace and its `</tool_call>` are framing.
    expect_close: bool,
    /// The whitespace run after `</function>` passed the cap: the rest of it is content.
    blank_overflow: bool,
    /// The call in progress, read so far.
    cursor: CallCursor,
    /// Where classifying a `<tool_call>` run in the thought resumes.
    run: RunScan,
    next_index: usize,
    /// Whitespace-only content held until the region it belongs to is decided.
    held: String,
    /// The current content region (before the first call, or after it) has visible text.
    visible: bool,
    argument_framing: ArgumentFraming,
    response_framing: ResponseFraming,
    json_answer: JsonAnswer,
    at_eos: bool,
    dropped_incomplete: bool,
    /// Arguments JSON streamed for the call in progress, and how many of its
    /// complete parameters that covers.
    streamed: String,
    typed_params: usize,
    /// Where the open string parameter starts in `streamed`, and how many bytes of
    /// its value were streamed.
    open: Option<(usize, usize)>,
    /// Whether the parameter at this index (the open one) may stream, decided once.
    eligible: Option<(usize, bool)>,
}

impl NemotronV4Native {
    fn new(tools: &[Tool]) -> Self {
        Self {
            tools: tools.iter().map(root_property_types).collect(),
            guided: qwen3_think_scanner(tools, true),
            phase: Phase::Reasoning,
            buf: String::new(),
            base: 0,
            token_markers: VecDeque::new(),
            text_ranges: VecDeque::new(),
            fresh: true,
            strip_newline: false,
            expect_close: false,
            blank_overflow: false,
            cursor: CallCursor::default(),
            run: RunScan::default(),
            next_index: 0,
            held: String::new(),
            visible: false,
            argument_framing: ArgumentFraming::default(),
            response_framing: ResponseFraming::default(),
            json_answer: JsonAnswer::default(),
            at_eos: false,
            dropped_incomplete: false,
            streamed: String::new(),
            typed_params: 0,
            open: None,
            eligible: None,
        }
    }

    fn prov(&self) -> Provenance<'_> {
        Provenance {
            base: self.base,
            tokens: &self.token_markers,
            text: &self.text_ranges,
        }
    }

    fn clear(&mut self, starting_state: UnifiedParserStartingState) -> String {
        let pending = std::mem::take(&mut self.held) + &std::mem::take(&mut self.buf);
        self.phase = match starting_state {
            UnifiedParserStartingState::Response => Phase::Content,
            _ => Phase::Reasoning,
        };
        self.base = 0;
        self.token_markers.clear();
        self.text_ranges.clear();
        self.fresh = true;
        self.strip_newline = false;
        self.expect_close = false;
        self.blank_overflow = false;
        self.cursor = CallCursor::default();
        self.run = RunScan::default();
        self.next_index = 0;
        self.visible = false;
        self.json_answer.reset(self.response_framing);
        self.at_eos = false;
        self.dropped_incomplete = false;
        self.end_streamed();
        pending
    }

    fn push_text(&mut self, text: &str) {
        let start = self.base + self.buf.len();
        match self.text_ranges.back_mut() {
            Some((_, end)) if *end == start => *end += text.len(),
            _ => self.text_ranges.push_back((start, start + text.len())),
        }
        self.buf.push_str(text);
    }

    fn push_token_texts(&mut self, token_texts: &[&str]) {
        for text in token_texts {
            if TOKEN_MARKERS.contains(text) {
                self.token_markers.push_back(self.base + self.buf.len());
            }
            self.buf.push_str(text);
        }
    }

    fn take(&mut self, n: usize) -> String {
        // The cursor's and the run's offsets are in the buffer as it was.
        self.cursor = CallCursor::default();
        self.run = RunScan::default();
        let rest = self.buf.split_off(n);
        self.base += n;
        while self.token_markers.front().is_some_and(|&p| p < self.base) {
            self.token_markers.pop_front();
        }
        while self
            .text_ranges
            .front()
            .is_some_and(|&(_, b)| b <= self.base)
        {
            self.text_ranges.pop_front();
        }
        std::mem::replace(&mut self.buf, rest)
    }

    fn drain(&mut self, eof: bool, out: &mut UnifiedParserOutput) -> Result<()> {
        while match self.phase {
            Phase::Reasoning => self.step_reasoning(eof, out),
            Phase::Content => self.step_content(eof, out)?,
        } {}
        Ok(())
    }

    /// One decision inside the thought; `true` when it made progress.
    fn step_reasoning(&mut self, eof: bool, out: &mut UnifiedParserOutput) -> bool {
        let prov = self.prov();
        if self.fresh {
            match prov.expect(&self.buf, 0, THINK, eof) {
                Some(true) => {
                    self.take(THINK.len());
                    self.fresh = false;
                    self.strip_newline = true;
                    return true;
                }
                None => return false,
                Some(false) if self.buf.is_empty() => return false,
                Some(false) => self.fresh = false,
            }
        }
        if self.strip_newline {
            if self.buf.is_empty() && !eof {
                return false;
            }
            self.strip_newline = false;
            if self.buf.starts_with('\n') {
                self.take(1);
            }
            return true;
        }
        if self.buf.starts_with(CALL) && self.prov().counts(0) {
            let mut scan = std::mem::take(&mut self.run);
            let mut cursor = std::mem::take(&mut self.cursor);
            return match classify_run(
                &self.buf,
                eof,
                &self.prov(),
                &mut scan,
                &mut cursor,
                self.argument_framing,
            ) {
                Run::Pending => {
                    (self.run, self.cursor) = (scan, cursor);
                    false
                }
                Run::Draft(n) => {
                    emit_reasoning(out, self.take(n));
                    true
                }
                Run::Calls => {
                    self.phase = Phase::Content;
                    true
                }
            };
        }
        let prov = self.prov();
        let end = prov.find(&self.buf, 0, END);
        let call = prov.find(&self.buf, 0, CALL);
        match (end, call) {
            (Some(e), c) if c.is_none_or(|c| e < c) => {
                emit_reasoning(out, self.take(e));
                self.take(END.len());
                self.phase = Phase::Content;
                true
            }
            (_, Some(c)) => {
                emit_reasoning(out, self.take(c));
                true
            }
            (None, None) => {
                let keep = if eof {
                    0
                } else {
                    prov.holdback(&self.buf, &[END, CALL])
                };
                let n = self.buf.len() - keep;
                emit_reasoning(out, self.take(n));
                false
            }
            _ => unreachable!("an end marker is matched by the first arm"),
        }
    }

    /// One decision after the thought; `true` when it made progress.
    fn step_content(&mut self, eof: bool, out: &mut UnifiedParserOutput) -> Result<bool> {
        if self.buf.is_empty() {
            return Ok(false);
        }
        if self.expect_close {
            // After `</function>`: whitespace, then the block's closer, another function
            // of the same block, or (the closer missing) the next block, the end or text.
            let ws = skip_ws(&self.buf, 0);
            if ws > 0 && (self.blank_overflow || self.held.len() + ws > MAX_HELD_BLANK_BYTES) {
                // Past the cap the run is visible content, however it was chunked.
                self.blank_overflow = true;
                let text = self.take(ws);
                self.emit_content(out, text);
                return Ok(true);
            }
            self.blank_overflow = false;
            match self.prov().expect(&self.buf, ws, CLOSE, eof) {
                Some(true) => {
                    self.take(ws + CLOSE.len());
                    self.expect_close = false;
                    return Ok(true);
                }
                None => return Ok(false),
                Some(false) => {}
            }
            match expect(&self.buf, ws, FUNC, eof) {
                None => return Ok(false),
                Some(true) => match self.read(Some(ws), eof) {
                    Block::Text => {}
                    block => return self.on_block(block, out),
                },
                Some(false) => {}
            }
            match block_marker(&self.buf, ws, eof, &self.prov()) {
                None => return Ok(false),
                // Framing before the next block or the end.
                Some(true) => _ = self.take(ws),
                Some(false) if ws == self.buf.len() => _ = self.take(ws),
                // Text ends the block; the whitespace before it is content.
                Some(false) => {}
            }
            self.expect_close = false;
            return Ok(true);
        }
        match self.json_answer.scan(&self.buf, eof) {
            JsonAnswerScan::Pending => return Ok(false),
            JsonAnswerScan::Text(length) if length > 0 => {
                let text = self.take(length);
                self.emit_content(out, text);
                return Ok(true);
            }
            JsonAnswerScan::Text(_) | JsonAnswerScan::Inactive => {}
        }
        let prov = self.prov();
        let Some(at) = prov.find(&self.buf, 0, CALL) else {
            let keep = if eof {
                0
            } else {
                prov.holdback(&self.buf, &[CALL])
            };
            let text = self.take(self.buf.len() - keep);
            self.emit_content(out, text);
            return Ok(false);
        };
        if at > 0 {
            let text = self.take(at);
            self.emit_content(out, text);
            return Ok(true);
        }
        match self.read(None, eof) {
            Block::Text => {
                let text = self.take(CALL.len());
                self.emit_content(out, text);
                Ok(true)
            }
            block => self.on_block(block, out),
        }
    }

    /// Read the call at `i` (`None`: the block at the start of the buffer), resuming
    /// from the cursor.
    fn read(&mut self, i: Option<usize>, eof: bool) -> Block {
        let mut cursor = std::mem::take(&mut self.cursor);
        let prov = self.prov();
        let block = match i {
            None => read_block(&self.buf, eof, &prov, &mut cursor, self.argument_framing),
            Some(i) => read_call(&self.buf, i, eof, &prov, &mut cursor, self.argument_framing),
        };
        self.cursor = cursor;
        block
    }

    fn on_block(&mut self, block: Block, out: &mut UnifiedParserOutput) -> Result<bool> {
        match block {
            Block::Pending(confirmed) => {
                if confirmed {
                    self.stream_progress(out)?;
                }
                Ok(false)
            }
            Block::Text => Ok(false),
            Block::Cut { name, params } => {
                self.buf.clear();
                self.cursor = CallCursor::default();
                if self.at_eos && !name.is_empty() {
                    self.emit_call(out, &name, &params)?;
                } else {
                    // A streamed prefix stays an incomplete call.
                    self.end_streamed();
                    self.dropped_incomplete = true;
                }
                Ok(false)
            }
            Block::Call {
                name,
                params,
                consumed,
            } => {
                self.take(consumed);
                self.emit_call(out, &name, &params)?;
                self.expect_close = true;
                Ok(true)
            }
        }
    }

    /// Content the reference parser keeps only where its region (before the first
    /// call, or after it) has visible text: whitespace is held until that is decided.
    fn emit_content(&mut self, out: &mut UnifiedParserOutput, mut text: String) {
        if text.is_empty() {
            return;
        }
        if !self.visible {
            if text.trim().is_empty() {
                self.held.push_str(&text);
                if self.held.len() <= MAX_HELD_BLANK_BYTES {
                    return;
                }
                text = String::new();
            }
            text.insert_str(0, &std::mem::take(&mut self.held));
            self.visible = true;
        }
        self.json_answer.note_text(&text);
        emit_text(out, text);
    }

    fn emit_call(
        &mut self,
        out: &mut UnifiedParserOutput,
        name: &str,
        params: &[(String, String)],
    ) -> Result<()> {
        if self.next_index == 0 {
            // Whitespace-only content before the first call is dropped.
            self.held.clear();
            self.visible = false;
        }
        let arguments = type_qwen_arguments(name, params, &self.tools)?;
        let streamed = self.end_streamed();
        let delta = if streamed.is_empty() {
            Some(ToolCallDelta {
                tool_index: self.next_index,
                name: Some(name.to_string()),
                arguments,
                complete: true,
            })
        } else {
            // The streamed prefix is built from the same values, so this holds.
            debug_assert!(arguments.starts_with(&streamed), "{arguments} / {streamed}");
            arguments
                .strip_prefix(streamed.as_str())
                .map(|rest| ToolCallDelta {
                    tool_index: self.next_index,
                    name: None,
                    arguments: rest.to_string(),
                    complete: true,
                })
        };
        match delta {
            Some(delta) => out.push_call(delta),
            None => {
                tracing::warn!(name, "streamed arguments do not prefix the call; dropped");
                self.dropped_incomplete = true;
            }
        }
        self.next_index += 1;
        Ok(())
    }

    /// Stream what is final of the call in progress: its name, its complete
    /// parameters, and the decided prefix of an open string parameter.
    fn stream_progress(&mut self, out: &mut UnifiedParserOutput) -> Result<()> {
        let before = self.streamed.len();
        if before == 0 {
            self.streamed.push('{');
        }
        let cur = &self.cursor;
        if cur.params.len() > self.typed_params {
            // An open value that completed is rewritten typed; it must extend what streamed.
            let streamed = self.open.take().map(|(at, _)| {
                let old = self.streamed.clone();
                self.streamed.truncate(at);
                old
            });
            for (key, value) in &cur.params[self.typed_params..] {
                let one =
                    type_qwen_arguments(&cur.name, &[(key.clone(), value.clone())], &self.tools)?;
                if self.streamed.len() > 1 {
                    self.streamed.push(',');
                }
                self.streamed.push_str(&one[1..one.len() - 1]);
            }
            self.typed_params = cur.params.len();
            if let Some(old) = streamed
                && !self.streamed.starts_with(&old)
            {
                // Cannot happen; the completion check reports the call if it did.
                self.streamed = old;
                return Ok(());
            }
        }
        // The open value streams only if final typing keeps every value as its text.
        if let Some(open) = &cur.open
            && Self::open_streams(
                &mut self.eligible,
                &self.tools,
                &cur.name,
                &cur.params,
                &open.key,
            )
        {
            let done = match self.open {
                Some((_, done)) => done,
                None => {
                    self.open = Some((self.streamed.len(), 0));
                    if self.streamed.len() > 1 {
                        self.streamed.push(',');
                    }
                    self.streamed.push_str(&serde_json::to_string(&open.key)?);
                    self.streamed.push_str(":\"");
                    0
                }
            };
            // Only the bytes decided since the last push.
            let (a, b) = open.framed(&self.buf);
            if let Some(new) = self.buf.get(a + done..b).filter(|new| !new.is_empty()) {
                let quoted = serde_json::to_string(new)?;
                self.streamed.push_str(&quoted[1..quoted.len() - 1]);
                self.open = self.open.map(|(at, _)| (at, b - a));
            }
        }
        if self.streamed.len() > before {
            out.push_call(ToolCallDelta {
                tool_index: self.next_index,
                name: (before == 0).then(|| cur.name.clone()),
                arguments: self.streamed[before..].to_string(),
                complete: false,
            });
        }
        Ok(())
    }

    /// Whether the open parameter `key` may stream, decided once per parameter.
    fn open_streams(
        eligible: &mut Option<(usize, bool)>,
        tools: &[QwenToolTypes],
        name: &str,
        params: &[(String, String)],
        key: &str,
    ) -> bool {
        let at = params.len();
        if let Some((index, cached)) = *eligible
            && index == at
        {
            return cached;
        }
        // A discarded header (empty or repeated key) shares the index of the next
        // parameter, so it is not cached.
        if key.is_empty() || params.iter().any(|(k, _)| k == key) {
            return false;
        }
        let streams = qwen_value_is_raw_string(name, key, tools);
        *eligible = Some((at, streams));
        streams
    }

    /// Forget the call in progress; returns what was streamed of it.
    fn end_streamed(&mut self) -> String {
        self.typed_params = 0;
        self.open = None;
        self.eligible = None;
        std::mem::take(&mut self.streamed)
    }
}

/// The reference parser's schema typing: a parameter declared in the root's `allOf`,
/// `anyOf` or `oneOf` branches, or behind a local `$ref`, is typed like one of the
/// root's `properties`; a name declared more than once there allows each
/// declaration's types. Top-level properties only; the walk visits each schema once.
/// Keep the original schema as the reference scope so pointers to root properties
/// resolve to their original targets.
fn root_property_types(tool: &Tool) -> QwenToolTypes {
    const COMBINATORS: [&str; 3] = ["allOf", "anyOf", "oneOf"];
    let params = &tool.parameters;
    let scope = RefScope::new(params);
    let mut declared: BTreeMap<&String, Vec<&Value>> = BTreeMap::new();
    let mut seen = HashSet::new();
    let mut stack = vec![params];
    while let Some(node) = stack.pop() {
        // A branch with its own `$id` resolves references elsewhere: its declarations
        // are not copied out of it.
        let other_resource = !std::ptr::eq(node, params) && node.get("$id").is_some();
        if !node.is_object() || other_resource || !seen.insert(std::ptr::from_ref(node)) {
            continue;
        }
        for (name, schema) in node
            .get("properties")
            .and_then(Value::as_object)
            .into_iter()
            .flatten()
        {
            // Each schema object is visited once, so a declaration is never repeated.
            declared.entry(name).or_default().push(schema);
        }
        for key in COMBINATORS {
            stack.extend(
                node.get(key)
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten(),
            );
        }
        if let Some(target) = node
            .get("$ref")
            .and_then(Value::as_str)
            .and_then(|reference| scope.resolve(node, reference))
        {
            stack.push(target);
        }
    }
    // Match the shared Qwen fallback for tool definitions that omit "properties".
    if declared.is_empty()
        && params.get("properties").is_none()
        && let Some(flat) = params.as_object()
    {
        declared.extend(flat.iter().map(|(name, schema)| (name, vec![schema])));
    }
    QwenToolTypes::new(&tool.name, &scope, declared)
}

fn emit_reasoning(out: &mut UnifiedParserOutput, text: String) {
    if !text.is_empty() {
        out.push_reasoning(text);
    }
}

fn emit_text(out: &mut UnifiedParserOutput, text: String) {
    if !text.is_empty() {
        out.push_text(text);
    }
}

fn skip_ws(s: &str, i: usize) -> usize {
    i + (s[i..].len() - s[i..].trim_start().len())
}

/// `s[i..]` starts with `marker`: `Some(true)`; may still become it: `None`; else `Some(false)`.
fn expect(s: &str, i: usize, marker: &str, eof: bool) -> Option<bool> {
    let rest = &s[i..];
    if rest.starts_with(marker) {
        Some(true)
    } else if !eof && marker.starts_with(rest) {
        None
    } else {
        Some(false)
    }
}

/// Where classifying a `<tool_call>` run in the thought resumes, so each push reads
/// only new bytes. Offsets are in the buffer, whose start does not move while the run
/// is pending.
#[derive(Debug, Default)]
struct RunScan {
    /// Where the block ends that the next opener follows (0: the run's first block).
    block: usize,
    /// Once the block's header is confirmed: where its first `<function=` starts.
    body: usize,
    /// The function being read, or the end of the last complete one.
    at: usize,
    /// `at` is the end of a complete function.
    between: bool,
    /// The block's functions are read: the rest of it is scanned from `at`.
    tail: bool,
}

/// Classify a run that starts with `<tool_call>` inside the thought, resuming where
/// `scan` and `cur` (the function being read) stopped.
fn classify_run(
    s: &str,
    eof: bool,
    prov: &Provenance,
    scan: &mut RunScan,
    cur: &mut CallCursor,
    framing: ArgumentFraming,
) -> Run {
    loop {
        if scan.body == 0 {
            // Here: a block opener.
            let i = skip_ws(s, scan.block);
            if i == s.len() {
                scan.block = i;
                return if eof { Run::Calls } else { Run::Pending };
            }
            match prov.expect(s, i, CALL, eof) {
                None => return Run::Pending,
                Some(false) => return Run::Draft(i),
                Some(true) => {}
            }
            let a = i + CALL.len();
            let j = skip_ws(s, a);
            match expect(s, j, FUNC, eof) {
                _ if j - a > MAX_HELD_BLANK_BYTES => return Run::Draft(a),
                None => return Run::Pending,
                Some(false) => return Run::Draft(a),
                Some(true) => {}
            }
            // A header content would read as text makes a draft, as in content.
            match read_header(s, j, eof) {
                Err(Block::Text) => return Run::Draft(a),
                Err(Block::Pending(_)) => return Run::Pending,
                _ => {}
            }
            (scan.body, scan.at) = (j, j);
        }
        // `</think>` inside a parameter value is data: read the functions that are
        // complete calls first, and wait while one is undecided.
        let next = 'block: {
            while !scan.tail {
                if scan.between {
                    let f = skip_ws(s, scan.at);
                    scan.at = f;
                    match expect(s, f, FUNC, eof) {
                        None => return Run::Pending,
                        Some(true) => scan.between = false,
                        // After complete functions: the block's closer, the next block or
                        // the end. Text there makes the run a draft, as it ends a block
                        // in content.
                        Some(false) => match block_marker(s, f, eof, prov) {
                            None => return Run::Pending,
                            Some(true) if s[f..].starts_with(CLOSE) => {
                                break 'block f + CLOSE.len();
                            }
                            Some(true) => break 'block f,
                            Some(false) if f == s.len() => return Run::Calls,
                            Some(false) => return Run::Draft(f),
                        },
                    }
                }
                let block = read_call(s, scan.at, eof, prov, cur, framing);
                // A `</think>` outside a value ends the thought, whatever follows.
                if let Some(k) = cur.thought_end {
                    return Run::Draft(k);
                }
                match block {
                    Block::Pending(_) => return Run::Pending,
                    Block::Call { consumed, .. } => (scan.at, scan.between) = (consumed, true),
                    // A cut call: its closed values are data, an open one is not.
                    Block::Cut { .. } => (scan.at, scan.tail) = (scan.at.max(cur.at), true),
                    // A function content would read as text makes a draft.
                    Block::Text if scan.at > scan.body => return Run::Draft(scan.at),
                    _ => scan.tail = true,
                }
                *cur = CallCursor::default();
            }
            // A cut or malformed function: the rest of the block runs to `</tool_call>`,
            // or to a new `<tool_call>` right after `</function>`; `</think>` there makes
            // the run a draft.
            let j = scan.body;
            loop {
                // One pass over the tags: each `<` is tested once.
                let Some(k) = s[scan.at..].find('<').map(|r| scan.at + r) else {
                    scan.at = s.len();
                    if !eof {
                        return Run::Pending;
                    }
                    return if s[j..].trim_end().ends_with(FUNC_END) {
                        Run::Calls
                    } else {
                        Run::Draft(s.len())
                    };
                };
                let rest = &s[k..];
                match [CLOSE, END, CALL]
                    .into_iter()
                    .find(|m| rest.starts_with(m) && prov.counts(k))
                {
                    Some(CLOSE) => break k + CLOSE.len(),
                    Some(END) => return Run::Draft(k),
                    Some(_) if s[j..k].trim_end().ends_with(FUNC_END) => break k,
                    Some(_) => scan.at = k + CALL.len(),
                    None if !eof
                        && [CLOSE, END, CALL]
                            .iter()
                            .any(|m| m.len() > rest.len() && m.starts_with(rest)) =>
                    {
                        // A marker may still start here.
                        scan.at = k;
                        return Run::Pending;
                    }
                    None => scan.at = k + 1,
                }
            }
        };
        *scan = RunScan {
            block: next,
            ..RunScan::default()
        };
    }
}

/// `s[p..]` starts a block marker (`<tool_call>` / `</tool_call>`): `Some(true)`;
/// may still: `None`; else `Some(false)`.
fn block_marker(s: &str, p: usize, eof: bool, prov: &Provenance) -> Option<bool> {
    any_of([prov.expect(s, p, CLOSE, eof), prov.expect(s, p, CALL, eof)])
}

/// Combine [`expect`] answers: one matches, else one may still match, else none.
fn any_of(answers: impl IntoIterator<Item = Option<bool>>) -> Option<bool> {
    let mut pending = false;
    for answer in answers {
        match answer {
            Some(true) => return Some(true),
            None => pending = true,
            Some(false) => {}
        }
    }
    (!pending).then_some(false)
}

/// Read one block that starts with `<tool_call>` in content.
fn read_block(
    s: &str,
    eof: bool,
    prov: &Provenance,
    cur: &mut CallCursor,
    framing: ArgumentFraming,
) -> Block {
    let i = skip_ws(s, CALL.len());
    match expect(s, i, FUNC, eof) {
        // Blanks past the cap are visible content: the opener before them is text.
        _ if i - CALL.len() > MAX_HELD_BLANK_BYTES => Block::Text,
        None => Block::Pending(false),
        Some(false) if eof && i == s.len() => cut_or_text(eof),
        Some(false) => Block::Text,
        Some(true) => read_call(s, i, eof, prov, cur, framing),
    }
}

/// Read the header of a call whose `<function=` starts at `i`: its name, and where
/// its body starts once a parameter or the closer confirms it is a call.
fn read_header(s: &str, i: usize, eof: bool) -> std::result::Result<(String, usize), Block> {
    let header = i + FUNC.len();
    let Some(close) = s[header..].find('>') else {
        return Err(if s[header..].contains(['<', '\n']) {
            Block::Text
        } else {
            cut_or_text(eof)
        });
    };
    // As before the `>` arrives: a `<` or newline in the header makes it text.
    let raw = &s[header..header + close];
    let name = raw.trim().trim_matches('"').trim();
    if name.is_empty() || raw.contains(['<', '\n']) {
        return Err(Block::Text);
    }
    let p = skip_ws(s, header + close + 1);
    // A header is a call only when a parameter or the closer follows it.
    match (expect(s, p, PARAM, eof), expect(s, p, FUNC_END, eof)) {
        (Some(true), _) | (_, Some(true)) => Ok((name.to_string(), p)),
        (None, _) | (_, None) => Err(Block::Pending(false)),
        _ if p == s.len() => Err(Block::Cut {
            name: name.to_string(),
            params: Vec::new(),
        }),
        _ => Err(Block::Text),
    }
}

/// Read one call whose `<function=` starts at `i`, resuming where `cur` stopped;
/// `consumed` counts from the start of `s`.
fn read_call(
    s: &str,
    i: usize,
    eof: bool,
    prov: &Provenance,
    cur: &mut CallCursor,
    framing: ArgumentFraming,
) -> Block {
    if cur.at == 0 {
        match read_header(s, i, eof) {
            Ok((name, at)) => (cur.name, cur.at) = (name, at),
            Err(block) => return block,
        }
    }
    loop {
        if cur.open.is_none() {
            let p = skip_ws(s, cur.at);
            cur.at = p;
            if s[p..].starts_with(FUNC_END) {
                return cur.call(p + FUNC_END.len());
            }
            // A block marker closes a call that is missing its `</function>`.
            match block_marker(s, p, eof, prov) {
                Some(true) => return cur.call(p),
                None if p < s.len() => return Block::Pending(true),
                _ => {}
            }
            if p == s.len()
                || (!eof && (PARAM.starts_with(&s[p..]) || FUNC_END.starts_with(&s[p..])))
            {
                return if eof { cur.cut() } else { Block::Pending(true) };
            }
            if !s[p..].starts_with(PARAM) {
                // Stray text between parameters: skip it up to the next tag.
                if !eof && s.len() - p < END.len() && END.starts_with(&s[p..]) {
                    return Block::Pending(true);
                }
                if cur.thought_end.is_none() && s[p..].starts_with(END) && prov.counts(p) {
                    cur.thought_end = Some(p);
                }
                let step = s[p..].chars().next().map_or(1, char::len_utf8);
                match s[p + step..].find('<') {
                    Some(k) => cur.at = p + step + k,
                    None if eof => return cur.cut(),
                    None => {
                        cur.at = s.len();
                        return Block::Pending(true);
                    }
                }
                continue;
            }
            let key_start = p + PARAM.len();
            // The header ends at its `>`; a `<` or newline first means it never closed.
            let Some(key_len) = s[key_start..].find(['>', '<', '\n']) else {
                return if eof { cur.cut() } else { Block::Pending(true) };
            };
            if !s[key_start + key_len..].starts_with('>') {
                let q = key_start + key_len;
                // An unfinished header before a block marker: the call ends there.
                match block_marker(s, q, eof, prov) {
                    Some(true) => return cur.call(q),
                    None => return Block::Pending(true),
                    Some(false) => {
                        cur.at = q;
                        continue;
                    }
                }
            }
            let key = s[key_start..key_start + key_len]
                .trim()
                .trim_matches('"')
                .trim();
            let start = key_start + key_len + 1;
            cur.open = Some(OpenValue {
                key: key.to_string(),
                start,
                from: start,
                decided: start,
                after_closer: start,
                #[cfg(test)]
                whitespace_scanned: 0,
            });
        }
        let open = cur.open.as_mut().expect("a parameter is open");
        match value_bounds(s, open, eof, prov, framing) {
            Bounds::Pending(decided) => {
                open.decided = decided;
                return Block::Pending(true);
            }
            Bounds::Cut => {
                let value = frame(&s[open.start..]);
                cur.close_value(value);
                return cur.cut();
            }
            Bounds::At(end, next) => {
                let value = frame(&s[open.start..end]);
                cur.close_value(value);
                cur.at = next;
            }
        }
    }
}

impl CallCursor {
    fn call(&mut self, consumed: usize) -> Block {
        Block::Call {
            name: std::mem::take(&mut self.name),
            params: std::mem::take(&mut self.params),
            consumed,
        }
    }

    fn cut(&mut self) -> Block {
        Block::Cut {
            name: std::mem::take(&mut self.name),
            params: std::mem::take(&mut self.params),
        }
    }

    /// End the open parameter with `value`; a repeated parameter keeps its first.
    fn close_value(&mut self, value: String) {
        let key = self.open.take().expect("a parameter is open").key;
        if !key.is_empty() && self.params.iter().all(|(k, _)| *k != key) {
            self.params.push((key, value));
        }
    }
}

fn cut_or_text(eof: bool) -> Block {
    if eof {
        Block::Cut {
            name: String::new(),
            params: Vec::new(),
        }
    } else {
        Block::Pending(false)
    }
}

/// One framing newline at each end of a value is the template's.
fn frame(value: &str) -> String {
    let value = value.strip_prefix('\n').unwrap_or(value);
    value.strip_suffix('\n').unwrap_or(value).to_string()
}

enum Bounds {
    /// Undecided; the value's bytes before this offset are value data.
    Pending(usize),
    /// The output ended inside the value.
    Cut,
    /// Value ends at `.0`; parsing resumes at `.1`.
    At(usize, usize),
}

/// Where the value starting at `start` ends (see the module docs). The scan starts
/// at `from`, and leaves there where the next one may resume.
fn value_bounds(
    s: &str,
    open: &mut OpenValue,
    eof: bool,
    prov: &Provenance,
    framing: ArgumentFraming,
) -> Bounds {
    let recover = framing != ArgumentFraming::SchemaConstrained;
    while let Some(rel) = s[open.from..].find('<') {
        let q = open.from + rel;
        let rest = &s[q..];
        let closer = if rest.starts_with(PARAM_END) {
            Some((PARAM_END.len(), true))
        } else if recover && rest.starts_with(FUNC_END) {
            Some((FUNC_END.len(), false))
        } else {
            None
        };
        if let Some((len, param_end)) = closer {
            // A closer counts when the next parameter, the call's end, a block marker
            // or the end of the output follows it.
            let lookahead = open.after_closer.max(q + len);
            let r = skip_ws(s, lookahead);
            #[cfg(test)]
            {
                open.whitespace_scanned += r - lookahead;
            }
            open.after_closer = r;
            let resume = if param_end { r } else { q };
            if r == s.len() {
                open.from = q;
                return if eof {
                    Bounds::At(q, resume)
                } else {
                    Bounds::Pending(q)
                };
            }
            let next = if param_end {
                [expect(s, r, PARAM, eof), expect(s, r, FUNC_END, eof)]
            } else {
                [Some(false), Some(false)]
            };
            match any_of(next.into_iter().chain([block_marker(s, r, eof, prov)])) {
                Some(true) => return Bounds::At(q, resume),
                None => {
                    open.from = q;
                    return Bounds::Pending(q);
                }
                Some(false) => {}
            }
        } else if recover
            && rest.starts_with(PARAM)
            && s[open.start..q]
                .trim_end_matches([' ', '\t'])
                .ends_with('\n')
        {
            return Bounds::At(q, q);
        } else if recover && (rest.starts_with(CLOSE) || rest.starts_with(CALL)) && prov.token(q) {
            // A block marker token ends the value even without closers.
            return Bounds::At(q, q);
        } else if !eof
            && [PARAM_END, PARAM, FUNC_END]
                .iter()
                .any(|m| m.len() > rest.len() && m.starts_with(rest))
        {
            open.from = q;
            return Bounds::Pending(q);
        }
        open.from = q + 1;
    }
    open.from = s.len();
    if eof {
        Bounds::Cut
    } else {
        Bounds::Pending(s.len())
    }
}

impl NativeUnified for NemotronV4Native {
    fn set_tool_policy(&mut self, policy: ToolCallPolicy) -> bool {
        if policy.malformed != MalformedToolCallPolicy::Drop
            || policy.argument_framing == ArgumentFraming::ConstrainedJson
        {
            return false;
        }
        self.argument_framing = policy.argument_framing;
        true
    }

    fn set_response_framing(&mut self, framing: ResponseFraming) {
        self.response_framing = framing;
        self.json_answer.reset(framing);
    }

    fn preserve_special_tokens(&self) -> bool {
        self.guided.preserve_special_tokens()
    }

    fn guided_reasoning(&self) -> Option<GuidedReasoning> {
        self.guided.guided_reasoning()
    }

    fn guided_grammar(&self) -> GuidedGrammar {
        self.guided.guided_grammar()
    }

    fn apply_native_init(&mut self, init: &UnifiedParserInit) -> Result<()> {
        self.clear(init.starting_state);
        Ok(())
    }

    fn restore_native_state(&mut self, starting_state: UnifiedParserStartingState) {
        self.clear(starting_state);
    }

    fn push_native(&mut self, delta: &str, output: &mut UnifiedParserOutput) -> Result<()> {
        self.push_text(delta);
        self.drain(false, output)
    }

    fn push_token_texts_native(
        &mut self,
        token_texts: &[&str],
        output: &mut UnifiedParserOutput,
    ) -> Result<()> {
        self.push_token_texts(token_texts);
        self.drain(false, output)
    }

    fn finish_native(&mut self, output: &mut UnifiedParserOutput) -> Result<()> {
        self.drain(true, output)?;
        // Undecided whitespace: kept in a turn without calls, else dropped.
        let held = std::mem::take(&mut self.held);
        if self.next_index == 0 {
            emit_text(output, held);
        }
        Ok(())
    }

    fn native_tool_completion(&self) -> Option<NativeToolCompletion> {
        Some(if self.dropped_incomplete {
            NativeToolCompletion::IncompleteCall
        } else {
            NativeToolCompletion::NoIncompleteCall
        })
    }

    fn has_pending_native_tool_call(&self) -> bool {
        // Only content opens calls: a run in the thought may still be reasoning.
        self.phase == Phase::Content
            && (self.cursor.at > 0 || (self.buf.starts_with(CALL) && self.prov().counts(0)))
    }

    fn allow_implicit_tool_terminator(&mut self) {
        self.at_eos = true;
    }

    fn reset_native(&mut self) -> String {
        self.clear(UnifiedParserStartingState::None)
    }
}

pub(crate) fn nemotron_v4_unified(tools: &[Tool]) -> Box<dyn UnifiedParser> {
    Box::new(
        GuidedRouted::new(NemotronV4Native::new(tools))
            .with_guided_reasoning_token_texts()
            .with_single_guided_reasoning_span(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unified::{UnifiedEvent, UnifiedParserExt, assemble};
    use serde_json::json;

    fn tools() -> Vec<Tool> {
        let tool = |name: &str, parameters| Tool {
            name: name.into(),
            description: None,
            parameters,
            strict: None,
        };
        vec![
            tool(
                "get_weather",
                json!({"type": "object", "properties": {"city": {"type": "string"}}}),
            ),
            tool(
                "write_file",
                json!({"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}),
            ),
            tool(
                "search",
                json!({"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}}),
            ),
        ]
    }

    const W: &str = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";

    fn run(
        state: UnifiedParserStartingState,
        tools: &[Tool],
        chunks: &[&str],
        eos: bool,
    ) -> Vec<UnifiedEvent> {
        let mut parser =
            crate::unified::create_unified_parser_for_family("nemotron_v4", tools).unwrap();
        parser
            .initialize_request(UnifiedParserInit {
                starting_state: state,
                ..Default::default()
            })
            .unwrap();
        let mut events = Vec::new();
        for chunk in chunks {
            events.extend(parser.push(chunk).unwrap());
        }
        events.extend(
            if eos {
                parser.finish_at_eos()
            } else {
                parser.finish()
            }
            .unwrap()
            .events,
        );
        assemble(&events)
    }

    fn r(t: &str) -> UnifiedEvent {
        UnifiedEvent::Reasoning { text: t.into() }
    }
    fn t(t: &str) -> UnifiedEvent {
        UnifiedEvent::Text { text: t.into() }
    }
    fn c(name: &str, arguments: serde_json::Value) -> UnifiedEvent {
        UnifiedEvent::ToolCall {
            name: name.into(),
            arguments,
        }
    }
    fn lyon() -> UnifiedEvent {
        c("get_weather", json!({"city": "Lyon"}))
    }
    fn paris() -> UnifiedEvent {
        c("get_weather", json!({"city": "Paris"}))
    }

    /// Every case: expected events, and the same events for every two-chunk split.
    #[test]
    fn cases_and_every_split() {
        use UnifiedParserStartingState::{Reasoning, Response};
        let write = |content: &str| {
            format!(
                "<tool_call>\n<function=write_file>\n<parameter=path>\na.py\n</parameter>\n<parameter=content>\n{content}\n</parameter>\n</function>\n</tool_call>"
            )
        };
        let cases: Vec<(&str, UnifiedParserStartingState, String, Vec<UnifiedEvent>)> = vec![
            ("normal", Reasoning, format!("I need weather.\n</think>\n{W}"), vec![r("I need weather.\n"), paris()]),
            ("thinking off", Response, format!("Sure.\n{W}"), vec![t("Sure.\n"), paris()]),
            ("call without </think> ends the thought", Reasoning, format!("I need weather.\n{W}\n"), vec![r("I need weather.\n"), paris()]),
            ("draft call stays reasoning", Reasoning, format!("Maybe {W} no.\n</think>\nSunny."), vec![r(&format!("Maybe {W} no.\n")), t("\nSunny.")]),
            ("unconfirmed header in the thought is a draft", Reasoning, "Plan <tool_call>\n<function=get_weather>\nthen more.</think>A".into(), vec![r("Plan <tool_call>\n<function=get_weather>\nthen more."), t("A")]),
            ("malformed call ending the thought stays reasoning", Reasoning, "Plan <tool_call>\n<function=get_weather> hi</function>".into(), vec![r("Plan <tool_call>\n<function=get_weather> hi</function>")]),
            ("draft then real call", Reasoning, format!("Plan: {W} ok.</think>{W}"), vec![r(&format!("Plan: {W} ok.")), paris()]),
            ("mention in reasoning", Reasoning, "Use <tool_call> markup.\n</think>\nAnswer.".into(), vec![r("Use <tool_call> markup.\n"), t("\nAnswer.")]),
            ("mention in content", Reasoning, "R</think>The <tool_call> tag opens a call.".into(), vec![r("R"), t("The <tool_call> tag opens a call.")]),
            ("think markers in content are text", Reasoning, "R</think>Use <think> and </think>.".into(), vec![r("R"), t("Use <think> and </think>.")]),
            ("bare function is text", Reasoning, "R</think>See <function=get_weather>\n<parameter=city>\nX\n</parameter>\n</function> here.".into(), vec![r("R"), t("See <function=get_weather>\n<parameter=city>\nX\n</parameter>\n</function> here.")]),
            ("replayed opener", Reasoning, "<think>\nR</think>A".into(), vec![r("R"), t("A")]),
            ("never closed", Reasoning, "thinking".into(), vec![r("thinking")]),
            ("parameter closer inside a value", Reasoning, format!("R</think>{}", write("print('</parameter>')\nx = 1")), vec![r("R"), c("write_file", json!({"path": "a.py", "content": "print('</parameter>')\nx = 1"}))]),
            ("call markup inside a value", Reasoning, format!("R</think>{}", write("<tool_call>\n<function=f>\n</function>")), vec![r("R"), c("write_file", json!({"path": "a.py", "content": "<tool_call>\n<function=f>\n</function>"}))]),
            ("missing parameter closer", Reasoning, "R</think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</function>\n</tool_call>".into(), vec![r("R"), paris()]),
            ("repeated parameter keeps the first", Reasoning, "R</think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=city>\nLyon\n</parameter>\n</function>\n</tool_call>".into(), vec![r("R"), paris()]),
            ("typed integer", Reasoning, "R</think><tool_call>\n<function=search>\n<parameter=query>\nkv\n</parameter>\n<parameter=limit>\n3\n</parameter>\n</function>\n</tool_call>".into(), vec![r("R"), c("search", json!({"query": "kv", "limit": 3}))]),
            ("two calls without separator", Reasoning, format!("R</think>{W}{W}"), vec![r("R"), paris(), paris()]),
            ("missing tool_call closer", Reasoning, "R</think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\nDone.".into(), vec![r("R"), paris(), t("\nDone.")]),
            ("text after call", Reasoning, format!("R</think>{W}\nDone."), vec![r("R"), paris(), t("\nDone.")]),
            ("header without parameters or closer is text", Reasoning, "R</think><tool_call><function=get_weather> is how.".into(), vec![r("R"), t("<tool_call><function=get_weather> is how.")]),
            ("truncated call is dropped", Reasoning, "R</think>A<tool_call>\n<function=get_weather>\n<parameter=city>\nPar".into(), vec![r("R"), t("A")]),
            ("missing </function> before </tool_call>", Reasoning, format!("R</think>{}{}", W.replace("</function>\n", ""), W.replace("Paris", "Lyon")), vec![r("R"), paris(), lyon()]),
            ("missing both closers before the next call", Reasoning, format!("R</think>{}\n{}", W.replace("</function>\n</tool_call>", ""), W.replace("Paris", "Lyon")), vec![r("R"), paris(), lyon()]),
            ("prose between calls keeps its whitespace", Reasoning, format!("R</think>{W}\nDone with Paris.\n  {}", W.replace("Paris", "Lyon")), vec![r("R"), paris(), t("\nDone with Paris.\n  "), lyon()]),
            ("unfinished parameter header ends at the block closer", Reasoning, "R</think><tool_call>\n<function=get_weather>\n<parameter=city</tool_call>\nThen prose.".into(), vec![r("R"), c("get_weather", json!({})), t("\nThen prose.")]),
            ("blank lines between calls", Reasoning, format!("R</think>{W}\n\n{}", W.replace("Paris", "Lyon")), vec![r("R"), paris(), lyon()]),
            // Content whitespace, as the reference parser (not streamed): before the first
            // call, and after it, a region is kept only when it has visible text.
            ("blank before the first call is dropped", Reasoning, format!("R</think>\n{W}\nDone."), vec![r("R"), paris(), t("\nDone.")]),
            ("blank after the last call is dropped", Reasoning, format!("R</think>Intro.\n{W}\n"), vec![r("R"), t("Intro.\n"), paris()]),
            ("blank between calls is kept before text", Reasoning, format!("R</think>{W}\n{}\nEnd.", W.replace("Paris", "Lyon")), vec![r("R"), paris(), lyon(), t("\n\nEnd.")]),
            ("blank between calls is dropped without later text", Reasoning, format!("R</think>A.{W}\n\n{}", W.replace("Paris", "Lyon")), vec![r("R"), t("A."), paris(), lyon()]),
            ("blank content without calls is kept", Reasoning, "R</think>\n\n".into(), vec![r("R"), t("\n\n")]),
            ("text after </function> keeps its whitespace", Reasoning, "R</think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>  \n\nDone.".into(), vec![r("R"), paris(), t("  \n\nDone.")]),
            ("an opener as text after a call keeps the whitespace", Reasoning, format!("R</think>{W}\n<tool_call> was it."), vec![r("R"), paris(), t("\n<tool_call> was it.")]),
            ("two functions in one block", Reasoning, "R</think>Hi.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n<function=get_weather>\n<parameter=city>\nLyon\n</parameter>\n</function>\n</tool_call>\nBye.".into(), vec![r("R"), t("Hi.\n"), paris(), lyon(), t("\nBye.")]),
            ("</think> in a draft call's value is data", Reasoning, "Check.<tool_call>\n<function=get_weather>\n<parameter=city>\n<think>雪</think>\n</parameter>\n</function>\n</tool_call>Then.".into(), vec![r("Check.<tool_call>\n<function=get_weather>\n<parameter=city>\n<think>雪</think>\n</parameter>\n</function>\n</tool_call>Then.")]),
            ("</think> in an unclosed draft value ends the thought", Reasoning, "Plan <tool_call>\n<function=get_weather>\n<parameter=city>\nP</think>A".into(), vec![r("Plan <tool_call>\n<function=get_weather>\n<parameter=city>\nP"), t("A")]),
            ("</think> in an unfinished parameter header ends the thought", Reasoning, "<tool_call>\n<function=get_weather>\n<parameter=city</think>\n</function>\n</tool_call>Then.".into(), vec![r("<tool_call>\n<function=get_weather>\n<parameter=city"), t("\n</function>\n</tool_call>Then.")]),
            ("newline in a function header is text", Reasoning, "R</think><tool_call>\n<function=get_weather\n>\n</function>\n</tool_call>".into(), vec![r("R"), t("<tool_call>\n<function=get_weather\n>\n</function>\n</tool_call>")]),
            ("</think> in a cut call's closed value is data", Reasoning, "R<tool_call>\n<function=get_weather>\n<parameter=city>\nX</think>\n</parameter>".into(), vec![r("R<tool_call>\n<function=get_weather>\n<parameter=city>\nX</think>\n</parameter>")]),
            ("text after a call in the thought, then more reasoning", Reasoning, "R<tool_call>\n<function=get_weather>\n</function>\nxyz</tool_call>Then.</think>A".into(), vec![r("R<tool_call>\n<function=get_weather>\n</function>\nxyz</tool_call>Then."), t("A")]),
            ("a closed value's </think> is data, a later header's ends the thought", Reasoning, "R<tool_call>\n<function=get_weather>\n<parameter=city>\nX</think>\n</parameter>\n<parameter=b</think>Answer</function></tool_call>".into(), vec![r("R<tool_call>\n<function=get_weather>\n<parameter=city>\nX</think>\n</parameter>\n<parameter=b"), t("Answer</function></tool_call>")]),
            ("rejected openers before a far closer", Reasoning, format!("R<tool_call>\n<function=get_weather>\n</function>x{}</tool_call>Then.", "<tool_call>".repeat(3)), vec![r(&format!("R<tool_call>\n<function=get_weather>\n</function>x{}</tool_call>Then.", "<tool_call>".repeat(3)))]),
            ("text in a block after a call in the thought is a draft", Reasoning, "<tool_call><function=get_weather></function>still thinking</tool_call>".into(), vec![r("<tool_call><function=get_weather></function>still thinking</tool_call>")]),
            ("a block opener ends a call missing its closers, and the next block is read", Reasoning, "<tool_call><function=get_weather><parameter=city>1</parameter><tool_call><function=get_weather><parameter=city>abc</think>def</parameter></function></tool_call>Then.".into(), vec![r("<tool_call><function=get_weather><parameter=city>1</parameter><tool_call><function=get_weather><parameter=city>abc</think>def</parameter></function></tool_call>Then.")]),
            ("a malformed later function in a thought block is a draft", Reasoning, "<tool_call><function=get_weather></function><function=>note</tool_call>".into(), vec![r("<tool_call><function=get_weather></function><function=>note</tool_call>")]),
            ("multibyte text", Reasoning, "réfléchir 雪</think>回答 <tool_call> 雪".into(), vec![r("réfléchir 雪"), t("回答 <tool_call> 雪")]),
        ];
        for (name, state, input, want) in cases {
            assert_eq!(run(state, &tools(), &[&input], false), want, "{name}");
            for (i, _) in input.char_indices().skip(1) {
                let got = run(state, &tools(), &[&input[..i], &input[i..]], false);
                assert_eq!(got, want, "{name} split at {i}");
            }
        }
    }

    /// Token texts: every marker of `TOKEN_MARKERS` one token, other text a token per char.
    fn tok(s: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut rest = s;
        while !rest.is_empty() {
            if let Some(m) = TOKEN_MARKERS.iter().find(|m| rest.starts_with(**m)) {
                out.push(m.to_string());
                rest = &rest[m.len()..];
            } else {
                let n = rest.chars().next().unwrap().len_utf8();
                out.push(rest[..n].to_string());
                rest = &rest[n..];
            }
        }
        out
    }

    /// Token texts that spell `s` with ordinary tokens only (a char per token).
    fn plain(s: &str) -> Vec<String> {
        s.chars().map(String::from).collect()
    }

    fn run_tokens(chunks: &[&[String]]) -> Vec<UnifiedEvent> {
        let mut parser =
            crate::unified::create_unified_parser_for_family("nemotron_v4", &tools()).unwrap();
        parser.initialize(&[]).unwrap();
        let mut out = UnifiedParserOutput::default();
        for chunk in chunks {
            let texts: Vec<&str> = chunk.iter().map(String::as_str).collect();
            parser.parse_token_texts_into(&texts, &mut out).unwrap();
        }
        out.append(&mut parser.finish().unwrap());
        out.assembled()
    }

    /// Markers count only where one token wrote them, at every token-boundary split.
    #[test]
    fn token_provenance_and_every_split() {
        let lyon_call = W.replace("Paris", "Lyon");
        let cases: Vec<(&str, Vec<String>, Vec<UnifiedEvent>)> = vec![
            ("a call quoted with ordinary tokens is text", [tok("R</think>See "), plain(W), tok(" then.")].concat(), vec![r("R"), t(&format!("See {W} then."))]),
            ("a call token inside a code fence is a call", [tok("R</think>Run:\n```\n"), tok(W), tok("\n```")].concat(), vec![r("R"), t("Run:\n```\n"), paris(), t("\n```")]),
            ("an ordinary-token </think> stays reasoning", [tok("I write "), plain("</think>"), tok(" here</think>A")].concat(), vec![r("I write </think> here"), t("A")]),
            ("an ordinary-token block marker in a value is data", [tok("R</think><tool_call>\n<function=write_file>\n<parameter=path>\na\n</parameter>\n<parameter=content>\n"), plain("x</tool_call>\n<tool_call>y"), tok("\n</parameter>\n</function>\n</tool_call>")].concat(), vec![r("R"), c("write_file", json!({"path": "a", "content": "x</tool_call>\n<tool_call>y"}))]),
            ("a block marker token ends a call missing both closers", [tok("R</think>"), tok(&W.replace("\n</parameter>\n</function>", "")), tok("\n"), tok(&lyon_call)].concat(), vec![r("R"), paris(), lyon()]),
            ("an unfinished parameter header ends at a closer token", tok("R</think><tool_call>\n<function=get_weather>\n<parameter=city</tool_call>\nThen prose."), vec![r("R"), c("get_weather", json!({})), t("\nThen prose.")]),
            ("prose between calls keeps its whitespace", tok(&format!("R</think>{W}\nDone.\n  {}", W.replace("Paris", "Lyon"))), vec![r("R"), paris(), t("\nDone.\n  "), lyon()]),
            ("an ordinary-token call in the thought stays reasoning", [tok("Maybe "), plain(W), tok("</think>A")].concat(), vec![r(&format!("Maybe {W}")), t("A")]),
        ];
        for (name, tokens, want) in cases {
            assert_eq!(run_tokens(&[&tokens]), want, "{name}");
            for i in 1..tokens.len() {
                assert_eq!(
                    run_tokens(&[&tokens[..i], &tokens[i..]]),
                    want,
                    "{name} split at token {i}"
                );
            }
        }
    }

    /// Past `MAX_HELD_BLANK_BYTES`, held whitespace counts as visible, whatever the chunking.
    #[test]
    fn long_blank_run_is_chunk_independent() {
        let state = UnifiedParserStartingState::Reasoning;
        let blank = " ".repeat(MAX_HELD_BLANK_BYTES + 1);
        let input = format!("R</think>{W}{blank}{}", W.replace("Paris", "Lyon"));
        let want = vec![r("R"), paris(), t(&blank), lyon()];
        let one_char: Vec<String> = input.chars().map(String::from).collect();
        let one_char: Vec<&str> = one_char.iter().map(String::as_str).collect();
        assert_eq!(run(state, &tools(), &[&input], false), want);
        assert_eq!(run(state, &tools(), &one_char, false), want);
        let at = input.find(&blank).unwrap();
        for split in [at, at + 1, at + blank.len() - 1, at + blank.len()] {
            let got = run(state, &tools(), &[&input[..split], &input[split..]], false);
            assert_eq!(got, want, "split at {split}");
        }
        // At the cap, the run is still framing.
        let blank = " ".repeat(MAX_HELD_BLANK_BYTES);
        let input = format!("R</think>{W}{blank}");
        assert_eq!(
            run(state, &tools(), &[&input], false),
            vec![r("R"), paris()]
        );
        let after_function = |blank: &str| {
            format!(
                "R</think>{}",
                W.replace("</function>\n", &format!("</function>{blank}"))
            )
        };
        assert_eq!(
            run(state, &tools(), &[&after_function(&blank)], false),
            vec![r("R"), paris()]
        );
        // Past it, blanks after `</function>` are content, and blanks after an opener
        // make it text, whatever the chunking.
        let blank = " ".repeat(MAX_HELD_BLANK_BYTES + 1);
        let after_opener = format!("R</think><tool_call>{blank}{}", &W[CALL.len()..]);
        for (input, want) in [
            (after_function(&blank), vec![r("R"), paris(), t(&blank)]),
            (
                after_opener.clone(),
                vec![r("R"), t(&after_opener["R</think>".len()..])],
            ),
        ] {
            let one_char: Vec<String> = input.chars().map(String::from).collect();
            let one_char: Vec<&str> = one_char.iter().map(String::as_str).collect();
            assert_eq!(run(state, &tools(), &[&input], false), want);
            assert_eq!(run(state, &tools(), &one_char, false), want);
        }
    }

    /// Each push resumes the open value's scan where the last one stopped.
    #[test]
    fn call_in_progress_reads_only_new_bytes() {
        let mut parser = NemotronV4Native::new(&tools());
        parser.clear(UnifiedParserStartingState::Reasoning);
        let mut out = UnifiedParserOutput::default();
        let head = "R</think><tool_call>\n<function=write_file>\n<parameter=content>\n";
        parser.push_native(head, &mut out).unwrap();
        for _ in 0..1000 {
            parser.push_native("a<b ", &mut out).unwrap();
            let open = parser.cursor.open.as_ref().unwrap();
            assert_eq!(open.from, parser.buf.len());
            assert_eq!(parser.text_ranges.len(), 1);
        }
        parser
            .push_native("\n</parameter>\n</function>\n</tool_call>", &mut out)
            .unwrap();
        parser.finish_native(&mut out).unwrap();
        assert_eq!(
            out.assembled(),
            vec![
                r("R"),
                c("write_file", json!({"content": "a<b ".repeat(1000)}))
            ]
        );
    }

    #[test]
    fn value_closer_lookahead_resumes_after_each_whitespace_delta() {
        let head = "R</think><tool_call><function=write_file><parameter=content>hello";
        for (candidate, tail, value) in [
            (PARAM_END, "</function></tool_call>", "hello".to_owned()),
            (FUNC_END, "</tool_call>", "hello".to_owned()),
            (
                PARAM_END,
                "there</parameter></function></tool_call>",
                format!("hello{PARAM_END}{}there", " ".repeat(1024)),
            ),
        ] {
            let mut parser = NemotronV4Native::new(&tools());
            let mut out = UnifiedParserOutput::default();
            parser.push_native(head, &mut out).unwrap();
            let closer_at = parser.buf.len();
            parser.push_native(candidate, &mut out).unwrap();
            for scanned in 1..=1024 {
                parser.push_native(" ", &mut out).unwrap();
                let open = parser.cursor.open.as_ref().unwrap();
                assert_eq!(open.from, closer_at);
                assert_eq!(open.after_closer, parser.buf.len());
                assert_eq!(open.whitespace_scanned, scanned);
            }
            parser.push_native(tail, &mut out).unwrap();
            parser.finish_native(&mut out).unwrap();
            assert_eq!(
                out.assembled(),
                vec![r("R"), c("write_file", json!({"content": value}))]
            );
        }
    }

    /// A run in the thought reads only new bytes too, across the block's functions.
    #[test]
    fn run_in_thought_reads_only_new_bytes() {
        let mut parser = NemotronV4Native::new(&tools());
        parser.clear(UnifiedParserStartingState::Reasoning);
        let mut out = UnifiedParserOutput::default();
        let head = "R<tool_call>\n<function=write_file>\n<parameter=content>\n";
        parser.push_native(head, &mut out).unwrap();
        for _ in 0..1000 {
            parser.push_native("a<b ", &mut out).unwrap();
            let open = parser.cursor.open.as_ref().unwrap();
            assert_eq!(open.from, parser.buf.len());
        }
        let tail = "\n</parameter>\n</function>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
        parser.push_native(tail, &mut out).unwrap();
        parser.finish_native(&mut out).unwrap();
        assert_eq!(
            out.assembled(),
            vec![
                r("R"),
                c("write_file", json!({"content": "a<b ".repeat(1000)})),
                paris()
            ]
        );
    }

    /// Whitespace after a call in the thought is read once too.
    #[test]
    fn run_tail_in_thought_reads_only_new_bytes() {
        let mut parser = NemotronV4Native::new(&tools());
        parser.clear(UnifiedParserStartingState::Reasoning);
        let mut out = UnifiedParserOutput::default();
        let head = "<tool_call>\n<function=get_weather>\n</function>";
        parser.push_native(head, &mut out).unwrap();
        for _ in 0..1000 {
            parser.push_native(" ", &mut out).unwrap();
            assert_eq!(parser.run.at, parser.buf.len());
        }
        parser.push_native("</tool_call>Then.", &mut out).unwrap();
        parser.finish_native(&mut out).unwrap();
        let tail = " ".repeat(1000);
        assert_eq!(
            out.assembled(),
            vec![r(&format!("{head}{tail}</tool_call>Then."))]
        );
    }

    /// Reasoning streams past a draft header; only a call in content is pending.
    #[test]
    fn draft_header_streams_and_pending_call_is_in_content() {
        let pushed = |input: &str| {
            let mut parser = nemotron_v4_unified(&tools());
            parser.initialize(&[]).unwrap();
            let events: Vec<_> = input
                .chars()
                .flat_map(|c| parser.push(&c.to_string()).unwrap())
                .collect();
            (assemble(&events), parser.has_pending_native_tool_call())
        };
        let draft = "Plan <tool_call>\n<function=get_weather>\nthen more";
        assert_eq!(pushed(draft), (vec![r(draft)], false));
        let run = "Plan <tool_call>\n<function=get_weather>\n<parameter=city>\nPar";
        assert_eq!(pushed(run), (vec![r("Plan ")], false));
        let open = "R</think><tool_call>\n<function=get_weather>\n<parameter=city>\nPar";
        assert_eq!(pushed(open), (vec![r("R")], true));
    }

    /// Guided JSON skips native invocations without changing the current channel.
    #[test]
    fn guided_json_native_markup_in_reasoning_is_chunk_invariant() {
        let thought = "<think>before <function=f>\n<parameter=x>\né🙂<par{value}\n</parameter>\n</function> after</think>";
        let payload = r#"[{"name": "get_weather", "arguments": {"city": "Paris"}}]"#;
        for (prefix, expected) in [
            ("", r("before  after")),
            ("</think>", t("<think>before after</think>")),
        ] {
            let input = format!("{prefix}{thought}{payload}");
            let chars: Vec<&str> = input
                .char_indices()
                .map(|(i, c)| &input[i..i + c.len_utf8()])
                .collect();
            for chunks in [vec![input.as_str()], chars] {
                let mut parser = nemotron_v4_unified(&tools());
                parser
                    .initialize_request(UnifiedParserInit {
                        starting_state: UnifiedParserStartingState::Reasoning,
                        tool_output_mode: crate::unified::UnifiedToolOutputMode::GuidedJson {
                            named_tool: None,
                        },
                        ..Default::default()
                    })
                    .unwrap();
                let mut events = Vec::new();
                for chunk in chunks {
                    events.extend(parser.push(chunk).unwrap());
                }
                events.extend(parser.finish().unwrap().events);
                assert_eq!(assemble(&events), vec![expected.clone(), paris()]);
            }
        }
    }

    /// Raw tool deltas when `input` arrives a char at a time.
    fn char_deltas(input: &str) -> Vec<ToolCallDelta> {
        let mut parser = nemotron_v4_unified(&tools());
        parser.initialize(&[]).unwrap();
        let mut out = UnifiedParserOutput::default();
        for (i, c) in input.char_indices() {
            parser
                .parse_into(&input[i..i + c.len_utf8()], &mut out)
                .unwrap();
        }
        out.append(&mut parser.finish().unwrap());
        out.events
            .into_iter()
            .filter_map(|event| match event {
                crate::unified::UnifiedParserEvent::ToolCall(call) => Some(call),
                _ => None,
            })
            .collect()
    }

    /// String arguments stream as they arrive; the deltas add up to the final JSON.
    #[test]
    fn string_arguments_stream() {
        let input = "R</think><tool_call>\n<function=search>\n<parameter=limit>\n3\n</parameter>\n<parameter=query>\nkv \"cache\" </parameter> é\n\n</parameter>\n</function>\n</tool_call>";
        let deltas = char_deltas(input);
        assert_eq!(deltas[0].name.as_deref(), Some("search"));
        assert!(deltas[1..].iter().all(|d| d.name.is_none()));
        assert!(deltas[..deltas.len() - 1].iter().all(|d| !d.complete));
        assert!(deltas.last().unwrap().complete);
        let joined: String = deltas.iter().map(|d| d.arguments.as_str()).collect();
        assert_eq!(
            joined,
            r#"{"limit":3,"query":"kv \"cache\" </parameter> é\n"}"#
        );
        // The integer is sent whole, then the string grows a piece at a time.
        let prefixes: Vec<String> = deltas
            .iter()
            .scan(String::new(), |acc, d| {
                acc.push_str(&d.arguments);
                Some(acc.clone())
            })
            .collect();
        assert!(prefixes.contains(&r#"{"limit":3"#.to_string()));
        assert!(prefixes.contains(&r#"{"limit":3,"query":"kv \"ca"#.to_string()));
        assert_eq!(
            run(
                UnifiedParserStartingState::Reasoning,
                &tools(),
                &[input],
                false
            ),
            vec![
                r("R"),
                c(
                    "search",
                    json!({"limit": 3, "query": "kv \"cache\" </parameter> é\n"})
                )
            ]
        );
    }

    /// A `string` parameter that final typing may not keep as text (here a schema past
    /// the coercion depth limit, where `null` becomes JSON null) does not stream: the
    /// call stays whole at every split.
    #[test]
    fn value_streams_only_when_final_typing_keeps_text() {
        let mut schema = json!({"type": "string"});
        for _ in 0..20 {
            schema = json!({"not": schema});
        }
        let deep = Tool {
            name: "f".into(),
            description: None,
            parameters: json!({"type": "object", "properties": {"x": {"type": "string", "not": schema}}}),
            strict: None,
        };
        let input = "R</think><tool_call>\n<function=f>\n<parameter=x>\nnull\n</parameter>\n</function>\n</tool_call>";
        let state = UnifiedParserStartingState::Reasoning;
        let want = run(state, std::slice::from_ref(&deep), &[input], false);
        assert_eq!(
            want,
            vec![
                r("R"),
                c(
                    "f",
                    serde_json::Value::Object(
                        [("x".into(), serde_json::Value::Null)]
                            .into_iter()
                            .collect()
                    )
                )
            ]
        );
        for (i, _) in input.char_indices().skip(1) {
            let got = run(
                state,
                std::slice::from_ref(&deep),
                &[&input[..i], &input[i..]],
                false,
            );
            assert_eq!(got, want, "split at {i}");
        }
    }

    /// Streaming eligibility agrees with final typing: an eligible parameter types
    /// every value as its text.
    #[test]
    fn eligibility_matches_final_typing() {
        let mut deep = json!({"type": "string"});
        for _ in 0..20 {
            deep = json!({"not": deep});
        }
        let schemas = [
            (json!({"type": "string"}), true),
            (json!({"type": "string", "nullable": true}), false),
            (json!({"type": ["string", "null"]}), false),
            (
                json!({"anyOf": [{"type": "string"}, {"type": "integer"}]}),
                false,
            ),
            (json!({"type": "integer"}), false),
            (json!({}), false),
            (json!({"type": "string", "not": deep}), false),
        ];
        for (schema, eligible) in schemas {
            let tools = [root_property_types(&Tool {
                name: "f".into(),
                description: None,
                parameters: json!({"type": "object", "properties": {"x": schema}}),
                strict: None,
            })];
            assert_eq!(
                qwen_value_is_raw_string("f", "x", &tools),
                eligible,
                "{schema}"
            );
            if eligible {
                for value in ["null", "42", "true", "{}", " x ", ""] {
                    let typed =
                        type_qwen_arguments("f", &[("x".into(), value.into())], &tools).unwrap();
                    assert_eq!(typed, json!({"x": value}).to_string(), "{schema} {value}");
                }
            }
        }
        // An unknown tool or parameter never streams.
        let tools = [root_property_types(&Tool {
            name: "f".into(),
            description: None,
            parameters: Value::Null,
            strict: None,
        })];
        assert!(!qwen_value_is_raw_string("g", "x", &tools));
        assert!(!qwen_value_is_raw_string("f", "x", &tools));
    }

    /// A call cut off after streaming stays incomplete; a repeated key streams once.
    #[test]
    fn streamed_call_cut_or_repeated() {
        let cut = "R</think><tool_call>\n<function=write_file>\n<parameter=content>\nabc";
        let deltas = char_deltas(cut);
        assert!(!deltas.is_empty() && deltas.iter().all(|d| !d.complete));
        let repeated = "R</think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=city>\nLyon\n</parameter>\n</function>\n</tool_call>";
        let joined: String = char_deltas(repeated)
            .iter()
            .map(|d| d.arguments.as_str())
            .collect();
        assert_eq!(joined, r#"{"city":"Paris"}"#);
        // The parameter after a discarded duplicate still streams before it closes.
        let input = "R</think><tool_call>\n<function=write_file>\n<parameter=path>\nfirst\n</parameter>\n<parameter=path>\nduplicate\n</parameter>\n<parameter=content>\nnext line\n</parameter>\n</function>\n</tool_call>";
        let close = input.find("\n</parameter>\n</function>").unwrap();
        let deltas = char_deltas(&input[..close]);
        let joined: String = deltas.iter().map(|d| d.arguments.as_str()).collect();
        assert_eq!(joined, r#"{"path":"first","content":"next line"#);
        let joined: String = char_deltas(input)
            .iter()
            .map(|d| d.arguments.as_str())
            .collect();
        assert_eq!(joined, r#"{"path":"first","content":"next line"}"#);
    }

    #[test]
    fn calls_parse_without_offered_tools() {
        let input = format!("R</think>{W}");
        assert_eq!(
            run(UnifiedParserStartingState::Reasoning, &[], &[&input], false),
            vec![r("R"), paris()]
        );
        let input = format!("R {W} more</think>A");
        assert_eq!(
            run(UnifiedParserStartingState::Reasoning, &[], &[&input], false),
            vec![r(&format!("R {W} more")), t("A")]
        );
    }

    /// Parameters declared in root combinators or behind a root `$ref` are typed.
    #[test]
    fn root_combinator_and_ref_parameters_are_typed() {
        let tool = |parameters| Tool {
            name: "edit".into(),
            description: None,
            parameters,
            strict: None,
        };
        let call = |params: &str| {
            format!("R</think><tool_call>\n<function=edit>\n{params}</function>\n</tool_call>")
        };
        let p = |k: &str, v: &str| format!("<parameter={k}>\n{v}\n</parameter>\n");
        let combinators = tool(json!({
            "type": "object",
            "allOf": [{"$ref": "#/$defs/Base"}, {"properties": {"count": {"type": "integer"}}}],
            "anyOf": [{"properties": {"mode": {"type": "integer"}}}, {"properties": {"mode": {"type": "boolean"}}}],
            "$defs": {"Base": {"properties": {"path": {"type": "string"}, "opts": {"type": "object"}}}}
        }));
        let input = call(
            &[
                p("path", "a.py"),
                p("opts", r#"{"x": 1}"#),
                p("count", "3"),
                p("mode", "true"),
            ]
            .concat(),
        );
        assert_eq!(
            run(
                UnifiedParserStartingState::Reasoning,
                &[combinators],
                &[&input],
                false
            ),
            vec![
                r("R"),
                c(
                    "edit",
                    json!({"path": "a.py", "opts": {"x": 1}, "count": 3, "mode": true})
                )
            ]
        );
        // A recursive model: the walk ends, and the parameter is still typed.
        let recursive = tool(json!({
            "$ref": "#/$defs/Node",
            "$defs": {"Node": {"allOf": [{"$ref": "#/$defs/Node"}], "properties": {"n": {"type": "integer"}}}}
        }));
        assert_eq!(
            run(
                UnifiedParserStartingState::Reasoning,
                &[recursive],
                &[&call(&p("n", "3"))],
                false
            ),
            vec![r("R"), c("edit", json!({"n": 3}))]
        );
        // A description is not a reference.
        let described = tool(json!({
            "description": "#",
            "allOf": [{"properties": {"n": {"type": "integer"}}}]
        }));
        assert_eq!(
            run(
                UnifiedParserStartingState::Reasoning,
                &[described],
                &[&call(&p("n", "3"))],
                false
            ),
            vec![r("R"), c("edit", json!({"n": 3}))]
        );
        // Merge the root's string declaration with the branch's integer reference.
        // The reference to the root property must still see only the original string.
        let into_properties = tool(json!({
            "properties": {
                "x": {"type": "string"},
                "y": {"$ref": "#/properties/x"},
                "z": {"$id": "urn:local:other-schema", "type": "string"}
            },
            "allOf": [{"properties": {"x": {"$ref": "#/$defs/Integer"}}}],
            "$defs": {"Integer": {"type": "integer"}}
        }));
        let tools = [into_properties];
        for (raw, expected) in [("42", json!(42)), ("literal", json!("literal"))] {
            let input = call(&(p("x", raw) + &p("y", "42")));
            let want = vec![r("R"), c("edit", json!({"x": expected, "y": "42"}))];
            for split in 0..=input.len() {
                assert_eq!(
                    run(
                        UnifiedParserStartingState::Reasoning,
                        &tools,
                        &[&input[..split], &input[split..]],
                        false
                    ),
                    want,
                    "input {raw}, split at {split}"
                );
            }
        }
    }

    #[test]
    fn cut_call_kept_only_at_eos() {
        let input = "R</think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n";
        let state = UnifiedParserStartingState::Reasoning;
        assert_eq!(run(state, &tools(), &[input], false), vec![r("R")]);
        assert_eq!(run(state, &tools(), &[input], true), vec![r("R"), paris()]);

        let mut parser = nemotron_v4_unified(&tools());
        parser.initialize(&[]).unwrap();
        parser.push(input).unwrap();
        parser.finish().unwrap();
        assert_eq!(
            parser.native_tool_completion(),
            Some(NativeToolCompletion::IncompleteCall)
        );
    }

    #[test]
    fn reset_reuses_the_parser() {
        let mut parser = nemotron_v4_unified(&tools());
        parser.initialize(&[]).unwrap();
        parser.push("R</think><tool_call>\n<func").unwrap();
        parser.reset();
        parser.initialize(&[]).unwrap();
        let mut events = parser.push(&format!("R</think>{W}")).unwrap();
        events.extend(parser.finish().unwrap().events);
        assert_eq!(assemble(&events), vec![r("R"), paris()]);
    }
}
