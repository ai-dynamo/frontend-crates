// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! INTELLECT-4 parsing.
//!
//! ```text
//! reasoning<｜user｜><｜content｜>On it.</｜content｜></｜user｜>
//! <｜tool｜><｜name｜>bash</｜name｜><｜content｜>
//!   <｜arg｜><｜name｜>command</｜name｜><｜content｜>ls -la</｜content｜></｜arg｜>
//! </｜content｜></｜tool｜><｜return｜>
//! ```
//!
//! (Line breaks are for reading only.) Untagged text is reasoning. The
//! `<｜content｜>` field of a `<｜user｜>` block is visible text; an optional
//! `<｜name｜>` header in that block is not shown. After a block, untagged text is
//! reasoning again. A `<｜tool｜>` block is a call: its name, then a content field
//! holding `<｜arg｜>` items. `<｜return｜>` is the stop token and is never output;
//! a call it cuts off is read like a truncated one. Whitespace is kept everywhere,
//! because the renderer writes a turn back exactly as it was generated.
//!
//! Visible text lives inside a block and reasoning outside one, so this grammar
//! has no reasoning marker pair and no wrapped tool block that the shared
//! wrapped-block scanner could own. Like Kimi K3, the family owns one state
//! machine, the seven states and eleven tags of the reference parser
//! (vLLM `vllm/parser/intellect4.py`); [`GuidedRouted`] owns the request
//! lifecycle and decoded-piece input.
//!
//! Every tag is one special token. [`with_decoded_pieces`] reads only whole
//! [`CONTROLS`] as tags, so a tag spelled as text in reasoning, a message or a
//! tool name stays text, as the reference matches tags by token ID. Inside a call
//! body the arguments are read as text: a value ends at `</｜content｜></｜arg｜>`
//! followed, past whitespace, by the next `<｜arg｜>` or the end of the body,
//! whether those tags are tokens or spelled out. Values stay raw text until the
//! tool schema types them: a string schema keeps the text, any other value is
//! the JSON value it spells, else the text. Calls are emitted whole.
//!
//! The plain-text parser ([`create_unified_parser_for_family`]) matches the tags
//! as text, like the other text families.
//!
//! [`create_unified_parser_for_family`]: crate::create_unified_parser_for_family

use super::token_input::{restore_guided_literals, shield_guided_literals};
use crate::tool_calling::arguments::schema::types::{
    LiteralTypes, SchemaType, collect_allowed_types,
};
use crate::tool_calling::beam_py::{PyDict, PyValue, is_space, json_loads, strip};
use crate::tool_calling::scan::{JsonAnswer, JsonAnswerScan};
use crate::tool_calling::traits::{Result, Tool, ToolCallDelta};
use crate::unified::{
    GuidedGrammar, GuidedReasoning, GuidedRouted, NativeUnified, ResponseFraming, UnifiedParser,
    UnifiedParserInit, UnifiedParserOutput, UnifiedParserStartingState,
};

pub(crate) const USER_START: &str = "<｜user｜>";
const USER_END: &str = "</｜user｜>";
pub(crate) const TOOL_START: &str = "<｜tool｜>";
pub(crate) const TOOL_END: &str = "</｜tool｜>";
pub(crate) const NAME_START: &str = "<｜name｜>";
pub(crate) const NAME_END: &str = "</｜name｜>";
pub(crate) const FIELD_START: &str = "<｜content｜>";
pub(crate) const FIELD_END: &str = "</｜content｜>";
pub(crate) const ARG_START: &str = "<｜arg｜>";
pub(crate) const ARG_END: &str = "</｜arg｜>";
pub(crate) const RETURN: &str = "<｜return｜>";

/// Dedicated control IDs of the INTELLECT-4 tokenizer: the eleven tags the parser
/// reads. Its other special tokens decode as text.
pub const CONTROLS: &[(u32, &str)] = &[
    (128004, USER_START),
    (128005, USER_END),
    (128006, TOOL_START),
    (128007, TOOL_END),
    (128008, NAME_START),
    (128009, NAME_END),
    (128010, FIELD_START),
    (128011, FIELD_END),
    (128014, ARG_START),
    (128015, ARG_END),
    (128016, RETURN),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tag {
    UserStart,
    UserEnd,
    ToolStart,
    ToolEnd,
    NameStart,
    NameEnd,
    FieldStart,
    FieldEnd,
    ArgStart,
    ArgEnd,
    Return,
}

const TAGS: [(Tag, &str); 11] = [
    (Tag::UserStart, USER_START),
    (Tag::UserEnd, USER_END),
    (Tag::ToolStart, TOOL_START),
    (Tag::ToolEnd, TOOL_END),
    (Tag::NameStart, NAME_START),
    (Tag::NameEnd, NAME_END),
    (Tag::FieldStart, FIELD_START),
    (Tag::FieldEnd, FIELD_END),
    (Tag::ArgStart, ARG_START),
    (Tag::ArgEnd, ARG_END),
    (Tag::Return, RETURN),
];

/// The reference parser's states.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    /// Untagged text.
    Reasoning,
    /// Inside `<｜user｜>`, outside its content field. Text here is held and
    /// dropped by the next tag the state reads; only the end of the stream
    /// shows it.
    Header,
    /// The content field of a `<｜user｜>` block.
    Content,
    /// After `<｜tool｜>`, before the call's `<｜name｜>`.
    Preamble,
    /// The call's name.
    Name,
    /// After the name, before the body's `<｜content｜>`.
    Between,
    /// The call body: raw arguments, tags included.
    Args,
}

impl State {
    fn in_call(self) -> bool {
        matches!(
            self,
            Self::Preamble | Self::Name | Self::Between | Self::Args
        )
    }
}

/// The tag `text` starts with, if any.
fn tag_at(text: &str) -> Option<(Tag, usize)> {
    TAGS.iter()
        .find(|(_, spelling)| text.starts_with(spelling))
        .map(|(tag, spelling)| (*tag, spelling.len()))
}

/// The INTELLECT-4 grammar owner. [`GuidedRouted`] adds the shared lifecycle.
pub(crate) struct Intellect4Native {
    tools: Vec<Tool>,
    /// Built for decoded pieces: text bytes arrive shielded, so only control tags
    /// start with `<`, and argument bodies are read restored.
    decoded: bool,
    state: State,
    initial: State,
    /// Bytes not yet read: a tail that may still become a tag.
    buffer: String,
    /// Header text since the header's last tag.
    header: String,
    name: String,
    body: String,
    /// The open call as received, returned by `reset`.
    open_call: String,
    next_index: usize,
    response_framing: ResponseFraming,
    /// A JSON answer in a message's content field owns the tags in its strings.
    json_answer: JsonAnswer,
}

impl Intellect4Native {
    fn new(tools: &[Tool], decoded: bool) -> Self {
        Self {
            tools: tools.to_vec(),
            decoded,
            state: State::Reasoning,
            initial: State::Reasoning,
            buffer: String::new(),
            header: String::new(),
            name: String::new(),
            body: String::new(),
            open_call: String::new(),
            next_index: 0,
            response_framing: ResponseFraming::default(),
            json_answer: JsonAnswer::default(),
        }
    }

    fn drain(&mut self, flush: bool, output: &mut UnifiedParserOutput) {
        let buffer = std::mem::take(&mut self.buffer);
        let mut pos = 0;
        while pos < buffer.len() {
            let rest = &buffer[pos..];
            if self.state == State::Content {
                match self.json_answer.scan(rest, flush) {
                    JsonAnswerScan::Pending => break,
                    JsonAnswerScan::Text(length) if length > 0 => {
                        output.push_text(&rest[..length]);
                        pos += length;
                        continue;
                    }
                    JsonAnswerScan::Text(_) | JsonAnswerScan::Inactive => {}
                }
            }
            let Some(at) = rest.find('<') else {
                self.read_text(rest, output);
                pos = buffer.len();
                break;
            };
            self.read_text(&rest[..at], output);
            pos += at;
            let rest = &buffer[pos..];
            if let Some((tag, len)) = tag_at(rest) {
                self.read_tag(tag, &rest[..len], output);
                pos += len;
            } else if !flush && TAGS.iter().any(|(_, tag)| tag.starts_with(rest)) {
                // A tag still arriving.
                break;
            } else {
                self.read_text("<", output);
                pos += 1;
            }
        }
        self.buffer = buffer[pos..].to_string();
    }

    /// Text, or a tag the current state does not read, goes where the state puts it.
    fn read_text(&mut self, text: &str, output: &mut UnifiedParserOutput) {
        if text.is_empty() {
            return;
        }
        if self.state.in_call() {
            self.open_call.push_str(text);
        }
        match self.state {
            State::Reasoning => output.push_reasoning(text),
            State::Content => {
                self.json_answer.note_text(text);
                output.push_text(text);
            }
            State::Header => self.header.push_str(text),
            State::Name => self.name.push_str(text),
            State::Args => self.body.push_str(text),
            State::Preamble | State::Between => {}
        }
    }

    fn read_tag(&mut self, tag: Tag, spelling: &str, output: &mut UnifiedParserOutput) {
        use State::*;
        if tag == Tag::Return {
            // The stop token is never output, and cuts nothing off by itself.
            if self.state == Header {
                self.header.clear();
            }
            return;
        }
        let next = match (self.state, tag) {
            (Reasoning, Tag::UserStart) => Header,
            (Reasoning, Tag::ToolStart) => {
                self.open_call.clear();
                self.open_call.push_str(spelling);
                Preamble
            }
            (Header, Tag::NameStart | Tag::NameEnd) => Header,
            (Header, Tag::FieldStart) => {
                // Each message's content is an answer of its own.
                self.json_answer.reset(self.response_framing);
                Content
            }
            (Header, Tag::UserEnd) | (Content, Tag::UserEnd) => Reasoning,
            (Content, Tag::FieldEnd) => Header,
            (Preamble, Tag::NameStart) => Name,
            (Name, Tag::NameEnd) => Between,
            (Between, Tag::FieldStart) => Args,
            (Preamble | Name | Between | Args, Tag::ToolEnd) => {
                self.end_call(output, false);
                Reasoning
            }
            // The tags inside a call body are its raw arguments.
            (
                Args,
                Tag::ArgStart
                | Tag::ArgEnd
                | Tag::NameStart
                | Tag::NameEnd
                | Tag::FieldStart
                | Tag::FieldEnd,
            ) => {
                self.body.push_str(spelling);
                self.open_call.push_str(spelling);
                return;
            }
            _ => {
                self.read_text(spelling, output);
                return;
            }
        };
        if self.state == Header {
            self.header.clear();
        }
        if next.in_call() && tag != Tag::ToolStart {
            self.open_call.push_str(spelling);
        }
        self.state = next;
    }

    /// Emit the open call. At the end of the output a call without its
    /// `</｜tool｜>` is emitted only when its arguments are closed; one cut off
    /// before that is dropped, as every family drops a call it never finished
    /// reading (`P2`). The reference parser emits it with the arguments it read.
    fn end_call(&mut self, output: &mut UnifiedParserOutput, at_eof: bool) {
        let raw_name = std::mem::take(&mut self.name);
        let raw_body = std::mem::take(&mut self.body);
        self.open_call.clear();
        if at_eof && !(self.state == State::Args && arguments_closed(&raw_body)) {
            tracing::warn!(
                why = "intellect4_truncated_call",
                skipped_bytes = raw_name.len() + raw_body.len(),
                "Dropped an INTELLECT-4 tool call cut off before its arguments closed"
            );
            return;
        }
        let name = if self.decoded {
            strip(&restore_guided_literals(&raw_name)).to_string()
        } else {
            strip(&raw_name).to_string()
        };
        if name.is_empty() {
            tracing::warn!(
                why = "intellect4_call_without_name",
                skipped_bytes = raw_body.len(),
                "Dropped an INTELLECT-4 tool call without a name"
            );
            return;
        }
        let arguments = if self.decoded {
            shield_guided_literals(&typed_arguments(
                &restore_guided_literals(&raw_body),
                &name,
                &self.tools,
            ))
        } else {
            typed_arguments(&raw_body, &name, &self.tools)
        };
        output.push_call(ToolCallDelta {
            tool_index: self.next_index,
            name: Some(name),
            arguments,
            complete: true,
        });
        self.next_index += 1;
    }

    fn clear(&mut self) -> String {
        let mut recovered = std::mem::take(&mut self.open_call);
        if self.state == State::Header {
            recovered.insert_str(0, &self.header);
        }
        recovered.push_str(&std::mem::take(&mut self.buffer));
        self.header.clear();
        self.name.clear();
        self.body.clear();
        self.next_index = 0;
        self.state = self.initial;
        self.json_answer.reset(self.response_framing);
        recovered
    }
}

impl NativeUnified for Intellect4Native {
    fn preserve_special_tokens(&self) -> bool {
        true
    }

    /// Reasoning has no marker pair or channel header the shared guided-JSON reader
    /// could route, so guided tool output is refused. A constrained request keeps
    /// the native format through the `intellect4` structural tag instead.
    fn guided_reasoning(&self) -> Option<GuidedReasoning> {
        None
    }

    fn has_reasoning_channel(&self) -> bool {
        true
    }

    fn guided_grammar(&self) -> GuidedGrammar {
        GuidedGrammar {
            control_markers: TAGS.iter().map(|(_, s)| (*s).to_string()).collect(),
            invoke_start: TOOL_START.to_string(),
            invoke_start_alternates: Vec::new(),
            invoke_end: TOOL_END.to_string(),
            native_body_start: None,
            invoke_boundary_factory: None,
            guided_prefix_policy: None,
            guided_prefix_factory: None,
        }
    }

    /// A JSON answer is the content of a message. Tags spelled in its strings are
    /// data, as a grammar that keeps tags out of the answer leaves them.
    fn set_response_framing(&mut self, framing: ResponseFraming) {
        self.response_framing = framing;
        self.json_answer.reset(framing);
    }

    fn apply_native_init(&mut self, init: &UnifiedParserInit) -> Result<()> {
        self.restore_native_state(init.starting_state);
        self.clear();
        Ok(())
    }

    /// `Response` means the prompt left a message's content field open.
    fn restore_native_state(&mut self, starting_state: UnifiedParserStartingState) {
        self.initial = match starting_state {
            UnifiedParserStartingState::None | UnifiedParserStartingState::Reasoning => {
                State::Reasoning
            }
            UnifiedParserStartingState::Response => State::Content,
        };
        self.state = self.initial;
    }

    fn push_native(&mut self, delta: &str, output: &mut UnifiedParserOutput) -> Result<()> {
        self.buffer.push_str(delta);
        self.drain(false, output);
        Ok(())
    }

    fn finish_native(&mut self, output: &mut UnifiedParserOutput) -> Result<()> {
        self.drain(true, output);
        match self.state {
            State::Header => output.push_text(std::mem::take(&mut self.header)),
            state if state.in_call() => self.end_call(output, true),
            _ => {}
        }
        self.state = State::Reasoning;
        Ok(())
    }

    fn has_pending_native_tool_call(&self) -> bool {
        self.state.in_call()
    }

    fn reset_native(&mut self) -> String {
        self.clear()
    }
}

// The argument body, read as the reference's `_intellect4_arg_converter` does.
const ARGUMENT_START: &str = "<｜arg｜><｜name｜>";
const KEY_END: &str = "</｜name｜><｜content｜>";
const VALUE_END: &str = "</｜content｜></｜arg｜>";

fn skip_whitespace(text: &str, pos: usize) -> usize {
    pos + text[pos..]
        .char_indices()
        .find(|(_, ch)| !is_space(*ch))
        .map_or(text.len() - pos, |(at, _)| at)
}

/// Whether the [`VALUE_END`] at `pos` closes a value: what follows it, past any
/// whitespace, is the next argument or the end of the body.
fn ends_value(body: &str, pos: usize) -> bool {
    let pos = skip_whitespace(body, pos + VALUE_END.len());
    if body[pos..].starts_with(FIELD_END) {
        return skip_whitespace(body, pos + FIELD_END.len()) == body.len();
    }
    pos == body.len() || body[pos..].starts_with(ARG_START)
}

/// Whether a call body read to the end of the output closed its argument field:
/// it ends with `</｜content｜>` right after the last value's end, or is empty.
fn arguments_closed(body: &str) -> bool {
    let trimmed = body.trim_end_matches(is_space);
    let Some(arguments) = trimmed.strip_suffix(FIELD_END) else {
        return false;
    };
    let arguments = arguments.trim_end_matches(is_space);
    arguments.trim_start_matches(is_space).is_empty() || arguments.ends_with(VALUE_END)
}

/// The complete arguments of a call body, in order, as raw text. A key given
/// twice keeps its first place and its last value. An argument cut off is left
/// out. Every search moves forward, so the scan is linear.
fn raw_arguments(body: &str) -> Vec<(&str, &str)> {
    let mut arguments: Vec<(&str, &str)> = Vec::new();
    let find = |needle: &str, from: usize| body[from..].find(needle).map(|at| from + at);
    let mut start = find(ARGUMENT_START, 0);
    while let Some(at) = start {
        let key_start = at + ARGUMENT_START.len();
        let Some(key_end) = find(KEY_END, key_start) else {
            break;
        };
        let value_start = key_end + KEY_END.len();
        let mut value_end = find(VALUE_END, value_start);
        while let Some(end) = value_end
            && !ends_value(body, end)
        {
            value_end = find(VALUE_END, end + 1);
        }
        let Some(value_end) = value_end else {
            break;
        };
        let (key, value) = (&body[key_start..key_end], &body[value_start..value_end]);
        match arguments.iter_mut().find(|(k, _)| *k == key) {
            Some(slot) => slot.1 = value,
            None => arguments.push((key, value)),
        }
        start = find(ARGUMENT_START, value_end + VALUE_END.len());
    }
    arguments
}

/// The types a parameter schema admits, or `None` when it admits any.
fn admitted(
    schema: Option<&serde_json::Value>,
    root: &serde_json::Value,
) -> Option<Vec<SchemaType>> {
    let (types, _) = collect_allowed_types(root, schema?, LiteralTypes::DeclaredFirst, &mut 4096);
    (!types.is_empty()).then(|| types.into_iter().collect())
}

fn json_type(value: &PyValue) -> SchemaType {
    match value {
        PyValue::None => SchemaType::Null,
        PyValue::Bool(_) => SchemaType::Boolean,
        PyValue::Int(_) => SchemaType::Integer,
        PyValue::Float(_) | PyValue::RawNumber(_) => SchemaType::Number,
        PyValue::Str(_) => SchemaType::String,
        PyValue::List(_) => SchemaType::Array,
        PyValue::Dict(_) => SchemaType::Object,
    }
}

/// Type one raw value: text when the schema admits only a string, else the JSON
/// value it spells (the text when it spells none), kept only as a type the
/// schema admits besides a string.
fn typed_value(raw: &str, admitted: Option<&[SchemaType]>) -> PyValue {
    if admitted == Some(&[SchemaType::String]) {
        return PyValue::Str(raw.to_string());
    }
    let decoded = json_loads(raw).unwrap_or_else(|| PyValue::Str(raw.to_string()));
    match admitted {
        Some(types) if types.contains(&SchemaType::String) => {
            let kind = json_type(&decoded);
            if kind != SchemaType::String && types.contains(&kind) {
                decoded
            } else {
                PyValue::Str(raw.to_string())
            }
        }
        _ => decoded,
    }
}

/// The arguments JSON of a call body, typed by the tool's parameter schema. The
/// last tool of that name defines it; an unknown tool, or a parameter it does not
/// declare beyond `additionalProperties`, types each value as JSON when it is.
fn typed_arguments(body: &str, name: &str, tools: &[Tool]) -> String {
    let parameters = tools
        .iter()
        .rev()
        .find(|tool| tool.name == name && tool.parameters.is_object())
        .map(|tool| &tool.parameters);
    let properties = parameters
        .and_then(|parameters| parameters.get("properties"))
        .and_then(serde_json::Value::as_object);
    let mut arguments = PyDict::new();
    for (key, raw) in raw_arguments(body) {
        let admitted = parameters.and_then(|root| {
            let schema = match properties {
                Some(properties) if properties.contains_key(key) => properties.get(key),
                _ => root.get("additionalProperties"),
            };
            admitted(schema, root)
        });
        arguments.insert(key.to_string(), typed_value(raw, admitted.as_deref()));
    }
    PyValue::Dict(arguments).dumps()
}

/// Only whole [`CONTROLS`] are tags; text is literal, as the reference reads
/// tags by token ID.
pub fn with_decoded_pieces(tools: &[Tool]) -> Box<dyn UnifiedParser> {
    let mut parser = GuidedRouted::new(Intellect4Native::new(tools, true));
    parser.controls = CONTROLS;
    Box::new(parser)
}

/// Text input: the tags match as text.
pub(crate) fn intellect4_unified(tools: &[Tool]) -> Box<dyn UnifiedParser> {
    Box::new(GuidedRouted::new(Intellect4Native::new(tools, false)))
}
