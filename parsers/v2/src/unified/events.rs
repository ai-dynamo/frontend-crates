// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::tool_calling::traits::ToolCallDelta;
use serde::{Deserialize, Serialize};

/// One ordered update produced while parsing assistant output.
///
/// This is the streaming vocabulary shared by the whole crate: the marker-scan
/// core emits it, tool-only parsers project it down to [`crate::tool_calling::traits::ToolParseResult`], and
/// unified parsers hand it to the caller as-is.
///
/// Name, variant order and payload shapes are aligned with the peer trait's event
/// type, so the two translate variant-for-variant under a compiler rather than by
/// a reader's judgement.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum UnifiedParserEvent {
    /// Keep commentary separate from final answers when phase preservation is enabled.
    MessageStart(MessagePhase),
    /// An explicit message terminator. EOF does not imply successful completion.
    MessageEnd,
    /// Normal assistant-visible text.
    Text(String),
    /// Reasoning text hidden from the normal content stream.
    Reasoning(String),
    /// A tool-call update. Carries the tool-only [`ToolCallDelta`] verbatim so
    /// the two surfaces cannot drift in how a call is described.
    ToolCall(ToolCallDelta),
    /// A provisional tool call was abandoned when native parsing resynchronized.
    /// Streaming consumers must discard any buffered fragments for this index.
    ToolCallAbandoned { tool_index: usize },
}

/// Explicit recipient of a visible assistant message; never inferred from its text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MessagePhase {
    Commentary,
    FinalAnswer,
}

/// One assembled event: the order-sensitive unit the unified conformance
/// surface compares. Serializes to the golden-corpus schema
/// (`{kind: message_start|message_end|reasoning|text|tool_call, …}`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum UnifiedEvent {
    MessageStart {
        phase: MessagePhase,
    },
    MessageEnd,
    Reasoning {
        text: String,
    },
    Text {
        text: String,
    },
    ToolCall {
        name: String,
        #[serde(default)]
        arguments: serde_json::Value,
    },
}

/// Assistant-channel state established by the rendered generation prompt.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum UnifiedParserStartingState {
    /// Use the family default, including implicit reasoning where configured.
    #[default]
    None,
    /// The prompt opened reasoning, so generated output begins inside it.
    Reasoning,
    /// The prompt opened the visible response channel.
    Response,
}

/// Tool-call wire format selected for one request.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum UnifiedToolOutputMode {
    /// Model-native tool-call markup.
    #[default]
    Native,
    /// Guided decoding emits bare JSON instead of model-native markup.
    ///
    /// A named choice contains only that tool's arguments. A required choice
    /// contains one call object or an array of call objects.
    GuidedJson { named_tool: Option<String> },
}

/// Caller policy when guided decoding violates the promised tool-call shape.
///
/// The three values are three different contracts, not three settings of one. Each
/// states what the caller gets when the payload turns out malformed, and that
/// answer is what decides whether the parser may stream:
///
/// | policy | malformed payload becomes | emits before the payload closes |
/// |---|---|---|
/// | [`Reject`](Self::Reject) | a typed error | no |
/// | [`RecoverAsText`](Self::RecoverAsText) | text; an array voids ATOMICALLY | no |
/// | [`StreamBestEffort`](Self::StreamBestEffort) | text, PER CALL | yes |
///
/// # Why streaming needed its own policy rather than a flag
///
/// A fragment cannot be unsaid. `Reject` promises an error, and that promise is
/// only keepable while nothing has been emitted. `RecoverAsText` promises that if
/// ANY element of a call array is invalid the WHOLE array surfaces as text — and
/// nothing can know element one is safe until element N has arrived. Both promises
/// are therefore incompatible with emitting early, and an earlier revision that
/// streamed under `RecoverAsText` did not weaken it visibly; it simply started
/// dispatching calls the contract says must become text.
///
/// So streaming is a THIRD contract that callers opt into, and the two existing
/// ones behave exactly as they did before.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum InvalidGuidedPayloadPolicy {
    /// Return a typed error so the serving layer can reject or retry the output.
    #[default]
    Reject,
    /// Preserve the corpus' best-effort behavior by surfacing the bytes as text.
    RecoverAsText,
    /// Stream each call as soon as its name and argument OBJECT are unambiguous.
    ///
    /// What the caller trades away, stated plainly:
    ///
    /// - A call already on the wire cannot later become recovery text. If a second
    ///   argument alias appears after the call went out, it is logged, not undone.
    /// - Recovery is PER CALL. One invalid element of an array surfaces as text on
    ///   its own; the valid elements around it still dispatch. Under
    ///   [`RecoverAsText`](Self::RecoverAsText) the whole array would have voided.
    ///
    /// What it keeps: the commit point requires the argument value to open with
    /// `{`, so `null`, a string, a number, an array, and a parameterless call never
    /// reach the wire early and are still judged by the buffered path.
    StreamBestEffort,
}

/// Fully resolved request-scoped parser configuration.
///
/// Prompt inspection and backend request resolution happen before this value is
/// built. Passing one owned object prevents starting state, wire format, and
/// malformed-payload policy from being initialized through paths that can drift.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnifiedParserInit {
    pub prompt_token_ids: Vec<u32>,
    pub starting_state: UnifiedParserStartingState,
    pub tool_output_mode: UnifiedToolOutputMode,
    pub invalid_guided_payload: InvalidGuidedPayloadPolicy,
}

/// Input forms a Unified parser can consume without losing model-token data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnifiedParserInputCapabilities {
    pub text: bool,
    pub token_ids: bool,
}

impl Default for UnifiedParserInputCapabilities {
    fn default() -> Self {
        Self {
            text: true,
            token_ids: false,
        }
    }
}

impl UnifiedParserInit {
    /// Neutral native-mode initialization used by peer-shaped callers.
    pub fn native(prompt_token_ids: &[u32]) -> Self {
        Self {
            prompt_token_ids: prompt_token_ids.to_vec(),
            ..Self::default()
        }
    }
}

/// What a native parser does with a tool call whose envelope or body is malformed
/// (missing terminator, header only, unclosed parameter). Not a guided-JSON policy;
/// see [`InvalidGuidedPayloadPolicy`] for that.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum MalformedToolCallPolicy {
    /// Best effort: discard only the bad region and keep parsing (conformance default).
    #[default]
    Drop,
    /// Fail malformed calls with a [`MalformedToolCall`]; `reset` returns uncommitted
    /// bytes. Previously returned output and events written to `parse_into` remain
    /// available. A failing `push` or `finish` returns no output from that advance,
    /// including events committed before the error. Native grammars may accept an
    /// omitted final terminator only through `finish_at_eos`.
    Reject,
}

/// How a native tool body frames argument values.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArgumentFraming {
    /// A value runs to the first closing tag, as the reference regex does.
    #[default]
    Lenient,
    /// Values that are JSON objects/arrays own their strings, so a closing tag inside
    /// a JSON string is data. Matches serving with strict, grammar-constrained output.
    ConstrainedJson,
    /// Per-parameter framing from the request's tool schemas, as the native serving
    /// grammar frames them: a parameter of a tool the grammar holds (every tool whose
    /// schema it can type, `strict` or not) whose admitted types are known and exclude
    /// `string` is JSON and owns its strings; every other slot (string-typed, unions
    /// containing string, unknown keys, unknown or unheld tools) is raw text that ends at the first closing tag, so an unmatched quote or a
    /// bare `{` in a string value is never an error and literal quotes are kept. The
    /// admitted types are read the way the serving grammar read them (a schema's own
    /// `type` UNIONED with its `anyOf`/`oneOf` branches), which is a framing decision
    /// and deliberately not the conjunctive rule ordinary argument typing applies.
    /// For Nemotron Shortcut's structural tags, an open XML parameter also owns
    /// tool boundary tokens until its parameter closer.
    SchemaConstrained,
}

/// How the request frames the visible answer. Apply with
/// [`super::UnifiedParser::set_response_framing`] before the first push.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ResponseFraming {
    /// Reasoning and tool markers in the answer are structural, including inside
    /// quotation.
    #[default]
    Lenient,
    /// The request constrains the answer to one JSON document (`response_format`, or
    /// guided JSON outside a tool call). When the first visible text of the answer
    /// (of each visible message, in a channel grammar) opens a JSON object, array
    /// or string, that document owns its strings: a reasoning or tool marker inside
    /// one is data. The parser's own reasoning boundary decides where the answer
    /// starts, so a thought is never read as the document. The document ends where
    /// it closes or at the first byte that is not JSON (a `{` or `[` right before
    /// that byte goes with it), and the rest is parsed as usual. Matches serving
    /// with grammar-constrained output, where a marker inside a string cannot be a
    /// control token.
    ConstrainedJson,
}

/// Request-scoped native tool-call policy. Apply with
/// [`super::UnifiedParser::set_tool_call_policy`] before the first push.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallPolicy {
    pub malformed: MalformedToolCallPolicy,
    pub argument_framing: ArgumentFraming,
}

/// Typed native failure for a tool call that can never complete. Raw bytes are
/// excluded; recover them through [`super::UnifiedParser::reset`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MalformedToolCall {
    pub reason: &'static str,
}

impl std::fmt::Display for MalformedToolCall {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "malformed tool call: {}", self.reason)
    }
}

impl std::error::Error for MalformedToolCall {}

/// Coarse payload classification carried by [`InvalidGuidedPayload`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InvalidGuidedPayloadKind {
    Missing,
    InvalidJson,
    WrongShape,
}

/// Typed guided-decoding contract failure.
///
/// Raw model bytes are deliberately excluded. Callers can downcast the error and
/// recover uncommitted bytes through [`super::UnifiedParser::reset`] without leaking them
/// into logs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvalidGuidedPayload {
    pub kind: InvalidGuidedPayloadKind,
    pub choice: &'static str,
}

impl std::fmt::Display for InvalidGuidedPayload {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "guided decoding emitted {:?} instead of the promised {} tool-call payload",
            self.kind, self.choice
        )
    }
}

impl std::error::Error for InvalidGuidedPayload {}

/// Whether the native grammar discarded an unfinished tool call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeToolCompletion {
    NoIncompleteCall,
    IncompleteCall,
}

/// Reasoning boundary observed in the rendered assistant prefill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningPrefillState {
    Open,
    Closed,
    Unknown,
}
