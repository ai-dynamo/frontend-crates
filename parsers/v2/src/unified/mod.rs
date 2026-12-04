// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unified parsing: ONE streaming state machine per stream that owns reasoning,
//! visible content, and tool calls, and emits ONE ordered event stream.
//!
//! # Why this exists
//!
//! Dynamo serves today by chaining two independent parsers: a reasoning parser
//! strips `<think>...</think>` over the whole stream into a single assembled
//! `reasoning_text` field, and a tool parser then scans the leftover content.
//! That shape cannot represent WHERE reasoning happened. Every thought is
//! hoisted to the front and merged into one span, so
//!
//! ```text
//! <think>Look it up.</think><tool_call>…</tool_call><think>Now answer.</think>It's 18C.
//! ```
//!
//! serves as `reasoning("Look it up.Now answer.")` → call → `text("It's 18C.")`:
//! the second thought moved ahead of the call it followed and fused with the
//! first. A client rendering thoughts inline shows them in the wrong place, and
//! a client counting reasoning turns sees one where there were two.
//!
//! Ordering is not a field the split can add; it is lost at the seam between the
//! two parsers. So a unified parser owns the whole grammar and emits deltas in
//! the order the model produced them:
//!
//! ```text
//! reasoning("Look it up.") | tool_call(get_weather, …) | reasoning("Now answer.") | text("It's 18C.")
//! ```
//!
//! # Shape
//!
//! [`UnifiedParserEvent`] is the streaming vocabulary — what one parser advance
//! produced, in order. [`UnifiedEvent`] is the assembled view: adjacent same-kind deltas
//! coalesced and per-call argument fragments joined into one typed object
//! (`I8`). [`assemble`] is the single implementation of that fold, so callers
//! and conformance harnesses never reimplement it and drift.
//!
//! Note the distinction between a unified INTERFACE and a unified PARSER. An
//! interface that internally calls a reasoning parser and then hands its leftover
//! content to a tool parser still has the seam described above — it has only moved
//! it behind one method. This is the latter: one state machine sees every byte and
//! decides its channel, so there is no handoff for ordering to be lost across.
//!
//! The public contract here is deliberately ALIGNED WITH PEER TRAITS — the Rust
//! streaming-parser contracts serving engines already expose — so this crate can be
//! adopted without a translation layer. Where it diverges from the peer shape, the
//! divergence is stated at the item.

pub mod beam;
pub mod prefill;
mod registration;
pub use registration::{
    AutoSelection, BatchPrefill, ForcedToolGuidance, Guidance, NativeGrammar, NativeToolBoundary,
    ReasoningControl, RequiredVocabularyToken, TokenPromptPrefix, UnifiedParserDescriptor,
    UnifiedParserRegistration,
};

mod blank_tool_turn;
pub mod deepseek_v4;
pub mod deepseek_v41;
pub mod gemma4;
pub mod glm47;
mod guided_cursor;
pub mod harmony;
pub mod hermes;
pub mod kimi_k2;
pub mod kimi_k3;
pub mod minimax_m3;
pub mod mistral;
pub mod muse_glimmer;
pub mod muse_spark;
pub mod qwen3;
mod shared_input;
#[cfg(test)]
mod streaming_checkpoints;

use crate::tool_calling::json_prefix::JsonPrefixState;

use std::collections::BTreeMap;
use std::ops::Range;

pub use guided_cursor::{CommittedCall, GuidedJsonCursor};

use serde::{Deserialize, Serialize};

use crate::tool_calling::arguments::{
    ParsedValue, parsed_json_literal, parsed_json_object, parsed_json_prefix_end,
};
use crate::tool_calling::scan::{
    GuidedInvokePrefix, GuidedInvokePrefixContext, InvokeBoundary, InvokeBoundaryFactory,
    InvokeEmitter, JsonBodyState, ProseControl, ProseControlState, ProseGrammarSpan, ReasoningSpec,
    WrappedBlockScanner, marker_prefix_suffix_len, prose_invoke_span as scan_prose_invoke_span,
    push_run, reasoning_opener_len,
};
use crate::tool_calling::traits::{Result, Tool, ToolCallDelta, ToolParseResult};

/// One ordered update produced while parsing assistant output.
///
/// This is the streaming vocabulary shared by the whole crate: the marker-scan
/// core emits it, tool-only parsers project it down to [`ToolParseResult`], and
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
    /// Fail the push/finish with a [`MalformedToolCall`] (or the family's typed body
    /// error); committed output stays readable and `reset` returns every uncommitted byte.
    Reject,
}

/// How a native tool body frames argument values.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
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
    SchemaConstrained,
}

/// Request-scoped native tool-call policy. Apply with
/// [`UnifiedParser::set_tool_call_policy`] before the first push.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallPolicy {
    pub malformed: MalformedToolCallPolicy,
    pub argument_framing: ArgumentFraming,
}

/// Typed native failure for a tool call that can never complete. Raw bytes are
/// excluded; recover them through [`UnifiedParser::reset`].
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
/// recover uncommitted bytes through [`UnifiedParser::reset`] without leaking them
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

/// An immutable parser-owned checkpoint. Forks omit previously emitted output
/// and keep independent generated state. Unsupported families/modes fall back
/// to ordinary initialization instead of pretending to support continuation.
pub trait UnifiedParserContinuation: Send {
    fn fork(&self) -> Result<Box<dyn UnifiedParser>>;
}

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

/// Inspect a rendered assistant prefill using the selected parser's grammar.
///
/// Prefer [`UnifiedParser::inspect_reasoning_prefill`] when a parser has already
/// been created for the request.
pub fn inspect_reasoning_prefill(family: &str, rendered: &str) -> Option<ReasoningPrefillState> {
    create_unified_parser_for_family(family, &[])
        .ok()?
        .inspect_reasoning_prefill(rendered)
}

/// A parser that owns reasoning + content + tool calls for one stream.
///
/// Streaming-first, like [`crate::ToolParser`]: [`Self::parse_into`] per decoded
/// delta, [`Self::finish`] once at end of stream. One instance parses exactly one
/// choice of one request, which is what gives per-stream isolation (`I4`) by
/// construction.
///
/// # This is a SYNTAX-only surface
///
/// A parser reports what the model's bytes SAY, never whether saying it was
/// allowed. An emitted [`UnifiedParserEvent::ToolCall`] therefore carries no
/// guarantee that the tool was offered, that `tool_choice` permits it, that the
/// arguments satisfy the tool's schema, or that parallel calls are allowed. A
/// model can name a tool that was never offered, and this will emit it.
///
/// The serving layer MUST validate tool availability, authorization, argument
/// schema and call policy before executing anything derived from these events.
/// Splitting it this way is deliberate — a parser that silently dropped
/// unrecognized calls would hide model misbehaviour that the caller needs to see —
/// but it means "the parser produced a ToolCall" is not "this call is safe to run".
pub trait UnifiedParser: Send {
    /// Freeze consumed state once, then fork independent continuations cheaply.
    /// A finished parser rejects checkpoints. None means the mode is unsupported.
    /// Unfinished headers and structural state can still determine fork cost.
    fn continuation(&mut self) -> Result<Option<Box<dyn UnifiedParserContinuation>>> {
        Ok(None)
    }

    /// Responses opts into message boundaries; existing consumers keep their event stream.
    fn preserve_message_phases(&mut self, _enabled: bool) {}
    /// Report which input representations this parser accepts.
    fn input_capabilities(&self) -> UnifiedParserInputCapabilities {
        UnifiedParserInputCapabilities::default()
    }

    /// Initialize parser state from prompt token IDs before output deltas arrive.
    ///
    /// Aligned with the peer trait, so a caller written against it reaches the same
    /// method with the same argument here.
    ///
    /// This is the peer-trait compatibility adapter. Request-aware callers resolve
    /// every request fact once and call [`UnifiedParser::initialize_request`].
    fn initialize(&mut self, prompt_token_ids: &[u32]) -> Result<()> {
        self.initialize_request(UnifiedParserInit::native(prompt_token_ids))
    }

    /// Apply the one fully resolved request configuration before parsing starts.
    fn initialize_request(&mut self, init: UnifiedParserInit) -> Result<()> {
        if init.starting_state != UnifiedParserStartingState::None {
            anyhow::bail!("this unified parser does not support prompt-prefilled channels");
        }
        if init.tool_output_mode != UnifiedToolOutputMode::Native {
            anyhow::bail!("this unified parser does not support guided tool output");
        }
        Ok(())
    }

    /// Apply the request-scoped native tool-call policy before parsing starts.
    /// Families without a policy-aware grammar accept only the default.
    fn set_tool_call_policy(&mut self, policy: ToolCallPolicy) -> Result<()> {
        if policy != ToolCallPolicy::default() {
            anyhow::bail!("this unified parser does not support a tool-call policy");
        }
        Ok(())
    }

    /// Feed one decoded text delta, appending committed events into `output`.
    ///
    /// THE required method, matching the peer traits. It is the only method that
    /// advances the parser; [`UnifiedParserExt::push`] and
    /// [`UnifiedParserExt::parse_complete`] are non-overridable conveniences defined
    /// in terms of it, so every family has one advance implementation.
    ///
    /// Error contract, aligned with the peer traits: on `Err`, whatever was already
    /// appended to `output` stays committed and the parser's uncommitted buffer is
    /// intact, so the caller can recover it with [`UnifiedParser::reset`].
    ///
    /// This guarantee is specific to `parse_into`, because the caller owns `output` and
    /// can still read it after an error. [`UnifiedParserExt::push`] owns its buffer and
    /// returns `Result<Vec<_>>`, which has nowhere to carry partial output — a parser
    /// that may commit events and THEN fail must be driven through `parse_into`.
    fn parse_into(&mut self, delta: &str, output: &mut UnifiedParserOutput) -> Result<()>;

    /// Feed one token-id chunk. Parsers without token-native ingestion fail
    /// explicitly so a caller cannot mistake an ignored chunk for parsed output.
    fn parse_token_ids_into(
        &mut self,
        _token_ids: &[u32],
        _output: &mut UnifiedParserOutput,
    ) -> Result<()> {
        anyhow::bail!("this unified parser does not support token-id ingestion")
    }

    /// Flush buffered partial state at end of stream.
    ///
    /// Open reasoning is promoted here rather than dropped or leaked as text,
    /// and an unrecoverable partial tool call is dropped without erroring
    /// (policy P2 — best-effort recovery).
    ///
    /// The peer traits give this a default that returns nothing. It is REQUIRED here:
    /// the signature a caller sees is identical, but a family that forgets to flush
    /// would silently drop the tail of every stream, and that is not a failure worth
    /// inheriting for symmetry's sake.
    fn finish(&mut self) -> Result<UnifiedParserOutput>;

    /// Finish at a confirmed, grammar-valid end of generation. A native grammar
    /// may accept an omitted final tool-call marker here. The caller must not use
    /// this for token limits, cancellation, transport EOF, or arbitrary user stops.
    fn finish_at_eos(&mut self) -> Result<UnifiedParserOutput> {
        self.finish()
    }

    /// Inspect the suffix of a rendered assistant generation prefill. `None`
    /// means the parser cannot inspect it. `Unknown` means no boundary was found.
    fn inspect_reasoning_prefill(&self, _rendered: &str) -> Option<ReasoningPrefillState> {
        None
    }

    /// Native tool-call evidence from a finished stream, if the grammar reports it.
    fn native_tool_completion(&self) -> Option<NativeToolCompletion> {
        None
    }

    /// An open native call before EOF fallback may recover ambiguous input.
    fn has_pending_native_tool_call(&self) -> bool {
        false
    }

    /// Return the parser to a FRESH-STREAM state and hand back any unconsumed text.
    ///
    /// This is not a mid-turn continuation hook. Everything restarts, including the
    /// tool index, so the returned text must be re-parsed as a NEW stream and any
    /// calls already emitted belong to the abandoned one — feeding the remainder
    /// back into the same turn would re-number from index 0 and collide with them.
    /// That follows from `I4`: one parser instance owns exactly one stream, so a
    /// retry is a new stream and gets a reset (or a new) parser, not a splice.
    fn reset(&mut self) -> String {
        String::new()
    }

    /// Whether decoded output must keep tokenizer special tokens.
    ///
    /// Mirrors the tool trait's method of the same name: a family whose markers
    /// ARE special tokens cannot be parsed from text that dropped them.
    fn preserve_special_tokens(&self) -> bool {
        false
    }

    /// The parser-supplied API ID for a tool call, when available.
    ///
    /// Qwen3's XML grammar carries no ID, so the default is correct for it.
    /// Kimi K2 preserves its model-emitted `functions.NAME:INDEX`, while Kimi K3
    /// generates a unique ID because its wire index restarts every response.
    /// `None` delegates ID generation to the serving layer. An available ID must
    /// remain stable across deltas for the same call.
    /// K2 IDs belong to the model protocol and may repeat in another response;
    /// they must retain their association with the originating assistant message.
    fn tool_call_id(&self, _tool_index: usize) -> Option<&str> {
        None
    }
}

/// Allocation conveniences over the required [`UnifiedParser`] lifecycle.
///
/// These methods live in a blanket extension trait so parser implementations cannot
/// override them and create a second advance path. Import this trait to call them.
pub trait UnifiedParserExt: UnifiedParser {
    /// Feed one decoded text delta; returns the events it committed, in order.
    ///
    /// This allocates a fresh output per advance, which is why a serving loop prefers
    /// [`UnifiedParser::parse_into`]. On `Err`, committed events in that local output
    /// cannot be recovered through `Result<Vec<_>>`; use `parse_into` when partial
    /// committed output must survive an error.
    fn push(&mut self, chunk: &str) -> Result<Vec<UnifiedParserEvent>> {
        let mut out = UnifiedParserOutput::default();
        self.parse_into(chunk, &mut out)?;
        Ok(out.events)
    }

    /// Feed one token-id chunk and return the events it committed, in order.
    fn push_tokens(&mut self, token_ids: &[u32]) -> Result<Vec<UnifiedParserEvent>> {
        let mut out = UnifiedParserOutput::default();
        self.parse_token_ids_into(token_ids, &mut out)?;
        Ok(out.events)
    }

    /// Parse complete output through `parse_into` + `finish`, then assemble.
    ///
    /// The fixed lifecycle makes stream/batch parity (`I6`) structural instead of a
    /// property two independently overridable paths have to agree on.
    fn parse_complete(&mut self, text: &str) -> Result<Vec<UnifiedEvent>> {
        let mut out = UnifiedParserOutput::default();
        self.parse_into(text, &mut out)?;
        out.append(&mut self.finish()?);
        Ok(assemble(&out.events))
    }
}

impl<T: UnifiedParser + ?Sized> UnifiedParserExt for T {}

/// Ordered updates committed by one parser advance.
///
/// Aligned with the peer traits' output type: a vector, not a bundle of parallel
/// channel fields. That is the whole point — a bundle cannot say whether text came
/// before or after a call, which is the ordering this surface exists to pin.
///
/// # The buffer is CUMULATIVE, and appending COALESCES
///
/// One buffer may be driven through many advances. `push_text` and `push_reasoning`
/// merge into a trailing event of the same kind, so two advances carrying `"hel"`
/// then `"lo"` produce ONE `Text("hello")`, not two events.
///
/// Two consequences a caller must know, because they were previously unstated and the
/// shipped implementations answered them differently:
///
/// - **Do not index a "what did this advance produce" window.** A watermark loop —
///   record `len()`, advance, read `events[n..]` — can legally observe NOTHING, because
///   the new bytes may have merged into `events[n - 1]`. Use [`UnifiedParserExt::push`],
///   which returns exactly one advance's events, when that is the question.
/// - **Append through the helpers, not `events.extend`.** `extend` bypasses the merge
///   and yields a different event vector for identical bytes. [`Self::append`] is NOT an
///   exception: it routes every event through these same helpers, so joining two
///   independently-built buffers gives the same result as accumulating straight through.
///
/// # This is a CONVENTION, not an enforced invariant
///
/// `events` is public — matching the peer type, which is the point of this surface — so
/// nothing stops a caller writing `UnifiedParserOutput { events: vec![Text("hel"), Text("lo")] }`
/// or `out.events.extend(..)` and holding a value that breaks the merge rule. Every
/// route this crate owns (the push helpers, [`Self::append`], `FromIterator`, and the
/// scanner's sink) does apply it; direct field access does not, and cannot be made to
/// without diverging from the peer shape. So: build through the helpers. A value that
/// did not come through them may carry adjacent same-kind events.
///
/// [`assemble`] performs the same fold, so a caller that coalesces here and one that
/// folds afterwards agree on the assembled result either way.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UnifiedParserOutput {
    /// Updates in the order the model produced them.
    pub events: Vec<UnifiedParserEvent>,
}

impl crate::tool_calling::scan::EventSink for UnifiedParserOutput {
    fn push_text(&mut self, text: &str) {
        UnifiedParserOutput::push_text(self, text);
    }

    fn push_reasoning(&mut self, text: &str) {
        UnifiedParserOutput::push_reasoning(self, text);
    }

    fn push_call(&mut self, call: ToolCallDelta) {
        UnifiedParserOutput::push_call(self, call);
    }
}

impl UnifiedParserOutput {
    fn push_event(&mut self, event: UnifiedParserEvent) {
        match event {
            UnifiedParserEvent::Text(text) => self.push_text(text),
            UnifiedParserEvent::Reasoning(text) => self.push_reasoning(text),
            UnifiedParserEvent::ToolCall(call) => self.push_call(call),
            boundary => self.events.push(boundary),
        }
    }

    /// Append another advance's updates, preserving order.
    ///
    /// Coalesces ACROSS the seam, matching the peer helper: routing every event through
    /// `push_text`/`push_reasoning`/`push_call` means two buffers joined here produce the
    /// same events as one buffer accumulated straight through. A plain `Vec::append` left
    /// `Text("hello") + Text(" world")` as two events where the peer yields one, so the
    /// same bytes described a different event stream depending on how the caller batched
    /// them.
    pub fn append(&mut self, other: &mut Self) {
        for event in std::mem::take(&mut other.events) {
            match event {
                UnifiedParserEvent::Text(t) => self.push_text(t),
                UnifiedParserEvent::Reasoning(t) => self.push_reasoning(t),
                UnifiedParserEvent::ToolCall(c) => self.push_call(c),
                boundary => self.events.push(boundary),
            }
        }
    }

    // --- Accumulation helpers, aligned with the peer traits in name and semantics
    // These COALESCE: appending text onto a trailing text event extends it rather
    // than adding a second one. `assemble` performs the same fold, so a caller
    // that accumulates through these and one that folds afterwards agree. Nothing
    // in this crate's parse path routes through them today — the corpus asserts on
    // the raw per-advance events — so adopting them cannot move the golden feed.

    /// Append one visible text event if `delta` is non-empty.
    pub fn push_text(&mut self, delta: impl AsRef<str> + Into<String>) {
        if delta.as_ref().is_empty() {
            return;
        }
        if let Some(UnifiedParserEvent::Text(last)) = self.events.last_mut() {
            last.push_str(delta.as_ref());
            return;
        }
        self.events.push(UnifiedParserEvent::Text(delta.into()));
    }

    /// Append one reasoning text event if `delta` is non-empty.
    pub fn push_reasoning(&mut self, delta: impl AsRef<str> + Into<String>) {
        if delta.as_ref().is_empty() {
            return;
        }
        if let Some(UnifiedParserEvent::Reasoning(last)) = self.events.last_mut() {
            last.push_str(delta.as_ref());
            return;
        }
        self.events
            .push(UnifiedParserEvent::Reasoning(delta.into()));
    }

    /// Append one tool-call event.
    pub fn push_call(&mut self, call: ToolCallDelta) {
        self.events.push(UnifiedParserEvent::ToolCall(call));
    }

    /// Whether this advance committed nothing.
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    /// Number of committed events.
    pub fn len(&self) -> usize {
        self.events.len()
    }

    /// Borrowing iterator over the committed events, in order.
    pub fn iter(&self) -> std::slice::Iter<'_, UnifiedParserEvent> {
        self.events.iter()
    }
}

// Additive ergonomics: the type carries a single `events` field, so these cannot
// change what is emitted — they only spare every caller
// an explicit `.events` when consuming an advance.
impl IntoIterator for UnifiedParserOutput {
    type Item = UnifiedParserEvent;
    type IntoIter = std::vec::IntoIter<UnifiedParserEvent>;
    fn into_iter(self) -> Self::IntoIter {
        self.events.into_iter()
    }
}

impl<'a> IntoIterator for &'a UnifiedParserOutput {
    type Item = &'a UnifiedParserEvent;
    type IntoIter = std::slice::Iter<'a, UnifiedParserEvent>;
    fn into_iter(self) -> Self::IntoIter {
        self.events.iter()
    }
}

impl FromIterator<UnifiedParserEvent> for UnifiedParserOutput {
    fn from_iter<T: IntoIterator<Item = UnifiedParserEvent>>(iter: T) -> Self {
        // Through the helpers, like every other way of building this type. A plain
        // `collect()` bypassed the merge, so `collect()`ing two adjacent `Text` events
        // produced a different event stream than pushing the same bytes — the same
        // defect `append` had, one constructor over.
        let mut out = Self::default();
        for event in iter {
            match event {
                UnifiedParserEvent::Text(t) => out.push_text(t),
                UnifiedParserEvent::Reasoning(t) => out.push_reasoning(t),
                UnifiedParserEvent::ToolCall(c) => out.push_call(c),
                boundary => out.events.push(boundary),
            }
        }
        out
    }
}

impl UnifiedParserOutput {
    /// Collapse into assembled events (see [`assemble`]).
    ///
    /// Additive: the peer traits have no assembled form, so their arguments stay
    /// string fragments end to end.
    pub fn assembled(&self) -> Vec<UnifiedEvent> {
        assemble(&self.events)
    }

    /// Verbatim argument bytes per `tool_index` (see [`tool_arguments_raw`]).
    pub fn tool_arguments_raw(&self) -> BTreeMap<usize, String> {
        tool_arguments_raw(&self.events)
    }
}

/// Each call's argument bytes exactly as the model produced them, keyed by
/// `tool_index`.
///
/// [`assemble`] parses arguments into a [`serde_json::Value`] because the
/// conformance corpus compares them semantically — key order and whitespace are
/// not defects there. A SERVING path has the opposite requirement: the OpenAI
/// wire format carries `arguments` as a string, and re-serializing a `Value`
/// rewrites the model's bytes (`{"city": "Tokyo"}` becomes `{"city":"Tokyo"}`).
///
/// A streaming caller never hits this because it forwards
/// [`ToolCallDelta::arguments`] verbatim. A non-streaming caller assembling the
/// same turn would, which would make the two disagree on identical input and
/// break argument fidelity (`I7`) on the batch path alone. This returns the same
/// joined bytes `assemble` folds, so a caller can have the parsed view and the
/// verbatim view without reimplementing the join and drifting from it (`I6`).
pub fn tool_arguments_raw(deltas: &[UnifiedParserEvent]) -> BTreeMap<usize, String> {
    let mut raw: BTreeMap<usize, String> = BTreeMap::new();
    for delta in deltas {
        if let UnifiedParserEvent::ToolCall(call) = delta {
            raw.entry(call.tool_index)
                .or_default()
                .push_str(&call.arguments);
        }
    }
    raw
}

/// Collapse an ordered delta stream into assembled events.
///
/// Adjacent same-kind reasoning/text deltas merge (`I8`); tool-call fragments
/// are joined by `tool_index` and parsed into a typed object, holding each
/// call's position at its FIRST delta so order survives fragmentation. Empty or
/// unparseable arguments become `{}` (policy P3) rather than an error, because a
/// malformed argument payload must not take down the rest of the turn.
/// Without `arbitrary-precision`, out-of-range numeric tokens become strings in
/// this projection, preserving sibling values. Raw argument deltas and
/// [`tool_arguments_raw`] retain the original numeric JSON tokens.
pub fn assemble(deltas: &[UnifiedParserEvent]) -> Vec<UnifiedEvent> {
    assemble_with_tool_indices(deltas)
        .into_iter()
        .map(|(_, event)| event)
        .collect()
}

/// Assemble events while retaining each call's original parser index.
/// Text and reasoning carry no index; dropping an incomplete call never renumbers survivors.
pub fn assemble_with_tool_indices(
    deltas: &[UnifiedParserEvent],
) -> Vec<(Option<usize>, UnifiedEvent)> {
    // Coalesce adjacent same-kind runs with the SAME helper the scan core uses, so
    // `I8` has exactly ONE implementation instead of one per type.
    let mut merged: Vec<UnifiedParserEvent> = Vec::new();
    for delta in deltas {
        match delta {
            UnifiedParserEvent::Reasoning(text) => push_run(&mut merged, Kind::Reasoning, text),
            UnifiedParserEvent::Text(text) => push_run(&mut merged, Kind::Text, text),
            call => merged.push(call.clone()),
        }
    }

    // Convert, joining each call's argument fragments. Keyed by `tool_index` so
    // fragments of two interleaved calls cannot merge, and carrying each call's
    // position so it stays where its FIRST delta landed.
    let mut out: Vec<(Option<usize>, UnifiedEvent)> = Vec::new();
    let mut calls: BTreeMap<usize, (usize, String, bool)> = BTreeMap::new();
    for delta in merged {
        match delta {
            UnifiedParserEvent::Reasoning(text) => {
                out.push((None, UnifiedEvent::Reasoning { text }))
            }
            UnifiedParserEvent::Text(text) => out.push((None, UnifiedEvent::Text { text })),
            UnifiedParserEvent::MessageStart(phase) => {
                out.push((None, UnifiedEvent::MessageStart { phase }))
            }
            UnifiedParserEvent::MessageEnd => out.push((None, UnifiedEvent::MessageEnd)),
            UnifiedParserEvent::ToolCall(call) => {
                let (pos, raw, complete) = calls.entry(call.tool_index).or_insert_with(|| {
                    out.push((
                        Some(call.tool_index),
                        UnifiedEvent::ToolCall {
                            name: String::new(),
                            arguments: serde_json::Value::Null,
                        },
                    ));
                    (out.len() - 1, String::new(), false)
                });
                raw.push_str(&call.arguments);
                if let Some(incoming) = call.name
                    && let UnifiedEvent::ToolCall { name, .. } = &mut out[*pos].1
                    && name.is_empty()
                {
                    *name = incoming;
                }
                *complete |= call.complete;
            }
        }
    }

    let mut incomplete_positions = Vec::new();
    for (pos, raw, complete) in calls.into_values() {
        if !complete {
            incomplete_positions.push(pos);
            continue;
        }
        if let UnifiedEvent::ToolCall { arguments, .. } = &mut out[pos].1 {
            // Best-effort (P3): a malformed payload must not take down the turn, but
            // it is NOT discarded silently — `{}` alone is indistinguishable from a
            // genuine no-arg call, so a corrupted argument would look like a clean parse.
            *arguments = serde_json::from_str(&raw)
                .or_else(|error| {
                    parsed_json_literal(&raw)
                        .map(|value| value.to_value())
                        .ok_or(error)
                })
                .unwrap_or_else(|e| {
                    if !raw.trim().is_empty() {
                        tracing::warn!(
                            why = "unified_unparseable_tool_arguments",
                            error = %e,
                            argument_bytes = raw.len(),
                            "tool-call arguments did not parse as JSON; emitting an empty object"
                        );
                    }
                    serde_json::json!({})
                });
        }
    }
    incomplete_positions.sort_unstable_by(|left, right| right.cmp(left));
    for pos in incomplete_positions {
        out.remove(pos);
    }
    let mut recoalesced = Vec::with_capacity(out.len());
    for (index, event) in out {
        match (recoalesced.last_mut(), event) {
            (
                Some((None, UnifiedEvent::Text { text: existing })),
                UnifiedEvent::Text { text: incoming },
            ) => existing.push_str(&incoming),
            (
                Some((None, UnifiedEvent::Reasoning { text: existing })),
                UnifiedEvent::Reasoning { text: incoming },
            ) => existing.push_str(&incoming),
            (_, event) => recoalesced.push((index, event)),
        }
    }
    recoalesced
}

/// The two payload kinds that carry a text run and coalesce when adjacent (`I8`).
/// Shared with the scan core, whose `push_run` is the single implementation.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Reasoning,
    Text,
}

impl ToolParseResult {
    /// Project an ordered delta stream down to the tool-only view.
    ///
    /// The tool-only contract has no reasoning channel and no text/call
    /// ordering, so reasoning folds into `normal_text` exactly where it
    /// occurred — which is what a reasoning-unaware tool parser sees anyway.
    /// This projection is the ONLY place the two surfaces are bridged, so the
    /// scan core can emit ordered deltas without changing tool-only behavior.
    pub fn from_deltas(deltas: Vec<UnifiedParserEvent>) -> Self {
        let mut out = Self::default();
        for delta in deltas {
            match delta {
                UnifiedParserEvent::Reasoning(text) | UnifiedParserEvent::Text(text) => {
                    out.normal_text.push_str(&text)
                }
                UnifiedParserEvent::ToolCall(call) => out.calls.push(call),
                // The legacy tool-only result has no Responses message-phase surface.
                UnifiedParserEvent::MessageStart(_) | UnifiedParserEvent::MessageEnd => {}
            }
        }
        out
    }
}

/// A [`UnifiedParser`] backed by the shared marker scanner.
///
/// Any family whose grammar [`WrappedBlockScanner`] already covers becomes a
/// one-line factory in `create_unified_parser_for_family` — there is no
/// per-family struct and no per-family trait impl to write, or to forget to keep
/// in sync when the trait grows. Construction lives in the registry, which is why
/// the trait itself has no `create`.
pub(crate) struct ScannerUnified<E: InvokeEmitter> {
    pub(crate) scanner: WrappedBlockScanner<E>,
    guided_prefix_policy: Option<GuidedPrefixPolicy>,
    guided_prefix_factory: Option<GuidedPrefixFactory>,
}

impl<E: InvokeEmitter> ScannerUnified<E> {
    pub(crate) fn new(scanner: WrappedBlockScanner<E>) -> Self {
        Self {
            scanner,
            guided_prefix_policy: None,
            guided_prefix_factory: None,
        }
    }

    pub(crate) fn with_guided_prefix_policy(
        mut self,
        policy: GuidedPrefixPolicy,
        factory: GuidedPrefixFactory,
    ) -> Self {
        self.guided_prefix_policy = Some(policy);
        self.guided_prefix_factory = Some(factory);
        self
    }
}

impl<E: InvokeEmitter + Send> NativeUnified for ScannerUnified<E> {
    fn preserve_special_tokens(&self) -> bool {
        self.scanner.preserve_special_tokens()
    }

    fn tool_call_id(&self, tool_index: usize) -> Option<&str> {
        self.scanner.tool_call_id(tool_index)
    }

    /// A marker-pair family declares its reasoning channel as a `ReasoningSpec`; a
    /// channel-envelope family (Beam) hands over the header hooks derived from its
    /// envelope table, so the guided reader resolves headers by the native rules.
    fn guided_reasoning(&self) -> Option<GuidedReasoning> {
        self.scanner
            .guided_channel()
            .map(GuidedReasoning::Channel)
            .or_else(|| self.scanner.reasoning_spec().map(GuidedReasoning::Pair))
    }

    fn guided_grammar(&self) -> GuidedGrammar {
        GuidedGrammar {
            control_markers: self.scanner.guided_control_markers(),
            invoke_start: self.scanner.invoke_start().to_string(),
            invoke_start_alternates: Vec::new(),
            invoke_end: self.scanner.invoke_end().to_string(),
            native_body_start: None,
            invoke_boundary_factory: self
                .scanner
                .invoke_boundary_factory()
                .and_then(InvokeBoundaryFactory::for_guided),
            guided_prefix_policy: self.guided_prefix_policy,
            guided_prefix_factory: self.guided_prefix_factory,
        }
    }

    fn set_tool_policy(&mut self, policy: ToolCallPolicy) -> bool {
        self.scanner.set_tool_policy(policy);
        self.scanner.has_envelope()
    }

    fn apply_native_init(&mut self, init: &UnifiedParserInit) -> Result<()> {
        self.scanner.reset();
        self.restore_native_state(init.starting_state);
        Ok(())
    }

    fn restore_native_state(&mut self, starting_state: UnifiedParserStartingState) {
        // `Response` means the prompt already opened visible content, so this
        // stream has no reasoning channel at all; `Reasoning` means it opened a
        // thought the model will close without ever emitting the opener.
        self.scanner.set_reasoning_mode(
            starting_state != UnifiedParserStartingState::Response,
            match starting_state {
                UnifiedParserStartingState::None => None,
                UnifiedParserStartingState::Reasoning => Some(true),
                UnifiedParserStartingState::Response => Some(false),
            },
        );
    }

    fn push_native(&mut self, delta: &str, output: &mut UnifiedParserOutput) -> Result<()> {
        self.scanner.push_ordered_into(delta, output)
    }

    fn finish_native(&mut self, output: &mut UnifiedParserOutput) -> Result<()> {
        self.scanner.finish_ordered_into(output)
    }

    fn native_tool_completion(&self) -> Option<NativeToolCompletion> {
        (!self.scanner.has_envelope()).then(|| {
            if self.scanner.dropped_incomplete_call() {
                NativeToolCompletion::IncompleteCall
            } else {
                NativeToolCompletion::NoIncompleteCall
            }
        })
    }

    fn has_pending_native_tool_call(&self) -> bool {
        self.scanner.has_pending_native_tool_call()
    }

    fn allow_implicit_tool_terminator(&mut self) {
        self.scanner.allow_implicit_tool_terminator();
    }

    fn reset_native(&mut self) -> String {
        self.scanner.reset()
    }
}

/// The family-native half of a unified parser, plus everything the guided reader
/// needs in order to be built for that family.
///
/// One trait so [`GuidedRouted`] below is written ONCE. Guided decoding used to
/// live INSIDE the shared-scanner adapter, which made "runs on the shared
/// scanner" and "can be served with guided decoding" the same fact. They are not:
/// guided decoding is a BACKEND feature and constrains the tool payload for any
/// family, while running on the shared scanner is a statement about the family's
/// tool grammar. Muse Glimmer is where the two came apart — its reasoning channel
/// is routed by a dynamic header, so it has its own state machine, and the only
/// way to serve it guided output was to copy the overlay beside it.
pub(crate) enum GuidedPrefilledHeader {
    Pending,
    Complete {
        tool_name: Option<String>,
        body_start: usize,
    },
}

pub(crate) trait NativeUnified {
    fn checkpoint_native(&mut self) {}

    fn fork_native(&self) -> Result<Option<Self>>
    where
        Self: Sized,
    {
        Ok(None)
    }

    fn preserve_message_phases(&mut self, _enabled: bool) {}

    /// Whether decoding must preserve tokenizer special tokens for this grammar.
    ///
    /// Answered by the family, NOT defaulted here. An adapter that inherited
    /// `false` while the tool-only adapter over the same scanner returned `true`
    /// made two surfaces report contradictory decoding requirements for identical
    /// markup.
    fn preserve_special_tokens(&self) -> bool;

    fn input_capabilities(&self) -> UnifiedParserInputCapabilities {
        UnifiedParserInputCapabilities::default()
    }

    /// Decode token IDs into the same text advance consumed by `push_native`.
    /// The default is an explicit unsupported-capability error.
    fn decode_token_ids(&mut self, _token_ids: &[u32]) -> Result<String> {
        anyhow::bail!("this unified parser does not support token-id ingestion")
    }

    /// Feed original token identities to the family-native reader when its
    /// grammar distinguishes special tokens from ordinary text with the same
    /// decoded spelling. The default adapter is safe only for grammars whose
    /// text representation is unambiguous.
    fn push_token_ids_native(
        &mut self,
        token_ids: &[u32],
        output: &mut UnifiedParserOutput,
    ) -> Result<()> {
        let decoded = self.decode_token_ids(token_ids)?;
        self.push_native(&decoded, output)
    }

    /// Decode token IDs for the shared guided reader. Families that distinguish
    /// ordinary marker-like text from control-token IDs may protect literals
    /// here and restore them in `restore_guided_token_literals`.
    fn decode_token_ids_for_guided(&mut self, token_ids: &[u32]) -> Result<String> {
        self.decode_token_ids(token_ids)
    }

    fn restore_guided_token_literals(&self, _output: &mut UnifiedParserOutput) {}

    /// Seed the shared guided reader with any unfinished family-specific prompt
    /// envelope. Completed prompt messages must not become generated output.
    fn guided_prompt_prefill(&self, _init: &UnifiedParserInit) -> Result<Option<String>> {
        Ok(None)
    }

    fn guided_prefilled_header(&self, _prefill: &str) -> Option<GuidedPrefilledHeader> {
        None
    }

    /// Finish token-only decoder state when the shared guided reader owns EOS.
    fn finish_guided_input(&mut self) -> Result<()> {
        Ok(())
    }

    /// The parser-supplied API ID for a native tool call, when available.
    fn tool_call_id(&self, _tool_index: usize) -> Option<&str> {
        None
    }

    /// How the guided reader recognises this family's reasoning channel, or `None`
    /// if the family has no reasoning channel at all.
    ///
    /// `None` is the ONLY answer that refuses guided decoding. "Has no marker
    /// PAIR" is not the same statement and must not be conflated with it — that
    /// conflation is what kept Muse Glimmer off this path.
    fn guided_reasoning(&self) -> Option<GuidedReasoning>;

    /// The tool-grammar markers the guided reader strips as stray markup.
    fn guided_grammar(&self) -> GuidedGrammar;

    /// Whether the native grammar honours a request-scoped [`ToolCallPolicy`].
    fn set_tool_policy(&mut self, _policy: ToolCallPolicy) -> bool {
        false
    }

    /// Apply the non-guided half of `init`. Called only after EVERY prerequisite
    /// has been checked, so a rejected initialize stays a no-op.
    fn apply_native_init(&mut self, init: &UnifiedParserInit) -> Result<()>;

    /// Re-apply `starting_state` after a reset, without clearing buffers again.
    fn restore_native_state(&mut self, starting_state: UnifiedParserStartingState);

    fn push_native(&mut self, delta: &str, output: &mut UnifiedParserOutput) -> Result<()>;
    fn finish_native(&mut self, output: &mut UnifiedParserOutput) -> Result<()>;

    fn native_tool_completion(&self) -> Option<NativeToolCompletion> {
        None
    }

    fn has_pending_native_tool_call(&self) -> bool {
        false
    }

    fn allow_implicit_tool_terminator(&mut self) {}

    /// Clear per-stream state, returning bytes the caller may replay.
    fn reset_native(&mut self) -> String;
}

/// Routes one request to the family's NATIVE parser or to the shared guided-JSON
/// reader, and owns the switch between them.
///
/// Every family reaches guided decoding through this ONE type, so the request
/// contract — what `initialize_request` accepts, when it refuses, and that a
/// refusal mutates nothing — is stated once instead of per family.
pub(crate) struct GuidedRouted<N: NativeUnified> {
    native: N,
    /// Some backends return native calls after reasoning despite a JSON grammar.
    /// The family supplies the wrapper stripped by the guided reader so the
    /// existing native scanner can resume, including parallel invocations.
    native_tool_fallback: Option<&'static str>,
    native_fallback_active: bool,
    native_named_call: Option<usize>,
    // Retain the request option when guided decoding rebuilds its parsing state.
    preserve_phases: bool,
    /// Which channel the PROMPT already opened. Held here as well as on the
    /// family parser because `reset` has to restore it, and because the guided
    /// path never reaches the family parser at all.
    starting_state: UnifiedParserStartingState,
    /// Set once the backend selects guided decoding for this request; `None` on
    /// the native path, which is every request that did not ask for it. Boxed so
    /// a native stream carries one null pointer, not a dozen idle fields.
    guided: Option<Box<GuidedState>>,
    guided_prefill: Option<String>,
    guided_prefill_pending: bool,
    guided_prefill_pending_input: Option<String>,
    guided_prefill_pending_generated: String,
    guided_prefilled_tool: bool,
    initial_guided_tool: Option<String>,
    guided_token_input: bool,
    started: bool,
    finished: bool,
}

impl<N: NativeUnified> GuidedRouted<N> {
    pub(crate) fn new(native: N) -> Self {
        Self {
            native,
            native_tool_fallback: None,
            native_fallback_active: false,
            native_named_call: None,
            preserve_phases: false,
            starting_state: UnifiedParserStartingState::None,
            guided: None,
            guided_prefill: None,
            guided_prefill_pending: false,
            guided_prefill_pending_input: None,
            guided_prefill_pending_generated: String::new(),
            guided_prefilled_tool: false,
            initial_guided_tool: None,
            guided_token_input: false,
            started: false,
            finished: false,
        }
    }

    pub(crate) fn with_native_tool_fallback(mut self, wrapper: &'static str) -> Self {
        self.native_tool_fallback = Some(wrapper);
        self
    }

    fn append_native_fallback(
        &mut self,
        mut native_output: UnifiedParserOutput,
        output: &mut UnifiedParserOutput,
    ) {
        let named_tool = self
            .guided
            .as_ref()
            .and_then(|guided| guided.named_tool.as_deref());
        for mut event in native_output.events.drain(..) {
            if let UnifiedParserEvent::ToolCall(call) = &mut event
                && let Some(expected) = named_tool
            {
                if self.native_named_call.is_none() && call.name.as_deref() == Some(expected) {
                    self.native_named_call = Some(call.tool_index);
                }
                if self.native_named_call != Some(call.tool_index) {
                    continue;
                }
                // Named guided output is exactly one call, indexed from zero,
                // even if the backend emitted other invocations first.
                call.tool_index = 0;
            }
            output.push_event(event);
        }
    }

    fn handoff_native(&mut self, output: &mut UnifiedParserOutput) -> Result<()> {
        let Some(guided) = self.guided.as_mut().filter(|guided| guided.native_handoff) else {
            return Ok(());
        };
        let input = std::mem::take(&mut guided.input);
        let starting_state = if guided.reasoning_enabled {
            UnifiedParserStartingState::None
        } else {
            UnifiedParserStartingState::Response
        };
        self.native.restore_native_state(starting_state);
        self.native_fallback_active = true;
        let mut native_output = UnifiedParserOutput::default();
        self.native.push_native(
            self.native_tool_fallback.expect("enabled native fallback"),
            &mut native_output,
        )?;
        self.native.push_native(&input, &mut native_output)?;
        self.append_native_fallback(native_output, output);
        Ok(())
    }

    fn apply_init(&mut self, init: UnifiedParserInit) -> Result<()> {
        if self.started || self.finished {
            anyhow::bail!("cannot initialize a unified parser after parsing has started");
        }
        let starting_state = init.starting_state;
        let tool_output_mode = init.tool_output_mode.clone();
        let invalid_guided_payload = init.invalid_guided_payload;
        let reasoning = self.native.guided_reasoning();
        // An EXPLICIT `Reasoning` demand that this family cannot represent must fail
        // here, before anything is mutated. Folding "cannot represent" into "off" is
        // right for the neutral `None` default but wrong for a caller that stated the
        // prompt already opened a thought: the model then closes a channel that was
        // never open, and its private reasoning is emitted as VISIBLE TEXT. Rejecting
        // is the only honest answer.
        if starting_state == UnifiedParserStartingState::Reasoning && reasoning.is_none() {
            anyhow::bail!(
                "starting_state=Reasoning was requested, but this family has no reasoning \
                 channel to continue; its private reasoning would be emitted as visible text"
            );
        }
        // EVERY prerequisite is resolved BEFORE any mutation. Guided mode used to be
        // validated after `starting_state`, the scanner reset and the reasoning mode
        // had already been applied, so a rejected initialization left the parser
        // half-configured, and a caller that caught the error and retried in a
        // supported mode was building on mutated state. A failed initialize must be a
        // no-op.
        let guided_reasoning = match tool_output_mode {
            UnifiedToolOutputMode::Native => None,
            UnifiedToolOutputMode::GuidedJson { .. } => match reasoning {
                // The guided reader strips native invokes up to their terminator; an
                // empty one matches everywhere and never advances.
                Some(_) if self.native.guided_grammar().invoke_end.is_empty() => {
                    anyhow::bail!("guided tool output needs a grammar with a call terminator")
                }
                Some(reasoning) => Some(reasoning),
                None => anyhow::bail!("guided tool output needs a reasoning-aware parser"),
            },
        };

        let starting_state = match (starting_state, reasoning) {
            (UnifiedParserStartingState::None, Some(GuidedReasoning::Pair(spec)))
                if spec.forced_start =>
            {
                UnifiedParserStartingState::Reasoning
            }
            _ => starting_state,
        };
        let (next_guided, guided_prefill, guided_prefilled_tool) =
            match (tool_output_mode, guided_reasoning) {
                (UnifiedToolOutputMode::Native, _) => (None, None, false),
                (UnifiedToolOutputMode::GuidedJson { named_tool }, Some(reasoning)) => {
                    let prefill = self.native.guided_prompt_prefill(&init)?;
                    let prefilled_header = prefill
                        .as_deref()
                        .and_then(|text| self.native.guided_prefilled_header(text));
                    let prefilled_tool = match prefilled_header.as_ref() {
                        Some(GuidedPrefilledHeader::Complete { tool_name, .. }) => {
                            tool_name.clone()
                        }
                        Some(GuidedPrefilledHeader::Pending) | None => None,
                    };
                    let named_tool = named_tool.or(prefilled_tool.clone());
                    let guided = GuidedState::new(
                        reasoning,
                        self.native.guided_grammar(),
                        named_tool,
                        starting_state,
                        invalid_guided_payload,
                    );
                    (Some(Box::new(guided)), prefill, prefilled_tool.is_some())
                }
                (UnifiedToolOutputMode::GuidedJson { .. }, None) => {
                    unreachable!(
                        "guided mode without a reasoning channel bails before any mutation"
                    )
                }
            };
        self.native.apply_native_init(&init)?;
        self.starting_state = starting_state;
        self.guided_prefill_pending = guided_prefill.is_some() && !guided_prefilled_tool;
        self.guided_prefill_pending_input = self
            .guided_prefill_pending
            .then(|| guided_prefill.clone())
            .flatten();
        self.guided_prefill_pending_generated.clear();
        self.initial_guided_tool = next_guided
            .as_ref()
            .and_then(|guided| guided.named_tool.clone());
        self.guided = next_guided;
        self.guided_prefill = guided_prefill;
        self.guided_prefilled_tool = guided_prefilled_tool;
        self.guided_token_input = false;
        if let Some(guided) = &mut self.guided {
            guided.preserve_phases = self.preserve_phases;
            guided.native_tool_fallback = self.native_tool_fallback;
        }
        self.finished = false;
        self.native_fallback_active = false;
        self.native_named_call = None;
        Ok(())
    }

    fn prefix_guided_input(&mut self, delta: &str, token_input: bool) -> Option<String> {
        if delta.is_empty() || !self.guided_prefill_pending {
            return None;
        }
        let mut input = self.guided_prefill_pending_input.clone()?;
        input.push_str(delta);
        let Some(header) = self.native.guided_prefilled_header(&input) else {
            self.guided_prefill_pending = false;
            self.guided_prefill_pending_input = None;
            self.guided_prefill_pending_generated.clear();
            return Some(input);
        };
        let GuidedPrefilledHeader::Complete {
            tool_name,
            body_start,
        } = header
        else {
            self.guided_prefill_pending_input = Some(input);
            if token_input {
                let mut output = UnifiedParserOutput::default();
                output.push_text(delta.to_string());
                self.native.restore_guided_token_literals(&mut output);
                for event in output.events {
                    if let UnifiedParserEvent::Text(text) = event {
                        self.guided_prefill_pending_generated.push_str(&text);
                    }
                }
            } else {
                self.guided_prefill_pending_generated.push_str(delta);
            }
            return Some(String::new());
        };
        self.guided_prefill_pending = false;
        self.guided_prefill_pending_input = None;
        self.guided_prefill_pending_generated.clear();
        if let Some(tool_name) = tool_name {
            let guided = self.guided.as_mut().expect("guided mode is active");
            guided.select_prefilled_tool(tool_name);
            Some(input[body_start..].to_string())
        } else {
            Some(input)
        }
    }
}

struct NativeContinuation<N: NativeUnified> {
    template: GuidedRouted<N>,
}

impl<N: NativeUnified + Send + 'static> UnifiedParserContinuation for NativeContinuation<N> {
    fn fork(&self) -> Result<Box<dyn UnifiedParser>> {
        self.template
            .fork_native_routed()?
            .map(|parser| Box::new(parser) as Box<dyn UnifiedParser>)
            .ok_or_else(|| anyhow::anyhow!("native continuation is unavailable"))
    }
}

impl<N: NativeUnified> GuidedRouted<N> {
    fn fork_native_routed(&self) -> Result<Option<Self>> {
        if self.finished {
            anyhow::bail!("cannot checkpoint a finished unified parser");
        }
        if self.guided.is_some() {
            return Ok(None);
        }
        let Some(native) = self.native.fork_native()? else {
            return Ok(None);
        };
        let mut fork = Self::new(native);
        fork.preserve_phases = self.preserve_phases;
        fork.starting_state = self.starting_state;
        fork.started = self.started;
        Ok(Some(fork))
    }
}

impl<N: NativeUnified + Send + 'static> UnifiedParser for GuidedRouted<N> {
    fn continuation(&mut self) -> Result<Option<Box<dyn UnifiedParserContinuation>>> {
        if self.finished {
            anyhow::bail!("cannot checkpoint a finished unified parser");
        }
        if self.guided.is_some() {
            return Ok(None);
        }
        self.native.checkpoint_native();
        Ok(self.fork_native_routed()?.map(|template| {
            Box::new(NativeContinuation { template }) as Box<dyn UnifiedParserContinuation>
        }))
    }

    fn preserve_message_phases(&mut self, enabled: bool) {
        self.preserve_phases = enabled;
        self.native.preserve_message_phases(enabled);
        if let Some(guided) = &mut self.guided {
            guided.preserve_phases = enabled;
        }
    }

    fn input_capabilities(&self) -> UnifiedParserInputCapabilities {
        self.native.input_capabilities()
    }

    fn preserve_special_tokens(&self) -> bool {
        self.native.preserve_special_tokens()
    }

    fn initialize_request(&mut self, init: UnifiedParserInit) -> Result<()> {
        self.apply_init(init)
    }

    fn set_tool_call_policy(&mut self, policy: ToolCallPolicy) -> Result<()> {
        if self.started || self.finished {
            anyhow::bail!("cannot set the tool-call policy after parsing has started");
        }
        if !self.native.set_tool_policy(policy) && policy != ToolCallPolicy::default() {
            anyhow::bail!("this unified parser does not support a tool-call policy");
        }
        Ok(())
    }

    fn parse_into(&mut self, delta: &str, output: &mut UnifiedParserOutput) -> Result<()> {
        if self.finished {
            anyhow::bail!("cannot push to a finished unified parser");
        }
        self.started = true;
        if self.native_fallback_active {
            let mut native_output = UnifiedParserOutput::default();
            self.native.push_native(delta, &mut native_output)?;
            self.append_native_fallback(native_output, output);
            return Ok(());
        }
        if self.guided.is_none() {
            // Native: straight into the caller's output. An event written here is
            // COMMITTED, so a later error in the same advance cannot retract it.
            return self.native.push_native(delta, output);
        }
        let guided_input = self
            .prefix_guided_input(delta, false)
            .unwrap_or_else(|| delta.to_string());
        self.guided
            .as_mut()
            .expect("guided mode was checked above")
            .push_into(&guided_input, output)?;
        self.handoff_native(output)
    }

    fn parse_token_ids_into(
        &mut self,
        token_ids: &[u32],
        output: &mut UnifiedParserOutput,
    ) -> Result<()> {
        if self.finished {
            anyhow::bail!("cannot push to a finished unified parser");
        }
        if !self.native.input_capabilities().token_ids {
            anyhow::bail!("this unified parser does not support token-id ingestion");
        }
        self.started = true;
        if self.guided.is_none() {
            return self.native.push_token_ids_native(token_ids, output);
        }
        self.guided_token_input = true;
        let decoded = self.native.decode_token_ids_for_guided(token_ids)?;
        let guided_input = self.prefix_guided_input(&decoded, true).unwrap_or(decoded);
        let mut mine = UnifiedParserOutput::default();
        let result = self
            .guided
            .as_mut()
            .expect("guided mode was checked above")
            .push_into(&guided_input, &mut mine);
        self.native.restore_guided_token_literals(&mut mine);
        output.append(&mut mine);
        result
    }

    fn finish(&mut self) -> Result<UnifiedParserOutput> {
        if self.finished {
            anyhow::bail!("cannot finish a unified parser twice");
        }
        self.started = true;
        self.finished = true;
        let mut out = UnifiedParserOutput::default();
        if self.native_fallback_active {
            let mut native_output = UnifiedParserOutput::default();
            self.native.finish_native(&mut native_output)?;
            self.append_native_fallback(native_output, &mut out);
            return Ok(out);
        }
        match self.guided.as_mut() {
            None => self.native.finish_native(&mut out)?,
            Some(guided) => {
                let result = guided.finish();
                self.native.finish_guided_input()?;
                for event in result? {
                    match event {
                        UnifiedParserEvent::Text(t) => out.push_text(t),
                        UnifiedParserEvent::Reasoning(t) => out.push_reasoning(t),
                        UnifiedParserEvent::ToolCall(c) => out.push_call(c),
                        boundary => out.events.push(boundary),
                    }
                }
                if self.guided_token_input {
                    self.native.restore_guided_token_literals(&mut out);
                }
            }
        }
        self.handoff_native(&mut out)?;
        if self.native_fallback_active {
            let mut native_output = UnifiedParserOutput::default();
            self.native.finish_native(&mut native_output)?;
            self.append_native_fallback(native_output, &mut out);
        }
        Ok(out)
    }

    fn finish_at_eos(&mut self) -> Result<UnifiedParserOutput> {
        if self.guided.is_none() && !self.finished {
            self.native.allow_implicit_tool_terminator();
        }
        self.finish()
    }

    fn inspect_reasoning_prefill(&self, rendered: &str) -> Option<ReasoningPrefillState> {
        let GuidedReasoning::Pair(spec) = self.native.guided_reasoning()? else {
            return None;
        };
        let tail = rendered.trim_end();
        Some(if tail.ends_with(spec.end) {
            ReasoningPrefillState::Closed
        } else if tail.ends_with(spec.start)
            || spec.start_label.is_some_and(|label| {
                tail.strip_suffix(label.trim_end())
                    .is_some_and(|prefix| prefix.ends_with(spec.start))
            })
        {
            ReasoningPrefillState::Open
        } else {
            ReasoningPrefillState::Unknown
        })
    }

    fn native_tool_completion(&self) -> Option<NativeToolCompletion> {
        if self.finished && (self.guided.is_none() || self.native_fallback_active) {
            self.native.native_tool_completion()
        } else {
            None
        }
    }

    fn has_pending_native_tool_call(&self) -> bool {
        !self.finished
            && (self.guided.is_none() || self.native_fallback_active)
            && self.native.has_pending_native_tool_call()
    }

    fn reset(&mut self) -> String {
        let mut recovered = String::new();
        if let Some(guided) = self.guided.as_mut() {
            let mut guided_recovered = guided.reset(self.starting_state);
            guided.restore_named_tool(self.initial_guided_tool.clone());
            if self.guided_token_input && !guided_recovered.is_empty() {
                let mut output = UnifiedParserOutput::default();
                output.push_text(std::mem::take(&mut guided_recovered));
                self.native.restore_guided_token_literals(&mut output);
                for event in output.events {
                    if let UnifiedParserEvent::Text(text) = event {
                        guided_recovered.push_str(&text);
                    }
                }
            }
            recovered.push_str(&guided_recovered);
        }
        recovered.push_str(&std::mem::take(&mut self.guided_prefill_pending_generated));
        recovered.push_str(&self.native.reset_native());
        self.native.restore_native_state(self.starting_state);
        self.native_fallback_active = false;
        self.native_named_call = None;
        self.guided_prefill_pending = self.guided_prefill.is_some() && !self.guided_prefilled_tool;
        self.guided_prefill_pending_input = self
            .guided_prefill_pending
            .then(|| self.guided_prefill.clone())
            .flatten();
        self.guided_token_input = false;
        self.started = false;
        self.finished = false;
        recovered
    }

    /// The parser-supplied API ID, delegated to the native emitter.
    /// See [`InvokeEmitter::tool_call_id`] — the trait default (`None`) is
    /// correct for every family whose grammar does not name the call; Kimi
    /// is the one family that overrides it.
    fn tool_call_id(&self, tool_index: usize) -> Option<&str> {
        if self.native_fallback_active
            && let Some(native_index) = self.native_named_call
        {
            return if tool_index == 0 {
                self.native.tool_call_id(native_index)
            } else {
                None
            };
        }
        self.native.tool_call_id(tool_index)
    }
}

/// Where a guided-decoding stream currently is, relative to the reasoning span.
///
/// Guided decoding constrains only the TOOL output to JSON; the model still
/// opens and closes its reasoning channel with native markers, so those have to
/// be stripped before the remainder can be parsed as JSON.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum GuidedMode {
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
struct GuidedToolCall {
    name: String,
    #[serde(default, deserialize_with = "deserialize_present_raw")]
    parameters: Option<Box<serde_json::value::RawValue>>,
    #[serde(default, deserialize_with = "deserialize_present_raw")]
    arguments: Option<Box<serde_json::value::RawValue>>,
}

/// Preserve a present JSON value as raw bytes, including `null`.
///
/// Serde's normal `Option<T>` field handling maps both a missing field and an
/// explicit `null` to `None`. Guided calls need the distinction: missing means
/// a parameterless call, while present `null` is a malformed argument value.
fn deserialize_present_raw<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<Box<serde_json::value::RawValue>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Box::<serde_json::value::RawValue>::deserialize(deserializer).map(Some)
}

/// How the guided path locates a family's reasoning channel.
///
/// Guided decoding constrains the TOOL payload to bare JSON and leaves the
/// reasoning channel UNCONSTRAINED, so the thought still arrives in the family's
/// own grammar and has to be recognised before the remainder can be read as JSON.
/// The drain asks that grammar exactly four questions — where a thought opens,
/// where it closes, what to hold back at a chunk boundary, and which literal
/// markers compete with tool syntax for a terminator — and there are two shapes
/// that answer them.
///
/// This is ONE type rather than a [`ReasoningSpec`] threaded through every site
/// plus a second path bolted on for families that have no marker pair. A guided
/// stream that consulted the pair at three sites and a header at a fourth is the
/// same class of defect the grammar's own `control_markers` set was consolidated
/// to prevent: four uses of "the reasoning markers" that can drift apart.
#[derive(Clone, Copy)]
pub(crate) enum GuidedReasoning {
    /// A literal marker PAIR — `<think>` … `</think>`, or gemma4's
    /// `<|channel>thought\n` … `<channel|>`. The opener is a fixed string, so
    /// `str::find` locates it and the only variable part is the optional role
    /// label the tokenizer writes immediately after it.
    Pair(ReasoningSpec),
    /// A channel routed by a DYNAMIC header, where no fixed opener string exists.
    /// Muse Glimmer is the case that forced this: a thought opens with
    /// `<|start|>assistant to=self<|message|>` whose role word is optional, whose
    /// spacing varies, and which shares every literal byte except the recipient
    /// with the content and tool channels. Matching a fixed string here would miss
    /// the bare-header form the family already accepts and would read a `to=user`
    /// content header as a thought.
    Channel(GuidedChannel),
}

/// What the guided reader knows about the channel run so far.
///
/// Passed to every header hook because header resolution is not a pure function of
/// the bytes: a family may resolve an UNFRAMED header at turn start and refuse the
/// identical bytes later, once the turn has been routed and they are something the
/// model merely quoted. A stateless hook cannot tell those apart, and reading the
/// quoted form as a real channel switch split a visible answer into an answer plus a
/// thought.
#[derive(Clone, Copy)]
pub(crate) struct GuidedChannelState {
    pub(crate) scope: GuidedTurnScope,
    pub(crate) content_routed: bool,
    pub(crate) content_json: JsonBodyState,
}

/// Where the turn stands, for families whose header resolution depends on it.
///
/// A single boolean cannot carry this: "has the turn been routed" and "which channel
/// is open" are INDEPENDENT, and collapsing them broke both directions at once. With
/// one flag, a guided payload that routed the turn left it permissive, so a bare
/// header quoted after the call was promoted; and consuming the turn's opening
/// reasoning header closed it, so a real bare tool header inside the thought — the
/// missing-terminator recovery boundary the native scan honours — was demoted and its
/// recipient words leaked into the reasoning.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GuidedTurnScope {
    /// Nothing has routed the turn yet, so a header may resolve without its framing:
    /// the prompt consumed the turn's opening framing and the model continues from
    /// there.
    Unrouted,
    /// A thought is open. A bare header here ENDS it — the recovery boundary — rather
    /// than being something the model quoted.
    InReasoning,
    /// Visible content or a tool payload has already routed this turn, so bare-looking
    /// headers from here on are words.
    Routed,
    /// The prompt already opened visible response content. A guided JSON payload may
    /// still arrive, but Harmony-looking text in the response is literal prose.
    ResponsePrefill,
}

impl GuidedTurnScope {
    /// Whether a header may resolve without its framing marker in this scope.
    ///
    /// The guided reader's only translation of scope into the bool the shared
    /// [`crate::tool_calling::muse_glimmer::resolve_header_latched`] takes, so the
    /// rule itself still lives in exactly one place, beside the native path.
    pub(crate) fn allows_bare_header(self) -> bool {
        matches!(self, Self::Unrouted | Self::InReasoning)
    }
}

/// The scan hooks a header-routed reasoning channel supplies to the guided path.
#[derive(Clone, Copy)]
pub(crate) struct GuidedChannel {
    /// Earliest reasoning OPENER in the haystack: `(offset, bytes to consume)`.
    /// `flush` marks end of stream, where a still-incomplete header can no longer
    /// grow and must be resolved rather than held.
    pub(crate) find_open:
        fn(haystack: &str, flush: bool, state: GuidedChannelState) -> Option<(usize, usize)>,
    /// Earliest reasoning CLOSER: `(offset, bytes to consume)`. Takes the same
    /// `flush`/state as the header hooks so an envelope family can skip a closer that
    /// sits inside a native tool body (where it is argument data).
    pub(crate) find_close:
        fn(haystack: &str, flush: bool, state: GuidedChannelState) -> Option<(usize, usize)>,
    /// Earliest TURN-END marker, as distinct from a message closer. `None` for a family
    /// whose grammar does not separate the two.
    pub(crate) find_turn_end:
        fn(haystack: &str, flush: bool, state: GuidedChannelState) -> Option<(usize, usize)>,
    /// Earliest header that routes to VISIBLE CONTENT, which ENDS an open thought.
    ///
    /// `None` for a marker-pair family: its thought ends only at its own closer.
    pub(crate) find_transition:
        fn(haystack: &str, flush: bool, state: GuidedChannelState) -> Option<(usize, usize)>,
    /// Earliest framing run that is neither a thought nor a channel switch — under
    /// guided decoding a tool-routed header wraps a payload delivered as JSON — to
    /// be stripped WHOLE.
    ///
    /// A marker-pair family has nothing here: its framing is exactly two literals,
    /// and the grammar's own `control_markers` already strip them. A header-routed
    /// channel does: its framing spans a role word and a recipient whose lengths
    /// the grammar does not bound, so stripping only the literal markers releases
    /// the bytes between them to the user as the model's answer.
    pub(crate) find_stray:
        fn(haystack: &str, flush: bool, state: GuidedChannelState) -> Option<(usize, usize)>,
    /// Earliest run that actually ROUTES the turn, as opposed to control markup that
    /// merely gets stripped. Only this spends the turn's routing scope.
    pub(crate) find_routing:
        fn(haystack: &str, flush: bool, state: GuidedChannelState) -> Option<(usize, usize)>,
    /// Trailing bytes to retain so a header split across a chunk boundary is never
    /// flushed into the payload buffer, where it would break the JSON parse.
    pub(crate) holdback: fn(haystack: &str, state: GuidedChannelState) -> usize,
    /// Remove this family's framing from a run about to be shown to the user.
    ///
    /// A marker-pair family needs nothing here: its framing is two literals the
    /// grammar's `control_markers` already strip positionally. A header-routed
    /// channel does, because a header only PARTLY resolves — `<|start|>wrong-role
    /// to=self<|message|>` yields a valid thought whose prefix is not part of the
    /// header, and that prefix still carries a control marker. Without this the
    /// marker went to the user verbatim while the native path stripped it, so the
    /// same bytes read differently by request mode (`I3`).
    pub(crate) strip_text: fn(text: &str) -> String,
    /// Optional request-local filter for reasoning BODY text.
    ///
    /// Header and control-marker recognition above decides where reasoning starts and
    /// ends. This filter handles family-reserved syntax that may be narrated inside an
    /// otherwise valid thought. It is a factory because filtering is incremental and
    /// each request needs independent chunk-boundary state.
    pub(crate) reasoning_filter: Option<GuidedReasoningFilterFactory>,
    /// Literal marker texts that compete with tool syntax for a terminator, and
    /// whose split prefixes are held back. The dynamic parts of a header cannot
    /// compete for a terminator — only its fixed markers can.
    pub(crate) competitors: &'static [&'static str],
    /// The subset of `competitors` that CLOSES a thought.
    pub(crate) close_markers: &'static [&'static str],
    /// Channel markers that stay literal after a response prefill has routed the
    /// turn to visible content.
    pub(crate) response_literal_markers: &'static [&'static str],
    /// Whether the current suffix is an incomplete multi-token channel header
    /// that must stay intact before generic marker stripping runs.
    pub(crate) header_pending: Option<fn(haystack: &str, flush: bool) -> bool>,
    /// Whether this channel's framing is a positional-token ENVELOPE.
    ///
    /// Two consequences, both mirroring the native envelope drain. A header owns
    /// every byte from its first one until it resolves: the run `holdback` names is
    /// unresolved, and no fixed marker inside it may be consumed first (the
    /// terminator of a header that will never complete, a closer inside a tool body).
    /// And a message body is cut only by its own terminators and a framed `start`, so
    /// inside an open thought only `close_markers` are structural while every other
    /// competitor is the thought's text.
    ///
    /// `false` for the header-routed families whose narrated tool markup inside a
    /// thought IS stripped, and whose `holdback` marks a marker-aligned safe prefix
    /// (the run it names begins AT a complete marker that must still be consumed).
    pub(crate) envelope_owned: bool,
}

/// Stateful family-owned cleanup applied only to guided reasoning events.
///
/// The guided reader owns channel routing, while the family owns which byte sequences
/// are reserved inside that channel. Keeping this capability behind a hook avoids
/// embedding Muse Spark's ATEM vocabulary in the shared guided state machine.
pub(crate) trait GuidedReasoningFilter: Send {
    /// Filter one non-terminal reasoning fragment.
    fn push(&mut self, text: &str) -> String;

    /// Filter the last fragment in the current reasoning span and reset span state.
    fn finish(&mut self, text: &str) -> String;

    /// Whether this filter owns the control run beginning at `text`.
    ///
    /// Owned narrated markup remains reasoning and is filtered rather than being
    /// discarded wholesale by the generic guided control scanner.
    fn owns_control(&self, text: &str) -> bool;

    /// Reset an abandoned stream, returning any raw prefix still held by the filter.
    fn recover(&mut self) -> String;
}

pub(crate) type GuidedReasoningFilterFactory = fn() -> Box<dyn GuidedReasoningFilter>;

impl GuidedReasoning {
    fn reasoning_filter_factory(&self) -> Option<GuidedReasoningFilterFactory> {
        match self {
            Self::Pair(_) => None,
            Self::Channel(channel) => channel.reasoning_filter,
        }
    }

    /// Earliest reasoning opener: `(offset, bytes to consume)`.
    ///
    /// The pair form returns `None` for an opener whose role label is still
    /// arriving, which is what makes the caller hold the bytes back instead of
    /// splitting the label; the channel form makes the same judgement about a
    /// half-arrived header.
    fn find_open(
        &self,
        haystack: &str,
        flush: bool,
        state: GuidedChannelState,
    ) -> Option<(usize, usize)> {
        match self {
            Self::Pair(spec) => {
                let at = haystack.find(spec.start)?;
                let len = reasoning_opener_len(
                    spec.start,
                    spec.start_label,
                    &haystack[at + spec.start.len()..],
                    flush,
                )?;
                Some((at, len))
            }
            Self::Channel(channel) => (channel.find_open)(haystack, flush, state),
        }
    }

    /// Length of the opener that begins at `at`, or `None` if it is incomplete.
    ///
    /// Separate from [`Self::find_open`] because two drain branches already know
    /// WHERE the opener is — one found it alongside a competing closer and picked
    /// the earlier, the other is consuming a redundant opener the prompt already
    /// wrote — and re-searching from byte zero there would find a DIFFERENT opener
    /// than the one the branch decided on.
    fn open_len_at(
        &self,
        haystack: &str,
        at: usize,
        flush: bool,
        state: GuidedChannelState,
    ) -> Option<usize> {
        match self {
            Self::Pair(spec) => {
                if !haystack[at..].starts_with(spec.start) {
                    return None;
                }
                reasoning_opener_len(
                    spec.start,
                    spec.start_label,
                    &haystack[at + spec.start.len()..],
                    flush,
                )
            }
            Self::Channel(channel) => (channel.find_open)(&haystack[at..], flush, state)
                .and_then(|(found, len)| (found == 0).then_some(len)),
        }
    }

    /// Earliest reasoning closer: `(offset, bytes to consume)`.
    fn find_close(
        &self,
        haystack: &str,
        flush: bool,
        state: GuidedChannelState,
    ) -> Option<(usize, usize)> {
        match self {
            Self::Pair(spec) => haystack.find(spec.end).map(|at| (at, spec.end.len())),
            Self::Channel(channel) => (channel.find_close)(haystack, flush, state),
        }
    }

    /// Earliest channel framing that is neither a thought nor a switch: strip it.
    fn find_stray(
        &self,
        haystack: &str,
        flush: bool,
        state: GuidedChannelState,
    ) -> Option<(usize, usize)> {
        match self {
            Self::Pair(_) => None,
            Self::Channel(channel) => (channel.find_stray)(haystack, flush, state),
        }
    }

    /// Earliest TURN-END marker, distinct from a message closer.
    fn find_turn_end(
        &self,
        haystack: &str,
        flush: bool,
        state: GuidedChannelState,
    ) -> Option<(usize, usize)> {
        match self {
            Self::Pair(_) => None,
            Self::Channel(channel) => (channel.find_turn_end)(haystack, flush, state),
        }
    }

    /// Earliest run that ROUTES the turn, rather than being stripped as markup.
    fn find_routing(
        &self,
        haystack: &str,
        flush: bool,
        state: GuidedChannelState,
    ) -> Option<(usize, usize)> {
        match self {
            Self::Pair(_) => None,
            Self::Channel(channel) => (channel.find_routing)(haystack, flush, state),
        }
    }

    /// Earliest switch to the visible-content channel, which ends an open thought.
    fn find_transition(
        &self,
        haystack: &str,
        flush: bool,
        state: GuidedChannelState,
    ) -> Option<(usize, usize)> {
        match self {
            Self::Pair(_) => None,
            Self::Channel(channel) => (channel.find_transition)(haystack, flush, state),
        }
    }

    /// Whether a still-growing opener occupies the whole of `haystack`.
    ///
    /// The redundant-opener branch needs this to keep waiting on a prefix instead
    /// of emitting it as the first bytes of the thought.
    fn open_pending(&self, haystack: &str, state: GuidedChannelState) -> bool {
        match self {
            Self::Pair(spec) => spec.start.starts_with(haystack),
            Self::Channel(channel) => (channel.holdback)(haystack, state) == haystack.len(),
        }
    }

    fn header_pending(&self, haystack: &str, flush: bool) -> bool {
        matches!(self, Self::Channel(channel)
            if channel.header_pending.is_some_and(|pending| pending(haystack, flush)))
    }

    /// Every literal marker this channel contributes to terminator competition and
    /// to chunk-boundary holdback.
    fn competitors(&self) -> Vec<&'static str> {
        match self {
            Self::Pair(spec) => vec![spec.start, spec.end],
            Self::Channel(channel) => channel.competitors.to_vec(),
        }
    }

    /// The markers that CLOSE a thought.
    ///
    /// Narrower than [`Self::competitors`] on purpose: inside an open thought only
    /// a closer bounds a stray tool header's terminator search. Letting an opener
    /// bound it too would change which marker owns a `>` for the families that
    /// already ship, and this scope has its own rule — a duplicate opener inside a
    /// thought is stray markup to strip, not a boundary.
    fn close_markers(&self) -> Vec<&'static str> {
        match self {
            Self::Pair(spec) => vec![spec.end],
            Self::Channel(channel) => channel.close_markers.to_vec(),
        }
    }

    /// Remove this family's framing from a run about to be shown to the user.
    fn strip_text<'a>(&self, text: &'a str) -> std::borrow::Cow<'a, str> {
        match self {
            Self::Pair(_) => std::borrow::Cow::Borrowed(text),
            Self::Channel(channel) => std::borrow::Cow::Owned((channel.strip_text)(text)),
        }
    }

    /// Trailing bytes this channel needs retained beyond the shared marker rules.
    fn holdback(&self, haystack: &str, state: GuidedChannelState) -> usize {
        match self {
            // The pair form's label holdback is expressed through `start_label`,
            // which `guided_holdback_len` already consumes.
            Self::Pair(_) => 0,
            Self::Channel(channel) => (channel.holdback)(haystack, state),
        }
    }

    /// Whether this channel's framing is a positional-token envelope
    /// ([`GuidedChannel::envelope_owned`]).
    fn is_envelope(&self) -> bool {
        matches!(self, Self::Channel(channel) if channel.envelope_owned)
    }

    fn preserves_response_markers(&self) -> bool {
        matches!(self, Self::Channel(channel) if !channel.response_literal_markers.is_empty())
    }

    fn response_literal_markers(&self) -> &'static [&'static str] {
        match self {
            Self::Pair(_) => &[],
            Self::Channel(channel) => channel.response_literal_markers,
        }
    }

    /// Control markers that are literal inside an open thought: for a positional-token
    /// envelope every competitor but the thought's own closers (see
    /// [`GuidedChannel::envelope_owned`]); nothing for the other families.
    fn thought_literal_markers(&self) -> Vec<&'static str> {
        match self {
            Self::Channel(channel) if channel.envelope_owned => channel
                .competitors
                .iter()
                .copied()
                .filter(|m| !channel.close_markers.contains(m))
                .collect(),
            _ => Vec::new(),
        }
    }

    /// Where the envelope's unresolved ownership of the tail begins: everything from
    /// here on is a header (or a tool body) still arriving, and no fixed marker in it
    /// may be consumed before the header resolves. At EOF, and for a channel that is
    /// not an envelope, nothing is pending.
    fn pending_from(&self, haystack: &str, flush: bool, state: GuidedChannelState) -> usize {
        match self {
            Self::Channel(channel) if channel.envelope_owned && !flush => {
                haystack.len() - self.holdback(haystack, state)
            }
            _ => haystack.len(),
        }
    }

    /// The earliest fixed framing marker that must stay attached to response prose.
    /// Pair-based reasoning markers are literal in Response; channel framing is still
    /// normalized when the later guided payload establishes the response boundary.
    fn response_marker_at(&self, haystack: &str) -> Option<(usize, usize)> {
        match self {
            Self::Pair(_) => None,
            Self::Channel(channel) if !channel.response_literal_markers.is_empty() => None,
            Self::Channel(channel) => channel
                .competitors
                .iter()
                .filter_map(|marker| haystack.find(marker).map(|at| (at, marker.len())))
                .min_by_key(|(at, _)| *at),
        }
    }

    /// The role label written immediately after a fixed opener, if any.
    fn start_label(&self) -> Option<(&'static str, &'static str)> {
        match self {
            Self::Pair(spec) => spec.start_label.map(|label| (spec.start, label)),
            // A dynamic header has no fixed opener for a label to follow; its own
            // `holdback` hook covers the same "still arriving" case.
            Self::Channel(_) => None,
        }
    }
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
    fn invoke_starts(&self) -> impl Iterator<Item = &str> {
        std::iter::once(self.invoke_start.as_str())
            .chain(self.invoke_start_alternates.iter().map(String::as_str))
    }

    fn find_invoke_start<'a>(&'a self, input: &str) -> Option<(usize, &'a str)> {
        self.invoke_starts()
            .filter_map(|start| input.find(start).map(|at| (at, start)))
            .min_by_key(|(at, _)| *at)
    }

    fn starts_with_invoke_start(&self, input: &str) -> bool {
        self.invoke_starts().any(|start| input.starts_with(start))
    }

    fn invoke_start_for<'a>(&'a self, input: &str) -> &'a str {
        self.invoke_starts()
            .find(|start| input.contains(start))
            .unwrap_or(&self.invoke_start)
    }

    fn has_prefix_invoke_start(&self) -> bool {
        self.invoke_starts().any(is_prefix_form)
    }

    fn has_markup_invoke_start(&self) -> bool {
        self.invoke_starts().any(|start| start.starts_with('<'))
    }
}

fn guided_prose_invoke_span(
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

struct GuidedState {
    native_tool_fallback: Option<&'static str>,
    native_handoff: bool,
    prose: ProseControlState,
    preserve_phases: bool,
    // Only explicit message terminators close this; EOF may mean truncation.
    open_message: bool,
    /// Any control markup was stripped this turn. Used only to tell a turn that
    /// produced nothing because it was ALL markup from a model that genuinely said
    /// nothing — the first is worth a log line, the second is not.
    stripped_markup: bool,
    reasoning: GuidedReasoning,
    /// Family-owned cleanup for narrated reserved syntax inside guided reasoning.
    reasoning_filter: Option<Box<dyn GuidedReasoningFilter>>,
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
    content_routed: bool,
    content_json: JsonBodyState,
    /// Whether anything has ROUTED this turn yet — a header consumed, visible text
    /// emitted, or a payload dispatched. Half of [`GuidedTurnScope`]; the other half
    /// is the open channel, which `mode` already carries.
    turn_routed: bool,
    /// EVERY control marker of the family's tool grammar, from the scanner's own
    /// declaration. One set, used for both lookup and chunk-boundary holdback, in
    /// both the inside-a-thought and outside-a-thought scopes. Assembling it
    /// per-site from openers and orphans is how those four uses drifted apart.
    grammar: GuidedGrammar,
    /// Guided decoding owns a separate request-local boundary from native parsing.
    invoke_boundary: Option<Box<dyn InvokeBoundary>>,
    guided_prefix: Option<Box<dyn GuidedPrefixScanner>>,
    /// Append cursors for the native-envelope and prefix views of the current
    /// retained candidate. The bytes already belong to `input`; retaining only
    /// their length avoids copying or comparing the growing prefix on every push.
    invoke_candidate: GuidedAppendCursor,
    invoke_prefix_candidate: GuidedAppendCursor,
    guided_prefix_candidate: GuidedAppendCursor,
    native_header: GuidedNativeHeader,
    named_tool: Option<String>,
    invalid_payload: InvalidGuidedPayloadPolicy,
    /// Response starting_state disables reasoning markers, but tool control markers
    /// still need scanning until the JSON value actually starts.
    reasoning_enabled: bool,
    mode: GuidedMode,
    /// Some backends re-emit the reasoning opener even though the prompt already
    /// opened the channel. Consume exactly one such echo instead of leaking it.
    accept_redundant_reasoning_start: bool,
    /// The one guided JSON payload has been emitted. Later bytes are ordinary
    /// visible/reasoning output and control markup, never a second payload.
    payload_emitted: bool,
    /// Visible post-payload text has started. Structural whitespace immediately
    /// after JSON may be discarded, but whitespace after visible text is content.
    post_payload_text_started: bool,
    /// The single owner of JSON lexical state for the streaming path.
    ///
    /// Built in the shape `tool_choice` selected: envelopes for a required choice,
    /// bare arguments for a named one. Idle unless
    /// [`InvalidGuidedPayloadPolicy::StreamBestEffort`] is in force —
    /// the other two contracts buffer to completion, so under them this never
    /// advances and the completion path below is unchanged.
    cursor: GuidedJsonCursor,
    /// Forward-only scanner for response-prefilled prose before a guided payload.
    response_prefill_probe: ResponsePrefillProbe,
    /// Reject keeps classified literal prose out of the JSON probe without
    /// publishing it until a later guided payload validates.
    response_prefill_prose: String,
    /// Whitespace after already-emitted response prose remains visible; leading
    /// whitespace before any prose is structural framing for the guided payload.
    response_prefill_text_emitted: bool,
    /// A stripped response wrapper may be followed by framing whitespace in a
    /// later chunk. Keep that whitespace structural until visible prose resumes.
    response_prefill_after_marker: bool,
    input: String,
    input_previous: Option<char>,
    json: String,
}

#[derive(Default)]
struct GuidedAppendCursor {
    len: usize,
    start: Option<usize>,
}

/// Prefix recovery cannot decide ownership until a native header terminates or
/// a payload/competing marker proves it cannot terminate. All family hooks and
/// channel states use this decision before discarding any part of an invocation.
#[derive(Default)]
#[cfg_attr(test, derive(Clone, Debug, PartialEq, Eq))]
struct GuidedNativeHeader {
    scanned: usize,
    start: Option<usize>,
    native: Option<bool>,
    body_channel_checked: bool,
    holdback_len: usize,
    body_scanned: usize,
    body_content: Option<bool>,
    body_is_markup: bool,
    body_end: Option<usize>,
    body_competitors: Vec<String>,
    body_pending: bool,
    trailing_whitespace_pending: bool,
    body_json_aware: bool,
    body_json_string: bool,
    body_json_escape: bool,
}

impl GuidedNativeHeader {
    fn append(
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

    fn begin_body(&mut self, competing: &[&str], json_body: bool) {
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

    fn waits_for_following_content(&mut self, candidate: &str, end: usize, flush: bool) -> bool {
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

    fn body_end(&mut self, candidate: &str, invoke_end: &str, flush: bool) -> Option<usize> {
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
    fn append<'a>(&mut self, candidate: &'a str, start: usize) -> Option<&'a str> {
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

    fn replace<'a>(&mut self, candidate: &'a str, start: usize) -> &'a str {
        self.len = candidate.len();
        self.start = Some(start);
        count_guided_append_replacement();
        candidate
    }

    fn reset(&mut self) {
        self.len = 0;
        self.start = None;
    }

    fn discard_prefix(&mut self, prefix_len: usize) {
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

fn count_guided_append_replacement() {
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

enum ResponsePayloadSearch {
    Payload(Range<usize>),
    ProsePrefix(usize),
    Pending,
}

/// Tracks complete JSON values in response-prefilled prose without reparsing the
/// accumulated response on every streamed chunk.
#[derive(Debug, Default)]
struct ResponsePrefillProbe {
    scan_at: usize,
    candidates: Vec<(usize, char)>,
    cursor_candidate_start: Option<usize>,
    // A candidate's valid prefix must reach the payload cursor before resync
    // discards it; otherwise commitment depends on the chunk boundary.
    valid_prefix_end: usize,
    invalid_prefix_yielded: bool,
    discard_after_yield: bool,
    candidate_after_yield: Option<(usize, char)>,
    json: JsonPrefixState,
    scan_steps: usize,
}

impl ResponsePrefillProbe {
    fn reset(&mut self) {
        *self = Self::default();
    }

    /// Returns each lexically complete root object or array in forward order.
    fn next_complete_value(&mut self, input: &str) -> Option<Range<usize>> {
        self.next_value(input, false)
    }

    fn next_value(&mut self, input: &str, yield_invalid_prefix: bool) -> Option<Range<usize>> {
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
    fn safe_prefix_len(&self, input: &str) -> usize {
        self.candidates
            .first()
            .map_or(input.len(), |(start, _)| *start)
    }

    /// Drop an emitted prefix while keeping lexical state relative to the retained tail.
    fn discard_prefix(&mut self, prefix_len: usize) {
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
fn prefix_header_end(haystack: &str, at: usize, limit: Option<usize>, competing: &[&str]) -> usize {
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

fn control_marker_at(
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
fn is_prefix_form(marker: &str) -> bool {
    marker.ends_with('=') || marker.ends_with("=\"")
}

/// Length of `marker` when it owns syntax at the exact byte `at`.
/// All guided syntax consumers use this owner so prefix-form completeness and
/// its bounded terminator rule cannot differ between leading, reasoning, and
/// post-payload paths.
fn control_marker_len_at(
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
fn guided_pending_suffix_len<F>(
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
fn guided_holdback_len(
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
fn guided_holdback_len_for_grammar(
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
fn json_payload_started(buf: &str) -> bool {
    matches!(buf.trim_start().as_bytes().first(), Some(b'{') | Some(b'['))
}

/// First opening brace/bracket whose suffix is valid JSON so far.
///
/// Response-prefilled output may quote brackets as ordinary prose before the
/// guided payload. A syntactically invalid candidate such as `[docs]` remains
/// visible text; an incomplete valid prefix remains buffered until its payload
/// finishes streaming.
fn json_payload_kind(payload: &str) -> &'static str {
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
fn guided_payload_syntax_boundary(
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
    fn select_prefilled_tool(&mut self, name: String) {
        if self.named_tool.is_none() {
            self.restore_named_tool(Some(name));
        }
    }

    fn restore_named_tool(&mut self, name: Option<String>) {
        self.cursor = match &name {
            Some(name) => GuidedJsonCursor::named(name.clone()),
            None => GuidedJsonCursor::new(),
        };
        self.named_tool = name;
    }

    fn new(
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
            input_previous: None,
            json: String::new(),
        }
    }

    fn mode_for(starting_state: UnifiedParserStartingState) -> GuidedMode {
        match starting_state {
            UnifiedParserStartingState::None => GuidedMode::OutsideReasoning,
            UnifiedParserStartingState::Reasoning => GuidedMode::Reasoning,
            UnifiedParserStartingState::Response => GuidedMode::OutsideReasoning,
        }
    }

    fn push_into(&mut self, chunk: &str, output: &mut UnifiedParserOutput) -> Result<()> {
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

    fn push_visible_text(&mut self, output: &mut Vec<UnifiedParserEvent>, text: &str) {
        if self.content_routed {
            self.content_json.advance(text);
        }
        push_run(output, Kind::Text, &self.reasoning.strip_text(text));
    }

    fn classify_visible_prose(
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

    fn push_response_prose(&mut self, output: &mut Vec<UnifiedParserEvent>, text: &str) {
        self.prose
            .consume_recovery(text, self.grammar.invoke_start_for(text));
        if self.response_prefill_text_emitted || !text.trim().is_empty() {
            self.push_visible_text(output, text);
            self.response_prefill_text_emitted = true;
        }
    }

    /// The ONE route for guided reasoning body text.
    fn push_reasoning_text(&mut self, output: &mut Vec<UnifiedParserEvent>, text: &str) {
        let text = match self.reasoning_filter.as_mut() {
            Some(filter) => filter.push(text),
            None => text.to_string(),
        };
        push_run(output, Kind::Reasoning, &text);
    }

    /// Close a guided reasoning span and flush any possible reserved-marker prefix.
    fn finish_reasoning_text(&mut self, output: &mut Vec<UnifiedParserEvent>, text: &str) {
        let text = match self.reasoning_filter.as_mut() {
            Some(filter) => filter.finish(text),
            None => text.to_string(),
        };
        push_run(output, Kind::Reasoning, &text);
    }

    fn is_guided_payload(&self, payload: &str) -> bool {
        match self.named_tool {
            Some(_) => parsed_json_object(payload).is_some(),
            None => parse_required_guided_calls(payload).is_some_and(|calls| !calls.is_empty()),
        }
    }

    fn native_envelope_owns_json_prefix(&mut self) -> bool {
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

    fn finish(&mut self) -> Result<Vec<UnifiedParserEvent>> {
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

    fn reset(&mut self, starting_state: UnifiedParserStartingState) -> String {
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
    fn emit_completed_json(&mut self) -> Result<Vec<UnifiedParserEvent>> {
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
    fn redundant_opener_state(&self) -> GuidedChannelState {
        GuidedChannelState {
            scope: GuidedTurnScope::Unrouted,
            content_routed: false,
            content_json: JsonBodyState::default(),
        }
    }

    fn opener_len_at(&self, at: usize, flush: bool) -> Option<usize> {
        self.reasoning
            .open_len_at(&self.input, at, flush, self.redundant_opener_state())
    }

    fn start_label(&self) -> Option<(&str, &str)> {
        self.reasoning.start_label()
    }

    /// What the family's header hooks need to know about the run so far.
    ///
    /// Derived, never stored: an open thought outranks having been routed, because a
    /// bare header inside one is the recovery boundary rather than a quote.
    fn channel_state(&self) -> GuidedChannelState {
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
    fn recovery_boundary(&self, at: usize, len: usize) -> (usize, usize) {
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
    fn answer_only(&self) -> bool {
        self.payload_emitted || self.content_routed
    }

    /// Guided Responses need the same commentary/final boundaries as native parsing.
    fn note_message_boundary(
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
        let close = self.reasoning.find_close(&self.input, true, state) == Some((at, len))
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
    fn note_content_transition(&mut self, at: usize, len: usize) {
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
        } else if self
            .reasoning
            .find_close(&self.input, true, state)
            .is_some_and(|hit| hit == (at, len))
        {
            self.content_routed = false;
        }
    }

    fn note_consumed(&mut self, at: usize, len: usize) {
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

    fn invoke_end_append(&mut self, candidate: &str, start: usize, flush: bool) -> Option<usize> {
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

    fn invoke_prefix_append(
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

    fn guided_prefix_append(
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

    fn reset_invoke_candidate(&mut self) {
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
    fn reset_invoke_candidate_if_input_empty(&mut self) {
        if self.input.is_empty() {
            self.reset_invoke_candidate();
        }
    }

    fn reset_guided_prefix_candidate(&mut self) {
        if let Some(prefix) = self.guided_prefix.as_mut() {
            prefix.reset();
        }
        self.guided_prefix_candidate.reset();
    }

    fn consume_input_prefix(&mut self, bytes: usize) {
        let previous = self.input[..bytes].chars().next_back();
        self.discard_invoke_candidate_prefix(bytes, previous);
        self.input.drain(..bytes);
    }

    fn discard_invoke_candidate_prefix(&mut self, prefix_len: usize, previous: Option<char>) {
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
    fn invoke_holdback_len(&self, text: &str) -> usize {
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

    fn invoke_holdback_start(&self, text: &str) -> Option<usize> {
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

    fn response_control_before_json(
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

    fn consume_response_control(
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

    fn response_prefix_holdback(&self, text: &str, flush: bool) -> usize {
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
    fn leads_into_payload(&mut self, from: usize, flush: bool) -> Option<bool> {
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

    fn control_marker_at(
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
    fn drain(&mut self, flush: bool) -> Vec<UnifiedParserEvent> {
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
                        .then(|| {
                            self.reasoning
                                .find_open(&self.input, flush, self.channel_state())
                        })
                        .flatten()
                        .filter(|(at, _)| unowned(*at));
                    // Position only: an opener still waiting on its label or its
                    // recipient is not YET an opener, but it already proves the
                    // bytes ahead of it are visible text rather than payload.
                    let open_at = scan_reasoning
                        .then(|| {
                            self.reasoning
                                .find_open(&self.input, true, self.channel_state())
                        })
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
                                .then(|| {
                                    self.reasoning.find_close(
                                        &self.input,
                                        flush,
                                        self.channel_state(),
                                    )
                                })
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
                        .reasoning
                        .find_close(&self.input, flush, self.channel_state())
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
                        .reasoning
                        .find_open(&self.input, flush, self.channel_state())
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
                    let owned_len = self
                        .invoke_candidate
                        .len
                        .max(self.native_header.holdback_len);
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
    fn finish_streamed_remainder(&mut self) -> Vec<UnifiedParserEvent> {
        let payload = self.json.trim().to_string();
        let mut out = Vec::new();

        // Named argument fragments are already on the wire, without completion.
        if self.named_tool.is_some() {
            return self.settle_streamed_named();
        }

        let Some(elements) = parse_required_guided_elements(&payload) else {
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
    fn settle_streamed_named(&self) -> Vec<UnifiedParserEvent> {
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

    fn response_native_body(&self, input: &str, candidate_start: usize) -> Option<(usize, usize)> {
        let boundary = self.invoke_boundary.as_ref()?;
        let (at, _) = self.grammar.find_invoke_start(input)?;
        if at >= candidate_start {
            return None;
        }
        let body = boundary.guided_native_body_start(input, at)?;
        Some((at, body))
    }

    fn native_owns_response_value(&mut self, input: &str, candidate_start: usize) -> bool {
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
    fn response_payload(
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

    fn stream_response_candidate(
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
    fn emit_incremental(&mut self, output: &mut Vec<UnifiedParserEvent>) {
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
    fn finish_json(&mut self) -> Result<Vec<UnifiedParserEvent>> {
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
            None => parse_required_guided_calls(payload),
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
struct GuidedCall {
    name: String,
    arguments: String,
}

/// One element of a required payload: the call it judges to (`None` when the
/// element is not a legal call), paired with that element's raw bytes for recovery.
struct GuidedElement {
    call: Option<GuidedCall>,
    raw: String,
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
fn warn_if_named_payload_looks_like_an_envelope(named_tool: &str, obj: &ParsedValue) {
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
fn convert_guided_call(call: GuidedToolCall) -> Option<GuidedCall> {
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
fn parse_required_guided_calls(payload: &str) -> Option<Vec<GuidedCall>> {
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
fn parse_required_guided_elements(payload: &str) -> Option<Vec<GuidedElement>> {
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

/// How a vendor supplies a parser: given the request's tools, build one parser for
/// one stream.
///
/// A plain `fn` pointer, not a boxed closure, so registering is `const`-friendly and
/// a factory cannot capture per-request state by accident — the per-stream state
/// belongs in the parser the factory returns (`I4`).
pub type UnifiedParserFactory = fn(&[Tool]) -> Result<Box<dyn UnifiedParser>>;

/// Vendor-supplied families, consulted BEFORE the built-in table.
///
/// Checking this first is what makes "implement your own version of a family we
/// already ship" work: registering `qwen3` shadows the built-in `qwen3` for the
/// whole process, and unregistering restores it. An add-only registry would force a
/// vendor who disagrees with one of our families to fork the crate.
static VENDOR_PARSERS: std::sync::LazyLock<
    std::sync::RwLock<std::collections::HashMap<String, UnifiedParserRegistration>>,
> = std::sync::LazyLock::new(|| std::sync::RwLock::new(std::collections::HashMap::new()));

/// Register `factory` for `family`, returning whatever it displaced.
///
/// Returns `Some(previous)` if this replaced an earlier VENDOR registration, and
/// `None` otherwise — including when it shadows a built-in, since the built-in is
/// still there and returns as soon as this registration is removed. Callers that
/// care whether they are shadowing should ask
/// [`builtin_unified_families`] first.
///
/// Factory-only overrides retain selector routing. The host can call
/// [`UnifiedParserRegistration::preserves_special_tokens`] to query the factory.
/// Use [`register_unified_parser_with_descriptor`] for additional integration policy.
///
/// # Startup-only
///
/// Register during startup, BEFORE serving. Every access is guarded by one `RwLock`,
/// and a create linearizes at the moment it reads the table — so the outcome is always
/// SOME well-defined selection, never undefined behaviour or a torn read. What is not
/// guaranteed is ORDERING against an overlapping mutation: the lookup copies the factory
/// and releases the lock before calling it, so a create that read the table first can
/// finish building after a concurrent `unregister` returns. Registering at startup
/// avoids having to reason about that window at all. A parser already constructed keeps
/// what it was built with, so a request in progress never changes implementation
/// mid-stream.
pub fn register_unified_parser(
    family: &str,
    factory: UnifiedParserFactory,
) -> Option<UnifiedParserFactory> {
    let mut descriptor = UnifiedParserDescriptor::new(family);
    if let Some(active) = resolve_unified_parser_pair(Some(family), None) {
        descriptor.compatible_tool_selectors = active.descriptor.compatible_tool_selectors;
        descriptor.legacy_configuration_selectors =
            active.descriptor.legacy_configuration_selectors;
        descriptor.auto_selection = active.descriptor.auto_selection;
        descriptor.auto_without_tool_selectors = active.descriptor.auto_without_tool_selectors;
    }
    register_linked_unified_parser(descriptor, registration::Factory::LegacyLinked(factory))
        .expect("an existing or default descriptor is valid")
        .and_then(|entry| entry.factory.linked())
}

/// Register metadata and factory atomically during startup. Aliases may not steal another family.
pub fn register_unified_parser_with_descriptor(
    descriptor: UnifiedParserDescriptor,
    factory: UnifiedParserFactory,
) -> Result<Option<UnifiedParserRegistration>> {
    register_linked_unified_parser(descriptor, registration::Factory::Linked(factory))
}

fn register_linked_unified_parser(
    mut descriptor: UnifiedParserDescriptor,
    factory: registration::Factory,
) -> Result<Option<UnifiedParserRegistration>> {
    anyhow::ensure!(
        !descriptor.family.is_empty(),
        "parser family must not be empty"
    );
    if let Some(builtin) = builtin_unified_registrations()
        .iter()
        .find(|entry| {
            entry
                .descriptor
                .claims_configured_selector(&descriptor.family)
        })
        .cloned()
    {
        descriptor.family = builtin.descriptor.family;
        descriptor.aliases.extend(builtin.descriptor.aliases);
        descriptor
            .legacy_configuration_selectors
            .extend(builtin.descriptor.legacy_configuration_selectors);
    }
    descriptor.guidance.structural_tag = descriptor.structural_tag_builder.is_some();
    descriptor.guidance.whole_turn = descriptor
        .structural_tag_builder
        .is_some_and(|builder| builder.constrains_every_turn());
    let mut vendors = VENDOR_PARSERS.write().unwrap_or_else(|e| e.into_inner());
    if let Some(previous) = vendors.values().find(|entry| {
        entry
            .descriptor
            .claims_configured_selector(&descriptor.family)
    }) {
        descriptor.family = previous.descriptor.family.clone();
        descriptor
            .aliases
            .extend(previous.descriptor.aliases.clone());
        descriptor.legacy_configuration_selectors.extend(
            previous
                .descriptor
                .legacy_configuration_selectors
                .iter()
                .cloned(),
        );
    }
    descriptor.aliases.sort();
    descriptor.aliases.dedup();
    descriptor.legacy_configuration_selectors.sort();
    descriptor.legacy_configuration_selectors.dedup();
    descriptor.validate()?;
    let builtins = builtin_unified_registrations();
    for name in descriptor.configured_selectors() {
        anyhow::ensure!(!name.is_empty(), "parser alias must not be empty");
        let collision = builtins.iter().chain(vendors.values()).any(|entry| {
            entry.descriptor.family != descriptor.family
                && entry.descriptor.claims_configured_selector(name)
        });
        anyhow::ensure!(
            !collision,
            "parser selector '{name}' belongs to another family"
        );
    }
    let family = descriptor.family.clone();
    Ok(vendors.insert(
        family,
        UnifiedParserRegistration {
            descriptor,
            factory,
            vendor: true,
        },
    ))
}

/// Remove a startup registration through its canonical name or alias.
pub fn unregister_unified_parser(family: &str) -> Option<UnifiedParserFactory> {
    let mut vendors = VENDOR_PARSERS.write().unwrap_or_else(|e| e.into_inner());
    let key = vendors
        .values()
        .find(|entry| entry.descriptor.claims_configured_selector(family))?
        .descriptor
        .family
        .clone();
    vendors
        .remove(&key)
        .and_then(|entry| entry.factory.linked())
}

/// Families currently registered by a vendor, sorted.
pub fn vendor_unified_families() -> Vec<String> {
    let mut names: Vec<_> = VENDOR_PARSERS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .keys()
        .cloned()
        .collect();
    names.sort();
    names
}

/// Snapshot effective registrations without constructing parser state.
pub fn unified_parser_registrations() -> Vec<UnifiedParserRegistration> {
    let vendors = VENDOR_PARSERS.read().unwrap_or_else(|e| e.into_inner());
    let mut entries = builtin_unified_registrations().to_vec();
    entries.retain(|entry| !vendors.contains_key(&entry.descriptor.family));
    entries.extend(vendors.values().cloned());
    entries.sort_by(|a, b| a.descriptor.family.cmp(&b.descriptor.family));
    entries
}

/// Resolve aliases against the same effective factory and metadata snapshot.
pub fn resolve_unified_parser(selector: &str) -> Option<UnifiedParserRegistration> {
    let vendors = VENDOR_PARSERS.read().unwrap_or_else(|e| e.into_inner());
    vendors
        .values()
        .find(|entry| entry.descriptor.accepts(selector))
        .cloned()
        .or_else(|| {
            builtin_unified_registrations()
                .iter()
                .find(|entry| entry.descriptor.accepts(selector))
                .cloned()
        })
}

/// Resolve compatible selectors, preferring the reasoning grammar when it borrows tool syntax.
pub fn resolve_unified_parser_pair(
    tool: Option<&str>,
    reasoning: Option<&str>,
) -> Option<UnifiedParserRegistration> {
    resolve_unified_parser_pair_in(&unified_parser_registrations(), tool, reasoning).cloned()
}

fn configured_selector_family<'a>(
    entries: &'a [UnifiedParserRegistration],
    selector: &str,
) -> Option<&'a str> {
    if let Some(entry) = entries
        .iter()
        .find(|entry| entry.descriptor.accepts(selector))
    {
        return Some(&entry.descriptor.family);
    }
    let mut matches = entries
        .iter()
        .filter(|entry| entry.descriptor.claims_configured_selector(selector));
    let entry = matches.next()?;
    matches.next().is_none().then_some(&entry.descriptor.family)
}

/// Resolve a selector pair using one host-retained effective catalog.
pub fn resolve_unified_parser_pair_in<'a>(
    entries: &'a [UnifiedParserRegistration],
    tool: Option<&str>,
    reasoning: Option<&str>,
) -> Option<&'a UnifiedParserRegistration> {
    let canonical = |selector| configured_selector_family(entries, selector);
    let tool = match tool {
        Some(selector) => Some(canonical(selector)?),
        None => None,
    };
    let reasoning = match reasoning {
        Some(selector) => Some(canonical(selector)?),
        None => None,
    };
    entries.iter().find(|entry| {
        let descriptor = &entry.descriptor;
        match (tool, reasoning) {
            (Some(tool), Some(reasoning)) => {
                descriptor.family == reasoning
                    && (descriptor.family == tool
                        || descriptor
                            .compatible_tool_selectors
                            .iter()
                            .any(|selector| canonical(selector) == Some(tool)))
            }
            (Some(selector), None) | (None, Some(selector)) => descriptor.family == selector,
            (None, None) => false,
        }
    })
}

/// Enforce descriptor-owned restrictions before automatic generation selection.
pub fn validate_auto_unified_pair(tool: Option<&str>, reasoning: Option<&str>) -> Result<()> {
    validate_auto_unified_pair_in(&unified_parser_registrations(), tool, reasoning)
}

/// Validate automatic selection against the same retained catalog as pair resolution.
pub fn validate_auto_unified_pair_in(
    entries: &[UnifiedParserRegistration],
    tool: Option<&str>,
    reasoning: Option<&str>,
) -> Result<()> {
    let tool_family = tool.and_then(|selector| configured_selector_family(entries, selector));
    let reasoning_family =
        reasoning.and_then(|selector| configured_selector_family(entries, selector));
    for entry in entries {
        let descriptor = &entry.descriptor;
        let family = Some(descriptor.family.as_str());
        if descriptor.auto_selection == AutoSelection::RequiresBothSelectors
            && (tool_family == family || reasoning_family == family)
        {
            anyhow::ensure!(
                tool_family == family && reasoning_family == family,
                "family '{}' requires both --dyn-tool-call-parser and --dyn-reasoning-parser to select that family",
                descriptor.family
            );
        }
    }
    Ok(())
}

/// THE built-in registry. One line per family — adding a family is adding a line
/// here and nothing else in this crate.
///
/// It used to be two things that had to agree: a `match` in the constructor and a
/// `REGISTERED_UNIFIED_FAMILIES` const the tests iterate. Adding a family meant
/// editing both, and a family added to one but not the other either failed to
/// construct or silently skipped its coverage. The macro generates both from this
/// single list, so they cannot disagree.
///
/// A family may carry aliases: the conformance corpus calls the Qwen XML grammar
/// `qwen3` while the tool-only registry calls it `qwen3_coder`, and callers should
/// not have to know which name they arrived with.
macro_rules! unified_registry {
    ($($family:literal $(| $alias:literal)* => ($ctor:path, $configure:expr)),+ $(,)?) => {
        /// Built-in native grammar names, including compatibility aliases.
        pub const REGISTERED_UNIFIED_FAMILIES: &[&str] = &[$($family, $($alias,)*)+];

        /// Every built-in selector, excluding vendor registrations.
        pub fn builtin_unified_families() -> &'static [&'static str] {
            REGISTERED_UNIFIED_FAMILIES
        }

        /// Canonical built-in grammar name. Use `resolve_unified_parser` for vendor discovery.
        pub fn canonical_unified_family(family: &str) -> Option<&'static str> {
            match family {
                $($family $(| $alias)* => Some($family),)+
                _ => None,
            }
        }

        pub(crate) fn builtin_unified_registrations() -> &'static [UnifiedParserRegistration] {
            static ENTRIES: std::sync::LazyLock<Vec<UnifiedParserRegistration>> = std::sync::LazyLock::new(|| vec![$(UnifiedParserRegistration {
                descriptor: UnifiedParserDescriptor::builtin($family, &[$($alias),*], $configure),
                factory: registration::Factory::Linked(|tools| Ok($ctor(tools))),
                vendor: false,
            }),+]);
            &ENTRIES
        }

        /// Construct fresh state from the effective startup registration.
        pub fn create_unified_parser_for_family(family: &str, tools: &[Tool]) -> Result<Box<dyn UnifiedParser>> {
            resolve_unified_parser(family)
                .ok_or_else(|| anyhow::anyhow!("no unified parser for family '{family}'. Built-in: {:?}. Vendor-registered: {:?}. To supply your own, call dynamo_parsers_v2::register_unified_parser(\"{family}\", your_factory) before serving.", REGISTERED_UNIFIED_FAMILIES, vendor_unified_families()))?
                .create(tools)
        }
    };
}

unified_registry! {
    "deepseek_v4" | "deepseek-v4" | "deepseekv4" => (deepseek_v4::deepseek_v4_unified, |d| {
        d.reasoning_control = registration::ReasoningControl::DeepSeek;
        d.native_tool_call_marker = Some("<｜DSML｜tool_calls>");
        d.structural_tag_builder = Some(&crate::structural_tag::builders::DEEPSEEK_DSML);
    }),
    "deepseek_v41" => (deepseek_v41::deepseek_v41_unified, |d| {
        d.legacy_backend_completion = true;
        d.reasoning_control = registration::ReasoningControl::DeepSeek;
        d.native_tool_call_marker = Some("<｜DSML｜ calls>");
        d.structural_tag_builder = Some(&crate::structural_tag::builders::DEEPSEEK_DSML_V41);
    }),
    "gemma4" | "gemma-4" => (gemma4::gemma4_unified, |d| {
        d.reasoning_control = registration::ReasoningControl::OptInUnlessToolSelected;
        d.disabled_reasoning_starts_response = true;
        d.prompt_style = prefill::PromptStyle::PartialThought;
        d.reasoning_markers = Some(("<|channel>", "<channel|>"));
        d.marker_free_batch_response = false;
        d.native_tool_call_marker = Some("<|tool_call>");
    }),
    "glm47" | "glm45" => (glm47::glm47_unified, |d| {
        d.unfinished_native_call_start = Some(glm47::unfinished_native_call_start);
        d.native_grammar = NativeGrammar::GlmXml;
        d.reasoning_control = registration::ReasoningControl::AlwaysParse;
        d.prompt_closure = prefill::PromptClosure::ClosedWhenPresent;
        d.native_tool_call_marker = Some("<tool_call>");
        d.structural_tag_builder = Some(&crate::structural_tag::builders::GLM47);
    }),
    "hermes" => (hermes::hermes_unified, |_| {}),
    "qwen3" | "qwen3_coder" => (qwen3::qwen3_unified, |d| {
        d.native_tool_boundary = Some(crate::tool_calling::qwen3_coder::native_tool_boundary);
        d.auto_without_tool_selectors.push("qwen3_coder".into());
        d.native_grammar = NativeGrammar::QwenXml;
        d.native_tool_call_marker = Some("<tool_call>");
        d.auto_selection = AutoSelection::RequiresToolSelector;
        d.structural_tag_builder = Some(&crate::structural_tag::builders::QWEN3_CODER);
    }),
    "nemotron_v3" | "nemotron3" => (qwen3::nemotron_v3_unified, |d| {
        d.native_tool_boundary = Some(crate::tool_calling::qwen3_coder::native_tool_boundary);
        d.native_grammar = NativeGrammar::QwenXml;
        d.native_tool_call_marker = Some("<tool_call>");
        d.implicit_stream_reasoning = true;
        d.disabled_reasoning_starts_response = true;
        d.compatible_tool_selectors.extend(["qwen3", "qwen3_coder"].map(str::to_owned));
        d.auto_selection = AutoSelection::RequiresToolSelector;
        d.structural_tag_builder = Some(&crate::structural_tag::builders::QWEN3_CODER);
    }),
    "minimax_m3" | "minimax-m3" => (minimax_m3::minimax_m3_unified, |d| {
        d.disabled_reasoning_starts_response = true;
        d.prompt_style = prefill::PromptStyle::Marker;
        d.prompt_closure = prefill::PromptClosure::OpenUnlessClosed;
        d.reasoning_markers = Some(("<mm:think>", "</mm:think>"));
        d.native_tool_call_marker = Some(minimax_m3::BLOCK_START);
        d.native_bare_invoke_marker = Some(minimax_m3::FUNCTION_START);
        d.native_call_owns_following_markers = true;
        d.batch_native_call_end = Some(minimax_m3::batch_native_call_end);
        d.structural_tag_builder = Some(&crate::structural_tag::builders::MINIMAX_M3);
    }),
    "muse_glimmer" | "muse" => (muse_glimmer::muse_glimmer_unified, |d| {
        d.legacy_backend_completion = true;
        d.prompt_style = prefill::PromptStyle::RecipientChannels;
        d.reasoning_markers = None;
        d.batch_prefill = BatchPrefill::MarkerPair;
        d.batch_markers = Some(("<|start|>", "<|eom|>"));
        d.marker_free_batch_response = false;
        d.native_tool_call_marker = Some("<atem:invoke");
        d.deprecated_aliases.push("muse".into());
        d.deprecation_note = Some("Muse Spark Open is a different parser: `muse_spark_open`".into());
    }),
    "muse_spark" | "muse_spark_open" => (muse_spark::muse_spark_unified, |d| {
        d.native_response_prefix = Some(|output| (output.trim_start(), "to="));
        d.guidance.forced_tool_choice = ForcedToolGuidance::RequireTagForForced;
        d.guidance.from_reasoning_selector = true;
        d.guidance.owns_reasoning_boundary = true;
        d.preserve_message_phases = true;
        d.reasoning_control = registration::ReasoningControl::AlwaysParse;
        d.reasoning_markers = None;
        d.batch_prefill = BatchPrefill::MarkerPair;
        d.batch_markers = Some(("<|start|>", "<|eom|>"));
        d.marker_free_batch_response = false;
        d.native_tool_call_marker = Some("<atem:invoke");
        d.structural_tag_builder = Some(&crate::structural_tag::builders::MUSE_SPARK);
    }),
    "beam" => (beam::beam_unified, |d| {
        d.guidance.forced_tool_choice = ForcedToolGuidance::Native;
        d.errors_are_fatal = true;
        d.reasoning_mandatory = true;
        d.reasoning_control = registration::ReasoningControl::AlwaysParse;
        d.guidance.argument_framing = Some(ArgumentFraming::SchemaConstrained);
        d.guidance.reject_malformed_calls = true;
        d.guidance.eos_completes_calls = true;
        d.prompt_style = prefill::PromptStyle::WholeTurnChannels;
        d.reasoning_markers = None;
        d.batch_prefill = BatchPrefill::HarmonyChannels;
        d.native_tool_call_marker = Some("<|start|>assistant to=");
        d.auto_selection = AutoSelection::RequiresBothSelectors;
        d.structural_tag_builder = Some(&crate::structural_tag::builders::BEAM);
    }),
    "kimi_k2" | "kimi_k25" => (kimi_k2::kimi_k2_unified, |d| {
        d.guidance.forced_tool_choice = ForcedToolGuidance::PreferTagForForced;
        d.native_tool_call_marker = Some("<|tool_call_begin|>");
        d.structural_tag_builder = Some(&crate::structural_tag::builders::KIMI_K2);
    }),
    "kimi_k3" | "kimi-k3" => (kimi_k3::kimi_k3_unified, |d| {
        d.guidance.forced_tool_choice = ForcedToolGuidance::PreferTagForNamed;
        d.prompt_style = prefill::PromptStyle::NamedChannels;
        d.reasoning_markers = None;
        d.batch_prefill = BatchPrefill::NamedChannels;
        d.native_tool_call_marker = Some("<|open|>call");
        d.structural_tag_builder = Some(&crate::structural_tag::builders::KIMI_K3);
    }),
    "mistral_4" => (mistral::mistral_unified, |d| {
        d.native_response_prefix = Some(|output| (output.trim_start_matches([' ', '\r', '\n', '\t']), "[THINK]"));
        d.reasoning_control = registration::ReasoningControl::AlwaysParse;
        d.reasoning_markers = Some(("[THINK]", "[/THINK]"));
        d.marker_free_batch_response = false;
        let legacy_selector = "mistral";
        d.legacy_configuration_selectors.push(legacy_selector.into());
        d.required_tokens.push(RequiredVocabularyToken {
            token: "[ARGS]".into(),
            tokenizer_description: "Mistral tokenizer v11 or later".into(),
            legacy_parser: Some(legacy_selector.into()),
        });
        d.native_completion_authoritative = true;
        d.discard_native_flush_calls_on_truncation = true;
        d.guidance.mistral_lark = true;
    }),
    "gpt_oss" | "harmony" => (harmony::gpt_oss_unified, |d| {
        d.continuation = true;
        d.token_prompt_prefix = Some(harmony::TOKEN_PROMPT_PREFIX);
        d.guidance.frames_structured_output = true;
        d.reasoning_control = registration::ReasoningControl::AlwaysParse;
        d.prompt_style = prefill::PromptStyle::Harmony;
        d.reasoning_markers = None;
        d.batch_prefill = BatchPrefill::ModelOpensChannels;
        d.token_id_input = true;
        d.structural_tag_builder = Some(&crate::structural_tag::builders::HARMONY);
    }),
}

/// Stderr instrumentation for the unified path under `DYNAMO_PARSERS_DEBUG`.
///
/// The tool-only registry has wrapped its parsers since audit B9 so a host can
/// confirm a Dynamo parser was selected and is parsing. The unified registry did
/// not, so setting the flag and seeing nothing was indistinguishable from the
/// parser never being reached — the exact question the flag is turned on to
/// answer. This mirrors `DebugToolParser`: announce at construction, report the
/// resolved request mode at initialize, and report each batch of updates.
struct DebugUnifiedParser {
    family: String,
    inner: Box<dyn UnifiedParser>,
}

impl DebugUnifiedParser {
    fn wrap(family: impl Into<String>, inner: Box<dyn UnifiedParser>) -> Box<dyn UnifiedParser> {
        if !crate::tool_calling::debug::debug_enabled() {
            return inner;
        }
        let family = family.into();
        crate::tool_calling::debug::emit(format_args!("UNIFIED family={family} created"));
        Box::new(Self { family, inner })
    }

    fn log(&self, method: &str, deltas: &[UnifiedParserEvent]) {
        if deltas.is_empty() {
            return;
        }
        let calls = deltas
            .iter()
            .filter_map(|d| match d {
                UnifiedParserEvent::ToolCall(c) => Some(c.name.as_deref().unwrap_or("…")),
                _ => None,
            })
            .collect::<Vec<_>>();
        crate::tool_calling::debug::emit(format_args!(
            "UNIFIED family={} {} emitted {} delta(s) calls={:?}",
            self.family,
            method,
            deltas.len(),
            calls
        ));
    }
}

struct DebugContinuation {
    family: String,
    inner: Box<dyn UnifiedParserContinuation>,
}

impl UnifiedParserContinuation for DebugContinuation {
    fn fork(&self) -> Result<Box<dyn UnifiedParser>> {
        Ok(Box::new(DebugUnifiedParser {
            family: self.family.clone(),
            inner: self.inner.fork()?,
        }))
    }
}

impl UnifiedParser for DebugUnifiedParser {
    fn continuation(&mut self) -> Result<Option<Box<dyn UnifiedParserContinuation>>> {
        Ok(self.inner.continuation()?.map(|inner| {
            Box::new(DebugContinuation {
                family: self.family.clone(),
                inner,
            }) as Box<dyn UnifiedParserContinuation>
        }))
    }

    fn inspect_reasoning_prefill(&self, rendered: &str) -> Option<ReasoningPrefillState> {
        self.inner.inspect_reasoning_prefill(rendered)
    }

    fn native_tool_completion(&self) -> Option<NativeToolCompletion> {
        self.inner.native_tool_completion()
    }

    fn has_pending_native_tool_call(&self) -> bool {
        self.inner.has_pending_native_tool_call()
    }

    fn preserve_message_phases(&mut self, enabled: bool) {
        self.inner.preserve_message_phases(enabled);
    }

    fn input_capabilities(&self) -> UnifiedParserInputCapabilities {
        self.inner.input_capabilities()
    }

    fn set_tool_call_policy(&mut self, policy: ToolCallPolicy) -> Result<()> {
        self.inner.set_tool_call_policy(policy)
    }

    fn initialize_request(&mut self, init: UnifiedParserInit) -> Result<()> {
        let mode = match &init.tool_output_mode {
            UnifiedToolOutputMode::Native => "native".to_string(),
            UnifiedToolOutputMode::GuidedJson {
                named_tool: Some(n),
            } => {
                format!("guided_json(named={n})")
            }
            UnifiedToolOutputMode::GuidedJson { named_tool: None } => {
                "guided_json(required)".to_string()
            }
        };
        crate::tool_calling::debug::emit(format_args!(
            "UNIFIED family={} initialize prompt_token_ids_len={} starting_state={:?} tool_output_mode={} invalid_guided_payload={:?}",
            self.family,
            init.prompt_token_ids.len(),
            init.starting_state,
            mode,
            init.invalid_guided_payload,
        ));
        self.inner.initialize_request(init)
    }

    /// Logs only what THIS advance committed, so the debug trace still reads one
    /// line per advance even though the caller's buffer may already hold earlier
    /// events.
    fn parse_into(&mut self, delta: &str, output: &mut UnifiedParserOutput) -> Result<()> {
        let mut mine = UnifiedParserOutput::default();
        let r = self.inner.parse_into(delta, &mut mine);
        self.log("push", &mine.events);
        output.append(&mut mine);
        r
    }

    fn parse_token_ids_into(
        &mut self,
        token_ids: &[u32],
        output: &mut UnifiedParserOutput,
    ) -> Result<()> {
        let mut mine = UnifiedParserOutput::default();
        let result = self.inner.parse_token_ids_into(token_ids, &mut mine);
        self.log("push_tokens", &mine.events);
        output.append(&mut mine);
        result
    }

    fn finish(&mut self) -> Result<UnifiedParserOutput> {
        let out = self.inner.finish()?;
        self.log("finish", &out.events);
        Ok(out)
    }

    fn finish_at_eos(&mut self) -> Result<UnifiedParserOutput> {
        let out = self.inner.finish_at_eos()?;
        self.log("finish", &out.events);
        Ok(out)
    }

    fn reset(&mut self) -> String {
        self.inner.reset()
    }

    // Everything below forwards to the wrapped parser. These have trait defaults,
    // so NOT forwarding them would silently swap a family's override for the
    // default the moment debug logging is switched on — the decode would differ
    // between a debug run and the run it is meant to explain. `DebugToolParser`
    // forwards its equivalents for the same reason. No family overrides these
    // today, which is exactly why the gap has to close before one does.

    fn preserve_special_tokens(&self) -> bool {
        self.inner.preserve_special_tokens()
    }

    fn tool_call_id(&self, tool_index: usize) -> Option<&str> {
        self.inner.tool_call_id(tool_index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn rendered_prefill_uses_the_selected_parser_reasoning_markers() {
        use ReasoningPrefillState::{Closed, Open, Unknown};

        for (family, open, close) in [
            ("glm47", "<think>", "</think>"),
            ("qwen3_coder", "<think>", "</think>"),
            ("nemotron3", "<think>", "</think>"),
            ("mistral_4", "[THINK]", "[/THINK]"),
            ("gemma4", "<|channel>thought\n", "<channel|>"),
        ] {
            let parser = create_unified_parser_for_family(family, &[]).unwrap();
            assert_eq!(
                parser.inspect_reasoning_prefill(open),
                Some(Open),
                "{family}"
            );
            assert_eq!(
                parser.inspect_reasoning_prefill(&format!("{open}{close} ")),
                Some(Closed),
                "{family}",
            );
            assert_eq!(
                parser.inspect_reasoning_prefill("assistant"),
                Some(Unknown),
                "{family}"
            );
        }
        assert_eq!(inspect_reasoning_prefill("beam", "<think>"), None);
    }

    // Corpus requests carry decoded text; capability admission and wrapper
    // forwarding require calls to the token-ID API itself.
    #[test]
    fn token_capabilities_and_rejection_match_through_debug_wrapper() {
        let ids = harmony::encode_harmony("hello").unwrap();
        for family in builtin_unified_families() {
            let supports_tokens = matches!(*family, "gpt_oss" | "harmony");
            let mut reference = create_unified_parser_for_family(family, &[]).unwrap();
            reference.initialize(&[]).unwrap();
            let expected = reference.parse_complete("hello").unwrap();
            for wrapped in [false, true] {
                let inner = create_unified_parser_for_family(family, &[]).unwrap();
                let mut parser: Box<dyn UnifiedParser> = if wrapped {
                    Box::new(DebugUnifiedParser {
                        family: family.to_string(),
                        inner,
                    })
                } else {
                    inner
                };
                assert_eq!(
                    parser.input_capabilities(),
                    UnifiedParserInputCapabilities {
                        text: true,
                        token_ids: supports_tokens,
                    },
                    "{family} wrapped={wrapped}"
                );
                assert_eq!(
                    parser.preserve_special_tokens(),
                    reference.preserve_special_tokens()
                );
                parser.initialize(&[]).unwrap();
                let mut out = UnifiedParserOutput::default();
                let result = parser.parse_token_ids_into(&ids, &mut out);
                if supports_tokens {
                    result.unwrap();
                } else {
                    assert!(
                        result
                            .unwrap_err()
                            .to_string()
                            .contains("does not support token-id ingestion")
                    );
                    assert!(out.events.is_empty());
                    parser.initialize(&[]).unwrap();
                    parser.parse_into("hello", &mut out).unwrap();
                }
                out.append(&mut parser.finish().unwrap());
                assert_eq!(out.assembled(), expected, "{family} wrapped={wrapped}");
                parser.reset();
                parser.initialize(&[]).unwrap();
                assert_eq!(parser.parse_complete("hello").unwrap(), expected);
            }
        }
    }

    #[test]
    fn guided_native_body_cursor_waits_for_marker_holdback() {
        let prefix = "<invoke>";
        let body_start = "<message>";
        let invoke_end = "<handoff>";
        let candidate = format!("{prefix}{body_start}{{");
        let body_at = prefix.len() + body_start.len();
        let mut header = GuidedNativeHeader::default();

        assert_eq!(
            header.append(&candidate, prefix, 0, Some(body_start)),
            Some(true)
        );
        header.begin_body(&[body_start], true);
        assert_eq!(header.body_scanned, body_at);
        assert_eq!(header.body_end(&candidate, invoke_end, false), None);
        assert_eq!(header.body_scanned, body_at);
    }

    fn competing_observation(
        parser: &mut dyn UnifiedParser,
        init: &UnifiedParserInit,
        chunks: &[&str],
    ) -> (Vec<UnifiedEvent>, Vec<String>, Vec<usize>) {
        parser.reset();
        parser.initialize_request(init.clone()).unwrap();
        let mut out = UnifiedParserOutput::default();
        let mut errors = Vec::new();
        for chunk in chunks {
            if let Err(error) = parser.parse_into(chunk, &mut out) {
                errors.push(error.to_string());
                break;
            }
        }
        match parser.finish() {
            Ok(mut tail) => out.append(&mut tail),
            Err(error) => errors.push(error.to_string()),
        }
        let completed = out
            .events
            .iter()
            .filter_map(|event| match event {
                UnifiedParserEvent::ToolCall(delta) if delta.complete => Some(delta.tool_index),
                _ => None,
            })
            .collect();
        (out.assembled(), errors, completed)
    }

    #[test]
    fn guided_competing_marker_property_matrix() {
        let mut failures = 0;
        let mut examples = Vec::new();
        for (family, open, header, close, thought, end, parameter) in [
            (
                "qwen3",
                "<function=",
                "f>",
                "</function>",
                "<think>",
                "</think>",
                "<parameter=x>",
            ),
            (
                "muse_glimmer",
                "<atem:invoke name=\"",
                "f\">",
                "</atem:invoke>",
                "<|start|>assistant to=self<|message|>",
                "<|eom|>",
                "<atem:parameter name=\"x\">",
            ),
            (
                "deepseek_v4",
                "<｜DSML｜invoke name=\"",
                "f\">",
                "</｜DSML｜invoke>",
                "<think>",
                "</think>",
                "<｜DSML｜parameter name=\"x\" string=\"true\">",
            ),
            (
                "deepseek_v41",
                "<｜DSML｜ invoke name=\"",
                "f\">",
                "</｜DSML｜ invoke>",
                "<think>",
                "</think>",
                "<｜DSML｜ parameter name=\"x\" string=\"true\">",
            ),
            (
                "gemma4",
                "call:",
                "f{",
                "<tool_call|>",
                "<|channel>thought\n",
                "<channel|>",
                "x:",
            ),
            (
                "kimi_k2",
                "<|tool_call_begin|>",
                "functions.f:0<|tool_call_argument_begin|>",
                "<|tool_call_end|>",
                "<think>",
                "</think>",
                "{\"x\":\"",
            ),
            (
                "kimi_k3",
                "<|open|>call tool=\"",
                "f\" index=\"0\"<|sep|>",
                "<|close|>call<|sep|>",
                "<|open|>think<|sep|>",
                "<|close|>think<|sep|>",
                "<|open|>argument key=\"x\" type=\"string\"<|sep|>",
            ),
        ] {
            let mut parser = create_unified_parser_for_family(family, &[]).unwrap();
            let mut checks = 0;
            let before_failures = failures;
            for head in [
                open.to_string(),
                format!("{open}{header}"),
                format!("{open}f\""),
            ] {
                for body in [
                    String::new(),
                    "é🙂".into(),
                    "{".into(),
                    "[".into(),
                    format!("{parameter}x"),
                    format!("{thought}x"),
                    format!("{thought}{thought}x"),
                    end.into(),
                    thought[..thought.len() - 1].into(),
                ] {
                    for tail in ["", close, end] {
                        for state in [
                            UnifiedParserStartingState::None,
                            UnifiedParserStartingState::Reasoning,
                            UnifiedParserStartingState::Response,
                        ] {
                            for policy in [
                                InvalidGuidedPayloadPolicy::RecoverAsText,
                                InvalidGuidedPayloadPolicy::Reject,
                                InvalidGuidedPayloadPolicy::StreamBestEffort,
                            ] {
                                for mode in [
                                    UnifiedToolOutputMode::Native,
                                    UnifiedToolOutputMode::GuidedJson { named_tool: None },
                                    UnifiedToolOutputMode::GuidedJson {
                                        named_tool: Some("f".into()),
                                    },
                                ] {
                                    let named = matches!(
                                        &mode,
                                        UnifiedToolOutputMode::GuidedJson {
                                            named_tool: Some(_)
                                        }
                                    );
                                    let payload = if named {
                                        r#"{"x":"ok"}"#
                                    } else {
                                        r#"[{"name":"f","arguments":{"x":"ok"}}]"#
                                    };
                                    let input = format!("{head}{body}{tail}{payload}");
                                    let init = UnifiedParserInit {
                                        starting_state: state,
                                        tool_output_mode: mode.clone(),
                                        invalid_guided_payload: policy,
                                        ..Default::default()
                                    };
                                    let whole =
                                        competing_observation(parser.as_mut(), &init, &[&input]);
                                    for (at, _) in input.char_indices() {
                                        let split = competing_observation(
                                            parser.as_mut(),
                                            &init,
                                            &[&input[..at], &input[at..]],
                                        );
                                        checks += 1;
                                        if split != whole {
                                            failures += 1;
                                            if examples.len() < 30 {
                                                examples.push(format!("{family} {state:?} {policy:?} {mode:?} split={at} input={input:?} whole={whole:?} split={split:?}"));
                                            }
                                        }
                                    }
                                    let chars: Vec<_> = input
                                        .char_indices()
                                        .map(|(at, ch)| &input[at..at + ch.len_utf8()])
                                        .collect();
                                    let scalar =
                                        competing_observation(parser.as_mut(), &init, &chars);
                                    checks += 1;
                                    if scalar != whole {
                                        failures += 1;
                                        if examples.len() < 30 {
                                            examples.push(format!("{family} {state:?} {policy:?} {mode:?} scalar input={input:?} whole={whole:?} scalar={scalar:?}"));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            println!(
                "competing matrix {family}: {checks} schedules, {} mismatches",
                failures - before_failures
            );
        }
        assert_eq!(failures, 0, "{}", examples.join("\n"));
    }

    #[test]
    fn guided_competing_channel_regressions_preserve_full_output() {
        for (family, prefix, state, reasoning, text, has_call) in [
            (
                "qwen3",
                "<function=<think>x</function>",
                UnifiedParserStartingState::None,
                "x</function>",
                "",
                false,
            ),
            (
                "muse_glimmer",
                "<atem:invoke name=\"x<|eom|>",
                UnifiedParserStartingState::None,
                "",
                "x",
                true,
            ),
            (
                "deepseek_v4",
                "<｜DSML｜invoke name=\"f\"><think>x</｜DSML｜invoke>",
                UnifiedParserStartingState::Reasoning,
                "f\">x",
                "",
                true,
            ),
            (
                "gemma4",
                "call:<|channel>thought\nx<channel|>",
                UnifiedParserStartingState::Reasoning,
                "call:x",
                "",
                true,
            ),
            (
                "kimi_k2",
                "<|tool_call_begin|>é🙂<|tool_call_end|>",
                UnifiedParserStartingState::Response,
                "",
                "",
                true,
            ),
            (
                "kimi_k2",
                "<|tool_call_begin|><think>x<|tool_call_end|>",
                UnifiedParserStartingState::Response,
                "",
                "",
                true,
            ),
            (
                "kimi_k2",
                "<|tool_call_begin|>f\"</think><|tool_call_end|>",
                UnifiedParserStartingState::Reasoning,
                "f\"",
                "",
                true,
            ),
            (
                "kimi_k2",
                "<|tool_call_begin|>{<|tool_call_end|>",
                UnifiedParserStartingState::Response,
                "",
                "{",
                true,
            ),
            (
                "qwen3",
                "<function={</function>",
                UnifiedParserStartingState::Response,
                "",
                "{</function>",
                true,
            ),
        ] {
            for policy in [
                InvalidGuidedPayloadPolicy::RecoverAsText,
                InvalidGuidedPayloadPolicy::Reject,
                InvalidGuidedPayloadPolicy::StreamBestEffort,
            ] {
                for named in [false, true] {
                    let payload = if named {
                        "{}"
                    } else {
                        r#"[{"name":"f","arguments":{}}]"#
                    };
                    let input = format!("{prefix}{payload}");
                    let mut expected = Vec::new();
                    if !text.is_empty() {
                        expected.push(UnifiedEvent::Text { text: text.into() });
                    }
                    if !reasoning.is_empty() {
                        expected.push(UnifiedEvent::Reasoning {
                            text: if has_call {
                                reasoning.into()
                            } else {
                                format!("{reasoning}{payload}")
                            },
                        });
                    }
                    if has_call {
                        expected.push(UnifiedEvent::ToolCall {
                            name: "f".into(),
                            arguments: serde_json::json!({}),
                        });
                    }
                    let init = UnifiedParserInit {
                        starting_state: state,
                        tool_output_mode: UnifiedToolOutputMode::GuidedJson {
                            named_tool: named.then(|| "f".into()),
                        },
                        invalid_guided_payload: policy,
                        ..Default::default()
                    };
                    let mut schedules: Vec<Vec<&str>> = input
                        .char_indices()
                        .map(|(at, _)| vec![&input[..at], &input[at..]])
                        .collect();
                    schedules.push(vec![&input]);
                    schedules.push(
                        input
                            .char_indices()
                            .map(|(at, ch)| &input[at..at + ch.len_utf8()])
                            .collect(),
                    );
                    let mut plain = create_unified_parser_for_family(family, &[]).unwrap();
                    let mut debug = crate::tool_calling::debug::debug_enabled().then(|| {
                        DebugUnifiedParser::wrap(
                            family,
                            create_unified_parser_for_family(family, &[]).unwrap(),
                        )
                    });
                    for chunks in schedules {
                        let run = |parser: &mut Box<dyn UnifiedParser>| {
                            parser.reset();
                            parser.initialize_request(init.clone()).unwrap();
                            let mut out = UnifiedParserOutput::default();
                            for chunk in &chunks {
                                parser.parse_into(chunk, &mut out).unwrap();
                            }
                            let finish = parser.finish();
                            if !has_call && policy == InvalidGuidedPayloadPolicy::Reject {
                                assert!(finish.unwrap_err().to_string().contains("Missing"));
                            } else {
                                out.append(&mut finish.unwrap());
                            }
                            assert_eq!(
                                out.assembled(),
                                expected,
                                "{family} {policy:?} named={named} chunks={chunks:?}"
                            );
                            assert_eq!(out.events.iter().filter(|e| matches!(e, UnifiedParserEvent::ToolCall(delta) if delta.complete)).count(), usize::from(has_call));
                            out.events
                        };
                        let plain_events = run(&mut plain);
                        if let Some(debug) = debug.as_mut() {
                            assert_eq!(run(debug), plain_events);
                        }
                    }
                }
            }
        }
    }

    fn assert_guided_envelope_matrix(
        family: &str,
        prefix: &str,
        state: UnifiedParserStartingState,
        before_call: &[UnifiedEvent],
    ) {
        let tools = [Tool {
            name: "get_weather".into(),
            description: None,
            parameters: serde_json::json!({"type":"object","properties":{"city":{"type":"string"}}}),
            strict: None,
        }];
        for policy in [
            InvalidGuidedPayloadPolicy::RecoverAsText,
            InvalidGuidedPayloadPolicy::Reject,
            InvalidGuidedPayloadPolicy::StreamBestEffort,
        ] {
            for named in [false, true] {
                let payload = if named {
                    r#"{"city":"Paris"}"#
                } else {
                    r#"[{"name":"get_weather","arguments":{"city":"Paris"}}]"#
                };
                let input = format!("{prefix}{payload}");
                let init = UnifiedParserInit {
                    starting_state: state,
                    tool_output_mode: UnifiedToolOutputMode::GuidedJson {
                        named_tool: named.then(|| "get_weather".into()),
                    },
                    invalid_guided_payload: policy,
                    ..Default::default()
                };
                let mut want = before_call.to_vec();
                want.push(UnifiedEvent::ToolCall {
                    name: "get_weather".into(),
                    arguments: serde_json::json!({"city":"Paris"}),
                });
                let mut schedules: Vec<Vec<&str>> = input
                    .char_indices()
                    .map(|(at, _)| vec![&input[..at], &input[at..]])
                    .collect();
                schedules.push(vec![&input]);
                schedules.push(
                    input
                        .char_indices()
                        .map(|(at, ch)| &input[at..at + ch.len_utf8()])
                        .collect(),
                );
                let mut plain = create_unified_parser_for_family(family, &tools).unwrap();
                let mut debug = crate::tool_calling::debug::debug_enabled().then(|| {
                    DebugUnifiedParser::wrap(
                        family,
                        create_unified_parser_for_family(family, &tools).unwrap(),
                    )
                });
                for (schedule, chunks) in schedules.iter().enumerate() {
                    let run = |parser: &mut Box<dyn UnifiedParser>| {
                        parser.reset();
                        parser.initialize_request(init.clone()).unwrap();
                        let mut out = UnifiedParserOutput::default();
                        for chunk in chunks {
                            parser.parse_into(chunk, &mut out).unwrap();
                        }
                        assert_eq!(
                            out.assembled(),
                            want,
                            "tool output must be available before EOF: {family} {state:?} {policy:?} named={named} schedule={schedule}"
                        );
                        assert_eq!(out.events.iter().filter(|event| matches!(event, UnifiedParserEvent::ToolCall(delta) if delta.complete)).count(), 1);
                        assert!(parser.finish().unwrap().events.is_empty());
                        assert!(parser.finish().is_err());
                        assert!(
                            parser
                                .parse_into("", &mut UnifiedParserOutput::default())
                                .is_err()
                        );
                        out.events
                    };
                    let plain_events = run(&mut plain);
                    if let Some(debug) = debug.as_mut() {
                        assert_eq!(run(debug), plain_events, "debug wrapper changed deltas");
                    }
                }
            }
        }
    }

    #[test]
    fn kimi_guided_response_uses_the_envelope_owner() {
        for family in ["kimi_k2", "kimi_k3"] {
            assert_guided_envelope_matrix(family, "", UnifiedParserStartingState::Response, &[]);
        }
    }

    #[test]
    fn guided_complete_native_body_is_owned_before_prefix_recovery() {
        for (family, prefix) in [
            (
                "qwen3",
                "<think>before <function=get_weather><parameter=city>Paris</parameter></function> after</think>",
            ),
            (
                "muse_glimmer",
                "<|start|>assistant to=self<|message|>before <atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Paris</atem:parameter></atem:invoke> after<|eom|>",
            ),
            (
                "deepseek_v41",
                "<think>before <｜DSML｜ invoke name=\"get_weather\"><｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter></｜DSML｜ invoke> after</think>",
            ),
            (
                "deepseek_v4",
                "<think>before <｜DSML｜invoke name=\"get_weather\"><｜DSML｜parameter name=\"city\" string=\"true\">Paris</｜DSML｜parameter></｜DSML｜invoke> after</think>",
            ),
            (
                "kimi_k2",
                "<think>before <|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"city\":\"Paris\"}<|tool_call_end|> after</think>",
            ),
            (
                "kimi_k3",
                "<|open|>think<|sep|>before <|open|>call tool=\"get_weather\" index=\"0\"<|sep|><|open|>argument key=\"city\" type=\"string\"<|sep|>Paris<|close|>argument<|sep|><|close|>call<|sep|> after<|close|>think<|sep|>",
            ),
            (
                "gemma4",
                "<|channel>thought\nbefore call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|> after<channel|>",
            ),
        ] {
            // The native body must not substitute for the guided call.
            let prefix = prefix.replace("Paris", "Rome");
            let quoted_markers = match family {
                "muse_glimmer" => "to=self<|message|>quoted<|eom|>",
                "kimi_k3" => "<|open|>think<|sep|>quoted<|close|>think<|sep|>",
                "gemma4" => "<|channel>thought\nquoted<channel|>",
                _ => "<think>quoted</think>",
            };
            for state in [
                UnifiedParserStartingState::None,
                UnifiedParserStartingState::Reasoning,
            ] {
                assert_guided_envelope_matrix(
                    family,
                    &prefix,
                    state,
                    &[UnifiedEvent::Reasoning {
                        text: "before  after".into(),
                    }],
                );
                assert_guided_envelope_matrix(
                    family,
                    &prefix.replace("Rome", quoted_markers),
                    state,
                    &[UnifiedEvent::Reasoning {
                        text: "before  after".into(),
                    }],
                );
                let unicode = prefix.replace("before ", "前é ").replace(" after", " 後🙂");
                assert_guided_envelope_matrix(
                    family,
                    &unicode,
                    state,
                    &[UnifiedEvent::Reasoning {
                        text: "前é  後🙂".into(),
                    }],
                );
            }
        }
    }

    #[test]
    fn guided_native_response_prefix_whitespace_is_split_invariant() {
        for (family, native) in [
            (
                "glm47",
                "<tool_call>f<arg_key>x</arg_key><arg_value>{\"city\":\"Rome\"}</arg_value></tool_call>",
            ),
            (
                "deepseek_v4",
                "<｜DSML｜invoke name=\"f\"><｜DSML｜parameter name=\"x\" string=\"false\">{\"city\":\"Rome\"}</｜DSML｜parameter></｜DSML｜invoke>",
            ),
            (
                "deepseek_v41",
                "<｜DSML｜ invoke name=\"f\"><｜DSML｜ parameter name=\"x\" string=\"false\">{\"city\":\"Rome\"}</｜DSML｜ parameter></｜DSML｜ invoke>",
            ),
            (
                "qwen3",
                "<function=f><parameter=x>{\"city\":\"Rome\"}</parameter></function>",
            ),
            (
                "muse_glimmer",
                "<atem:invoke name=\"f\"><atem:parameter name=\"x\">{\"city\":\"Rome\"}</atem:parameter></atem:invoke>",
            ),
        ] {
            for whitespace in [" ", "\n\t ", "\u{2003}"] {
                let prefix = format!("{native}{whitespace}ok then ");
                assert_guided_envelope_matrix(
                    family,
                    &prefix,
                    UnifiedParserStartingState::Response,
                    &[UnifiedEvent::Text {
                        text: "ok then ".into(),
                    }],
                );
            }
        }
    }

    #[test]
    fn guided_pending_response_headers_preserve_state_counterfactual() {
        for (family, prefix, visible, prose, thought) in [
            (
                "deepseek_v41",
                "I mean <think>self literal</think><｜DSML｜ invoke name=\"",
                "I mean <think>self literal</think>",
                "I mean ",
                "self literal",
            ),
            (
                "muse_glimmer",
                "I mean to=self<|message|>literal<|eom|><atem:invoke name=\"</atem:invoke>",
                "I mean to=selfliteral",
                "I mean",
                "literal",
            ),
        ] {
            assert_guided_envelope_matrix(
                family,
                prefix,
                UnifiedParserStartingState::Response,
                &[UnifiedEvent::Text {
                    text: visible.into(),
                }],
            );
            assert_guided_envelope_matrix(
                family,
                prefix,
                UnifiedParserStartingState::None,
                &[
                    UnifiedEvent::Text { text: prose.into() },
                    UnifiedEvent::Reasoning {
                        text: thought.into(),
                    },
                ],
            );
        }
        for (family, prefix) in [
            ("deepseek_v41", "<｜DSML｜ invoke name=\""),
            ("muse_glimmer", "<atem:invoke name=\"</atem:invoke>"),
        ] {
            assert_guided_envelope_matrix(
                family,
                prefix,
                UnifiedParserStartingState::Response,
                &[],
            );
        }
    }

    // The corpus observes events, not how often a retained native body is scanned.
    #[test]
    fn guided_native_body_scans_only_new_bytes() {
        for (family, open, close) in [
            (
                "qwen3",
                "<function=f><parameter=x>",
                "</parameter></function>",
            ),
            (
                "muse_glimmer",
                "<atem:invoke name=\"f\"><atem:parameter name=\"x\">",
                "</atem:parameter></atem:invoke>",
            ),
        ] {
            for state in [
                UnifiedParserStartingState::None,
                UnifiedParserStartingState::Reasoning,
                UnifiedParserStartingState::Response,
            ] {
                for policy in [
                    InvalidGuidedPayloadPolicy::Reject,
                    InvalidGuidedPayloadPolicy::RecoverAsText,
                    InvalidGuidedPayloadPolicy::StreamBestEffort,
                ] {
                    let mut previous_work = 0;
                    for repeats in [256, 512] {
                        let body = "é🙂<par{value}".repeat(repeats);
                        let whitespace = " ".repeat(repeats);
                        let input = format!(
                            "{open}{body}{close}{whitespace}[{{\"name\":\"f\",\"arguments\":{{\"x\":\"ok\"}}}}]"
                        );
                        let init = UnifiedParserInit {
                            starting_state: state,
                            tool_output_mode: UnifiedToolOutputMode::GuidedJson {
                                named_tool: None,
                            },
                            invalid_guided_payload: policy,
                            ..Default::default()
                        };
                        let mut whole = create_unified_parser_for_family(family, &[]).unwrap();
                        whole.initialize_request(init.clone()).unwrap();
                        let want = whole.parse_complete(&input).unwrap_or_else(|error| {
                            panic!("{family} {state:?} whole input: {error}")
                        });
                        assert_eq!(
                            want,
                            vec![UnifiedEvent::ToolCall {
                                name: "f".into(),
                                arguments: serde_json::json!({"x":"ok"})
                            }]
                        );
                        let mut streamed = create_unified_parser_for_family(family, &[]).unwrap();
                        streamed.initialize_request(init).unwrap();
                        reset_guided_prefix_examined_bytes();
                        let mut events = Vec::new();
                        for character in input.chars() {
                            events.extend(streamed.push(&character.to_string()).unwrap());
                        }
                        events.extend(streamed.finish().unwrap().events);
                        assert_eq!(assemble(&events), want, "{family} {state:?}");
                        let work = guided_prefix_examined_bytes();
                        println!(
                            "{family} {state:?} {policy:?}: {work} examined bytes for {} input bytes (body {})",
                            input.len(),
                            body.len()
                        );
                        assert!(work >= body.len(), "native-body bytes were not measured");
                        assert!(
                            work < input.len() * 200,
                            "{family} {state:?}: {work} examined bytes for {} input bytes",
                            input.len()
                        );
                        if previous_work > 0 {
                            assert!(
                                work <= previous_work * 2 + 256,
                                "body scan is not linear: {previous_work} -> {work}"
                            );
                        }
                        previous_work = work;
                    }
                }
            }
        }
    }

    #[test]
    fn guided_native_parameter_braces_remain_owned_at_every_split() {
        for (family, prefix) in [
            (
                "qwen3",
                "<function=f><parameter=x>é🙂<par{value}</parameter></function>",
            ),
            (
                "muse_glimmer",
                "<atem:invoke name=\"f\"><atem:parameter name=\"x\">é🙂<par{value}</atem:parameter></atem:invoke>",
            ),
        ] {
            for state in [
                UnifiedParserStartingState::None,
                UnifiedParserStartingState::Reasoning,
                UnifiedParserStartingState::Response,
            ] {
                assert_guided_envelope_matrix(family, prefix, state, &[]);
                for body in [
                    r#"{"city":"Rome"}"#,
                    r#"[{"name":"get_weather","arguments":{"city":"Rome"}}]"#,
                ] {
                    let input = prefix.replace("é🙂<par{value}", body);
                    assert_guided_envelope_matrix(family, &input, state, &[]);
                }
            }
        }
    }

    #[test]
    fn guided_competing_channel_markers_do_not_bypass_native_ownership() {
        for state in [
            UnifiedParserStartingState::None,
            UnifiedParserStartingState::Reasoning,
        ] {
            assert_guided_envelope_matrix(
                "qwen3",
                "<function=<think>reason</think>",
                state,
                &[UnifiedEvent::Reasoning {
                    text: "reason".into(),
                }],
            );
        }
        assert_guided_envelope_matrix(
            "muse_glimmer",
            "<|start|>assistant to=self<|message|>before <atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Rome</atem:parameter></atem:invoke> after<|eom|>",
            UnifiedParserStartingState::Response,
            &[UnifiedEvent::Text {
                text: "assistant to=selfbefore after".into(),
            }],
        );
    }

    #[test]
    fn guided_pending_header_reset_does_not_contaminate_next_request() {
        for (family, prefix) in [
            ("qwen3", "<function=abé"),
            ("qwen3", "<function=f><parameter=x>é🙂<par{value}"),
            ("muse_glimmer", "<atem:invoke name=\"abc"),
            (
                "muse_glimmer",
                "<atem:invoke name=\"f\"><atem:parameter name=\"x\">é🙂<par{value}",
            ),
            ("deepseek_v41", "<｜DSML｜ invoke name=\"abc"),
            ("deepseek_v4", "<｜DSML｜invoke name=\"abc"),
            ("gemma4", "call:abc"),
            ("kimi_k2", "<|tool_call_begin|>functions.abc"),
            ("kimi_k3", "<|open|>call tool=\"abc"),
        ] {
            for state in [
                UnifiedParserStartingState::None,
                UnifiedParserStartingState::Reasoning,
                UnifiedParserStartingState::Response,
            ] {
                let init = UnifiedParserInit {
                    starting_state: state,
                    tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
                    ..Default::default()
                };
                let wrapped_modes = std::iter::once(false)
                    .chain(crate::tool_calling::debug::debug_enabled().then_some(true));
                for wrapped in wrapped_modes {
                    let mut parser = create_unified_parser_for_family(family, &[]).unwrap();
                    if wrapped {
                        parser = DebugUnifiedParser::wrap(family, parser);
                    }
                    parser.initialize_request(init.clone()).unwrap();
                    for ch in prefix.chars() {
                        parser.push(&ch.to_string()).unwrap();
                    }
                    assert!(parser.initialize_request(init.clone()).is_err());
                    parser.reset();
                    parser
                        .initialize_request(UnifiedParserInit::default())
                        .unwrap();
                    assert_eq!(
                        parser.parse_complete("answer").unwrap(),
                        vec![UnifiedEvent::Text {
                            text: "answer".into()
                        }]
                    );
                    parser.reset();
                    parser
                        .initialize_request(UnifiedParserInit {
                            tool_output_mode: UnifiedToolOutputMode::GuidedJson {
                                named_tool: Some("get_weather".into()),
                            },
                            invalid_guided_payload: InvalidGuidedPayloadPolicy::StreamBestEffort,
                            ..Default::default()
                        })
                        .unwrap();
                    assert_eq!(
                        parser.parse_complete(r#"{"city":"Paris"}"#).unwrap(),
                        vec![UnifiedEvent::ToolCall {
                            name: "get_weather".into(),
                            arguments: serde_json::json!({"city":"Paris"})
                        }]
                    );
                }
            }
        }
    }

    // Corpus Init cannot select StreamBestEffort. EOF must apply its provisional
    // commit contract even when native-envelope lookahead delayed the payload.
    #[test]
    fn guided_eof_exposed_named_payload_preserves_provisional_bytes() {
        let payload = r#"{<|close|>think<|sep|>{"x":"ok"}"#;
        let input =
            format!("<|open|>call tool=\"f\" index=\"0\"<|sep|><|close|>call<|sep|>{payload}");
        let init = UnifiedParserInit {
            starting_state: UnifiedParserStartingState::Reasoning,
            tool_output_mode: UnifiedToolOutputMode::GuidedJson {
                named_tool: Some("f".into()),
            },
            invalid_guided_payload: InvalidGuidedPayloadPolicy::StreamBestEffort,
            ..Default::default()
        };
        let mut schedules: Vec<Vec<&str>> = input
            .char_indices()
            .map(|(at, _)| vec![&input[..at], &input[at..]])
            .collect();
        schedules.push(vec![&input]);
        schedules.push(
            input
                .char_indices()
                .map(|(at, ch)| &input[at..at + ch.len_utf8()])
                .collect(),
        );
        let wrapped_modes = std::iter::once(false)
            .chain(crate::tool_calling::debug::debug_enabled().then_some(true));
        for wrapped in wrapped_modes {
            let mut parser = create_unified_parser_for_family("kimi_k3", &[]).unwrap();
            if wrapped {
                parser = DebugUnifiedParser::wrap("kimi_k3", parser);
            }
            for chunks in &schedules {
                parser.reset();
                parser.initialize_request(init.clone()).unwrap();
                let mut out = UnifiedParserOutput::default();
                for chunk in chunks {
                    parser.parse_into(chunk, &mut out).unwrap();
                }
                out.append(&mut parser.finish().unwrap());
                let deltas: Vec<_> = out
                    .events
                    .iter()
                    .filter_map(|event| match event {
                        UnifiedParserEvent::ToolCall(delta) => Some(delta),
                        _ => None,
                    })
                    .collect();
                assert_eq!(
                    deltas
                        .iter()
                        .filter_map(|delta| delta.name.as_deref())
                        .collect::<Vec<_>>(),
                    vec!["f"]
                );
                assert_eq!(
                    deltas
                        .iter()
                        .map(|delta| delta.arguments.as_str())
                        .collect::<String>(),
                    payload
                );
                assert!(
                    deltas
                        .iter()
                        .all(|delta| delta.tool_index == 0 && !delta.complete)
                );
                assert_eq!(
                    out.assembled(),
                    vec![UnifiedEvent::Text {
                        text: r#"{"x":"ok"}"#.into()
                    }]
                );
            }
        }
    }

    // Corpus Init cannot select StreamBestEffort, so this terminal-delta contract
    // needs a Rust regression rather than a generated corpus row.
    #[test]
    fn streamed_named_completion_requires_a_valid_object() {
        for payload in [r#"{"city":"Paris"}"#, r#"{"city":"Par"#] {
            let mut parser = create_unified_parser_for_family("qwen3", &[]).unwrap();
            parser
                .initialize_request(UnifiedParserInit {
                    tool_output_mode: UnifiedToolOutputMode::GuidedJson {
                        named_tool: Some("get_weather".into()),
                    },
                    invalid_guided_payload: InvalidGuidedPayloadPolicy::StreamBestEffort,
                    ..Default::default()
                })
                .unwrap();
            let mut events = parser.push(payload).unwrap();
            assert!(events.iter().any(|event| matches!(event, UnifiedParserEvent::ToolCall(delta) if !delta.arguments.is_empty())));
            events.extend(parser.finish().unwrap().events);
            assert_eq!(events.iter().filter(|event| matches!(event, UnifiedParserEvent::ToolCall(delta) if delta.complete)).count(), usize::from(payload.ends_with('}')));
        }
    }

    fn call(tool_index: usize, name: Option<&str>, arguments: &str) -> UnifiedParserEvent {
        UnifiedParserEvent::ToolCall(ToolCallDelta {
            tool_index,
            name: name.map(str::to_string),
            arguments: arguments.to_string(),
            complete: true,
        })
    }

    fn guided_events_at_every_split(
        family: &str,
        input: &str,
        starting_state: UnifiedParserStartingState,
    ) -> Vec<Vec<UnifiedEvent>> {
        let tools = vec![Tool {
            name: "get_weather".to_string(),
            description: None,
            parameters: serde_json::json!({"type":"object"}),
            strict: None,
        }];
        input
            .char_indices()
            .map(|(split, _)| split)
            .chain(std::iter::once(input.len()))
            .map(|split| {
                let mut parser = create_unified_parser_for_family(family, &tools).unwrap();
                parser
                    .initialize_request(UnifiedParserInit {
                        starting_state,
                        tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
                        invalid_guided_payload: InvalidGuidedPayloadPolicy::RecoverAsText,
                        ..UnifiedParserInit::default()
                    })
                    .unwrap();
                let mut events = parser.push(&input[..split]).unwrap();
                events.extend(parser.push(&input[split..]).unwrap());
                events.extend(parser.finish().unwrap().events);
                assemble(&events)
            })
            .collect()
    }

    #[test]
    fn response_prefill_keeps_literal_reasoning_markers_out_of_guided_json_at_every_split() {
        let payload = r#"[{"name":"get_weather","arguments":{"city":"Paris"}}]"#;
        for prefix in ["I mean <think>self literal</think>", "See [docs] before "] {
            let input = format!("{prefix}{payload}");
            let want = vec![
                UnifiedEvent::Text {
                    text: prefix.to_string(),
                },
                UnifiedEvent::ToolCall {
                    name: "get_weather".to_string(),
                    arguments: serde_json::json!({"city":"Paris"}),
                },
            ];
            for (index, got) in
                guided_events_at_every_split("qwen3", &input, UnifiedParserStartingState::Response)
                    .into_iter()
                    .enumerate()
            {
                assert_eq!(got, want, "qwen3 split {index}: {prefix}");
            }
        }
    }

    #[test]
    fn response_prefill_emits_prose_before_guided_payload_closes() {
        let mut parser = qwen3::qwen3_unified(&[]);
        parser
            .initialize_request(UnifiedParserInit {
                starting_state: UnifiedParserStartingState::Response,
                tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
                invalid_guided_payload: InvalidGuidedPayloadPolicy::RecoverAsText,
                ..UnifiedParserInit::default()
            })
            .unwrap();

        let prose = "The answer begins before the call. ";
        assert_eq!(
            parser.push(prose).unwrap(),
            vec![UnifiedParserEvent::Text(prose.into())],
            "response prose must not wait for a complete guided payload"
        );

        let payload = r#"[{"name":"get_weather","arguments":{"city":"Paris"}}]"#;
        let split = payload.find("Paris").expect("payload shape") + 2;
        assert_eq!(
            parser.push(&payload[..split]).unwrap(),
            Vec::<UnifiedParserEvent>::new(),
            "the incomplete payload must not dispatch a call"
        );
        assert_eq!(
            parser.push(&payload[split..]).unwrap(),
            vec![call(0, Some("get_weather"), r#"{"city":"Paris"}"#)],
            "the call must be emitted by the push that closes its payload"
        );
        assert!(parser.finish().unwrap().events.is_empty());
    }

    #[test]
    fn reject_response_prefill_buffers_prose_until_guided_payload_validates() {
        let mut parser = qwen3::qwen3_unified(&[]);
        parser
            .initialize_request(UnifiedParserInit {
                starting_state: UnifiedParserStartingState::Response,
                tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
                invalid_guided_payload: InvalidGuidedPayloadPolicy::Reject,
                ..UnifiedParserInit::default()
            })
            .unwrap();

        assert!(
            parser.push("ordinary response prose").unwrap().is_empty(),
            "Reject must not commit response prose before payload validation"
        );
        assert!(
            parser
                .push(r#"{"not_a_tool_call":true}"#)
                .unwrap()
                .is_empty(),
            "a complete non-call candidate is still uncommitted until finish"
        );

        let error = parser
            .finish()
            .expect_err("the malformed guided payload must be rejected");
        let typed = error
            .downcast_ref::<InvalidGuidedPayload>()
            .expect("Reject must return the typed guided-payload error");
        assert_eq!(typed.kind, InvalidGuidedPayloadKind::InvalidJson);
    }

    #[test]
    fn response_prefill_skips_valid_json_prose_before_required_calls_at_every_split() {
        let payload = r#"[{"name":"get_weather","arguments":{"city":"Paris"}}]"#;
        let prefix = "{\"message\":\"ordinary JSON prose\",\"items\":[\"cafe\",\"東京\"]} ";
        let input = format!("{prefix}{payload}");
        let want = vec![
            UnifiedEvent::Text {
                text: prefix.to_string(),
            },
            UnifiedEvent::ToolCall {
                name: "get_weather".to_string(),
                arguments: serde_json::json!({"city":"Paris"}),
            },
        ];
        for (index, got) in
            guided_events_at_every_split("qwen3", &input, UnifiedParserStartingState::Response)
                .into_iter()
                .enumerate()
        {
            assert_eq!(got, want, "qwen3 split {index}");
        }
    }

    #[test]
    fn response_prefill_skips_empty_array_before_required_calls_at_every_split() {
        let payload = r#"[{"name":"get_weather","arguments":{"city":"Paris"}}]"#;
        let prefix = "The result list is []. ";
        let input = format!("{prefix}{payload}");
        let want = vec![
            UnifiedEvent::Text {
                text: prefix.to_string(),
            },
            UnifiedEvent::ToolCall {
                name: "get_weather".to_string(),
                arguments: serde_json::json!({"city":"Paris"}),
            },
        ];
        for (index, got) in
            guided_events_at_every_split("qwen3", &input, UnifiedParserStartingState::Response)
                .into_iter()
                .enumerate()
        {
            assert_eq!(got, want, "qwen3 split {index}");
        }
    }

    #[test]
    fn response_prefill_discards_structural_whitespace_before_required_call_at_every_split() {
        let payload = r#"[{"name":"get_weather","arguments":{"city":"Paris"}}]"#;
        for starting_state in [
            UnifiedParserStartingState::None,
            UnifiedParserStartingState::Response,
        ] {
            let input = format!(" \n\t{payload}");
            let want = vec![UnifiedEvent::ToolCall {
                name: "get_weather".to_string(),
                arguments: serde_json::json!({"city":"Paris"}),
            }];
            for (index, got) in guided_events_at_every_split("qwen3", &input, starting_state)
                .into_iter()
                .enumerate()
            {
                assert_eq!(
                    got, want,
                    "split {index}, starting_state {starting_state:?}"
                );
            }
        }
    }

    #[test]
    fn response_prefill_resynchronizes_after_unmatched_bracket_prose_at_every_split() {
        let payload = r#"[{"name":"get_weather","arguments":{"city":"Paris"}}]"#;
        for prefix in ["See { unfinished prose ", "See { mismatched prose ] "] {
            let input = format!("{prefix}{payload}");
            let want = vec![
                UnifiedEvent::Text {
                    text: prefix.to_string(),
                },
                UnifiedEvent::ToolCall {
                    name: "get_weather".to_string(),
                    arguments: serde_json::json!({"city":"Paris"}),
                },
            ];

            for (index, got) in
                guided_events_at_every_split("qwen3", &input, UnifiedParserStartingState::Response)
                    .into_iter()
                    .enumerate()
            {
                assert_eq!(got, want, "qwen3 split {index}: {prefix}");
            }
        }
    }

    #[test]
    fn response_prefill_resynchronizes_after_invalid_json_before_required_call_at_every_split() {
        let payload = r#"[{"name":"get_weather","arguments":{"city":"Paris"}}]"#;
        for prefix in [
            r#"{"note":tru"#,
            r#"{"a""#,
            r#"{"a":x"#,
            r#"{"note":"bad\q"#,
        ] {
            let input = format!("{prefix}{payload}");
            let want = vec![
                UnifiedEvent::Text {
                    text: prefix.to_string(),
                },
                UnifiedEvent::ToolCall {
                    name: "get_weather".to_string(),
                    arguments: serde_json::json!({"city":"Paris"}),
                },
            ];

            for (index, got) in
                guided_events_at_every_split("qwen3", &input, UnifiedParserStartingState::Response)
                    .into_iter()
                    .enumerate()
            {
                assert_eq!(got, want, "qwen3 split {index}: {prefix}");
            }
        }
    }

    #[test]
    fn response_prefill_probe_scans_each_byte_once() {
        let input = r#"{"message":"ordinary JSON prose"} [{"name":"get_weather","arguments":{}}]"#;
        let expected_start = input.find('[').unwrap();
        let mut probe = ResponsePrefillProbe::default();
        let mut candidate = None;
        for end in input.char_indices().map(|(at, ch)| at + ch.len_utf8()) {
            while let Some(found) = probe.next_complete_value(&input[..end]) {
                if parse_required_guided_calls(&input[found.clone()])
                    .is_some_and(|calls| !calls.is_empty())
                {
                    candidate = Some(found);
                }
            }
            assert_eq!(probe.scan_at, end);
        }
        assert_eq!(candidate, Some(expected_start..input.len()));
    }

    #[test]
    fn response_prefill_probe_resynchronizes_malformed_nested_prose_linearly() {
        let malformed = format!("{{a{}", "{{".repeat(4096));
        let payload = r#"[{"name":"get_weather","arguments":{}}]"#;
        let input = format!("{malformed}{payload}");
        let mut probe = ResponsePrefillProbe::default();

        assert_eq!(
            probe.next_complete_value(&input),
            Some(malformed.len()..input.len()),
            "the payload must remain discoverable after malformed nested prose"
        );
        assert_eq!(
            probe.scan_steps,
            input.len(),
            "resynchronization must not rescan the accumulated candidate"
        );
    }

    #[test]
    fn guided_pending_probe_is_bounded_to_the_invoke_suffix() {
        let input = "x".repeat(32 * 1024);
        let probes = Cell::new(0);

        let policy = |_: GuidedPrefixContext<'_>| {
            probes.set(probes.get() + 1);
            GuidedPrefix::NoMatch
        };
        assert_eq!(
            guided_pending_suffix_len(
                &input,
                "call:",
                policy,
                GuidedPrefixContext {
                    text: &input,
                    at: 0,
                    outside_reasoning: true,
                    payload_is_empty: true,
                    preceded_by_response_text: false,
                    followed_by_competing_marker: false,
                },
            ),
            0
        );
        assert!(
            probes.get() <= "call:".len(),
            "guided holdback probed {} offsets for a {}-byte marker",
            probes.get(),
            "call:".len()
        );
    }

    #[test]
    fn guided_payload_boundary_accepts_multibyte_trailing_text() {
        let reasoning = GuidedReasoning::Pair(ReasoningSpec {
            start: "<think>",
            end: "</think>",
            forced_start: false,
            start_label: None,
            preserve_special_tokens: false,
        });

        assert_eq!(
            guided_payload_syntax_boundary(
                "[{\"name\":\"f\",\"arguments\":{}}]é",
                reasoning,
                &[],
                "</function>",
            ),
            None
        );
    }

    #[test]
    fn registered_families_all_create() {
        for family in REGISTERED_UNIFIED_FAMILIES {
            create_unified_parser_for_family(family, &[]).unwrap_or_else(|e| {
                panic!("REGISTERED_UNIFIED_FAMILIES entry '{family}' does not create: {e}")
            });
        }
    }

    #[test]
    fn kimi_k3_hyphen_alias_is_canonical_and_creates() {
        assert_eq!(canonical_unified_family("kimi-k3"), Some("kimi_k3"));
        assert!(create_unified_parser_for_family("kimi-k3", &[]).is_ok());
    }

    #[test]
    fn guided_reset_restores_all_request_scoped_flags() {
        let mut guided = GuidedState::new(
            GuidedReasoning::Pair(ReasoningSpec {
                start: "<think>",
                end: "</think>",
                forced_start: false,
                start_label: None,
                preserve_special_tokens: false,
            }),
            GuidedGrammar {
                control_markers: vec!["<tool_call>".into(), "</tool_call>".into()],
                invoke_start: "<function=".into(),
                invoke_start_alternates: Vec::new(),
                invoke_end: "</function>".into(),
                native_body_start: None,
                invoke_boundary_factory: None,
                guided_prefix_policy: None,
                guided_prefix_factory: None,
            },
            None,
            UnifiedParserStartingState::None,
            InvalidGuidedPayloadPolicy::RecoverAsText,
        );
        assert_eq!(guided.native_header, GuidedNativeHeader::default());
        // Exhaustive construction makes a new field require an explicit lifecycle
        // assertion. The retained candidate is its checkpoint: rebasing prose
        // preserves it, consuming the candidate or resetting the request clears it.
        let checkpoint = GuidedNativeHeader {
            scanned: 13,
            start: Some(0),
            native: Some(true),
            body_channel_checked: true,
            holdback_len: 27,
            body_scanned: 19,
            body_content: Some(true),
            body_is_markup: true,
            body_end: Some(23),
            body_competitors: vec!["</think>".into()],
            body_pending: true,
            trailing_whitespace_pending: true,
            body_json_aware: false,
            body_json_string: false,
            body_json_escape: false,
        };
        guided.native_header = checkpoint.clone();
        guided.invoke_candidate = GuidedAppendCursor {
            len: 3,
            start: Some(1),
        };
        guided.invoke_prefix_candidate = GuidedAppendCursor {
            len: 4,
            start: Some(2),
        };
        guided.guided_prefix_candidate = GuidedAppendCursor {
            len: 5,
            start: Some(3),
        };
        guided.input.push_str("retained candidate");
        guided.reset_invoke_candidate_if_input_empty();
        assert_eq!(guided.native_header, checkpoint);
        assert_eq!(guided.invoke_candidate.start, Some(1));
        assert_eq!(guided.invoke_prefix_candidate.start, Some(2));
        assert_eq!(guided.guided_prefix_candidate.start, Some(3));
        guided.input.clear();
        guided.reset_invoke_candidate_if_input_empty();
        assert_eq!(guided.native_header, GuidedNativeHeader::default());
        assert_eq!(guided.invoke_candidate.start, None);
        assert_eq!(guided.invoke_prefix_candidate.start, None);
        assert_eq!(guided.guided_prefix_candidate.start, None);
        guided.native_header = checkpoint.clone();
        guided.guided_prefix_candidate.start = Some(3);
        guided.reset_invoke_candidate();
        assert_eq!(guided.native_header, GuidedNativeHeader::default());
        assert_eq!(guided.guided_prefix_candidate.start, None);
        guided
            .push_into("</tool_call>", &mut UnifiedParserOutput::default())
            .unwrap();
        assert!(guided.stripped_markup, "fixture did not mutate the flag");
        guided.payload_emitted = true;
        guided.native_header = checkpoint;

        guided.reset(UnifiedParserStartingState::None);

        assert!(!guided.stripped_markup);
        assert!(!guided.payload_emitted);
        assert_eq!(guided.mode, GuidedMode::OutsideReasoning);
        assert!(guided.input.is_empty());
        assert!(guided.json.is_empty());
        assert_eq!(guided.native_header, GuidedNativeHeader::default());
    }

    /// The returning and appending spellings are one implementation, so they
    /// cannot disagree — but only a test says so. Without this, `parse_into`
    /// could be re-implemented later and silently drift from `push`, which is
    /// the divergent-copy failure this crate keeps hitting.
    #[test]
    fn parse_into_and_push_agree_chunk_for_chunk() {
        let chunks = [
            "<think>weigh it</think>ok ",
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n",
            "</function>\n</tool_call>done",
        ];

        let mut pushed = Vec::new();
        let mut a = create_unified_parser_for_family("qwen3", &[]).unwrap();
        for c in chunks {
            pushed.extend(a.push(c).unwrap());
        }
        pushed.extend(a.finish().unwrap().events);

        let mut appended = UnifiedParserOutput::default();
        let mut b = create_unified_parser_for_family("qwen3", &[]).unwrap();
        for c in chunks {
            b.parse_into(c, &mut appended).unwrap();
        }
        appended.append(&mut b.finish().unwrap());

        assert_eq!(
            pushed, appended.events,
            "parse_into must commit exactly what push returns, in the same order"
        );
        assert_eq!(assemble(&pushed), appended.assembled());
        assert!(
            pushed
                .iter()
                .any(|d| matches!(d, UnifiedParserEvent::ToolCall(_))),
            "fixture should produce a call, otherwise this asserts nothing"
        );
    }

    /// The batch path must be able to emit the model's argument bytes, not a
    /// re-serialization of them. Without this, a non-streaming turn rewrites
    /// `{"city": "Tokyo"}` to `{"city":"Tokyo"}` while the streaming path (which
    /// forwards `ToolCallDelta.arguments`) does not — the two disagree on
    /// identical input, which is an `I6`/`I7` break on the batch path alone.
    #[test]
    fn raw_arguments_survive_assembly_verbatim() {
        let spaced = r#"{"city": "Tokyo",  "unit": "c"}"#;
        let deltas = vec![
            UnifiedParserEvent::Text("ok".into()),
            call(0, Some("get_weather"), &spaced[..14]),
            call(0, None, &spaced[14..]),
        ];

        let raw = tool_arguments_raw(&deltas);
        assert_eq!(
            raw.get(&0).map(String::as_str),
            Some(spaced),
            "fragments must rejoin byte-for-byte"
        );

        // The assembled view still parses, so semantic consumers are unchanged.
        let events = assemble(&deltas);
        let UnifiedEvent::ToolCall { arguments, .. } = &events[1] else {
            panic!("expected a tool call at position 1, got {events:?}")
        };
        assert_eq!(arguments["city"], "Tokyo");
        // …and the re-serialization is genuinely lossy, which is why raw is needed.
        assert_ne!(serde_json::to_string(arguments).unwrap(), spaced);
    }

    #[test]
    fn assemble_coalesces_adjacent_same_kind() {
        let out = assemble(&[
            UnifiedParserEvent::Reasoning("think".into()),
            UnifiedParserEvent::Reasoning("ing".into()),
            UnifiedParserEvent::Text("he".into()),
            UnifiedParserEvent::Text("llo".into()),
        ]);
        assert_eq!(
            out,
            vec![
                UnifiedEvent::Reasoning {
                    text: "thinking".into()
                },
                UnifiedEvent::Text {
                    text: "hello".into()
                },
            ]
        );
    }

    #[test]
    fn assemble_does_not_coalesce_across_a_call() {
        // The whole point of the surface: two thoughts separated by a call stay
        // two thoughts, in position.
        let out = assemble(&[
            UnifiedParserEvent::Reasoning("a".into()),
            call(0, Some("f"), r#"{"x":"1"}"#),
            UnifiedParserEvent::Reasoning("b".into()),
        ]);
        assert_eq!(out.len(), 3);
        assert_eq!(out[0], UnifiedEvent::Reasoning { text: "a".into() });
        assert_eq!(out[2], UnifiedEvent::Reasoning { text: "b".into() });
    }

    #[test]
    fn assemble_joins_argument_fragments_at_the_first_position() {
        let out = assemble(&[
            call(0, Some("f"), r#"{"x":"#),
            UnifiedParserEvent::Text("mid".into()),
            call(0, None, r#""1"}"#),
        ]);
        assert_eq!(
            out,
            vec![
                UnifiedEvent::ToolCall {
                    name: "f".into(),
                    arguments: serde_json::json!({"x": "1"}),
                },
                UnifiedEvent::Text { text: "mid".into() },
            ]
        );
    }

    // Overflow must not erase siblings at any depth in the Value projection.
    #[test]
    fn assemble_out_of_range_numbers_preserves_nested_siblings() {
        let raw = r#"{"before":true,"nested":{"value":1e400,"city":"Paris"},"items":[-1e400,1.5,null],"after":"ok"}"#;
        let projected = |raw: &str| {
            serde_json::from_str::<serde_json::Value>(raw)
                .unwrap_or_else(|_| serde_json::Value::String(raw.into()))
        };
        let expected = vec![UnifiedEvent::ToolCall {
            name: "f".into(),
            arguments: serde_json::json!({
                "before":true, "nested":{"value":projected("1e400"),"city":"Paris"},
                "items":[projected("-1e400"),1.5,null], "after":"ok"
            }),
        }];
        let split = raw.find("1e400").unwrap() + 2;
        assert_eq!(
            assemble(&[
                call(0, Some("f"), &raw[..split]),
                call(0, None, &raw[split..]),
            ]),
            expected
        );
        for malformed in [
            r#"{"value":1e400,"broken":}"#,
            r#"{"value":1e400} trailing"#,
            r#"{"value":1e+}"#,
        ] {
            assert_eq!(
                assemble(&[call(0, Some("f"), malformed)]),
                vec![UnifiedEvent::ToolCall {
                    name: "f".into(),
                    arguments: serde_json::json!({}),
                }]
            );
        }
    }

    #[test]
    fn assemble_defaults_unusable_arguments_to_empty_object() {
        // P3 / best-effort: a malformed payload must not error out the turn.
        let out = assemble(&[call(0, Some("f"), "not json")]);
        assert_eq!(
            out,
            vec![UnifiedEvent::ToolCall {
                name: "f".into(),
                arguments: serde_json::json!({}),
            }]
        );
    }

    #[test]
    fn assemble_keeps_a_malformed_completed_multi_fragment_call() {
        let mut first = match call(0, Some("f"), r#"{"x":"#) {
            UnifiedParserEvent::ToolCall(call) => call,
            _ => unreachable!(),
        };
        first.complete = false;
        let mut second = match call(0, None, "broken") {
            UnifiedParserEvent::ToolCall(call) => call,
            _ => unreachable!(),
        };
        second.complete = true;
        assert_eq!(
            assemble(&[
                UnifiedParserEvent::ToolCall(first),
                UnifiedParserEvent::ToolCall(second),
            ]),
            vec![UnifiedEvent::ToolCall {
                name: "f".into(),
                arguments: serde_json::json!({}),
            }]
        );
    }

    #[test]
    fn assemble_recoalesces_text_after_removing_interleaved_incomplete_calls() {
        let mut second = match call(1, Some("second"), r#"{"x":"#) {
            UnifiedParserEvent::ToolCall(call) => call,
            _ => unreachable!(),
        };
        second.complete = false;
        let mut first = match call(0, Some("first"), r#"{"y":"#) {
            UnifiedParserEvent::ToolCall(call) => call,
            _ => unreachable!(),
        };
        first.complete = false;
        assert_eq!(
            assemble(&[
                UnifiedParserEvent::Text("before".into()),
                UnifiedParserEvent::ToolCall(second),
                UnifiedParserEvent::Text("between".into()),
                UnifiedParserEvent::ToolCall(first),
                UnifiedParserEvent::Text("after".into()),
            ]),
            vec![UnifiedEvent::Text {
                text: "beforebetweenafter".into()
            }]
        );
    }

    #[test]
    fn indexed_assembly_keeps_sparse_interleaved_indices_after_drops() {
        let mut incomplete = call(2, Some("drop"), "{");
        if let UnifiedParserEvent::ToolCall(ref mut call) = incomplete {
            call.complete = false;
        }
        let deltas = vec![
            incomplete,
            call(9, Some("f"), "{\"x\":"),
            UnifiedParserEvent::Text("between".into()),
            call(5, Some("f"), "{\"x\":1}"),
            call(9, None, "1}"),
        ];
        let indexed = assemble_with_tool_indices(&deltas);
        assert_eq!(
            indexed.iter().map(|(index, _)| *index).collect::<Vec<_>>(),
            vec![Some(9), None, Some(5)]
        );
        assert_eq!(
            indexed
                .iter()
                .map(|(_, event)| event.clone())
                .collect::<Vec<_>>(),
            assemble(&deltas)
        );
    }

    #[test]
    fn tool_only_projection_drops_order_but_not_bytes() {
        let result = ToolParseResult::from_deltas(vec![
            UnifiedParserEvent::Reasoning("a".into()),
            call(0, Some("f"), "{}"),
            UnifiedParserEvent::Text("b".into()),
        ]);
        assert_eq!(
            result,
            ToolParseResult {
                normal_text: "ab".into(),
                calls: vec![ToolCallDelta {
                    tool_index: 0,
                    name: Some("f".into()),
                    arguments: "{}".into(),
                    complete: true,
                }],
            }
        );
    }

    #[test]
    fn debug_wrapper_preserves_capabilities_and_guided_deltas() {
        let mut plain = qwen3::qwen3_unified(&[]);
        let mut debug = DebugUnifiedParser::wrap("qwen3", qwen3::qwen3_unified(&[]));

        assert_eq!(
            plain.preserve_special_tokens(),
            debug.preserve_special_tokens()
        );
        assert_eq!(plain.tool_call_id(0), debug.tool_call_id(0));

        for parser in [&mut plain, &mut debug] {
            parser
                .initialize_request(UnifiedParserInit {
                    tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
                    invalid_guided_payload: InvalidGuidedPayloadPolicy::RecoverAsText,
                    ..UnifiedParserInit::default()
                })
                .unwrap();
        }
        for chunk in [
            "<think>checking</think>",
            r#"[{"name":"get_weather","arguments":{"city":"Paris"}}]"#,
        ] {
            assert_eq!(plain.push(chunk).unwrap(), debug.push(chunk).unwrap());
        }
        assert_eq!(
            plain.finish().unwrap().events,
            debug.finish().unwrap().events
        );
        assert_eq!(plain.reset(), debug.reset());
    }

    #[test]
    fn debug_wrapper_matches_gemma_across_reset_and_guided_reuse() {
        let tools = vec![Tool {
            name: "get_weather".into(),
            description: None,
            parameters: serde_json::json!({"type": "object"}),
            strict: None,
        }];
        let mut plain = gemma4::gemma4_unified(&tools);
        let mut debug = DebugUnifiedParser::wrap("gemma4", gemma4::gemma4_unified(&tools));
        let initial = UnifiedParserInit {
            tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
            invalid_guided_payload: InvalidGuidedPayloadPolicy::RecoverAsText,
            ..UnifiedParserInit::default()
        };

        for parser in [&mut plain, &mut debug] {
            parser
                .initialize_request(initial.clone())
                .expect("initial guided request");
            assert!(
                parser
                    .push("<|tool_call>call:get_weather{city:<|\"|>Par")
                    .expect("partial native-looking candidate")
                    .is_empty()
            );
        }
        assert_eq!(plain.reset(), debug.reset());

        let reuse = UnifiedParserInit {
            tool_output_mode: UnifiedToolOutputMode::GuidedJson {
                named_tool: Some("get_weather".into()),
            },
            invalid_guided_payload: InvalidGuidedPayloadPolicy::StreamBestEffort,
            ..UnifiedParserInit::default()
        };
        for parser in [&mut plain, &mut debug] {
            parser
                .initialize_request(reuse.clone())
                .expect("reused guided request");
        }
        assert_eq!(
            plain.push(r#"{"city":"Paris"}"#).expect("guided JSON"),
            debug.push(r#"{"city":"Paris"}"#).expect("guided JSON"),
            "the wrapper must preserve Gemma's pre-finish guided commit"
        );
        assert_eq!(
            plain.finish().expect("finish").events,
            debug.finish().expect("finish").events
        );
    }

    #[test]
    fn unified_event_matches_the_golden_corpus_schema() {
        let yaml = "- {kind: reasoning, text: \"a\"}\n\
                    - {kind: tool_call, name: f, arguments: {x: \"1\"}}\n\
                    - {kind: text, text: \"b\"}\n";
        let parsed: Vec<UnifiedEvent> = serde_yaml::from_str(yaml).expect("golden schema");
        assert_eq!(
            parsed,
            vec![
                UnifiedEvent::Reasoning { text: "a".into() },
                UnifiedEvent::ToolCall {
                    name: "f".into(),
                    arguments: serde_json::json!({"x": "1"}),
                },
                UnifiedEvent::Text { text: "b".into() },
            ]
        );
    }
}

#[cfg(test)]
mod append_seam_tests {
    use super::*;

    /// The peer's regression: joining two buffers must yield the same events as
    /// accumulating straight through, so the same bytes cannot describe a different
    /// event stream depending on how the caller batched them.
    /// The peer's exact seam regression: a multi-buffer join must produce the same
    /// events as one buffer accumulated straight through, across two appends and both
    /// text and reasoning runs.
    #[test]
    fn append_coalesces_adjacent_same_kind_events_across_the_seam() {
        let mut acc = UnifiedParserOutput::default();
        acc.push_text("hello");

        let mut second = UnifiedParserOutput::default();
        second.push_text(" world");
        second.push_reasoning("think");
        acc.append(&mut second);

        let mut third = UnifiedParserOutput::default();
        third.push_reasoning("ing");
        third.push_text("!");
        acc.append(&mut third);

        assert_eq!(
            acc.events,
            vec![
                UnifiedParserEvent::Text("hello world".to_string()),
                UnifiedParserEvent::Reasoning("thinking".to_string()),
                UnifiedParserEvent::Text("!".to_string()),
            ],
            "same-kind runs must merge across every seam, different kinds must not"
        );
        assert!(
            second.events.is_empty(),
            "append must consume the source events"
        );
        assert!(
            third.events.is_empty(),
            "append must consume the source events"
        );
    }

    /// Different kinds must NOT merge, and calls never merge with anything.
    #[test]
    fn append_keeps_distinct_kinds_separate() {
        let mut a = UnifiedParserOutput::default();
        a.push_text("visible");
        let mut b = UnifiedParserOutput::default();
        b.push_reasoning("thought");
        a.append(&mut b);

        assert_eq!(
            a.events.len(),
            2,
            "text and reasoning must stay distinct: {:?}",
            a.events
        );
    }
}

/// The recovery contract through the PUBLIC surface a caller actually uses:
/// `UnifiedParser::parse_into` with a caller-owned `UnifiedParserOutput`.
///
/// The scanner-level tests in `scan::recovery_tests` prove drain-after-success. They do
/// NOT prove this: they drive a `Vec` sink directly, so reverting `parse_into` to collect
/// into a local vector and copy at the end would leave them green while the caller's
/// committed events were silently dropped by `?`. These tests are that missing control.
#[cfg(test)]
mod parse_into_recovery_tests {
    use super::*;
    use crate::tool_calling::scan::test_support::{FailOnBoom, failing_scanner};

    fn parser() -> GuidedRouted<ScannerUnified<FailOnBoom>> {
        GuidedRouted::new(ScannerUnified::new(failing_scanner()))
    }

    fn call(index: usize) -> UnifiedParserEvent {
        UnifiedParserEvent::ToolCall(ToolCallDelta {
            tool_index: index,
            name: Some("ok".to_string()),
            arguments: "{}".to_string(),
            complete: true,
        })
    }

    /// A failure on the FIRST wrapped invoke: text committed before it survives.
    #[test]
    fn first_wrapped_failure_keeps_committed_text_and_recovers_the_invoke() {
        let mut p = parser();
        let mut out = UnifiedParserOutput::default();
        let r = p.parse_into(
            "prefix<tool_call><function=boom></function></tool_call>suffix",
            &mut out,
        );
        assert!(r.is_err(), "the injected emitter must surface its error");
        assert_eq!(
            out.events,
            vec![UnifiedParserEvent::Text("prefix".to_string())],
            "text committed before the failure belongs to the caller"
        );
        assert_eq!(
            p.reset(),
            "<tool_call><function=boom></function></tool_call>suffix"
        );
    }

    /// A failure on a LATER wrapped invoke: the call that already succeeded survives too.
    /// This is the case that a local-vector implementation loses entirely.
    #[test]
    fn later_wrapped_failure_keeps_the_call_that_already_succeeded() {
        let mut p = parser();
        let mut out = UnifiedParserOutput::default();
        let r = p.parse_into(
            "prefix<tool_call><function=ok></function><function=boom></function></tool_call>suffix",
            &mut out,
        );
        assert!(r.is_err(), "the injected emitter must surface its error");
        assert_eq!(
            out.events,
            vec![UnifiedParserEvent::Text("prefix".to_string()), call(0)],
            "an event already committed cannot be retracted by a later error"
        );
        assert_eq!(p.reset(), "<function=boom></function></tool_call>suffix");
    }

    #[test]
    fn first_bare_failure_keeps_committed_text_and_recovers_the_invoke() {
        let mut p = parser();
        let mut out = UnifiedParserOutput::default();
        let r = p.parse_into("prefix<function=boom></function>suffix", &mut out);
        assert!(r.is_err(), "the injected emitter must surface its error");
        assert_eq!(
            out.events,
            vec![UnifiedParserEvent::Text("prefix".to_string())],
            "text committed before the failure belongs to the caller"
        );
        assert_eq!(p.reset(), "<function=boom></function>suffix");
    }

    #[test]
    fn later_bare_failure_keeps_the_call_that_already_succeeded() {
        let mut p = parser();
        let mut out = UnifiedParserOutput::default();
        let r = p.parse_into(
            "prefix<function=ok></function><function=boom></function>suffix",
            &mut out,
        );
        assert!(r.is_err(), "the injected emitter must surface its error");
        assert_eq!(
            out.events,
            vec![UnifiedParserEvent::Text("prefix".to_string()), call(0)],
            "an event already committed cannot be retracted by a later error"
        );
        assert_eq!(p.reset(), "<function=boom></function>suffix");
    }
}

/// Every way of BUILDING this type must agree, not just the push helpers.
///
/// `append` was fixed to coalesce and `FromIterator` was not, so `collect()` still
/// produced a different event stream than pushing the same bytes. These pin every
/// constructor to the one merge rule so the next one cannot drift alone.
#[cfg(test)]
mod construction_parity_tests {
    use super::*;

    fn adjacent() -> Vec<UnifiedParserEvent> {
        vec![
            UnifiedParserEvent::Text("hel".to_string()),
            UnifiedParserEvent::Text("lo".to_string()),
            UnifiedParserEvent::Reasoning("thin".to_string()),
            UnifiedParserEvent::Reasoning("king".to_string()),
        ]
    }

    fn pushed() -> UnifiedParserOutput {
        let mut out = UnifiedParserOutput::default();
        for e in adjacent() {
            match e {
                UnifiedParserEvent::Text(t) => out.push_text(t),
                UnifiedParserEvent::Reasoning(t) => out.push_reasoning(t),
                UnifiedParserEvent::ToolCall(c) => out.push_call(c),
                boundary => out.events.push(boundary),
            }
        }
        out
    }

    #[test]
    fn collect_agrees_with_pushing_the_same_events() {
        let collected: UnifiedParserOutput = adjacent().into_iter().collect();
        assert_eq!(
            collected,
            pushed(),
            "`collect()` must apply the same merge rule as the push helpers"
        );
        assert_eq!(
            collected.events,
            vec![
                UnifiedParserEvent::Text("hello".to_string()),
                UnifiedParserEvent::Reasoning("thinking".to_string()),
            ],
            "adjacent same-kind events must merge when collected"
        );
    }

    #[test]
    fn append_agrees_with_pushing_the_same_events() {
        let mut joined = UnifiedParserOutput::default();
        let mut src: UnifiedParserOutput = adjacent().into_iter().collect();
        joined.append(&mut src);
        assert_eq!(
            joined,
            pushed(),
            "`append` must apply the same merge rule as the push helpers"
        );
    }
}

#[cfg(test)]
mod debug_marker_tests {
    use crate::tool_calling::debug::{DEBUG_ENV, is_truthy};

    /// The values `DYNAMO_PARSERS_DEBUG` must accept.
    ///
    /// Born from a real miss: the flag was set, the unified parser demonstrably
    /// ran, and no marker appeared — so an operator (and the author) concluded
    /// the parser was never reached. It cost hours.
    ///
    /// This asserts the PURE predicate, not `debug_enabled()`. That wrapper
    /// caches in a `OnceLock`, so a test that sets the env and calls it only
    /// passes when it happens to run before anything else touches the lock —
    /// which is exactly how the first version of this test passed locally and
    /// failed in CI. A global latch is not testable in-process; the parsing
    /// rule it depends on is.
    #[test]
    fn debug_env_accepts_the_documented_truthy_values() {
        assert_eq!(DEBUG_ENV, "DYNAMO_PARSERS_DEBUG");
        for v in ["1", "true", "TRUE", "on", "yes", "Yes"] {
            assert!(is_truthy(v), "{v:?} should enable debug output");
        }
        for v in ["0", "false", "off", "no", "", "maybe"] {
            assert!(!is_truthy(v), "{v:?} must NOT enable debug output");
        }
    }
}

/// Initialization must REJECT what it cannot represent, and a rejection must leave
/// the parser untouched.
///
/// These live here, not in an integration test, because they need a scanner built
/// WITHOUT `.with_reasoning(..)` — a shape no registered family has today, so it is
/// unreachable through the public registry. An earlier version of this test used
/// the built-in `qwen3`, which always installs a reasoning spec: it asserted that
/// `Reasoning` SUCCEEDS and so could never have caught the defect it was named for.
#[cfg(test)]
mod initialize_preflight_tests {
    use super::*;

    fn init(
        starting_state: UnifiedParserStartingState,
        tool_output_mode: UnifiedToolOutputMode,
    ) -> UnifiedParserInit {
        UnifiedParserInit {
            starting_state,
            tool_output_mode,
            invalid_guided_payload: InvalidGuidedPayloadPolicy::RecoverAsText,
            ..UnifiedParserInit::default()
        }
    }

    /// The REAL qwen3 scanner, built WITHOUT `.with_reasoning(..)`.
    ///
    /// Same plumbing every family uses; the single difference is the missing
    /// reasoning channel, which is precisely the condition under test.
    fn reasoningless()
    -> GuidedRouted<ScannerUnified<impl crate::tool_calling::scan::InvokeEmitter + Send + 'static>>
    {
        GuidedRouted::new(ScannerUnified::new(
            crate::tool_calling::qwen3_coder::qwen3_scanner(&[]),
        ))
    }

    #[test]
    fn explicit_reasoning_is_rejected_when_the_family_has_no_reasoning_channel() {
        let mut p = reasoningless();
        let err = p
            .initialize_request(init(
                UnifiedParserStartingState::Reasoning,
                UnifiedToolOutputMode::Native,
            ))
            .expect_err("Reasoning must be rejected: there is no channel to continue");
        assert!(err.to_string().contains("no reasoning channel"), "{err}");
    }

    #[test]
    fn neutral_and_response_starts_remain_accepted_without_a_reasoning_channel() {
        for state in [
            UnifiedParserStartingState::None,
            UnifiedParserStartingState::Response,
        ] {
            let mut p = reasoningless();
            assert!(
                p.initialize_request(init(state, UnifiedToolOutputMode::Native))
                    .is_ok(),
                "{state:?} must stay accepted; only an EXPLICIT Reasoning demand fails"
            );
        }
    }

    /// A rejected initialization must not have mutated anything. Otherwise a caller
    /// that catches the error and retries in a supported mode builds on half-applied
    /// state.
    #[test]
    fn a_rejected_initialization_leaves_the_parser_reusable() {
        let mut p = reasoningless();

        assert!(
            p.initialize_request(init(
                UnifiedParserStartingState::Reasoning,
                UnifiedToolOutputMode::Native
            ))
            .is_err()
        );
        assert_eq!(
            p.starting_state,
            UnifiedParserStartingState::None,
            "starting_state must be untouched by a rejected initialize"
        );

        // Guided is unsupported here too, and used to mutate before discovering that.
        assert!(
            p.initialize_request(init(
                UnifiedParserStartingState::None,
                UnifiedToolOutputMode::GuidedJson { named_tool: None }
            ))
            .is_err()
        );
        assert!(
            p.guided.is_none(),
            "a rejected guided initialize must not install guided state"
        );

        // ...and the parser still works through a supported mode afterwards.
        p.initialize_request(init(
            UnifiedParserStartingState::None,
            UnifiedToolOutputMode::Native,
        ))
        .expect("a supported mode must still initialize after two rejections");
        let out = p.push("plain text").unwrap();
        assert_eq!(out, vec![UnifiedParserEvent::Text("plain text".into())]);
    }
}
