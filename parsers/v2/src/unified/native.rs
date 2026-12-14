// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::events::{
    NativeToolCompletion, ReasoningPrefillState, ResponseFraming, ToolCallPolicy,
    UnifiedParserEvent, UnifiedParserInit, UnifiedParserInputCapabilities,
    UnifiedParserStartingState, UnifiedToolOutputMode,
};
use super::guided_channel::GuidedReasoning;
use super::guided_payload::{GuidedGrammar, GuidedPrefixFactory, GuidedPrefixPolicy, GuidedState};
use super::output::UnifiedParserOutput;
use super::parser::{UnifiedParser, UnifiedParserContinuation};
use super::token_input::{
    DecodedPiece, GUIDED_LITERAL_ESCAPE, GUIDED_LITERAL_LT, restore_events,
    restore_guided_literals, shield_guided_literals,
};
use crate::tool_calling::scan::{
    InvokeBoundaryFactory, InvokeEmitter, ProseControlState, WrappedBlockScanner,
};
use crate::tool_calling::traits::Result;

/// A [`UnifiedParser`] backed by the shared marker scanner.
///
/// Any family whose grammar [`WrappedBlockScanner`] already covers becomes a
/// one-line factory in `create_unified_parser_for_family` — there is no
/// per-family struct and no per-family trait impl to write, or to forget to keep
/// in sync when the trait grows. Construction lives in the registry, which is why
/// the trait itself has no `create`.
pub(crate) struct ScannerUnified<E: InvokeEmitter> {
    pub(crate) scanner: WrappedBlockScanner<E>,
    pub(super) guided_prefix_policy: Option<GuidedPrefixPolicy>,
    pub(super) guided_prefix_factory: Option<GuidedPrefixFactory>,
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
        self.scanner.set_tool_policy(policy)
    }

    fn set_response_framing(&mut self, framing: ResponseFraming) {
        self.scanner.set_response_framing(framing);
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
#[cfg_attr(not(feature = "harmony"), allow(dead_code))]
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

    /// Take the request-scoped [`ResponseFraming`]. Required, so each native grammar
    /// states how its visible answer keeps the markers inside a JSON document.
    fn set_response_framing(&mut self, framing: ResponseFraming);

    /// Apply the non-guided half of `init`. Called only after EVERY prerequisite
    /// has been checked, so a rejected initialize stays a no-op.
    fn apply_native_init(&mut self, init: &UnifiedParserInit) -> Result<()>;

    /// Re-apply `starting_state` after a reset, without clearing buffers again.
    fn restore_native_state(&mut self, starting_state: UnifiedParserStartingState);

    fn push_native(&mut self, delta: &str, output: &mut UnifiedParserOutput) -> Result<()>;

    /// See [`UnifiedParser::parse_token_texts_into`]. The default parses the joined text.
    fn push_token_texts_native(
        &mut self,
        token_texts: &[&str],
        output: &mut UnifiedParserOutput,
    ) -> Result<()> {
        self.push_native(&token_texts.concat(), output)
    }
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
    pub(super) native: N,
    pub(super) controls: &'static [(u32, &'static str)],
    /// Some backends return native calls after reasoning despite a JSON grammar.
    /// The family supplies the wrapper stripped by the guided reader so the
    /// existing native scanner can resume, including parallel invocations.
    pub(super) native_tool_fallback: Option<&'static str>,
    pub(super) native_fallback_active: bool,
    pub(super) native_named_call: Option<usize>,
    // Retain the request option when guided decoding rebuilds its parsing state.
    pub(super) preserve_phases: bool,
    /// Which channel the PROMPT already opened. Held here as well as on the
    /// family parser because `reset` has to restore it, and because the guided
    /// path never reaches the family parser at all.
    pub(super) starting_state: UnifiedParserStartingState,
    /// Set once the backend selects guided decoding for this request; `None` on
    /// the native path, which is every request that did not ask for it. Boxed so
    /// a native stream carries one null pointer, not a dozen idle fields.
    pub(super) guided: Option<Box<GuidedState>>,
    pub(super) guided_prefill: Option<String>,
    pub(super) guided_prefill_pending: bool,
    pub(super) guided_prefill_pending_input: Option<String>,
    pub(super) guided_prefill_pending_generated: String,
    pub(super) guided_prefilled_tool: bool,
    pub(super) initial_guided_tool: Option<String>,
    pub(super) guided_token_input: bool,
    guided_reasoning_token_texts: bool,
    single_guided_reasoning_span: bool,
    pub(super) started: bool,
    pub(super) finished: bool,
}

impl<N: NativeUnified> GuidedRouted<N> {
    pub(crate) fn new(native: N) -> Self {
        Self {
            native,
            controls: &[],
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
            guided_reasoning_token_texts: false,
            single_guided_reasoning_span: false,
            started: false,
            finished: false,
        }
    }

    pub(crate) fn with_guided_reasoning_token_texts(mut self) -> Self {
        self.guided_reasoning_token_texts = true;
        self
    }

    pub(crate) fn with_single_guided_reasoning_span(mut self) -> Self {
        self.single_guided_reasoning_span = true;
        self
    }

    pub(crate) fn with_native_tool_fallback(mut self, wrapper: &'static str) -> Self {
        self.native_tool_fallback = Some(wrapper);
        self
    }

    pub(super) fn append_native_fallback(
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

    pub(super) fn handoff_native(&mut self, output: &mut UnifiedParserOutput) -> Result<()> {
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

    pub(super) fn apply_init(&mut self, init: UnifiedParserInit) -> Result<()> {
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
                    let mut guided = GuidedState::new(
                        reasoning,
                        self.native.guided_grammar(),
                        named_tool,
                        starting_state,
                        invalid_guided_payload,
                    );
                    let controls = self.controls;
                    guided.cursor.literal_input = !controls.is_empty();
                    // A marker spelled in text, such as Gemma's `call:`, keeps its quote rules.
                    if !controls.is_empty()
                        && (guided.grammar.control_markers.iter().map(String::as_str))
                            .chain(guided.grammar.invoke_starts())
                            .chain(guided.reasoning.competitors())
                            .all(|marker| controls.iter().any(|(_, control)| *control == marker))
                    {
                        guided.prose = ProseControlState::quote_blind();
                    }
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
            guided.single_reasoning_span = self.single_guided_reasoning_span;
            guided.native_tool_fallback = self.native_tool_fallback;
        }
        self.finished = false;
        self.native_fallback_active = false;
        self.native_named_call = None;
        Ok(())
    }

    pub(super) fn prefix_guided_input(&mut self, delta: &str, token_input: bool) -> Option<String> {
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

pub(super) struct NativeContinuation<N: NativeUnified> {
    pub(super) template: GuidedRouted<N>,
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
    fn push_text(&mut self, delta: &str, output: &mut UnifiedParserOutput) -> Result<()> {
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

    pub(super) fn fork_native_routed(&self) -> Result<Option<Self>> {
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
        fork.controls = self.controls;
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
        if !self.controls.is_empty() && policy.argument_framing != Default::default() {
            anyhow::bail!("unsupported argument framing for decoded pieces");
        }
        if !self.native.set_tool_policy(policy) && policy != ToolCallPolicy::default() {
            anyhow::bail!("this unified parser does not support a tool-call policy");
        }
        Ok(())
    }

    fn set_response_framing(&mut self, framing: ResponseFraming) -> Result<()> {
        if self.started || self.finished {
            anyhow::bail!("cannot set the response framing after parsing has started");
        }
        self.native.set_response_framing(framing);
        Ok(())
    }

    fn parse_into(&mut self, delta: &str, output: &mut UnifiedParserOutput) -> Result<()> {
        if self.controls.is_empty() {
            return self.push_text(delta, output);
        }
        self.parse_decoded_pieces_into(&[DecodedPiece::Text(delta)], output)
    }

    fn parse_decoded_pieces_into(
        &mut self,
        pieces: &[DecodedPiece<'_>],
        output: &mut UnifiedParserOutput,
    ) -> Result<()> {
        anyhow::ensure!(
            !self.controls.is_empty(),
            "this parser does not support decoded pieces"
        );
        let mut projected = String::new();
        for piece in pieces {
            match *piece {
                DecodedPiece::Control(id) => {
                    let (_, marker) = self
                        .controls
                        .iter()
                        .find(|(key, _)| *key == id)
                        .ok_or_else(|| anyhow::anyhow!("unknown control ID {id}"))?;
                    projected.push_str(marker);
                }
                DecodedPiece::Text(text)
                    if text.contains(['<', GUIDED_LITERAL_ESCAPE, GUIDED_LITERAL_LT]) =>
                {
                    projected.push_str(&shield_guided_literals(text));
                }
                DecodedPiece::Text(text) => projected.push_str(text),
            }
        }
        let mut mine = UnifiedParserOutput::default();
        let result = self.push_text(&projected, &mut mine);
        restore_events(&mut mine);
        output.append(&mut mine);
        result
    }

    fn parse_token_texts_into(
        &mut self,
        token_texts: &[&str],
        output: &mut UnifiedParserOutput,
    ) -> Result<()> {
        if !self.finished
            && !self.native_fallback_active
            && !self.guided_prefill_pending
            && self.guided_reasoning_token_texts
            && let Some(guided) = self.guided.as_mut()
        {
            self.started = true;
            guided.push_reasoning_token_texts(token_texts, output)?;
            return self.handoff_native(output);
        }
        if self.finished || self.native_fallback_active || self.guided.is_some() {
            return self.parse_into(&token_texts.concat(), output);
        }
        self.started = true;
        self.native.push_token_texts_native(token_texts, output)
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
        let guided = self.guided.as_mut().expect("guided mode was checked above");
        guided.cursor.literal_input = true;
        let result = guided.push_into(&guided_input, &mut mine);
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
        if !self.controls.is_empty() {
            restore_events(&mut out);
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
            guided.cursor.literal_input = !self.controls.is_empty();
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
        if !self.controls.is_empty() {
            return restore_guided_literals(&recovered);
        }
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

#[cfg(test)]
mod reject_tests {
    use super::*;
    use crate::Tool;
    use crate::unified::{
        MalformedToolCall, MalformedToolCallPolicy, UnifiedEvent, assemble,
        create_unified_parser_for_family,
    };
    use serde_json::json;

    fn parser(family: &str) -> Box<dyn UnifiedParser> {
        let mut parser = create_unified_parser_for_family(family, &[Tool {
            name: "get_weather".into(), description: None, strict: None,
            parameters: json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}),
        }]).unwrap();
        parser
            .set_tool_call_policy(ToolCallPolicy {
                malformed: MalformedToolCallPolicy::Reject,
                ..Default::default()
            })
            .unwrap();
        parser
    }

    fn feed(
        parser: &mut dyn UnifiedParser,
        input: &str,
        width: usize,
        out: &mut UnifiedParserOutput,
    ) -> Result<()> {
        for chunk in input.chars().collect::<Vec<_>>().chunks(width) {
            parser.parse_into(&chunk.iter().collect::<String>(), out)?;
        }
        Ok(())
    }

    #[test]
    fn scanner_families_reject_truncation_and_require_explicit_or_eos_terminators() {
        // Body, call terminator, wrapper closer, and whether native EOS can close the body.
        let cases = [
            (
                "beam",
                "<|start|>assistant to=get_weather<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name=\"city\">\nParis\n</rfl:parameter>",
                "<|call|>",
                "",
                true,
            ),
            (
                "deepseek_v4",
                "<｜DSML｜tool_calls><｜DSML｜invoke name=\"get_weather\"><｜DSML｜parameter name=\"city\" string=\"true\">Paris</｜DSML｜parameter>",
                "</｜DSML｜invoke>",
                "</｜DSML｜tool_calls>",
                false,
            ),
            (
                "deepseek_v41",
                "<｜DSML｜ calls><｜DSML｜ invoke name=\"get_weather\"><｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>",
                "</｜DSML｜ invoke>",
                "</｜DSML｜ calls>",
                false,
            ),
            (
                "gemma4",
                "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}",
                "<tool_call|>",
                "",
                true,
            ),
            (
                "glm47",
                "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>",
                "</tool_call>",
                "",
                true,
            ),
            (
                "hermes",
                "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}",
                "</tool_call>",
                "",
                true,
            ),
            (
                "kimi_k2",
                "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"city\":\"Paris\"}",
                "<|tool_call_end|>",
                "<|tool_calls_section_end|>",
                true,
            ),
            (
                "minimax_m3",
                "]<]minimax[>[<tool_call>]<]minimax[>[<invoke name=\"get_weather\">]<]minimax[>[<city>Paris]<]minimax[>[</city>",
                "]<]minimax[>[</invoke>",
                "]<]minimax[>[</tool_call>",
                false,
            ),
            (
                "mistral_4",
                "[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\"",
                "}",
                "",
                false,
            ),
            (
                "qwen3",
                "<tool_call><function=get_weather><parameter=city>Paris</parameter>",
                "</function>",
                "</tool_call>",
                false,
            ),
            (
                "qwen3_coder",
                "<tool_call><function=get_weather><parameter=city>Paris</parameter>",
                "</function>",
                "</tool_call>",
                false,
            ),
            (
                "nemotron_v3",
                "<tool_call><function=get_weather><parameter=city>Paris</parameter>",
                "</function>",
                "</tool_call>",
                false,
            ),
            (
                "solar_open2",
                "<|tool_call:start|>get_weather\n<|tool_arg:start|>city<|tool_arg:value|>Paris<|tool_arg:end|>",
                "<|tool_call:end|>",
                "",
                false,
            ),
        ];
        for (family, body, terminator, wrapper, implicit_eos) in cases {
            for width in [1, 3, 7, usize::MAX] {
                for eos in [false, true] {
                    for complete in [false, true] {
                        let input = if complete {
                            format!("{body}{terminator}{wrapper}")
                        } else {
                            body.into()
                        };
                        let mut parser = parser(family);
                        let mut out = UnifiedParserOutput::default();
                        let result =
                            feed(parser.as_mut(), &input, width, &mut out).and_then(|()| {
                                if eos {
                                    parser.finish_at_eos()
                                } else {
                                    parser.finish()
                                }
                            });
                        if complete || (eos && implicit_eos) {
                            out.append(&mut result.unwrap_or_else(|e| {
                                panic!(
                                    "{family} width={width} eos={eos} complete={complete}: {e:#}"
                                )
                            }));
                            assert_eq!(
                                assemble(&out.events),
                                vec![UnifiedEvent::ToolCall {
                                    name: "get_weather".into(),
                                    arguments: json!({"city":"Paris"}),
                                }],
                                "{family}"
                            );
                        } else {
                            let error = result.unwrap_err();
                            assert!(
                                error.downcast_ref::<MalformedToolCall>().is_some(),
                                "{family}: {error:#}"
                            );
                            assert_eq!(parser.reset(), input, "{family}");
                            assert!(assemble(&out.events).is_empty(), "{family}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn reject_nonblank_closed_wrappers_preserves_bytes() {
        for (family, open, close) in [
            ("qwen3_coder", "<tool_call>", "</tool_call>"),
            (
                "kimi_k2",
                "<|tool_calls_section_begin|>",
                "<|tool_calls_section_end|>",
            ),
        ] {
            for text in [
                " \n\t",
                "garbage",
                "\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n",
            ] {
                let input = format!("{open}{text}{close}");
                for width in [1, 3, 7, usize::MAX] {
                    let mut parser = parser(family);
                    let mut out = UnifiedParserOutput::default();
                    let result = feed(parser.as_mut(), &input, width, &mut out)
                        .and_then(|()| parser.finish());
                    if text.trim().is_empty() {
                        assert!(result.unwrap().events.is_empty());
                        assert_eq!(parser.reset(), "");
                    } else {
                        let error = result.unwrap_err();
                        assert_eq!(
                            error.downcast_ref::<MalformedToolCall>().unwrap().reason,
                            "unexpected text in tool-call block"
                        );
                        assert_eq!(parser.reset(), input);
                    }
                    assert!(out.events.is_empty());
                }
            }
        }
    }

    #[test]
    fn reject_allows_whitespace_in_a_block_after_a_tool_separator() {
        let input = "ok\n\n<｜DSML｜tool_calls>\n</｜DSML｜tool_calls>";
        for width in [1, 3, 7, usize::MAX] {
            let mut parser = parser("deepseek_v4");
            let mut out = UnifiedParserOutput::default();
            feed(parser.as_mut(), input, width, &mut out).unwrap();
            out.append(&mut parser.finish().unwrap());
            assert_eq!(
                assemble(&out.events),
                [UnifiedEvent::Text { text: "ok".into() }]
            );
            assert_eq!(parser.reset(), "");
        }
    }

    #[test]
    fn reject_reports_stray_text_after_a_completed_invocation() {
        let input = "<tool_call><function=get_weather><parameter=city>Paris</parameter></function>\ntrailing</tool_call>";
        for width in [1, 3, 7, usize::MAX] {
            let mut parser = parser("qwen3_coder");
            let mut out = UnifiedParserOutput::default();
            let error = feed(parser.as_mut(), input, width, &mut out).unwrap_err();
            assert_eq!(
                error.downcast_ref::<MalformedToolCall>().unwrap().reason,
                "unexpected text in tool-call block"
            );
            assert_eq!(assemble(&out.events).len(), 1);
            assert_eq!(parser.reset(), "\ntrailing</tool_call>");
        }
    }

    #[test]
    fn reject_malformed_json_bodies_before_completion() {
        let kimi = |body: &str| {
            format!(
                "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{body}<|tool_call_end|><|tool_calls_section_end|>"
            )
        };
        for (family, input) in [
            (
                "mistral_4",
                r#"[TOOL_CALLS]f[ARGS]{"x": [TOOL_CALLS]g[ARGS]{"y": "2"}"#,
            ),
            ("mistral_4", "[TOOL_CALLS]f[ARGS][TOOL_CALLS]g[ARGS]{}"),
            ("mistral_4", r#"[TOOL_CALLS]f[ARGS]{"x":1} junk"#),
            ("kimi_k2", &kimi(r#"{"city": }"#)),
            ("kimi_k2", &kimi("")),
            ("kimi_k2", &kimi(r#"{"x":1} junk"#)),
            (
                "hermes",
                r#"<tool_call>{"name":"get_weather","arguments":{"city": }}</tool_call>"#,
            ),
        ] {
            for width in [1, 3, 7, usize::MAX] {
                let mut parser = parser(family);
                let mut out = UnifiedParserOutput::default();
                let error = feed(parser.as_mut(), input, width, &mut out)
                    .and_then(|()| parser.finish())
                    .unwrap_err();
                assert_eq!(
                    error.downcast_ref::<MalformedToolCall>().unwrap().reason,
                    "malformed tool-call body",
                    "{family} width={width}"
                );
                assert!(!out.events.iter().any(
                    |event| matches!(event, UnifiedParserEvent::ToolCall(call) if call.complete)
                ));
                let recovered = parser.reset();
                assert!(!recovered.is_empty() && input.starts_with(&recovered));
            }
        }

        let body = r#"{"n": 1e9999}"#;
        for (family, input) in [
            ("mistral_4", format!("[TOOL_CALLS]f[ARGS]{body}")),
            ("kimi_k2", kimi(body)),
        ] {
            for width in [1, 3, 7, usize::MAX] {
                let mut parser = parser(family);
                let mut out = UnifiedParserOutput::default();
                feed(parser.as_mut(), &input, width, &mut out).unwrap();
                out.append(&mut parser.finish().unwrap());
                assert_eq!(out.tool_arguments_raw()[&0], body);
                assert!(out.events.iter().any(
                    |event| matches!(event, UnifiedParserEvent::ToolCall(call) if call.complete)
                ));
            }
        }
    }

    #[test]
    fn reject_wraps_deepseek_emitter_errors_and_accepts_both_v4_dialects() {
        for body in [
            "{",
            "<｜DSML｜ parameter name=\"city\" string=\"true\">Paris",
        ] {
            let input = format!(
                "<｜DSML｜ calls><｜DSML｜ invoke name=\"get_weather\">{body}</｜DSML｜ invoke>"
            );
            for width in [1, 3, 7, usize::MAX] {
                let mut parser = parser("deepseek_v41");
                let mut out = UnifiedParserOutput::default();
                let error = feed(parser.as_mut(), &input, width, &mut out)
                    .and_then(|()| parser.finish())
                    .unwrap_err();
                assert!(
                    error.downcast_ref::<MalformedToolCall>().is_some(),
                    "{error:#}"
                );
                assert_eq!(parser.reset(), input);
            }
        }
        let mut parser = crate::unified::deepseek_v4::deepseek_dsml_unified(true);
        parser
            .set_tool_call_policy(ToolCallPolicy {
                malformed: MalformedToolCallPolicy::Reject,
                ..Default::default()
            })
            .unwrap();
        let mut out = UnifiedParserOutput::default();
        feed(parser.as_mut(), "<｜DSML｜ calls><｜DSML｜ invoke name=\"get_weather\"><｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>", 1, &mut out).unwrap();
        out.append(&mut parser.finish().unwrap());
        assert_eq!(assemble(&out.events).len(), 1);
    }

    #[test]
    fn muse_scanners_explicitly_decline_reject_policy() {
        for family in ["muse_glimmer", "muse_spark"] {
            let mut parser = create_unified_parser_for_family(family, &[]).unwrap();
            assert!(
                parser
                    .set_tool_call_policy(ToolCallPolicy {
                        malformed: MalformedToolCallPolicy::Reject,
                        ..Default::default()
                    })
                    .is_err()
            );
        }
    }
}
