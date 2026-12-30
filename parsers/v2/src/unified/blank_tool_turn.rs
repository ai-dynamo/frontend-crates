// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whitespace-only text in a tool-only turn (issue #406).
//!
//! Nemotron frames each Qwen3-Coder call with a newline on both sides, so a turn
//! that only calls tools parsed to `Text("\n") | call | Text("\n")`. The rule here
//! follows the v1 jail's (`hold_blank_content` / `settle_blank_content` in
//! `dynamo-parsers`), with one difference: a Unified parser never sees the finish
//! reason, so it cannot keep the whitespace on a truncated (`length`,
//! `content_filter`) turn the way v1 does. A truncated turn that completed a call
//! drops it here.
//!
//! - Whitespace-only text is held until visible (non-whitespace) text arrives. It is
//!   then released unchanged in front of that text, and holding stops for the rest
//!   of the stream.
//! - At finish, held whitespace is dropped if the stream completed a tool call and
//!   showed no visible text; otherwise it is released unchanged.
//! - `reset` returns held whitespace ahead of the inner parser's unconsumed text.
//! - Holding stops at [`MAX_HELD_BLANK_BYTES`], so a model stuck emitting newlines
//!   still streams.
//!
//! Reasoning and tool-call events pass through untouched and in order. The visible
//! text channel is byte-identical whenever the turn has visible text; the one thing
//! that can move is where held whitespace sits relative to an earlier reasoning or
//! call event, because it is released in front of the visible text that decided it.
//!
//! # Why a wrapper in the factory, and only for some families
//!
//! The rule is about the turn, not a grammar: whether whitespace is framing depends
//! on bytes that have not arrived yet (a later call, or later prose), which no single
//! scanner position can see, so it wraps whatever parser the factory builds.
//!
//! It applies to `nemotron_v3` (and its aliases) only, because that is where it was
//! measured. Nemotron's chat template trims assistant content, so a history turn
//! with the framing newlines and one with no content render the same prompt tokens,
//! and dropping them costs no prefix-cache reuse. Templates that render content
//! verbatim would lose reuse at that turn on every later request, so other families
//! keep their output unchanged (see [`applies_to`]).
//!
//! Solar Open2 gets the rule too, and more. Its template renders `message.content`
//! verbatim in front of the call list and writes the newline between and after
//! calls itself, so whitespace echoed back as content would be rendered on top of
//! that framing and change the history prompt. Solar therefore also drops
//! whitespace that follows a completed call even when the turn has prose:
//! `Checking both.<call>\n<call>\n` keeps only `Checking both.` as content. Each
//! completed call drops the whitespace held so far and starts holding again;
//! whitespace followed by visible text is still released in front of it
//! (`<call>\nDone.` keeps `\nDone.`). The supplier vLLM parser does the same.

use super::{
    NativeToolCompletion, ReasoningPrefillState, ResponseFraming, ToolCallPolicy, UnifiedParser,
    UnifiedParserEvent, UnifiedParserInit, UnifiedParserInputCapabilities, UnifiedParserOutput,
};
use crate::tool_calling::traits::Result;

/// Whitespace held before visible text is released past this size. Matches the v1 jail.
pub(crate) const MAX_HELD_BLANK_BYTES: usize = 4096;

/// Families that get the tool-only-turn rule. Keyed by canonical family name.
pub(crate) fn applies_to(canonical_family: &str) -> bool {
    matches!(canonical_family, "nemotron_v3" | "solar_open2")
}

/// Wrap `inner` with the tool-only-turn whitespace rule if its family gets it.
pub(crate) fn wrap(
    canonical_family: &str,
    inner: Box<dyn UnifiedParser>,
) -> Box<dyn UnifiedParser> {
    if !applies_to(canonical_family) {
        return inner;
    }
    let mut wrapped = BlankToolTurn::new(inner);
    wrapped.drop_after_each_call = canonical_family == "solar_open2";
    Box::new(wrapped)
}

/// Holds whitespace-only text until the turn shows whether it is framing.
struct BlankToolTurn {
    inner: Box<dyn UnifiedParser>,
    /// Whitespace-only text not yet released.
    held: String,
    /// Holding is over for this stream: visible text arrived or the cap was reached.
    closed: bool,
    /// This stream completed a tool call. A provisional delta does not count:
    /// `assemble` drops a call that never completes (truncated, or invalidated by
    /// a duplicate parameter), and the turn then has no call to frame.
    made_tool_call: bool,
    /// Solar Open2: a completed call drops held whitespace and holding restarts,
    /// so whitespace between and after calls goes even when the turn has prose.
    drop_after_each_call: bool,
}

impl BlankToolTurn {
    fn new(inner: Box<dyn UnifiedParser>) -> Self {
        Self {
            inner,
            held: String::new(),
            closed: false,
            made_tool_call: false,
            drop_after_each_call: false,
        }
    }

    /// Route one advance's events into `output`, holding whitespace-only text.
    fn filter(&mut self, events: UnifiedParserOutput, output: &mut UnifiedParserOutput) {
        for event in events {
            match event {
                UnifiedParserEvent::Text(text) if !self.closed => {
                    if text.trim().is_empty()
                        && self.held.len() + text.len() <= MAX_HELD_BLANK_BYTES
                    {
                        self.held.push_str(&text);
                        continue;
                    }
                    self.closed = true;
                    output.push_text(std::mem::take(&mut self.held));
                    output.push_text(text);
                }
                UnifiedParserEvent::ToolCall(call) => {
                    // Same rule `assemble` uses to keep a call.
                    self.made_tool_call |= call.complete;
                    if call.complete && self.drop_after_each_call {
                        self.held.clear();
                        self.closed = false;
                    }
                    output.push_call(call);
                }
                other => output.push_event(other),
            }
        }
    }

    /// Release held whitespace unchanged and stop holding.
    fn release(&mut self, output: &mut UnifiedParserOutput) {
        self.closed = true;
        output.push_text(std::mem::take(&mut self.held));
    }

    fn settle_tail(&mut self, tail: UnifiedParserOutput) -> UnifiedParserOutput {
        let mut filtered = UnifiedParserOutput::default();
        self.filter(tail, &mut filtered);
        if self.held.is_empty() {
            return filtered;
        }
        if self.made_tool_call {
            self.held.clear();
            self.closed = true;
            return filtered;
        }
        let mut output = UnifiedParserOutput::default();
        self.release(&mut output);
        output.append(&mut filtered);
        output
    }
}

impl UnifiedParser for BlankToolTurn {
    fn preserve_message_phases(&mut self, enabled: bool) {
        self.inner.preserve_message_phases(enabled);
    }

    fn input_capabilities(&self) -> UnifiedParserInputCapabilities {
        self.inner.input_capabilities()
    }

    fn initialize_request(&mut self, init: UnifiedParserInit) -> Result<()> {
        self.inner.initialize_request(init)
    }

    fn set_tool_call_policy(&mut self, policy: ToolCallPolicy) -> Result<()> {
        self.inner.set_tool_call_policy(policy)
    }

    fn set_response_framing(&mut self, framing: ResponseFraming) -> Result<()> {
        self.inner.set_response_framing(framing)
    }

    /// Token-id ingestion (GPT-OSS Harmony) gets the same rule as text deltas.
    fn parse_token_ids_into(
        &mut self,
        token_ids: &[u32],
        output: &mut UnifiedParserOutput,
    ) -> Result<()> {
        let mut advanced = UnifiedParserOutput::default();
        let result = self.inner.parse_token_ids_into(token_ids, &mut advanced);
        self.filter(advanced, output);
        if result.is_err() {
            self.release(output);
        }
        result
    }

    fn parse_decoded_pieces_into(
        &mut self,
        pieces: &[super::DecodedPiece<'_>],
        output: &mut UnifiedParserOutput,
    ) -> Result<()> {
        let mut advanced = UnifiedParserOutput::default();
        let result = self.inner.parse_decoded_pieces_into(pieces, &mut advanced);
        self.filter(advanced, output);
        if result.is_err() {
            self.release(output);
        }
        result
    }

    fn parse_token_texts_into(
        &mut self,
        token_texts: &[&str],
        output: &mut UnifiedParserOutput,
    ) -> Result<()> {
        let mut advanced = UnifiedParserOutput::default();
        let result = self
            .inner
            .parse_token_texts_into(token_texts, &mut advanced);
        self.filter(advanced, output);
        if result.is_err() {
            self.release(output);
        }
        result
    }

    fn parse_into(&mut self, delta: &str, output: &mut UnifiedParserOutput) -> Result<()> {
        let mut advanced = UnifiedParserOutput::default();
        let result = self.inner.parse_into(delta, &mut advanced);
        self.filter(advanced, output);
        if result.is_err() {
            // The error contract keeps committed output with the caller. Held
            // whitespace was committed by the inner parser, so it goes out too.
            self.release(output);
        }
        result
    }

    fn finish(&mut self) -> Result<UnifiedParserOutput> {
        let tail = self.inner.finish()?;
        Ok(self.settle_tail(tail))
    }

    fn finish_at_eos(&mut self) -> Result<UnifiedParserOutput> {
        let tail = self.inner.finish_at_eos()?;
        Ok(self.settle_tail(tail))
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

    fn reset(&mut self) -> String {
        // Held whitespace was never emitted, so it is unconsumed text like the inner
        // parser's buffer: return it first, in stream order, for the caller to recover.
        let mut remainder = std::mem::take(&mut self.held);
        self.closed = false;
        self.made_tool_call = false;
        remainder.push_str(&self.inner.reset());
        remainder
    }

    fn preserve_special_tokens(&self) -> bool {
        self.inner.preserve_special_tokens()
    }

    fn tool_call_id(&self, tool_index: usize) -> Option<&str> {
        self.inner.tool_call_id(tool_index)
    }
}

#[cfg(test)]
mod tests {
    use super::super::MessagePhase;
    use super::*;

    #[derive(Default)]
    struct LifecycleParser {
        preserve_phases: bool,
    }

    impl UnifiedParser for LifecycleParser {
        fn preserve_message_phases(&mut self, enabled: bool) {
            self.preserve_phases = enabled;
        }

        fn parse_into(&mut self, delta: &str, output: &mut UnifiedParserOutput) -> Result<()> {
            if delta == "CALL" {
                output.push_call(super::super::ToolCallDelta {
                    tool_index: 0,
                    name: Some("run".into()),
                    arguments: "{}".into(),
                    complete: true,
                });
            } else {
                if self.preserve_phases {
                    output.push_event(UnifiedParserEvent::MessageStart(MessagePhase::FinalAnswer));
                }
                output.push_text(delta);
            }
            Ok(())
        }

        fn finish(&mut self) -> Result<UnifiedParserOutput> {
            let mut output = UnifiedParserOutput::default();
            output.push_reasoning("ordinary");
            output.push_text("\n");
            Ok(output)
        }

        fn finish_at_eos(&mut self) -> Result<UnifiedParserOutput> {
            let mut output = UnifiedParserOutput::default();
            output.push_reasoning("eos");
            output.push_text("\n");
            Ok(output)
        }
    }

    #[test]
    fn message_phase_setting_reaches_the_inner_parser() {
        let mut wrapped = BlankToolTurn::new(Box::new(LifecycleParser::default()));
        wrapped.preserve_message_phases(true);
        let mut output = UnifiedParserOutput::default();
        wrapped.parse_into("Done.", &mut output).unwrap();
        assert!(matches!(
            output.events.first(),
            Some(UnifiedParserEvent::MessageStart(MessagePhase::FinalAnswer))
        ));
    }

    #[test]
    fn ordinary_and_eos_finish_keep_the_inner_lifecycle_and_blank_rule() {
        for eos in [false, true] {
            let mut wrapped = BlankToolTurn::new(Box::new(LifecycleParser::default()));
            let mut output = UnifiedParserOutput::default();
            wrapped.parse_into("\n", &mut output).unwrap();
            wrapped.parse_into("CALL", &mut output).unwrap();
            let tail = if eos {
                wrapped.finish_at_eos()
            } else {
                wrapped.finish()
            }
            .unwrap();
            assert_eq!(tail.events.len(), 1);
            assert!(
                matches!(&tail.events[0], UnifiedParserEvent::Reasoning(text) if text == if eos { "eos" } else { "ordinary" })
            );
            assert!(wrapped.held.is_empty());
        }
    }

    #[test]
    fn applies_only_to_nemotron_v3_and_solar_open2() {
        assert!(applies_to("nemotron_v3"));
        assert!(applies_to("solar_open2"));
        for family in [
            "qwen3",
            "qwen3_coder",
            "deepseek_v4",
            "deepseek_v41",
            "gpt_oss",
            "beam",
        ] {
            assert!(!applies_to(family), "{family}");
        }
    }

    /// The wrapper forwards the request-scoped tool-call policy (Beam supports one);
    /// without forwarding, the trait default would reject every non-default policy.
    #[test]
    fn tool_call_policy_reaches_the_wrapped_parser() {
        let policy = ToolCallPolicy {
            argument_framing: crate::ArgumentFraming::ConstrainedJson,
            ..Default::default()
        };
        let mut wrapped = BlankToolTurn::new(super::super::beam::beam_unified(&[]));
        wrapped.set_tool_call_policy(policy).unwrap();
    }
}
