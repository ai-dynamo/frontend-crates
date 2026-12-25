// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::events::{
    NativeToolCompletion, ReasoningPrefillState, ResponseFraming, ToolCallPolicy,
    UnifiedParserEvent, UnifiedParserInit, UnifiedParserInputCapabilities, UnifiedToolOutputMode,
};
use super::output::UnifiedParserOutput;
use super::parser::{UnifiedParser, UnifiedParserContinuation};
use crate::tool_calling::traits::Result;

/// Stderr instrumentation for the unified path under `DYNAMO_PARSERS_DEBUG`.
///
/// The tool-only registry has wrapped its parsers since audit B9 so a host can
/// confirm a Dynamo parser was selected and is parsing. The unified registry did
/// not, so setting the flag and seeing nothing was indistinguishable from the
/// parser never being reached — the exact question the flag is turned on to
/// answer. This mirrors `DebugToolParser`: announce at construction, report the
/// resolved request mode at initialize, and report each batch of updates.
pub(super) struct DebugUnifiedParser {
    pub(super) family: String,
    pub(super) inner: Box<dyn UnifiedParser>,
}

impl DebugUnifiedParser {
    pub(super) fn wrap(
        family: impl Into<String>,
        inner: Box<dyn UnifiedParser>,
    ) -> Box<dyn UnifiedParser> {
        if !crate::tool_calling::debug::debug_enabled() {
            return inner;
        }
        let family = family.into();
        crate::tool_calling::debug::emit(format_args!("UNIFIED family={family} created"));
        Box::new(Self { family, inner })
    }

    pub(super) fn log(&self, method: &str, deltas: &[UnifiedParserEvent]) {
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

pub(super) struct DebugContinuation {
    pub(super) family: String,
    pub(super) inner: Box<dyn UnifiedParserContinuation>,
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

    fn set_response_framing(&mut self, framing: ResponseFraming) -> Result<()> {
        self.inner.set_response_framing(framing)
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

    fn parse_token_texts_into(
        &mut self,
        token_texts: &[&str],
        output: &mut UnifiedParserOutput,
    ) -> Result<()> {
        let mut mine = UnifiedParserOutput::default();
        let result = self.inner.parse_token_texts_into(token_texts, &mut mine);
        self.log("push_token_texts", &mine.events);
        output.append(&mut mine);
        result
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

    fn parse_decoded_pieces_into(
        &mut self,
        pieces: &[super::DecodedPiece<'_>],
        output: &mut UnifiedParserOutput,
    ) -> Result<()> {
        let mut mine = UnifiedParserOutput::default();
        let result = self.inner.parse_decoded_pieces_into(pieces, &mut mine);
        self.log("push_pieces", &mine.events);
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
