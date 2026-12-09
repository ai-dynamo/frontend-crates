// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::events::{
    NativeToolCompletion, ReasoningPrefillState, ResponseFraming, ToolCallPolicy, UnifiedEvent,
    UnifiedParserEvent, UnifiedParserInit, UnifiedParserInputCapabilities,
    UnifiedParserStartingState, UnifiedToolOutputMode,
};
use super::output::{UnifiedParserOutput, assemble};
use crate::tool_calling::traits::Result;

/// An immutable parser-owned checkpoint. Forks omit previously emitted output
/// and keep independent generated state. Unsupported families/modes fall back
/// to ordinary initialization instead of pretending to support continuation.
pub trait UnifiedParserContinuation: Send {
    fn fork(&self) -> Result<Box<dyn UnifiedParser>>;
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

    /// Apply the request-scoped answer framing before parsing starts. Every
    /// registered family accepts it. Unlike [`Self::set_tool_call_policy`], the
    /// default accepts and ignores it, so a parser written before the framing
    /// existed keeps parsing as it did.
    fn set_response_framing(&mut self, _framing: ResponseFraming) -> Result<()> {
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

    /// Feed visible pieces to a parser constructed for decoded input. Ordinary
    /// text may contain literal marker spellings. Unknown controls fail the push.
    fn parse_decoded_pieces_into(
        &mut self,
        _pieces: &[super::DecodedPiece<'_>],
        _output: &mut UnifiedParserOutput,
    ) -> Result<()> {
        anyhow::bail!("this unified parser does not support decoded pieces")
    }

    /// Feed one chunk as the decoded texts of the tokens that produced it, in order.
    ///
    /// A family whose control markers are single tokens reads the boundaries to tell a
    /// marker token from the same spelling written with ordinary tokens (prose that
    /// quotes the markup). The default parses the joined text.
    fn parse_token_texts_into(
        &mut self,
        token_texts: &[&str],
        output: &mut UnifiedParserOutput,
    ) -> Result<()> {
        self.parse_into(&token_texts.concat(), output)
    }

    /// Flush buffered partial state at end of stream.
    ///
    /// Open reasoning is promoted here rather than dropped or leaked as text,
    /// and the default policy drops an unrecoverable partial tool call (policy P2).
    /// Under Reject, malformed calls error. An error returns no output from this
    /// advance, including events committed before it; `reset` recovers only bytes
    /// that remain uncommitted, not those earlier events.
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
