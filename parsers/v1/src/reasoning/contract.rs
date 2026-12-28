// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[derive(Debug, Clone, Default)]
pub struct ParserResult {
    /// The normal text outside of reasoning blocks.
    pub normal_text: String,

    /// The extracted reasoning text from within reasoning blocks.
    pub reasoning_text: String,
}

/// Ownership established by a reasoning parser, retained until tool parsing.
/// Native marker-based tool parsing must not reparse literal content. Request-level
/// required/named JSON formats retain their authoritative interpretation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NormalTextSegment {
    /// Visible content whose ownership was established upstream.
    Literal(String),
    /// Bytes that still require the selected tool parser's interpretation.
    Protocol(String),
}

#[derive(Debug, Clone, Default)]
pub struct ReasoningOutput {
    pub reasoning_text: String,
    pub normal_segments: Vec<NormalTextSegment>,
}

impl From<ParserResult> for ReasoningOutput {
    fn from(result: ParserResult) -> Self {
        Self {
            reasoning_text: result.reasoning_text,
            normal_segments: if result.normal_text.is_empty() {
                Vec::new()
            } else {
                vec![NormalTextSegment::Protocol(result.normal_text)]
            },
        }
    }
}

impl ParserResult {
    pub fn get_some_reasoning(&self) -> Option<String> {
        if self.reasoning_text.is_empty() {
            None
        } else {
            Some(self.reasoning_text.clone())
        }
    }

    pub fn get_some_normal_text(&self) -> Option<String> {
        if self.normal_text.is_empty() {
            None
        } else {
            Some(self.normal_text.clone())
        }
    }
}

pub trait ReasoningParser: Send + std::fmt::Debug {
    /// Context-preserving standalone handoff to a downstream tool parser.
    /// The default preserves the legacy protocol interpretation.
    fn detect_and_parse_reasoning_with_context(
        &mut self,
        text: &str,
        token_ids: &[u32],
    ) -> ReasoningOutput {
        self.detect_and_parse_reasoning(text, token_ids).into()
    }

    fn parse_reasoning_streaming_with_context(
        &mut self,
        text: &str,
        token_ids: &[u32],
    ) -> ReasoningOutput {
        self.parse_reasoning_streaming_incremental(text, token_ids)
            .into()
    }

    fn finish_reasoning_stream_with_context(&mut self) -> ReasoningOutput {
        self.finish_reasoning_stream().into()
    }

    /// Parses a standalone, non-streaming input chunk. Implementations may reset or ignore
    /// internal streaming state and should return the split of normal vs reasoning text for
    /// this complete input. This legacy projection does not retain literal vs
    /// protocol ownership; use the context method when composing with tools.
    fn detect_and_parse_reasoning(&mut self, text: &str, token_ids: &[u32]) -> ParserResult;

    /// Parses a streaming chunk and updates internal state. The return value should be the
    /// delta: only the newly discovered normal and reasoning text attributable to this chunk
    /// (not the cumulative totals). This legacy projection does not retain literal
    /// vs protocol ownership; use the context method when composing with tools.
    fn parse_reasoning_streaming_incremental(
        &mut self,
        text: &str,
        token_ids: &[u32],
    ) -> ParserResult;

    /// Finalizes a stream after the last chunk, before parser state is dropped.
    ///
    /// Incremental parsing may buffer a partial delimiter prefix instead of
    /// emitting it immediately because the next chunk could complete a marker
    /// like `<think>` or `</think>`. At EOF, no next chunk is coming, so the
    /// parser must flush the undecided bytes as normal or reasoning text based
    /// on its current state.
    ///
    /// Callers must call this once the stream ends, including when the last
    /// chunk carries a `finish_reason` such as `length` or `stop`. Inside
    /// reasoning, a chunk ending in any prefix of the close marker, even a
    /// single `<` for `</think>` or `[` for `[/THINK]`, is held back, and that
    /// text is only returned here.
    fn finish_reasoning_stream(&mut self) -> ParserResult {
        ParserResult::default()
    }

    /// Override the parser's initial reasoning state. When called with `true`, the parser
    /// starts in reasoning mode without waiting for the start token in the completion stream.
    /// Use this when the chat template already injected the start token (e.g., `<think>`)
    /// into the prompt, so it won't appear in the model's output.
    fn set_in_reasoning(&mut self, _in_reasoning: bool) {
        // Default no-op for parsers that don't support per-request overrides.
    }
}
