// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;

use super::{UnifiedParserEvent, UnifiedParserOutput};
use anyhow::Result;

pub(super) const GUIDED_LITERAL_ESCAPE: char = '\u{e000}';

// Distinct suffixes keep adjacent triggers and literal escapes reversible.
pub(super) fn shield_guided_literals(text: &str, trigger: char) -> String {
    let mut shielded = String::with_capacity(text.len());
    for ch in text.chars() {
        if ch == GUIDED_LITERAL_ESCAPE {
            shielded.push(GUIDED_LITERAL_ESCAPE);
            shielded.push('e');
        } else if ch == trigger {
            shielded.push(GUIDED_LITERAL_ESCAPE);
            shielded.push('l');
        } else {
            shielded.push(ch);
        }
    }
    shielded
}

pub(super) fn restore_guided_literals(text: &str, trigger: char) -> String {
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
                    restored.push(trigger);
                }
                _ => restored.push(ch),
            }
        } else {
            restored.push(ch);
        }
    }
    restored
}

pub(super) fn restore_events(output: &mut UnifiedParserOutput, trigger: char) {
    for event in &mut output.events {
        match event {
            UnifiedParserEvent::Text(text) | UnifiedParserEvent::Reasoning(text) => {
                if text.contains(GUIDED_LITERAL_ESCAPE) {
                    *text = restore_guided_literals(text, trigger);
                }
            }
            UnifiedParserEvent::ToolCall(call) => {
                if call.arguments.contains(GUIDED_LITERAL_ESCAPE) {
                    call.arguments = restore_guided_literals(&call.arguments, trigger);
                }
            }
            UnifiedParserEvent::MessageStart(_)
            | UnifiedParserEvent::MessageEnd
            | UnifiedParserEvent::ToolCallAbandoned { .. } => {}
        }
    }
}

/// Request-local decoder for a contiguous run of ordinary IDs. Append only
/// stable UTF-8. A control ID or EOF ends the run and resets its context.
pub trait OrdinaryDecoder: Send {
    fn push(&mut self, id: u32, text: &mut String) -> Result<()>;
    fn finish_span(&mut self, text: &mut String) -> Result<()>;
}

/// Binds a family's dedicated IDs to the request's ordinary decoder.
pub struct TokenDecoder {
    controls: HashMap<u32, &'static str>,
    ordinary: Box<dyn OrdinaryDecoder>,
    pub(super) cut: bool,
}

impl TokenDecoder {
    pub fn new(
        controls: impl IntoIterator<Item = (u32, &'static str)>,
        ordinary: impl OrdinaryDecoder + 'static,
    ) -> Self {
        Self {
            controls: controls.into_iter().collect(),
            ordinary: Box::new(ordinary),
            cut: false,
        }
    }

    /// The lookup appends a rank's original bytes, including partial scalars.
    pub fn byte_bpe(
        controls: impl IntoIterator<Item = (u32, &'static str)>,
        lookup: impl Fn(u32, &mut Vec<u8>) -> Result<()> + Send + 'static,
    ) -> Self {
        Self::new(
            controls,
            ByteBpe {
                lookup,
                pending: Vec::new(),
            },
        )
    }

    pub fn control(&self, id: u32) -> Option<&'static str> {
        self.controls.get(&id).copied()
    }

    /// Append stable ordinary text, returning a control separately. A host
    /// can drive a second decoder with the same configuration for stop matching.
    pub fn step(&mut self, id: u32, text: &mut String) -> Result<Option<&'static str>> {
        if let Some(marker) = self.control(id) {
            self.ordinary.finish_span(text)?;
            Ok(Some(marker))
        } else {
            self.ordinary.push(id, text)?;
            Ok(None)
        }
    }

    pub(super) fn project(&mut self, ids: &[u32], limit: Option<usize>) -> Result<String> {
        anyhow::ensure!(!self.cut, "token input already ended at a visible stop");
        let mut projected = String::new();
        let mut text = String::new();
        for &id in ids {
            if let Some(marker) = self.step(id, &mut text)? {
                anyhow::ensure!(limit.is_none(), "a control ID must be consumed whole");
                projected.push_str(&shield_guided_literals(&text, '<'));
                text.clear();
                projected.push_str(marker);
            }
        }
        if let Some(end) = limit {
            self.cut = true;
            anyhow::ensure!(text.is_char_boundary(end), "invalid decoded token prefix");
            text.truncate(end);
        }
        if projected.is_empty() && !text.contains(['<', GUIDED_LITERAL_ESCAPE]) {
            return Ok(text);
        }
        projected.push_str(&shield_guided_literals(&text, '<'));
        Ok(projected)
    }

    pub(super) fn finish(&mut self) -> Result<String> {
        let mut tail = String::new();
        self.ordinary.finish_span(&mut tail)?;
        if self.cut {
            tail.clear();
        }
        Ok(shield_guided_literals(&tail, '<'))
    }
}

struct ByteBpe<F> {
    lookup: F,
    pending: Vec<u8>,
}

impl<F: Fn(u32, &mut Vec<u8>) -> Result<()> + Send> OrdinaryDecoder for ByteBpe<F> {
    fn push(&mut self, id: u32, text: &mut String) -> Result<()> {
        (self.lookup)(id, &mut self.pending)?;
        let mut rest = self.pending.as_slice();
        loop {
            match std::str::from_utf8(rest) {
                Ok(valid) => {
                    text.push_str(valid);
                    self.pending.clear();
                    return Ok(());
                }
                Err(error) => {
                    let (valid, tail) = rest.split_at(error.valid_up_to());
                    text.push_str(std::str::from_utf8(valid).unwrap());
                    rest = tail;
                    let Some(len) = error.error_len() else { break };
                    text.push(char::REPLACEMENT_CHARACTER);
                    rest = &rest[len..];
                }
            }
        }
        self.pending.drain(..self.pending.len() - rest.len());
        Ok(())
    }

    fn finish_span(&mut self, text: &mut String) -> Result<()> {
        if !self.pending.is_empty() {
            text.push(char::REPLACEMENT_CHARACTER);
            self.pending.clear();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_tail_ends_at_controls_and_eof() {
        let mut decoder = TokenDecoder::byte_bpe([(256, "<|close|>")], |id, bytes| {
            bytes.push(u8::try_from(id)?);
            Ok(())
        });
        assert_eq!(decoder.project(&[0xff, 0xe4], None).unwrap(), "�");
        assert_eq!(decoder.project(&[256, 0xe4], None).unwrap(), "�<|close|>");
        assert_eq!(decoder.finish().unwrap(), "�");
        assert_eq!(decoder.finish().unwrap(), "");
        let literal = "[\u{e000}l[";
        let shielded = shield_guided_literals(literal, '[');
        assert!(!shielded.contains('['));
        assert_eq!(restore_guided_literals(&shielded, '['), literal);
    }
}
