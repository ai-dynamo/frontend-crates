// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{UnifiedParserEvent, UnifiedParserOutput};

/// The host decodes ordinary IDs and admits only whole control IDs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodedPiece<'a> {
    Control(u32),
    Text(&'a str),
}

pub(super) const GUIDED_LITERAL_ESCAPE: char = '\u{e000}';

// Distinct suffixes keep adjacent '<' and literal escapes reversible.
pub(super) fn shield_guided_literals(text: &str) -> String {
    let mut shielded = String::with_capacity(text.len());
    for ch in text.chars() {
        if ch == GUIDED_LITERAL_ESCAPE {
            shielded.push(GUIDED_LITERAL_ESCAPE);
            shielded.push('e');
        } else if ch == '<' {
            shielded.push(GUIDED_LITERAL_ESCAPE);
            shielded.push('l');
        } else {
            shielded.push(ch);
        }
    }
    shielded
}

pub(super) fn restore_guided_literals(text: &str) -> String {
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
                    restored.push('<');
                }
                _ => restored.push(ch),
            }
        } else {
            restored.push(ch);
        }
    }
    restored
}

pub(super) fn restore_events(output: &mut UnifiedParserOutput) {
    for event in &mut output.events {
        match event {
            UnifiedParserEvent::Text(text) | UnifiedParserEvent::Reasoning(text) => {
                if text.contains(GUIDED_LITERAL_ESCAPE) {
                    *text = restore_guided_literals(text);
                }
            }
            UnifiedParserEvent::ToolCall(call) => {
                if call.arguments.contains(GUIDED_LITERAL_ESCAPE) {
                    call.arguments = restore_guided_literals(&call.arguments);
                }
            }
            UnifiedParserEvent::MessageStart(_)
            | UnifiedParserEvent::MessageEnd
            | UnifiedParserEvent::ToolCallAbandoned { .. } => {}
        }
    }
}
