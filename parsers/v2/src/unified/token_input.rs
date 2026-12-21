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
pub(super) const GUIDED_LITERAL_LT: char = '\u{e001}';

// One character per '<': a parser holdback cannot split it, and a grammar
// cannot read part of it as an identifier.
pub(crate) fn shield_guided_literals(text: &str) -> String {
    let mut shielded = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '<' => shielded.push(GUIDED_LITERAL_LT),
            GUIDED_LITERAL_ESCAPE | GUIDED_LITERAL_LT => {
                shielded.push(GUIDED_LITERAL_ESCAPE);
                shielded.push(ch);
            }
            _ => shielded.push(ch),
        }
    }
    shielded
}

pub(crate) fn restore_guided_literals(text: &str) -> String {
    let mut restored = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            GUIDED_LITERAL_LT => restored.push('<'),
            GUIDED_LITERAL_ESCAPE => restored.push(
                chars
                    .next_if(|next| matches!(*next, GUIDED_LITERAL_ESCAPE | GUIDED_LITERAL_LT))
                    .unwrap_or(ch),
            ),
            _ => restored.push(ch),
        }
    }
    restored
}

pub(super) fn restore_events(output: &mut UnifiedParserOutput) {
    for event in &mut output.events {
        match event {
            UnifiedParserEvent::Text(text) | UnifiedParserEvent::Reasoning(text) => {
                if text.contains([GUIDED_LITERAL_ESCAPE, GUIDED_LITERAL_LT]) {
                    *text = restore_guided_literals(text);
                }
            }
            UnifiedParserEvent::ToolCall(call) => {
                for text in call.name.iter_mut().chain([&mut call.arguments]) {
                    if text.contains([GUIDED_LITERAL_ESCAPE, GUIDED_LITERAL_LT]) {
                        *text = restore_guided_literals(text);
                    }
                }
            }
            UnifiedParserEvent::MessageStart(_)
            | UnifiedParserEvent::MessageEnd
            | UnifiedParserEvent::ToolCallAbandoned { .. } => {}
        }
    }
}
