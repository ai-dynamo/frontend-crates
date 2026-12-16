// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::events::{UnifiedEvent, UnifiedParserEvent};
use crate::tool_calling::arguments::parsed_json_literal;
use crate::tool_calling::scan::push_run;
use crate::tool_calling::traits::{ToolCallDelta, ToolParseResult};
use std::collections::BTreeMap;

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
///   the new bytes may have merged into `events[n - 1]`. Use [`super::UnifiedParserExt::push`],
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
    pub(super) fn push_event(&mut self, event: UnifiedParserEvent) {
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

    /// Mark a provisional tool call as abandoned during parser recovery.
    pub fn push_abandoned_call(&mut self, tool_index: usize) {
        self.events
            .push(UnifiedParserEvent::ToolCallAbandoned { tool_index });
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
        match delta {
            UnifiedParserEvent::ToolCall(call) => raw
                .entry(call.tool_index)
                .or_default()
                .push_str(&call.arguments),
            UnifiedParserEvent::ToolCallAbandoned { tool_index } => {
                raw.remove(tool_index);
            }
            _ => {}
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
    let mut incomplete_positions = Vec::new();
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
            UnifiedParserEvent::ToolCallAbandoned { tool_index } => {
                if let Some((position, _, _)) = calls.remove(&tool_index) {
                    incomplete_positions.push(position);
                }
            }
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
                UnifiedParserEvent::ToolCallAbandoned { tool_index } => {
                    out.calls.retain(|call| call.tool_index != tool_index);
                }
            }
        }
        out
    }
}
