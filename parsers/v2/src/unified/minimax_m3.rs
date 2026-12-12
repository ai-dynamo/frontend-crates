// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Streaming XML-ish tool-call parser for MiniMax-M3.
//!
//! MiniMax-M3 prefixes every tag with the namespace token `]<]minimax[>[` and
//! names parameters by their TAG (not a `name=` attribute):
//!   `]<]minimax[>[<tool_call>
//!    ]<]minimax[>[<invoke name="NAME">
//!    ]<]minimax[>[<KEY>value]<]minimax[>[</KEY>
//!    ]<]minimax[>[</invoke>
//!    ]<]minimax[>[</tool_call>`
//! plus a bare `]<]minimax[>[<invoke ...>...</invoke>` back-off form when the
//! outer wrapper is absent.
//!
use crate::tool_calling::scan::{
    BareRecoveryLatch, GuidedInvokePrefix, GuidedInvokePrefixContext, InvokeBoundary,
    InvokeBoundaryFactory, InvokeEmitter, InvokeLatch, ReasoningSpec, WrappedBlockScanner,
    WrappedBlockSpec, marker_prefix_suffix_len,
};
use crate::tool_calling::v1core::{MiniMaxM3ParserConfig, ToolDefinition};

use super::{GuidedRouted, MalformedToolCall, ScannerUnified, UnifiedParser};
use crate::tool_calling::traits::{Tool, ToolCallDelta};
use crate::tool_calling::v1core::xml::minimax_m3_parser::{
    M3ParameterKind, M3Tools, camel_case_name, closing_tag_matches, parse_invoke_name,
};
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

/// The namespace token emitted before every M3 tag.
const NS: &str = "]<]minimax[>[";
pub(super) const BLOCK_START: &str = "]<]minimax[>[<tool_call>";
const BLOCK_END: &str = "]<]minimax[>[</tool_call>";
/// Bare `<invoke` (no trailing `>`): matches both `<invoke name="...">` and the
/// malformed nameless `<invoke>` (whose parse yields no call and is dropped).
pub(super) const FUNCTION_START: &str = "]<]minimax[>[<invoke";
const FUNCTION_END: &str = "]<]minimax[>[</invoke>";
/// Every closing tag starts with this.
const CLOSE_PREFIX: &str = "]<]minimax[>[</";

pub(super) fn batch_native_call_end(input: &str) -> Option<usize> {
    fn invoke_end(input: &str) -> Option<usize> {
        input.starts_with(FUNCTION_START).then_some(())?;
        // Batch inference has no tool schema. Require a confirmed boundary;
        // the streaming parser's EOF recovery is not evidence of a full call.
        M3InvokeBoundary {
            require_balanced_tags: true,
            ..Default::default()
        }
        .end_append(input, "", false, 0)
    }

    let Some(mut tail) = input.strip_prefix(BLOCK_START) else {
        return invoke_end(input);
    };
    loop {
        tail = tail.trim_start();
        if tail.starts_with(BLOCK_END) {
            return Some(input.len() - tail.len() + BLOCK_END.len());
        }
        tail = &tail[invoke_end(tail)?..];
    }
}

fn spec(tools: Arc<M3Tools>) -> WrappedBlockSpec {
    WrappedBlockSpec {
        family: "minimax_m3",
        block_starts: vec![BLOCK_START.to_string()],
        block_ends: vec![BLOCK_END.to_string()],
        invoke_start: FUNCTION_START.to_string(),
        invoke_end: FUNCTION_END.to_string(),
        orphan_markers: vec![BLOCK_END.to_string()],
        // BLOCK_END is held back too: after a bare-invoke recovery latches
        // suppression, a split closing marker must be retained whole so the
        // orphan-close path (which clears the latch) can match it.
        holdback_markers: vec![
            BLOCK_START.to_string(),
            FUNCTION_START.to_string(),
            BLOCK_END.to_string(),
        ],
        bare_recovery_latch: BareRecoveryLatch::Set,
        invoke_latch: InvokeLatch::IfEmitted,
        drop_invoke_crossing_block_end: false,
        // Every wrapped family's markers are special tokens today.
        preserve_special_tokens: true,
        invoke_boundary_factory: Some(InvokeBoundaryFactory::Configured(Arc::new(move || {
            Box::new(M3InvokeBoundary {
                tools: tools.clone(),
                ..Default::default()
            })
        }))),
        narrated_invoke_header_end: None,
    }
}

/// The shared scanner owns channels and buffering. This cursor only locates an
/// invoke's closing tag: reserved markers inside a parameter belong to its value.
#[derive(Default)]
struct M3InvokeBoundary {
    tools: Arc<M3Tools>,
    require_balanced_tags: bool,
    name: Option<String>,
    cursor: usize,
    tag_scanned: usize,
    path: Vec<String>,
    /// Open tags on `path` per `camel_case_name`, so a closer finds out in
    /// constant time whether any open tag matches it.
    open_names: HashMap<String, usize>,
    /// The open string's tag; its first equivalent closer ends it.
    literal_name: Option<String>,
    /// A closer named no open tag, so the invoke is malformed and its next
    /// `</invoke>` ends it.
    malformed: bool,
    parameter_only: bool,
    fallback_end: Option<usize>,
    completed_end: Option<usize>,
    guided_scanned: usize,
    guided_name_closed: bool,
    guided_native: bool,
    #[cfg(test)]
    examined: usize,
}

impl M3InvokeBoundary {
    fn push_tag(&mut self, tag: &str) {
        *self.open_names.entry(camel_case_name(tag)).or_default() += 1;
        self.path.push(tag.to_string());
    }

    fn truncate_tags(&mut self, len: usize) {
        for tag in self.path.drain(len..) {
            if let Some(count) = self.open_names.get_mut(&camel_case_name(&tag)) {
                *count -= 1;
            }
        }
    }
}

impl InvokeBoundary for M3InvokeBoundary {
    fn owns_guided_prefix(&self) -> bool {
        true
    }

    fn is_guided_invoke_marker(&self, marker: &str) -> bool {
        marker == FUNCTION_START
    }

    fn guided_prefix_append(
        &mut self,
        candidate: &str,
        _append: &str,
        context: GuidedInvokePrefixContext,
    ) -> Option<GuidedInvokePrefix> {
        // Guided generation sometimes retains this unclosed native header
        // before the JSON payload. A complete header instead owns a native body.
        const PREFIX: &str = "]<]minimax[>[<invoke name=\"";
        if self.guided_native {
            return Some(GuidedInvokePrefix::NativeBody);
        }
        if self.guided_scanned == 0 {
            if PREFIX.starts_with(candidate) {
                return Some(GuidedInvokePrefix::Pending);
            }
            if !candidate.starts_with(PREFIX) {
                return Some(GuidedInvokePrefix::NoMatch);
            }
            self.guided_scanned = PREFIX.len();
        }
        while self.guided_scanned < candidate.len() {
            let ch = candidate[self.guided_scanned..].chars().next()?;
            if matches!(ch, '{' | '[') {
                let len = if self.guided_name_closed {
                    self.guided_scanned
                } else {
                    PREFIX.len()
                };
                return Some(if context.outside_reasoning {
                    GuidedInvokePrefix::Match(len)
                } else {
                    GuidedInvokePrefix::Strip(len)
                });
            }
            if context.followed_by_competing_marker || ch == '<' {
                return Some(GuidedInvokePrefix::Strip(PREFIX.len()));
            }
            if ch == '>' && self.guided_name_closed {
                self.guided_native = true;
                return Some(GuidedInvokePrefix::NativeBody);
            }
            self.guided_name_closed |= ch == '"';
            self.guided_scanned += ch.len_utf8();
        }
        Some(GuidedInvokePrefix::Pending)
    }

    fn end_append(
        &mut self,
        candidate: &str,
        _append: &str,
        flush: bool,
        _index: usize,
    ) -> Option<usize> {
        if let Some(end) = self.completed_end {
            return Some(end);
        }
        // A malformed parameter never completes; the whole invoke reports it.
        if self.parameter_only && self.malformed {
            return None;
        }
        loop {
            if let Some(open) = self.literal_name.take() {
                // Every byte of a string, markers included, is its value up to
                // the first complete closer that names it.
                let Some(relative) = candidate[self.cursor..].find(CLOSE_PREFIX) else {
                    let tail = &candidate[self.cursor..];
                    self.cursor = candidate.len() - marker_prefix_suffix_len(tail, [CLOSE_PREFIX]);
                    self.literal_name = Some(open);
                    return if flush { self.fallback_end } else { None };
                };
                let start = self.cursor + relative;
                let name_start = start + CLOSE_PREFIX.len();
                let scan_from = self.tag_scanned.max(name_start);
                // A namespace still arriving holds a '>' that ends no closer.
                let settled =
                    candidate.len() - marker_prefix_suffix_len(&candidate[scan_from..], [NS]);
                let next_tag = candidate[scan_from..].find(NS).map(|at| scan_from + at);
                let Some(gt) = candidate[scan_from..next_tag.unwrap_or(settled)]
                    .find('>')
                    .map(|at| scan_from + at)
                else {
                    self.literal_name = Some(open);
                    if next_tag.is_some() {
                        // A namespace before '>': these bytes are not a closer.
                        self.tag_scanned = 0;
                        self.cursor = name_start;
                        continue;
                    }
                    self.cursor = start;
                    self.tag_scanned = settled;
                    return if flush { self.fallback_end } else { None };
                };
                self.tag_scanned = 0;
                self.cursor = gt + 1;
                let name = &candidate[name_start..gt];
                if !closing_tag_matches(&open, name) {
                    if name == "invoke" && self.fallback_end.is_none() {
                        self.fallback_end = Some(self.cursor);
                    }
                    self.literal_name = Some(open);
                    continue;
                }
                self.truncate_tags(self.path.len() - 1);
                self.fallback_end = None;
                if self.path.is_empty() && self.parameter_only {
                    self.completed_end = Some(self.cursor);
                    return self.completed_end;
                }
                continue;
            }
            let Some(relative) = candidate[self.cursor..].find(NS) else {
                break;
            };
            #[cfg(test)]
            {
                self.examined += relative + NS.len();
            }
            let start = self.cursor + relative;
            let tag_start = start + NS.len();
            if tag_start == candidate.len() {
                self.cursor = start;
                return if flush { self.fallback_end } else { None };
            }
            if !candidate[tag_start..].starts_with('<') {
                self.cursor = tag_start;
                continue;
            }
            let scan_from = self.tag_scanned.max(tag_start + 1);
            // A namespace still arriving holds a '>' that ends no tag.
            let settled = candidate.len() - marker_prefix_suffix_len(&candidate[scan_from..], [NS]);
            let end = candidate[scan_from..settled]
                .find('>')
                .map(|at| scan_from + at);
            // A new namespace before the terminator belongs to a new tag. The
            // preceding unterminated tag-looking bytes are argument data.
            if let Some(next) = candidate[scan_from..].find(NS).map(|at| scan_from + at)
                && end.is_none_or(|end| next < end)
            {
                self.cursor = next;
                self.tag_scanned = 0;
                continue;
            }
            #[cfg(test)]
            {
                self.examined += end.map_or(candidate.len() - scan_from, |end| end - scan_from + 1);
            }
            let Some(end) = end else {
                self.cursor = start;
                self.tag_scanned =
                    candidate.len() - marker_prefix_suffix_len(&candidate[scan_from..], [NS]);
                return flush.then_some(self.fallback_end).flatten();
            };
            self.tag_scanned = 0;
            let tag = &candidate[tag_start + 1..end];
            self.cursor = end + 1;
            if start == 0
                && let Some(attributes) = tag.strip_prefix("invoke")
            {
                self.name = parse_invoke_name(attributes);
            } else if let Some(name) = tag.strip_prefix('/') {
                if name == "invoke" && self.path.is_empty() {
                    if self.require_balanced_tags && self.name.as_deref().is_none_or(str::is_empty)
                    {
                        return None;
                    }
                    self.completed_end = Some(self.cursor);
                    return self.completed_end;
                }
                // Without the schema, a mismatched closer may be literal
                // data in the current parameter. It cannot confirm an end.
                if self.require_balanced_tags
                    && self
                        .path
                        .last()
                        .is_none_or(|part| !closing_tag_matches(part, name))
                {
                    return None;
                }
                if self
                    .open_names
                    .get(&camel_case_name(name))
                    .is_some_and(|count| *count > 0)
                {
                    let at = self
                        .path
                        .iter()
                        .rposition(|part| closing_tag_matches(part, name))
                        .expect("a counted open tag matches");
                    self.truncate_tags(at);
                    if self.path.is_empty() {
                        self.fallback_end = None;
                        if self.parameter_only {
                            self.completed_end = Some(self.cursor);
                            return self.completed_end;
                        }
                    }
                } else if name == "invoke" {
                    // A malformed invoke ends at its first `</invoke>` that closes
                    // no open parameter and lies outside a string.
                    if self.malformed {
                        self.completed_end = Some(self.cursor);
                        return self.completed_end;
                    }
                    if self.fallback_end.is_none() {
                        self.fallback_end = Some(self.cursor);
                    }
                } else {
                    // A closer that names no open tag makes the invoke malformed.
                    // The schema path stays until a known closer unwinds it.
                    self.malformed = true;
                    if self.parameter_only {
                        return None;
                    }
                }
            } else if !tag.is_empty() {
                self.push_tag(tag);
                if self.name.as_deref().is_some_and(|name| {
                    matches!(
                        self.tools.path_kind(name, &self.path),
                        M3ParameterKind::LiteralString
                    )
                }) {
                    self.literal_name = Some(tag.to_string());
                }
            }
        }
        #[cfg(test)]
        {
            self.examined += candidate.len() - self.cursor;
        }
        self.cursor = candidate.len() - marker_prefix_suffix_len(&candidate[self.cursor..], [NS]);
        if flush { self.fallback_end } else { None }
    }

    fn opens(&self, _text: &str, _at: usize) -> bool {
        true
    }
    fn holdback(&self, _text: &str) -> usize {
        0
    }
    fn resync(&mut self, _text: &str, _flush: bool, _index: usize) -> Option<usize> {
        None
    }
    fn reset(&mut self) {
        *self = Self {
            tools: self.tools.clone(),
            ..Self::default()
        };
    }
}

/// Append-only argument emission, with final typing owned by the shared value converter.
struct M3Emitter {
    config: MiniMaxM3ParserConfig,
    tools: Arc<M3Tools>,
    partial: Option<PartialArguments>,
    header_scanned: usize,
    header_rejected: bool,
}

struct PartialArguments {
    name: String,
    header_end: usize,
    emitted: String,
    cursor: usize,
    tag_scanned: usize,
    seen: HashSet<String>,
    /// Parameters whose JSON text has gone out, as (parameter, value text), so a
    /// close that no longer extends `emitted` can append only what changed.
    members: Vec<(String, String)>,
    active: Option<PartialParameter>,
    blocked: bool,
}

struct PartialParameter {
    name: String,
    start: usize,
    boundary: M3InvokeBoundary,
}

impl InvokeEmitter for M3Emitter {
    fn abandon_invoke(&mut self) {
        self.partial = None;
        self.header_scanned = 0;
        self.header_rejected = false;
    }

    fn parse_partial_invoke(
        &mut self,
        invoke: &str,
        tool_index: usize,
    ) -> anyhow::Result<Option<ToolCallDelta>> {
        if self.header_rejected {
            return Ok(None);
        }
        if self.partial.is_none() {
            let scan_from = self.header_scanned.max(FUNCTION_START.len());
            let Some(end) = invoke[scan_from..].find('>').map(|at| at + scan_from) else {
                self.header_scanned = invoke.len();
                return Ok(None);
            };
            let Some(name) = parse_invoke_name(&invoke[FUNCTION_START.len()..end])
                .filter(|name| !name.is_empty())
            else {
                self.header_rejected = true;
                return Ok(None);
            };
            self.partial = Some(PartialArguments {
                name,
                header_end: end + 1,
                emitted: String::new(),
                cursor: end + 1,
                tag_scanned: 0,
                seen: HashSet::new(),
                members: Vec::new(),
                active: None,
                blocked: false,
            });
        }
        let partial = self.partial.as_mut().expect("initialized above");
        if partial.blocked {
            return Ok(None);
        }
        let mut arguments = String::new();
        loop {
            if let Some(active) = &mut partial.active {
                {
                    // Reuse the schema-aware cursor so nested strings own
                    // their literal tags while this typed parameter is open.
                    let end = active.boundary.end_append(invoke, "", false, tool_index);
                    let Some(end) = end else {
                        break;
                    };
                    // Reuse the sole value converter for this completed parameter.
                    // The original header avoids re-quoting a model-supplied name.
                    let one_parameter = format!(
                        "{}{}{FUNCTION_END}",
                        &invoke[..partial.header_end],
                        &invoke[active.start..end]
                    );
                    // A malformed parameter stops streaming; the completed invoke
                    // then drops the call.
                    let parsed = match self.tools.parse_invoke(&one_parameter, &self.config) {
                        Err(error) if error.is::<MalformedToolCall>() => None,
                        parsed => parsed?,
                    };
                    let Some((_, typed)) = parsed else {
                        partial.blocked = true;
                        break;
                    };
                    arguments.push(if partial.emitted.is_empty() && arguments.is_empty() {
                        '{'
                    } else {
                        ','
                    });
                    let member = &typed[1..typed.len() - 1];
                    arguments.push_str(member);
                    let key = serde_json::to_string(&active.name)?;
                    // Fall back to the whole member when the converter spelled the key
                    // differently; an unmatched member is only re-appended, never lost.
                    let value = member
                        .strip_prefix(key.as_str())
                        .and_then(|rest| rest.strip_prefix(':'))
                        .unwrap_or(member);
                    partial
                        .members
                        .push((active.name.clone(), value.to_string()));
                    partial.cursor = end;
                    partial.active = None;
                    continue;
                }
            }
            let tail = &invoke[partial.cursor..];
            let Some(relative) = tail.find(NS) else {
                partial.cursor = invoke.len() - marker_prefix_suffix_len(tail, [NS]);
                break;
            };
            let tag_start = partial.cursor + relative + NS.len();
            partial.cursor += relative;
            if tag_start == invoke.len() {
                break;
            }
            if !invoke[tag_start..].starts_with('<') {
                partial.cursor = tag_start;
                continue;
            }
            let scan_from = partial.tag_scanned.max(tag_start + 1);
            // A tag ends before the next namespace token, whose own '>' (even one
            // still streaming in) ends nothing.
            let settled = invoke.len() - marker_prefix_suffix_len(&invoke[scan_from..], [NS]);
            let next_ns = invoke[scan_from..settled].find(NS).map(|at| scan_from + at);
            let Some(end) = invoke[scan_from..next_ns.unwrap_or(settled)]
                .find('>')
                .map(|at| scan_from + at)
            else {
                if let Some(next) = next_ns {
                    // An unterminated tag is text; resume at the next namespace.
                    partial.cursor = next;
                    partial.tag_scanned = 0;
                    continue;
                }
                partial.tag_scanned = settled;
                break;
            };
            partial.tag_scanned = 0;
            let parameter = &invoke[tag_start + 1..end];
            // A missing closer must remain recoverable without retracting bytes.
            let kind = self
                .tools
                .path_kind(&partial.name, &[parameter.to_string()]);
            if parameter.is_empty()
                || parameter.starts_with('/')
                || !partial.seen.insert(parameter.to_string())
                || matches!(kind, M3ParameterKind::Buffered)
            {
                partial.blocked = true;
                break;
            }
            partial.active = Some(PartialParameter {
                name: parameter.to_string(),
                start: tag_start - NS.len(),
                boundary: M3InvokeBoundary {
                    tools: self.tools.clone(),
                    name: Some(partial.name.clone()),
                    cursor: end + 1,
                    path: vec![parameter.to_string()],
                    open_names: HashMap::from([(camel_case_name(parameter), 1)]),
                    literal_name: matches!(kind, M3ParameterKind::LiteralString)
                        .then(|| parameter.to_string()),
                    parameter_only: true,
                    ..Default::default()
                },
            });
        }
        if arguments.is_empty() {
            return Ok(None);
        }
        let first = partial.emitted.is_empty();
        partial.emitted.push_str(&arguments);
        Ok(Some(ToolCallDelta {
            tool_index,
            name: first.then(|| partial.name.clone()),
            arguments,
            complete: false,
        }))
    }

    fn parse_invoke(
        &mut self,
        invoke: &str,
        tool_index: usize,
    ) -> anyhow::Result<Option<ToolCallDelta>> {
        self.header_scanned = 0;
        self.header_rejected = false;
        // Taken first: a malformed invoke must not leave its prefix to the next one.
        let partial = self.partial.take();
        let parsed = match self.tools.parse_invoke(invoke, &self.config) {
            // M3 supports only the default `MalformedToolCallPolicy::Drop`: discard
            // the malformed call and keep parsing.
            Err(error) if error.is::<MalformedToolCall>() => {
                tracing::warn!(
                    why = "minimax_m3_malformed_call",
                    %error,
                    "stream dropped a malformed tool call"
                );
                return Ok(None);
            }
            parsed => parsed?,
        };
        let Some((name, arguments)) = parsed else {
            return Ok(None);
        };
        // Appended at the end, so the streamed prefix still holds.
        let arguments = self.tools.append_required_nulls(&name, arguments)?;
        let prefix = partial
            .as_ref()
            .map_or("", |partial| partial.emitted.as_str());
        if !arguments.starts_with(prefix) {
            // A repeated parameter changed a value that is already out: the batch
            // converter aggregates repeats into an array, and bytes already sent
            // cannot be retracted. As Beam does, close what is open and append
            // every member whose text is not already out. The concatenation is
            // one JSON object whose last-wins reading is the batch result, so
            // whole and streamed input assemble identically at every split.
            let partial = partial.expect("a non-empty prefix was streamed");
            let members = partial.members;
            let mut rest = String::new();
            for (key, value) in object_members(&arguments)? {
                if members
                    .iter()
                    .any(|(name, text)| *name == key && *text == value)
                {
                    continue;
                }
                rest.push(',');
                rest.push_str(&serde_json::to_string(&key)?);
                rest.push(':');
                rest.push_str(&value);
            }
            rest.push('}');
            tracing::warn!(
                why = "minimax_m3_streamed_call_reconciled_after_duplicate_parameter",
                tool_index,
                "a repeated parameter changed a streamed MiniMax M3 argument; the member is appended again"
            );
            return Ok(Some(ToolCallDelta {
                tool_index,
                name: None,
                arguments: rest,
                complete: true,
            }));
        }
        Ok(Some(ToolCallDelta {
            tool_index,
            name: prefix.is_empty().then_some(name),
            arguments: arguments[prefix.len()..].to_string(),
            complete: true,
        }))
    }

    fn reset(&mut self) {
        self.partial = None;
        self.header_scanned = 0;
        self.header_rejected = false;
    }
}

/// The members of a JSON object in source order, with each value's original text.
fn object_members(json: &str) -> anyhow::Result<Vec<(String, String)>> {
    struct Members;
    impl<'de> serde::de::Visitor<'de> for Members {
        type Value = Vec<(String, String)>;
        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a JSON object")
        }
        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut map: A,
        ) -> Result<Self::Value, A::Error> {
            let mut members = Vec::new();
            while let Some((key, value)) =
                map.next_entry::<String, Box<serde_json::value::RawValue>>()?
            {
                members.push((key, value.get().to_string()));
            }
            Ok(members)
        }
    }
    let mut deserializer = serde_json::Deserializer::from_str(json);
    Ok(serde::Deserializer::deserialize_map(
        &mut deserializer,
        Members,
    )?)
}

/// Build the shared M3 scanner with ordered reasoning and tool events.
pub(crate) fn minimax_m3_unified(tools: &[Tool]) -> Box<dyn UnifiedParser> {
    let tools: Arc<[ToolDefinition]> = tools.iter().map(ToolDefinition::from).collect();
    let tools = Arc::new(M3Tools::new(tools));
    Box::new(
        GuidedRouted::new(ScannerUnified::new(
            WrappedBlockScanner::new(
                spec(tools.clone()),
                M3Emitter {
                    config: MiniMaxM3ParserConfig::default(),
                    tools,
                    partial: None,
                    header_scanned: 0,
                    header_rejected: false,
                },
            )
            .with_reasoning(ReasoningSpec {
                start: "<mm:think>",
                end: "</mm:think>",
                ..Default::default()
            }),
        ))
        .with_native_tool_fallback(BLOCK_START),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_native_call_end_accepts_only_complete_bare_or_wrapped_calls() {
        let bare = format!("{FUNCTION_START} name=\"x\">{NS}<x>v{NS}</x>{FUNCTION_END}");
        assert_eq!(batch_native_call_end(&bare), Some(bare.len()));

        let wrapped = format!("{BLOCK_START}{bare}{BLOCK_END}");
        assert_eq!(batch_native_call_end(&wrapped), Some(wrapped.len()));

        // Either spelling of a name closes it.
        for (open, close) in [("time_out", "timeOut"), ("timeOut", "time_out")] {
            let variant =
                format!("{FUNCTION_START} name=\"x\">{NS}<{open}>v{NS}</{close}>{FUNCTION_END}");
            assert_eq!(batch_native_call_end(&variant), Some(variant.len()));
        }

        let empty_name = format!("{FUNCTION_START} name=\"\">{NS}</invoke>");
        let mismatched_close =
            format!("{FUNCTION_START} name=\"x\">{NS}<x>v{NS}</y>{FUNCTION_END}");
        let rejected = [
            "",
            "ordinary prose",
            "<invoke name=\"x\">value</invoke>",
            empty_name.as_str(),
            mismatched_close.as_str(),
            &format!(".{bare}"),
        ];
        for input in rejected {
            assert_eq!(batch_native_call_end(input), None, "{input:?}");
        }
    }

    #[test]
    fn boundary_work_is_linear_for_long_headers_and_values() {
        for size in [1_024, 8_192] {
            let name = "n".repeat(size);
            let value = "v".repeat(size);
            let input = format!(
                "{FUNCTION_START} name=\"{name}\">{NS}<{name}>{value}{NS}</{name}>{FUNCTION_END}"
            );
            let mut boundary = M3InvokeBoundary::default();
            for end in 1..=input.len() {
                let result = boundary.end_append(&input[..end], &input[end - 1..end], false, 0);
                assert_eq!(result, (end == input.len()).then_some(end));
            }
            assert!(
                boundary.examined < 20 * input.len(),
                "{} bytes examined for {} input bytes",
                boundary.examined,
                input.len()
            );
            // Guided routing can probe the completed candidate again before
            // deciding whether the following bytes are narration or payload.
            assert_eq!(boundary.end_append(&input, "", false, 0), Some(input.len()));
            boundary.reset();
            assert_eq!(
                boundary.end_append(FUNCTION_START, FUNCTION_START, false, 0),
                None
            );
        }
    }
}
