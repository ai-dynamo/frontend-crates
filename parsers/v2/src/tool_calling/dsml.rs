// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! DeepSeek V4 DSML grammar and the legacy ToolParser projection.
//!
//! `WrappedBlockScanner` is the sole DSML state machine. The public
//! `DeepSeekV4ToolStreamParser` remains for compatibility, but it projects the
//! native UnifiedParser's ordered events instead of maintaining another parser.

use serde_json::Value;

use crate::tool_calling::arguments::{ParsedObject, ParsedValue, parsed_json_literal};

use crate::tool_calling::scan::{
    BareRecoveryLatch, GuidedInvokePrefix, GuidedInvokePrefixContext, InvokeBoundary,
    InvokeBoundaryFactory, InvokeEmitter, InvokeLatch, WrappedBlockScanner, WrappedBlockSpec,
};
use crate::tool_calling::traits::{Tool, ToolCallDelta, ToolParseResult, ToolParser};
use crate::unified::{
    UnifiedParser, UnifiedParserExt, UnifiedParserInit, UnifiedParserStartingState, deepseek_v41,
};

pub(crate) const BLOCK_START: &str = "<｜DSML｜tool_calls>";
pub(crate) const BLOCK_SEPARATOR: &str = "\n\n";
pub(crate) const BLOCK_END: &str = "</｜DSML｜tool_calls>";
pub(crate) const INVOKE_START_PREFIX: &str = "<｜DSML｜invoke name=\"";
pub(crate) const INVOKE_END: &str = "</｜DSML｜invoke>";
pub(crate) const PARAMETER_PREFIX: &str = "<｜DSML｜parameter name=";
pub(crate) const PARAMETER_END: &str = "</｜DSML｜parameter>";

pub(crate) fn deepseek_v4_scanner(both_dialects: bool) -> WrappedBlockScanner<DsmlEmitter> {
    let mut spec = WrappedBlockSpec {
        family: "deepseek_v4",
        block_starts: vec![BLOCK_START.to_string()],
        block_ends: vec![BLOCK_END.to_string()],
        invoke_start: INVOKE_START_PREFIX.to_string(),
        invoke_end: INVOKE_END.to_string(),
        orphan_markers: vec![BLOCK_END.to_string(), INVOKE_END.to_string()],
        holdback_markers: vec![
            BLOCK_START.to_string(),
            BLOCK_END.to_string(),
            INVOKE_START_PREFIX.to_string(),
            INVOKE_END.to_string(),
            PARAMETER_PREFIX.to_string(),
            PARAMETER_END.to_string(),
        ],
        bare_recovery_latch: BareRecoveryLatch::Set,
        invoke_latch: InvokeLatch::IfEmitted,
        // A DSML block may omit its outer close after a complete invoke.
        drop_invoke_crossing_block_end: false,
        invoke_boundary_factory: Some(InvokeBoundaryFactory::custom(dsml_invoke_boundary)),
        preserve_special_tokens: true,
        narrated_invoke_header_end: None,
    };
    if both_dialects {
        spec.block_starts.push(deepseek_v41::BLOCK_START.into());
        spec.block_ends.push(deepseek_v41::BLOCK_END.into());
        // Both invocation openers share this anchor; the boundary's opens()
        // distinguishes complete invocation headers from other DSML markup.
        spec.invoke_start = "<｜DSML｜".into();
        spec.orphan_markers.extend([
            deepseek_v41::BLOCK_END.into(),
            deepseek_v41::INVOKE_END.into(),
        ]);
        spec.holdback_markers.extend([
            deepseek_v41::BLOCK_START.into(),
            deepseek_v41::BLOCK_END.into(),
            deepseek_v41::INVOKE_START.into(),
            deepseek_v41::INVOKE_END.into(),
            deepseek_v41::PARAMETER_START.into(),
            deepseek_v41::PARAMETER_END.into(),
        ]);
    }
    let invoke_prefixes: &[&str] = if both_dialects {
        &[INVOKE_START_PREFIX, deepseek_v41::INVOKE_START]
    } else {
        &[INVOKE_START_PREFIX]
    };
    WrappedBlockScanner::new(spec, DsmlEmitter)
        .with_tool_separator(BLOCK_SEPARATOR, invoke_prefixes)
}

pub(crate) struct DsmlEmitter;

#[derive(Default)]
pub(crate) struct DsmlInvokeFollower {
    close_at: Option<usize>,
    cursor: usize,
}

impl DsmlInvokeFollower {
    pub(crate) fn follows(
        &mut self,
        candidate: &str,
        close_at: usize,
        invoke_end: &str,
        invoke_start: &str,
    ) -> Option<bool> {
        if self.close_at != Some(close_at) {
            self.close_at = Some(close_at);
            self.cursor = close_at + invoke_end.len();
        }
        // A long whitespace separator can arrive one character at a time.
        // Retain its cursor instead of rescanning it on every push.
        while let Some(ch) = candidate[self.cursor..].chars().next() {
            count_boundary_bytes(ch.len_utf8());
            if !ch.is_whitespace() {
                break;
            }
            self.cursor += ch.len_utf8();
        }
        let tail = &candidate[self.cursor..];
        if invoke_start.starts_with(tail) && tail.len() < invoke_start.len() {
            return None;
        }
        Some(tail.starts_with(invoke_start))
    }
}

#[cfg(test)]
std::thread_local! {
    static BOUNDARY_EXAMINED_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn count_boundary_bytes(bytes: usize) {
    #[cfg(test)]
    BOUNDARY_EXAMINED_BYTES.with(|examined| examined.set(examined.get() + bytes));
    #[cfg(not(test))]
    let _ = bytes;
}

#[cfg(test)]
pub(crate) fn reset_boundary_examined_bytes() {
    BOUNDARY_EXAMINED_BYTES.with(|examined| examined.set(0));
}

#[cfg(test)]
pub(crate) fn boundary_examined_bytes() -> usize {
    BOUNDARY_EXAMINED_BYTES.with(std::cell::Cell::get)
}

#[derive(Default)]
struct DsmlInvokeBoundary {
    // Delegate spaced invocations to the existing V4.1 grammar. Selection is
    // per invocation, so parallel calls can use either dialect without rewriting data.
    v41: Option<Box<dyn InvokeBoundary>>,
    candidate_len: usize,
    cursor: usize,
    mode: DsmlLexMode,
    unterminated_parameter_block_end: Option<usize>,
    following_invoke: DsmlInvokeFollower,
    guided_prefix_scanned: usize,
    guided_prefix_name_closed: bool,
    guided_prefix_rejected: bool,
}

enum DsmlLexMode {
    Header {
        name_closed: bool,
    },
    Body,
    ParameterHeader {
        in_quote: bool,
    },
    ParameterValue,
    Json {
        stack: Vec<char>,
        in_string: bool,
        escape: bool,
    },
}

impl Default for DsmlLexMode {
    fn default() -> Self {
        Self::Header { name_closed: false }
    }
}

fn dsml_invoke_boundary() -> Box<dyn InvokeBoundary> {
    Box::new(DsmlInvokeBoundary::default())
}

impl InvokeBoundary for DsmlInvokeBoundary {
    fn owns_guided_prefix(&self) -> bool {
        true
    }

    fn guided_prefix_append(
        &mut self,
        candidate: &str,
        _append: &str,
        context: GuidedInvokePrefixContext,
    ) -> Option<GuidedInvokePrefix> {
        if self.guided_prefix_rejected {
            return Some(GuidedInvokePrefix::NoMatch);
        }
        if self.guided_prefix_scanned == 0 {
            if !candidate.starts_with(INVOKE_START_PREFIX) {
                return Some(GuidedInvokePrefix::NoMatch);
            }
            self.guided_prefix_scanned = INVOKE_START_PREFIX.len();
            count_boundary_bytes(INVOKE_START_PREFIX.len());
        }
        while self.guided_prefix_scanned < candidate.len() {
            let ch = candidate[self.guided_prefix_scanned..].chars().next()?;
            count_boundary_bytes(ch.len_utf8());
            if !self.guided_prefix_name_closed {
                if matches!(ch, '{' | '[') {
                    return Some(if context.outside_reasoning {
                        GuidedInvokePrefix::Match(INVOKE_START_PREFIX.len())
                    } else {
                        GuidedInvokePrefix::Strip(INVOKE_START_PREFIX.len())
                    });
                }
                if context.followed_by_competing_marker || ch == '<' {
                    return Some(GuidedInvokePrefix::Strip(INVOKE_START_PREFIX.len()));
                }
                self.guided_prefix_name_closed = ch == '"';
                self.guided_prefix_scanned += ch.len_utf8();
                continue;
            }
            if matches!(ch, '{' | '[') {
                let prefix_len = self.guided_prefix_scanned;
                return Some(if context.outside_reasoning {
                    GuidedInvokePrefix::Match(prefix_len)
                } else {
                    GuidedInvokePrefix::Strip(prefix_len)
                });
            }
            if ch == '>' {
                self.guided_prefix_rejected = true;
                return Some(GuidedInvokePrefix::NoMatch);
            }
            if context.followed_by_competing_marker || ch == '<' {
                return Some(GuidedInvokePrefix::Strip(INVOKE_START_PREFIX.len()));
            }
            self.guided_prefix_scanned += ch.len_utf8();
        }
        Some(GuidedInvokePrefix::Pending)
    }

    fn end_append(
        &mut self,
        candidate: &str,
        append: &str,
        flush: bool,
        tool_index: usize,
    ) -> Option<usize> {
        if candidate.starts_with(deepseek_v41::INVOKE_START) {
            return self
                .v41
                .get_or_insert_with(deepseek_v41::invocation_boundary)
                .end_append(candidate, append, flush, tool_index);
        }
        if candidate.len() != self.candidate_len + append.len() {
            self.reset();
        }
        self.candidate_len = candidate.len();
        if self.cursor == 0 {
            if !candidate.starts_with(INVOKE_START_PREFIX) {
                return None;
            }
            count_boundary_bytes(INVOKE_START_PREFIX.len());
            self.cursor = INVOKE_START_PREFIX.len();
        }

        while self.cursor < candidate.len() {
            let rest = &candidate[self.cursor..];
            match &mut self.mode {
                DsmlLexMode::Header { name_closed } => {
                    let ch = rest.chars().next()?;
                    count_boundary_bytes(ch.len_utf8());
                    if ch == '"' {
                        *name_closed = true;
                    } else if ch == '>' && *name_closed {
                        self.mode = DsmlLexMode::Body;
                    }
                    self.cursor += ch.len_utf8();
                }
                DsmlLexMode::Body => {
                    for marker in [INVOKE_END, BLOCK_END, PARAMETER_PREFIX] {
                        if marker.starts_with(rest) && rest.len() < marker.len() {
                            count_boundary_bytes(rest.len());
                            return None;
                        }
                    }
                    if rest.starts_with(INVOKE_END) {
                        count_boundary_bytes(INVOKE_END.len());
                        return Some(self.cursor + INVOKE_END.len());
                    }
                    if rest.starts_with(BLOCK_END) {
                        // Return the bytes before the outer close as a malformed
                        // invoke candidate. The emitter rejects it, then the shared
                        // scanner consumes the still-buffered block close and emits
                        // any following visible text.
                        count_boundary_bytes(BLOCK_END.len());
                        return Some(self.cursor);
                    }
                    if rest.starts_with(PARAMETER_PREFIX) {
                        count_boundary_bytes(PARAMETER_PREFIX.len());
                        self.cursor += PARAMETER_PREFIX.len();
                        self.mode = DsmlLexMode::ParameterHeader { in_quote: false };
                        continue;
                    }
                    let ch = rest.chars().next()?;
                    count_boundary_bytes(ch.len_utf8());
                    if matches!(ch, '{' | '[') {
                        self.mode = DsmlLexMode::Json {
                            stack: vec![if ch == '{' { '}' } else { ']' }],
                            in_string: false,
                            escape: false,
                        };
                    }
                    self.cursor += ch.len_utf8();
                }
                DsmlLexMode::ParameterHeader { in_quote } => {
                    let ch = rest.chars().next()?;
                    count_boundary_bytes(ch.len_utf8());
                    if ch == '"' {
                        *in_quote = !*in_quote;
                    } else if ch == '>' && !*in_quote {
                        self.mode = DsmlLexMode::ParameterValue;
                    }
                    self.cursor += ch.len_utf8();
                }
                DsmlLexMode::ParameterValue => {
                    for marker in [PARAMETER_END, INVOKE_END, BLOCK_END] {
                        if marker.starts_with(rest) && rest.len() < marker.len() {
                            count_boundary_bytes(rest.len());
                            return None;
                        }
                    }
                    if rest.starts_with(PARAMETER_END) {
                        count_boundary_bytes(PARAMETER_END.len());
                        self.cursor += PARAMETER_END.len();
                        self.mode = DsmlLexMode::Body;
                        self.unterminated_parameter_block_end = None;
                        continue;
                    }
                    if rest.starts_with(INVOKE_END) {
                        match self.following_invoke.follows(
                            candidate,
                            self.cursor,
                            INVOKE_END,
                            INVOKE_START_PREFIX,
                        ) {
                            Some(true) => {
                                tracing::warn!(
                                    why = "dsml_unterminated_parameter_before_invoke",
                                    skipped_bytes = self.cursor,
                                    "Dropped an unclosed DSML parameter before the next invocation"
                                );
                                return Some(self.cursor);
                            }
                            None if !flush => return None,
                            _ => {}
                        }
                        let invoke_end = self.cursor + INVOKE_END.len();
                        let after_invoke = candidate[invoke_end..].trim_start();
                        if after_invoke.is_empty() {
                            if flush {
                                count_boundary_bytes(INVOKE_END.len());
                                return Some(invoke_end);
                            }
                            return None;
                        }
                        if after_invoke.starts_with(BLOCK_END) {
                            count_boundary_bytes(INVOKE_END.len());
                            return Some(invoke_end);
                        }
                        if BLOCK_END.starts_with(after_invoke) {
                            return None;
                        }
                    }
                    if rest.starts_with(BLOCK_END) {
                        count_boundary_bytes(BLOCK_END.len());
                        self.unterminated_parameter_block_end
                            .get_or_insert(self.cursor);
                        self.cursor += BLOCK_END.len();
                        continue;
                    }
                    let ch = rest.chars().next()?;
                    count_boundary_bytes(ch.len_utf8());
                    self.cursor += ch.len_utf8();
                }
                DsmlLexMode::Json {
                    stack,
                    in_string,
                    escape,
                } => {
                    if !*in_string {
                        if BLOCK_END.starts_with(rest) && rest.len() < BLOCK_END.len() {
                            count_boundary_bytes(rest.len());
                            return None;
                        }
                        if rest.starts_with(BLOCK_END) {
                            count_boundary_bytes(BLOCK_END.len());
                            return Some(self.cursor);
                        }
                    }
                    let ch = rest.chars().next()?;
                    count_boundary_bytes(ch.len_utf8());
                    if *in_string {
                        if *escape {
                            *escape = false;
                        } else if ch == '\\' {
                            *escape = true;
                        } else if ch == '"' {
                            *in_string = false;
                        }
                    } else {
                        match ch {
                            '"' => *in_string = true,
                            '{' => stack.push('}'),
                            '[' => stack.push(']'),
                            '}' | ']' if stack.pop() != Some(ch) => return None,
                            _ => {}
                        }
                    }
                    self.cursor += ch.len_utf8();
                    if stack.is_empty() {
                        self.mode = DsmlLexMode::Body;
                    }
                }
            }
        }
        flush
            .then_some(self.unterminated_parameter_block_end)
            .flatten()
    }

    fn expect_flush(&mut self) {
        // Only the spaced dialect may hold an end back, and its boundary is
        // the delegate: without this it would never learn that it can wait.
        self.v41
            .get_or_insert_with(deepseek_v41::invocation_boundary)
            .expect_flush();
    }

    fn opens(&self, text: &str, at: usize) -> bool {
        text[at..].starts_with(INVOKE_START_PREFIX)
            || text[at..].starts_with(deepseek_v41::INVOKE_START)
    }

    fn holdback(&self, text: &str) -> usize {
        crate::tool_calling::scan::marker_prefix_suffix_len(
            text,
            [
                INVOKE_START_PREFIX,
                INVOKE_END,
                PARAMETER_PREFIX,
                PARAMETER_END,
            ],
        )
    }

    fn resync(&mut self, _text: &str, _flush: bool, _tool_index: usize) -> Option<usize> {
        None
    }

    fn reset(&mut self) {
        // The delegate is reset, not dropped: its own reset withdraws
        // `expect_flush` and keeps what the end of the stream settled.
        let mut v41 = self.v41.take();
        if let Some(boundary) = v41.as_mut() {
            boundary.reset();
        }
        *self = Self {
            v41,
            ..Self::default()
        };
    }
}

impl InvokeEmitter for DsmlEmitter {
    fn parse_invoke(
        &mut self,
        invoke: &str,
        tool_index: usize,
    ) -> anyhow::Result<Option<ToolCallDelta>> {
        if invoke.starts_with(deepseek_v41::INVOKE_START) {
            return deepseek_v41::DeepSeekV41.parse_invoke(invoke, tool_index);
        }
        let Some((name, header_len)) = parse_invoke_header(invoke) else {
            return Ok(None);
        };
        let Some(body) = invoke[header_len..].strip_suffix(INVOKE_END) else {
            return Ok(None);
        };
        let arguments = parse_parameters(body)?.json_text()?;
        Ok(Some(ToolCallDelta {
            tool_index,
            name: Some(name),
            arguments,
            complete: true,
        }))
    }

    fn defer_parse_error(&self, invoke: &str, error: &anyhow::Error) -> bool {
        invoke.starts_with(deepseek_v41::INVOKE_START)
            && deepseek_v41::DeepSeekV41.defer_parse_error(invoke, error)
    }

    fn parse_invoke_deltas(
        &mut self,
        invoke: &str,
        tool_index: usize,
    ) -> anyhow::Result<Option<Vec<ToolCallDelta>>> {
        let Some(delta) = self.parse_invoke(invoke, tool_index)? else {
            return Ok(None);
        };
        Ok(Some(vec![
            ToolCallDelta {
                tool_index,
                name: delta.name,
                arguments: String::new(),
                complete: false,
            },
            ToolCallDelta {
                tool_index,
                name: None,
                arguments: delta.arguments,
                complete: true,
            },
        ]))
    }
}

/// Compatibility adapter for V4 and V4.1 DSML through the `deepseek_v4` selector.
pub struct DeepSeekV4ToolStreamParser {
    parser: Box<dyn UnifiedParser>,
}

impl DeepSeekV4ToolStreamParser {
    pub fn new() -> Self {
        Self::new_with_tools(&[])
    }

    pub fn new_with_tools(_tools: &[Tool]) -> Self {
        let mut parser = crate::unified::deepseek_v4::deepseek_dsml_unified(true);
        // Tool-only callers own reasoning extraction and need its delimiters intact.
        parser
            .initialize_request(UnifiedParserInit {
                starting_state: UnifiedParserStartingState::Response,
                ..Default::default()
            })
            .expect("native response-mode initialization is valid");
        Self { parser }
    }
}

impl Default for DeepSeekV4ToolStreamParser {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolParser for DeepSeekV4ToolStreamParser {
    fn create(tools: &[Tool]) -> anyhow::Result<Box<dyn ToolParser>>
    where
        Self: Sized + 'static,
    {
        Ok(Box::new(Self::new_with_tools(tools)))
    }

    fn preserve_special_tokens(&self) -> bool {
        self.parser.preserve_special_tokens()
    }

    fn push(&mut self, chunk: &str) -> anyhow::Result<ToolParseResult> {
        Ok(ToolParseResult::from_deltas(self.parser.push(chunk)?))
    }

    fn finish(&mut self) -> anyhow::Result<ToolParseResult> {
        Ok(ToolParseResult::from_deltas(self.parser.finish()?.events))
    }
}

fn parse_invoke_header(s: &str) -> Option<(String, usize)> {
    let after_prefix = s.strip_prefix(INVOKE_START_PREFIX)?;
    let name_end = after_prefix.find('"')?;
    let name = after_prefix[..name_end].trim().to_string();
    let rest = &after_prefix[name_end + 1..];
    let gt = rest.find('>')?;
    let header_len = INVOKE_START_PREFIX.len() + name_end + 1 + gt + 1;
    Some((name, header_len))
}

fn parse_parameters(body: &str) -> anyhow::Result<ParsedValue> {
    let mut params = ParsedObject::new();
    let mut cursor = 0;
    while let Some(rel_start) = body[cursor..].find(PARAMETER_PREFIX) {
        let start = cursor + rel_start + PARAMETER_PREFIX.len();
        let Some(after_name_quote) = body[start..].strip_prefix('"') else {
            cursor = start;
            continue;
        };
        let Some(name_end) = after_name_quote.find('"') else {
            break;
        };
        let name = after_name_quote[..name_end].trim();
        let attrs_start = start + 1 + name_end + 1;
        let Some(header_end_rel) = body[attrs_start..].find('>') else {
            break;
        };
        let attrs = &body[attrs_start..attrs_start + header_end_rel];
        let value_start = attrs_start + header_end_rel + 1;
        let Some(value_end_rel) = body[value_start..].find(PARAMETER_END) else {
            break;
        };
        let raw_value = &body[value_start..value_start + value_end_rel];
        let value = if attrs.contains(r#"string="true""#) {
            ParsedValue::from(Value::String(raw_value.to_string()))
        } else {
            let raw_value = raw_value.trim();
            parsed_json_literal(raw_value)
                .unwrap_or_else(|| ParsedValue::from(Value::String(raw_value.to_string())))
        };
        params.insert(name.to_string(), value);
        cursor = value_start + value_end_rel + PARAMETER_END.len();
    }
    if params.is_empty()
        && body.trim().starts_with('{')
        && let Some(object) = parsed_json_literal(body.trim())
    {
        return Ok(object);
    }
    Ok(ParsedValue::Object(params))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unified::{
        InvalidGuidedPayloadPolicy, UnifiedToolOutputMode, guided_append_work,
        reset_guided_append_work,
    };

    #[test]
    fn unclosed_parameter_recovers_the_following_invoke_at_every_split() {
        for (family, gap, block) in [
            ("deepseek_v4", "", "tool_calls"),
            ("deepseek_v41", " ", " calls"),
        ] {
            for (name, body, expected) in [
                (
                    "get_weather",
                    format!(
                        "<｜DSML｜{gap}parameter name=\"city\" string=\"true\">Paris café 杭州</｜DSML｜{gap}parameter>"
                    ),
                    serde_json::json!({"city":"Paris café 杭州"}),
                ),
                ("f", String::new(), serde_json::json!({})),
            ] {
                for separator in ["", " \n\t"] {
                    let input = format!(
                        "<｜DSML｜{block}><｜DSML｜{gap}invoke name=\"bad\"><｜DSML｜{gap}parameter name=\"x\" string=\"true\">unfinished</｜DSML｜{gap}invoke>{separator}<｜DSML｜{gap}invoke name=\"{name}\">{body}</｜DSML｜{gap}invoke>"
                    );
                    let want = vec![crate::unified::UnifiedEvent::ToolCall {
                        name: name.into(),
                        arguments: expected.clone(),
                    }];
                    let boundaries: Vec<_> = input
                        .char_indices()
                        .map(|(i, _)| i)
                        .chain([input.len()])
                        .collect();
                    let chars = boundaries.windows(2).map(|w| &input[w[0]..w[1]]).collect();
                    for chunks in boundaries
                        .iter()
                        .map(|&split| vec![&input[..split], "", &input[split..]])
                        .chain(std::iter::once(chars))
                    {
                        let mut parser =
                            crate::unified::create_unified_parser_for_family(family, &[]).unwrap();
                        parser
                            .initialize_request(UnifiedParserInit::default())
                            .unwrap();
                        let mut output = crate::unified::UnifiedParserOutput::default();
                        for chunk in chunks {
                            parser.parse_into(chunk, &mut output).unwrap();
                        }
                        assert_eq!(
                            output.assembled(),
                            want,
                            "{family}: recovery must progress before the outer close or EOF"
                        );
                        parser
                            .parse_into(&format!("</｜DSML｜{block}>"), &mut output)
                            .unwrap();
                        output.append(&mut parser.finish().unwrap());
                        assert_eq!(output.assembled(), want, "{family}: finish");
                        parser.reset();
                        parser
                            .initialize_request(UnifiedParserInit::default())
                            .unwrap();
                        assert_eq!(
                            parser.parse_complete(&input).unwrap(),
                            want,
                            "{family}: reuse"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn invoke_follower_holds_partial_openers_and_scans_whitespace_once() {
        let mut follower = DsmlInvokeFollower::default();
        let mut candidate = INVOKE_END.to_string();
        reset_boundary_examined_bytes();
        for _ in 0..4_096 {
            candidate.push(' ');
            assert_eq!(
                follower.follows(&candidate, 0, INVOKE_END, INVOKE_START_PREFIX),
                None
            );
        }
        assert_eq!(boundary_examined_bytes(), 4_096);
        for ch in INVOKE_START_PREFIX.chars() {
            candidate.push(ch);
            let want = (candidate.len() == INVOKE_END.len() + 4_096 + INVOKE_START_PREFIX.len())
                .then_some(true);
            assert_eq!(
                follower.follows(&candidate, 0, INVOKE_END, INVOKE_START_PREFIX),
                want
            );
        }
    }

    #[test]
    fn isolated_and_other_dialect_invoke_closers_remain_parameter_data() {
        for (family, gap, other_gap, block) in [
            ("deepseek_v4", "", " ", "tool_calls"),
            ("deepseek_v41", " ", "", " calls"),
        ] {
            for tail in [
                " \nordinary café".to_string(),
                format!(" \n<｜DSML｜{other_gap}invoke name=\"literal\">"),
            ] {
                let value = format!("text</｜DSML｜{gap}invoke>{tail}");
                let input = format!(
                    "<｜DSML｜{block}><｜DSML｜{gap}invoke name=\"echo\"><｜DSML｜{gap}parameter name=\"x\" string=\"true\">{value}</｜DSML｜{gap}parameter></｜DSML｜{gap}invoke></｜DSML｜{block}>"
                );
                for split in input.char_indices().map(|(i, _)| i).chain([input.len()]) {
                    let mut parser =
                        crate::unified::create_unified_parser_for_family(family, &[]).unwrap();
                    let mut output = crate::unified::UnifiedParserOutput::default();
                    parser.parse_into(&input[..split], &mut output).unwrap();
                    parser.parse_into(&input[split..], &mut output).unwrap();
                    output.append(&mut parser.finish().unwrap());
                    assert_eq!(
                        output.assembled(),
                        vec![crate::unified::UnifiedEvent::ToolCall {
                            name: "echo".into(),
                            arguments: serde_json::json!({"x": value}),
                        }],
                        "{family}: split {split}"
                    );
                    let pending = format!(
                        "<｜DSML｜{block}><｜DSML｜{gap}invoke name=\"bad\"><｜DSML｜{gap}parameter name=\"x\" string=\"true\">bad</｜DSML｜{gap}invoke> \n<｜DSML｜{gap}invoke name=\""
                    );
                    parser.reset();
                    parser
                        .initialize_request(UnifiedParserInit::default())
                        .unwrap();
                    parser
                        .parse_into(
                            &pending,
                            &mut crate::unified::UnifiedParserOutput::default(),
                        )
                        .unwrap();
                    assert!(!parser.reset().is_empty());
                    parser
                        .initialize_request(UnifiedParserInit::default())
                        .unwrap();
                    assert_eq!(
                        parser.parse_complete(&input).unwrap(),
                        output.assembled(),
                        "{family}: reset pending lookahead"
                    );
                }
            }
        }
    }

    fn boundary_work_for_parameter_bytes(value_len: usize) -> usize {
        reset_boundary_examined_bytes();
        let input = format!(
            "{BLOCK_START}{INVOKE_START_PREFIX}run\">{PARAMETER_PREFIX}\"payload\" string=\"true\">{}{PARAMETER_END}",
            "x".repeat(value_len)
        );
        let mut scanner = deepseek_v4_scanner(false);
        for ch in input.chars() {
            scanner
                .push_ordered(&ch.to_string())
                .expect("push character");
        }
        scanner.finish_ordered().expect("finish");
        boundary_examined_bytes()
    }

    #[test]
    fn tool_selector_accepts_both_dialects_without_rewriting_arguments() {
        let value = "café 杭州 </｜DSML｜invoke> </｜DSML｜ invoke> &amp; <think>literal</think>";
        let invokes = ["", " "].map(|gap| format!(
            "<｜DSML｜{gap}invoke name=\"inspect\"><｜DSML｜{gap}parameter name=\"value\" string=\"true\">{value}</｜DSML｜{gap}parameter></｜DSML｜{gap}invoke>"
        ));
        let blocks = ["tool_calls", " calls"]
            .into_iter()
            .zip(&invokes)
            .map(|(tag, invoke)| format!("<｜DSML｜{tag}>{invoke}</｜DSML｜{tag}>"))
            .collect::<Vec<_>>();
        let prefix = "<think>reason café</think>before ";
        for body in [
            blocks.concat(),
            format!("{}{}", blocks[1], blocks[0]),
            invokes.concat(),
        ] {
            let input = format!("{prefix}{body}");
            let boundaries: Vec<_> = input
                .char_indices()
                .map(|(i, _)| i)
                .chain([input.len()])
                .collect();
            let chars: Vec<_> = boundaries.windows(2).map(|w| &input[w[0]..w[1]]).collect();
            for chunks in boundaries
                .iter()
                .map(|&split| vec![&input[..split], "", &input[split..]])
                .chain(std::iter::once(chars))
            {
                let mut parser = crate::create_tool_parser_for_family("deepseek_v4", &[]).unwrap();
                let mut result = ToolParseResult::default();
                for chunk in chunks {
                    result.append(parser.push(chunk).unwrap());
                }
                result.append(parser.finish().unwrap());
                let result = result.coalesce_calls();
                assert_eq!(result.normal_text, prefix);
                assert_eq!(result.calls.len(), 2);
                for (index, call) in result.calls.iter().enumerate() {
                    assert_eq!(call.tool_index, index);
                    assert_eq!(call.name.as_deref(), Some("inspect"));
                    assert_eq!(
                        serde_json::from_str::<Value>(&call.arguments).unwrap(),
                        serde_json::json!({"value": value})
                    );
                }
            }
        }
    }

    #[test]
    fn tool_selector_keeps_quoted_spaced_markup_in_a_string_value() {
        // Regression: the selector delegates a spaced invocation to the V4.1
        // boundary but did not pass on that the invocation is offered again at
        // EOF, so the delegate ended the value at the first quoted close.
        let content = "```\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">app/main.py</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n```";
        let input = format!(
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"write\">\n<｜DSML｜ parameter name=\"content\" string=\"true\">{content}</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"i\" string=\"true\">doc</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
        );
        let boundaries: Vec<_> = input
            .char_indices()
            .map(|(i, _)| i)
            .chain([input.len()])
            .collect();
        let chars: Vec<_> = boundaries.windows(2).map(|w| &input[w[0]..w[1]]).collect();
        for chunks in boundaries
            .iter()
            .map(|&split| vec![&input[..split], &input[split..]])
            .chain(std::iter::once(chars))
        {
            let mut parser = crate::create_tool_parser_for_family("deepseek_v4", &[]).unwrap();
            let mut result = ToolParseResult::default();
            for chunk in chunks {
                result.append(parser.push(chunk).unwrap());
            }
            result.append(parser.finish().unwrap());
            let result = result.coalesce_calls();
            assert_eq!(result.normal_text, "");
            assert_eq!(result.calls.len(), 1);
            assert_eq!(result.calls[0].name.as_deref(), Some("write"));
            assert_eq!(
                serde_json::from_str::<Value>(&result.calls[0].arguments).unwrap(),
                serde_json::json!({"content": content, "i": "doc"})
            );
        }
    }

    #[test]
    fn nested_native_numbers_and_explicit_strings_keep_their_exact_json_shape() {
        let value = parse_parameters(concat!(
            "<｜DSML｜parameter name=\"nested\">",
            r#"{"fraction":9007199254740992.5,"tiny":1e-400,"large":9007199254740993}"#,
            "</｜DSML｜parameter>",
            "<｜DSML｜parameter name=\"label\" string=\"true\">9007199254740993.0</｜DSML｜parameter>"
        ))
        .expect("parameters parse");

        assert_eq!(
            value.json_text().expect("arguments serialize"),
            serde_json::to_string(&serde_json::from_str::<Value>(
                r#"{"nested":{"fraction":"FRACTION","tiny":"TINY","large":"LARGE"},"label":"9007199254740993.0"}"#,
            ).unwrap()).unwrap().replace("\"FRACTION\"", "9007199254740992.5")
                .replace("\"TINY\"", "1e-400").replace("\"LARGE\"", "9007199254740993")
        );
    }

    #[test]
    fn public_constructor_remains_zero_argument_and_factory_accepts_tools() {
        let _parser = DeepSeekV4ToolStreamParser::new();
        let tool = Tool {
            name: "run".into(),
            description: None,
            parameters: serde_json::json!({"type": "object"}),
            strict: None,
        };
        let _tool_aware = DeepSeekV4ToolStreamParser::new_with_tools(std::slice::from_ref(&tool));
        DeepSeekV4ToolStreamParser::create(&[tool]).expect("tool-aware factory");
    }

    #[test]
    fn invoke_boundary_work_is_linear_for_one_character_chunks() {
        let small_len = 4_096;
        let large_len = small_len * 2;
        let small_work = boundary_work_for_parameter_bytes(small_len);
        let large_work = boundary_work_for_parameter_bytes(large_len);
        println!("DSML boundary work: {small_len}={small_work:?}, {large_len}={large_work:?}");

        assert!(small_work >= small_len);
        assert!(large_work >= large_len);
        assert_eq!(
            large_work - small_work,
            large_len - small_len,
            "each additional parameter byte must be examined exactly once"
        );
        assert!(
            large_work <= small_work * 2 + 256,
            "doubling payload size must roughly double scan work: {small_work:?} -> {large_work:?}"
        );
    }

    #[test]
    fn invoke_boundary_accepts_append_and_candidate_replacement() {
        reset_boundary_examined_bytes();
        let mut boundary = DsmlInvokeBoundary::default();
        let first = format!("{INVOKE_START_PREFIX}one\">partial");
        assert_eq!(boundary.end_append(&first, &first, false, 0), None);

        let replacement = format!("{INVOKE_START_PREFIX}two\">body{INVOKE_END}");
        assert_eq!(
            boundary.end_append(&replacement, &replacement, false, 0),
            Some(replacement.len())
        );
    }

    #[test]
    fn guided_append_tracking_is_constant_work_per_chunk_and_resets_for_reuse() {
        fn work(value_len: usize) -> usize {
            reset_guided_append_work();
            reset_boundary_examined_bytes();
            let input = format!("{INVOKE_START_PREFIX}{}", "x".repeat(value_len));
            let mut parser = crate::unified::deepseek_v4::deepseek_v4_unified(&[]);
            parser
                .initialize_request(UnifiedParserInit {
                    starting_state: UnifiedParserStartingState::None,
                    tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
                    invalid_guided_payload: InvalidGuidedPayloadPolicy::RecoverAsText,
                    ..UnifiedParserInit::default()
                })
                .expect("initialize guided parser");
            for ch in input.chars() {
                parser.push(&ch.to_string()).expect("push character");
            }
            parser.finish().expect("finish partial candidate");
            guided_append_work()
        }

        let small = work(4_096);
        let large = work(8_192);
        println!("guided append work: 4096={small:?}, 8192={large:?}");
        assert_eq!(small, 0);
        assert_eq!(large, 0);

        let mut parser = crate::unified::deepseek_v4::deepseek_v4_unified(&[]);
        parser
            .initialize_request(UnifiedParserInit {
                tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
                ..UnifiedParserInit::default()
            })
            .expect("initialize guided parser");
        parser
            .push(&format!("{INVOKE_START_PREFIX}abandoned"))
            .expect("partial first request");
        parser.reset();
        let payload = r#"[{"name":"weather","arguments":{"city":"Paris"}}]"#;
        let events = parser.push(payload).expect("replacement payload");
        assert_eq!(events.len(), 1);
        parser.finish().expect("finish replacement request");
    }

    #[test]
    fn legacy_parser_projects_response_mode_unified_dsml_events() {
        let input = "before<think>reason</think><｜DSML｜tool_calls><｜DSML｜invoke name=\"get_weather\"><｜DSML｜parameter name=\"city\" string=\"true\">Paris</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>after";
        let split = input.find("<｜DSML｜tool_calls>").expect("DSML block");
        let mut legacy = DeepSeekV4ToolStreamParser::default();
        let mut legacy_result = legacy.push(&input[..split]).expect("legacy prefix");
        legacy_result.append(legacy.push(&input[split..]).expect("legacy suffix"));
        legacy_result.append(legacy.finish().expect("legacy finish"));

        let mut unified = crate::unified::deepseek_v4::deepseek_v4_unified(&[]);
        unified
            .initialize_request(UnifiedParserInit {
                starting_state: UnifiedParserStartingState::Response,
                ..UnifiedParserInit::native(&[])
            })
            .expect("initialize unified");
        let mut unified_events = unified.push(&input[..split]).expect("unified prefix");
        unified_events.extend(unified.push(&input[split..]).expect("unified suffix"));
        unified_events.extend(unified.finish().expect("unified finish").events);

        assert_eq!(ToolParseResult::from_deltas(unified_events), legacy_result);
    }

    #[test]
    fn missing_parameter_close_keeps_call_with_empty_arguments_at_every_split() {
        let input = concat!(
            "<｜DSML｜tool_calls>",
            "<｜DSML｜invoke name=\"get_weather\">",
            "<｜DSML｜parameter name=\"location\" string=\"true\">NYC",
            "</｜DSML｜invoke>",
            "</｜DSML｜tool_calls>",
        );
        let expected = ToolParseResult {
            calls: vec![ToolCallDelta {
                tool_index: 0,
                name: Some("get_weather".to_string()),
                arguments: "{}".to_string(),
                complete: true,
            }],
            normal_text: String::new(),
        };

        for split in input
            .char_indices()
            .map(|(at, _)| at)
            .chain(std::iter::once(input.len()))
        {
            let mut parser = DeepSeekV4ToolStreamParser::new();
            let mut result = parser.push(&input[..split]).expect("prefix");
            result.append(parser.push(&input[split..]).expect("suffix"));
            result.append(parser.finish().expect("finish"));
            assert_eq!(result.coalesce_calls(), expected, "split at {split}");
        }
    }

    #[test]
    fn string_parameters_preserve_whitespace() {
        for value in ["  café\n", "\t\r\n ", "", "null"] {
            let input = format!(
                "<｜DSML｜tool_calls><｜DSML｜invoke name=\"edit\">\
                 <｜DSML｜parameter name=\"text\" string=\"true\">{value}</｜DSML｜parameter>\
                 <｜DSML｜parameter name=\"count\" string=\"false\"> 42 </｜DSML｜parameter>\
                 </｜DSML｜invoke></｜DSML｜tool_calls>"
            );
            let mut parser = DeepSeekV4ToolStreamParser::new();
            let mut result = parser.push(&input).expect("push");
            result.append(parser.finish().expect("finish"));
            let result = result.coalesce_calls();
            assert!(result.normal_text.is_empty());
            assert_eq!(result.calls.len(), 1);
            let arguments: Value = serde_json::from_str(&result.calls[0].arguments).unwrap();
            assert_eq!(arguments, serde_json::json!({"text": value, "count": 42}));
        }
    }

    #[test]
    fn invoke_close_inside_parameter_value_remains_data() {
        let input = concat!(
            "<｜DSML｜tool_calls>",
            "<｜DSML｜invoke name=\"run\">",
            "<｜DSML｜parameter name=\"cmd\" string=\"true\">",
            "before</｜DSML｜invoke>after",
            "</｜DSML｜parameter>",
            "</｜DSML｜invoke>",
            "</｜DSML｜tool_calls>",
        );
        let mut parser = DeepSeekV4ToolStreamParser::new();
        let mut result = parser.push(input).expect("push");
        result.append(parser.finish().expect("finish"));
        assert_eq!(
            result.coalesce_calls().calls[0].arguments,
            r#"{"cmd":"before</｜DSML｜invoke>after"}"#
        );
    }
}
