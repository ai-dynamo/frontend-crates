// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use anyhow::Context;

use serde_json::Value;

use crate::tool_calling::arguments::{
    ParsedObject, ParsedValue, parsed_json_literal, parsed_json_object,
};
use crate::tool_calling::dsml::{BLOCK_SEPARATOR, DsmlInvokeFollower};
use crate::tool_calling::scan::{
    BareRecoveryLatch, InvokeBoundary, InvokeBoundaryFactory, InvokeEmitter, ReasoningSpec,
    WrappedBlockScanner, WrappedBlockSpec,
};
use crate::tool_calling::traits::{Tool, ToolCallDelta};
use crate::unified::{
    GuidedInvokePrefix, GuidedInvokePrefixContext, GuidedRouted, JsonPrefixState, ScannerUnified,
    UnifiedParser,
};

pub(crate) const BLOCK_START: &str = "<｜DSML｜ calls>";
pub(crate) const BLOCK_END: &str = "</｜DSML｜ calls>";
pub(crate) const INVOKE_START: &str = "<｜DSML｜ invoke name=\"";
pub(crate) const INVOKE_END: &str = "</｜DSML｜ invoke>";
pub(crate) const PARAMETER_START: &str = "<｜DSML｜ parameter name=\"";
pub(crate) const PARAMETER_END: &str = "</｜DSML｜ parameter>";

pub(crate) fn deepseek_v41_unified(_tools: &[Tool]) -> Box<dyn UnifiedParser> {
    let spec = WrappedBlockSpec {
        family: "deepseek_v41",
        block_starts: vec![BLOCK_START.into()],
        block_ends: vec![BLOCK_END.into()],
        invoke_start: INVOKE_START.into(),
        invoke_end: INVOKE_END.into(),
        orphan_markers: vec![BLOCK_END.into()],
        holdback_markers: vec![BLOCK_START.into(), BLOCK_END.into(), INVOKE_START.into()],
        bare_recovery_latch: BareRecoveryLatch::Set,
        invoke_boundary_factory: Some(InvokeBoundaryFactory::custom(invocation_boundary)),
        preserve_special_tokens: true,
        ..Default::default()
    };
    let scanner = WrappedBlockScanner::new(spec, DeepSeekV41)
        .with_tool_separator(BLOCK_SEPARATOR, &[INVOKE_START])
        .with_reasoning(ReasoningSpec {
            start: "<think>",
            end: "</think>",
            preserve_special_tokens: true,
            ..Default::default()
        });
    Box::new(GuidedRouted::new(ScannerUnified::new(scanner)))
}

fn parameter_header(text: &str) -> Option<(&str, bool, &str)> {
    let (name, rest) = text.strip_prefix(PARAMETER_START)?.split_once('"')?;
    // The attribute is matched literally: searching for the end of the header
    // would rescan a malformed one up to the next `">` every time it is tried.
    let rest = rest.strip_prefix(" string=\"")?;
    if let Some(value) = rest.strip_prefix("true\">") {
        Some((name, true, value))
    } else {
        let value = rest.strip_prefix("false\">")?;
        Some((name, false, value))
    }
}

#[cfg(test)]
std::thread_local! {
    static BOUNDARY_EXAMINED_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static NESTED_READINGS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn count_boundary_bytes(bytes: usize) {
    #[cfg(test)]
    BOUNDARY_EXAMINED_BYTES.with(|examined| examined.set(examined.get() + bytes));
    #[cfg(not(test))]
    let _ = bytes;
}

fn find_from(text: &str, start: usize, marker: &str) -> Option<usize> {
    let suffix = &text[start..];
    count_boundary_bytes(suffix.len());
    suffix.find(marker).map(|at| start + at)
}

fn find_payload_from(text: &str, start: usize) -> Option<usize> {
    let suffix = &text[start..];
    count_boundary_bytes(suffix.len());
    suffix.find(['{', '[']).map(|at| start + at)
}

fn next_scan_start(text: &str, marker_len: usize) -> usize {
    let mut start = text.len().saturating_sub(marker_len.saturating_sub(1));
    while !text.is_char_boundary(start) {
        start -= 1;
    }
    start
}

/// A `string="false"` parameter value as the JSON literal it holds.
fn json_literal(raw: &str) -> anyhow::Result<ParsedValue> {
    let raw = serde_json::from_str::<Box<serde_json::value::RawValue>>(raw)?;
    parsed_json_literal(raw.get()).context("invalid DeepSeek V4.1 parameter JSON")
}

/// A JSON invocation body as its arguments object.
fn json_arguments(body: &str) -> anyhow::Result<ParsedValue> {
    let raw = serde_json::from_str::<Box<serde_json::value::RawValue>>(body)?;
    parsed_json_object(raw.get()).context("invalid DeepSeek V4.1 JSON arguments")
}

/// Arguments of a parameter body. `value_end` gives, for the value starting at
/// a body offset, the offset where its close starts.
fn parameters(
    body: &str,
    value_end: impl Fn(usize) -> Option<usize>,
) -> anyhow::Result<ParsedObject> {
    let mut arguments = ParsedObject::new();
    let mut at = 0;
    while !body[at..].trim().is_empty() {
        let (name, string, value) = parameter_header(body[at..].trim_start())
            .context("invalid DeepSeek V4.1 parameter header")?;
        let value_start = body.len() - value.len();
        let end = value_end(value_start).context("incomplete DeepSeek V4.1 parameter")?;
        let raw = &body[value_start..end];
        let value = if string {
            ParsedValue::from(Value::String(raw.to_string()))
        } else {
            json_literal(raw)?
        };
        anyhow::ensure!(
            arguments.insert(name.to_string(), value).is_none(),
            "duplicate DeepSeek V4.1 parameter {name:?}"
        );
        at = end + PARAMETER_END.len();
    }
    Ok(arguments)
}

/// Close selection for `string="true"` parameter values, for a body the
/// first-close rule does not parse.
///
/// The grammar has no escape, so a value that quotes DSML markup can contain a
/// literal `</｜DSML｜ parameter>`. Closes are chosen so that the whole body
/// parses: well-formed parameters with distinct names and valid
/// `string="false"` JSON.
///
/// A value that quotes whole parameters ends at the first close that pairs
/// with none of the openers it quotes (`balanced`). When that reading does not
/// parse either, other closes are searched (`select`): of the parses found,
/// the one whose values quote the most balanced markup is taken.
///
/// A close followed by a malformed parameter header is never skipped by the
/// search: that header is a model error, not quoted data, so the call stays
/// rejected as under the first-close rule instead of losing the parameter
/// silently.
struct ValueCloses<'a> {
    body: &'a str,
    /// Offset just past each `PARAMETER_END` in `body`, ascending.
    ends: Vec<usize>,
    /// Offset of each `PARAMETER_START` in `body`, ascending.
    opens: Vec<usize>,
    /// For each close, whether the text after it parses as a run of
    /// parameters when their names are not compared. Filled for the search.
    parses: Vec<bool>,
    /// For each index into `ends`, the first index at or after it whose close
    /// is followed by text that parses or by a malformed parameter header.
    /// One extra trailing `None`. Filled for the search.
    next: Vec<Option<usize>>,
    /// `(value start, index into ends)` for each parameter of the selected
    /// parse of the whole body, ascending; empty when the body has no parse.
    selected: Vec<(usize, usize)>,
}

impl<'a> ValueCloses<'a> {
    /// `search` allows `select` when the balanced reading does not parse.
    fn new(body: &'a str, search: bool) -> Self {
        let mut closes = Self {
            body,
            ends: body
                .match_indices(PARAMETER_END)
                .map(|(at, _)| at + PARAMETER_END.len())
                .collect(),
            opens: body
                .match_indices(PARAMETER_START)
                .map(|(at, _)| at)
                .collect(),
            parses: Vec::new(),
            next: Vec::new(),
            selected: Vec::new(),
        };
        if let Some(parse) = closes.balanced() {
            closes.selected = parse;
        } else if search {
            closes.parses = vec![false; closes.ends.len()];
            closes.next = vec![None; closes.ends.len() + 1];
            // A remainder only depends on closes after it, so fill from the end.
            for index in (0..closes.ends.len()).rev() {
                let at = closes.ends[index];
                closes.parses[index] = closes.parses_from(at);
                closes.next[index] = if closes.parses[index] || closes.malformed_header_at(at) {
                    Some(index)
                } else {
                    closes.next[index + 1]
                };
            }
            closes.selected = closes.select().unwrap_or_default();
        }
        closes
    }

    /// The parse in which every string value ends at the first close that
    /// pairs with no parameter opener inside the value, as `(value start,
    /// close)` pairs. A value that quotes whole parameters, however many,
    /// ends at its own close under this reading.
    ///
    /// One pass over the openers and closes of the body.
    fn balanced(&self) -> Option<Vec<(usize, usize)>> {
        let mut parse = Vec::new();
        let mut names = std::collections::HashSet::new();
        let mut at = 0;
        while !self.body[at..].trim_start().is_empty() {
            let (name, string, value) = parameter_header(self.body[at..].trim_start())?;
            if !names.insert(name) {
                return None;
            }
            let value_start = self.body.len() - value.len();
            let mut close = self.first_close(value_start);
            if string {
                let mut open = self.opens.partition_point(|&opener| opener < value_start);
                let mut quoted = 0usize;
                loop {
                    let close_at = *self.ends.get(close)? - PARAMETER_END.len();
                    while self
                        .opens
                        .get(open)
                        .is_some_and(|&opener| opener < close_at)
                    {
                        quoted += 1;
                        open += 1;
                    }
                    let Some(left) = quoted.checked_sub(1) else {
                        break;
                    };
                    quoted = left;
                    close += 1;
                }
            } else {
                let close_at = *self.ends.get(close)? - PARAMETER_END.len();
                json_literal(&self.body[value_start..close_at]).ok()?;
            }
            parse.push((value_start, close));
            at = self.ends[close];
        }
        Some(parse)
    }

    /// Whether `body[at..]` starts, after whitespace, with a parameter opener
    /// whose header does not parse.
    fn malformed_header_at(&self, at: usize) -> bool {
        let rest = self.body[at..].trim_start();
        rest.starts_with(PARAMETER_START) && parameter_header(rest).is_none()
    }

    /// Index into `ends` of the first close at or after `value_start`.
    fn first_close(&self, value_start: usize) -> usize {
        self.ends
            .partition_point(|&end| end < value_start + PARAMETER_END.len())
    }

    /// The parameter opening `body[at..]` after whitespace: its name, whether
    /// it is a string, where its value starts, and the earliest close its
    /// value can end at.
    fn parameter_at(&self, at: usize) -> Option<(&'a str, bool, usize, usize)> {
        let (name, string, value) = parameter_header(self.body[at..].trim_start())?;
        let value_start = self.body.len() - value.len();
        let first = self.first_close(value_start);
        let close = if string { self.next[first]? } else { first };
        if !*self.parses.get(close)? {
            return None;
        }
        if !string {
            let value_end = self.ends[close] - PARAMETER_END.len();
            json_literal(&self.body[value_start..value_end]).ok()?;
        }
        Some((name, string, value_start, close))
    }

    /// Whether `body[at..]` parses as a run of parameters with valid
    /// `string="false"` values, without comparing their names.
    fn parses_from(&self, at: usize) -> bool {
        self.body[at..].trim_start().is_empty() || self.parameter_at(at).is_some()
    }

    /// The parse of the whole body to use, as `(value start, close)` pairs.
    ///
    /// A parse gives every parameter a distinct name. Parses are visited with
    /// each string value, in order, ending at its earliest possible close, so
    /// the first one visited is the first-close parse whenever that exists,
    /// and it is then returned as is. Otherwise the parse whose values quote
    /// the most balanced markup wins (see `unbalanced_markers`), the earliest
    /// visited on a tie: a quoted example is normally complete, so its closes
    /// pair with its own openers rather than with the call's.
    ///
    /// Only a repeated name or a rejected parse makes the search back up, so
    /// an ordinary body takes one step per parameter. The step and parse
    /// limits keep crafted input linear; past them the best parse found so
    /// far stands.
    fn select(&self) -> Option<Vec<(usize, usize)>> {
        let mut steps = 64 + 4 * self.ends.len();
        let mut parses_left = MAX_CLOSE_CANDIDATES;
        let mut best: Option<(usize, Vec<(usize, usize)>)> = None;
        // Parameters taken so far: name, whether it is a string, value start,
        // chosen close.
        let mut taken: Vec<(&'a str, bool, usize, usize)> = Vec::new();
        let mut at = 0;
        'search: while steps > 0 {
            steps -= 1;
            let mut advanced = false;
            if self.body[at..].trim_start().is_empty() {
                let parse: Vec<(usize, usize)> = taken
                    .iter()
                    .map(|&(_, _, value_start, close)| (value_start, close))
                    .collect();
                let first_closes = parse
                    .iter()
                    .all(|&(value_start, close)| close == self.first_close(value_start));
                let cost = if first_closes {
                    Some(0)
                } else {
                    parse
                        .iter()
                        .map(|&(value_start, close)| self.unbalanced_markers(value_start, close))
                        .sum()
                };
                if let Some(cost) = cost
                    && best.as_ref().is_none_or(|(least, _)| cost < *least)
                {
                    best = Some((cost, parse));
                }
                parses_left -= 1;
                if cost == Some(0) || parses_left == 0 {
                    break;
                }
            } else if let Some(parameter) = self
                .parameter_at(at)
                .filter(|&(name, ..)| taken.iter().all(|&(seen, ..)| seen != name))
            {
                at = self.ends[parameter.3];
                taken.push(parameter);
                advanced = true;
            }
            if advanced {
                continue;
            }
            // Move the latest string value that has one to its next close.
            while let Some((name, string, value_start, close)) = taken.pop() {
                let later = self.next[close + 1].filter(|&later| self.parses[later]);
                if let Some(later) = later.filter(|_| string) {
                    at = self.ends[later];
                    taken.push((name, string, value_start, later));
                    continue 'search;
                }
            }
            break;
        }
        best.map(|(_, parse)| parse)
    }

    /// Number of parameter openers and closes in the value from `value_start`
    /// to `close` that do not pair up inside it.
    ///
    /// `None` when the value holds a close and still ends inside an opener it
    /// never closes. The close ending such a value belongs to that opener: the
    /// value runs across the end of one real parameter into the next, as with
    /// a repeated parameter or one whose `string="false"` value is invalid.
    /// That is a model error, not quoted data.
    fn unbalanced_markers(&self, value_start: usize, close: usize) -> Option<usize> {
        let value = &self.body[value_start..self.ends[close] - PARAMETER_END.len()];
        let mut opens = value
            .match_indices(PARAMETER_START)
            .map(|(at, _)| at)
            .peekable();
        let (mut open, mut unpaired, mut closes) = (0usize, 0usize, 0usize);
        for (end, _) in value.match_indices(PARAMETER_END) {
            closes += 1;
            while opens.next_if(|&at| at < end).is_some() {
                open += 1;
            }
            match open.checked_sub(1) {
                Some(left) => open = left,
                None => unpaired += 1,
            }
        }
        let open = open + opens.count();
        (open == 0 || closes == 0).then_some(open + unpaired)
    }

    /// Start of the close ending the value at `value_start`: the close the
    /// selected parse gives it, else its first close, so a body without a
    /// parse is rejected exactly as under the first-close rule.
    fn value_end(&self, value_start: usize) -> Option<usize> {
        let chosen = match self
            .selected
            .binary_search_by_key(&value_start, |&(start, _)| start)
        {
            Ok(found) => self.selected[found].1,
            Err(_) => self.first_close(value_start),
        };
        self.ends.get(chosen).map(|end| end - PARAMETER_END.len())
    }
}

/// Name and arguments of one complete invocation.
///
/// A parameter body is read under the first-close rule. When that does not
/// parse, a string value may hold a quoted close: the closes of
/// [`ValueCloses`] are used instead, and the first-close error stands when
/// they give no parse either. `search` allows [`ValueCloses::select`].
fn parse_invocation(invoke: &str, search: bool) -> anyhow::Result<(&str, ParsedValue)> {
    let (name, body) = invoke
        .strip_prefix(INVOKE_START)
        .and_then(|text| text.split_once("\">"))
        .context("invalid DeepSeek V4.1 invocation header")?;
    anyhow::ensure!(!name.is_empty(), "empty DeepSeek V4.1 tool name");
    let body = body
        .strip_suffix(INVOKE_END)
        .context("incomplete DeepSeek V4.1 invocation")?;
    if body.trim_start().starts_with('{') {
        return Ok((name, json_arguments(body)?));
    }
    let first_close = |value_start: usize| {
        body[value_start..]
            .find(PARAMETER_END)
            .map(|at| value_start + at)
    };
    let arguments = match parameters(body, first_close) {
        Ok(arguments) => arguments,
        Err(error) => {
            let closes = ValueCloses::new(body, search);
            if closes.selected.is_empty() {
                return Err(error);
            }
            parameters(body, |value_start| closes.value_end(value_start))?
        }
    };
    Ok((name, ParsedValue::Object(arguments)))
}

/// Complete parses `ValueCloses::select` compares before it keeps the best one
/// found. With its step limit this keeps the search linear in the body.
const MAX_CLOSE_CANDIDATES: usize = 16;

/// How a reading of the invocation at byte zero ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScanEnd {
    /// Offset just past the invocation close.
    Closed(usize),
    /// Offset of a closer inside a parameter value where the reading gives the
    /// parameter up as never closed. The first-close reading does so at an
    /// invocation close that the next invocation follows, and the invocation
    /// is dropped there. The nested reading also does so at a parameter close
    /// that would end the value inside an invocation it quotes, and is itself
    /// given up at either.
    UnclosedParameter(usize),
}

impl ScanEnd {
    /// Offset just past the invocation close the first-close reading stopped
    /// at.
    fn past_close(self) -> usize {
        match self {
            Self::Closed(end) => end,
            Self::UnclosedParameter(at) => at + INVOKE_END.len(),
        }
    }
}

#[derive(Default)]
enum InvocationPosition {
    #[default]
    Header,
    Body,
    JsonValue,
    BetweenParameters,
    ParameterHeader {
        start: usize,
        scan_from: usize,
    },
    ParameterValue {
        start: usize,
        value_start: usize,
        string: bool,
        scan_from: usize,
    },
    InvalidParameter {
        scan_from: usize,
    },
}

/// Openers the string value being scanned has quoted and not closed again.
#[derive(Clone, Copy, Default)]
struct QuotedOpeners {
    parameters: usize,
    invocations: usize,
}

/// One reading of the invocation at byte zero, advanced over appended bytes
/// only.
///
/// The first-close reading ends every value at its first parameter close. The
/// nested reading (`quoted` is set) pairs a close inside a string value with
/// an opener the value quoted before it, so a quoted parameter, invocation or
/// calls block stays inside the value. The two readings agree until a string
/// value quotes an opener ahead of a closer.
///
/// Like the first-close reading, the nested reading gives the parameter up
/// at an invocation close that no quoted opener pairs with and that the next
/// invocation follows. It also does so at a parameter close that would end
/// the value inside an invocation it quotes: the closes of the invocation
/// itself may then have been paired with openers the value only mentions.
/// The invocation keeps the first-close reading in both cases.
#[derive(Default)]
struct InvocationScan {
    position: InvocationPosition,
    scan_from: usize,
    json: JsonPrefixState,
    following_invoke: DsmlInvokeFollower,
    /// First-close reading: a string value quotes an opener ahead of the
    /// closer the reading took, i.e. a parameter opener before the value's
    /// first close, or an invocation opener before an invocation close taken
    /// for an unclosed parameter. The nested reading reads that closer as
    /// data.
    quoted_opener: bool,
    /// Nested reading: the openers quoted by the current string value.
    quoted: Option<QuotedOpeners>,
}

/// The nested reading of an invocation whose first-close reading stopped at a
/// closer that a quoted opener precedes.
#[derive(Default)]
enum NestedReading {
    #[default]
    NotStarted,
    Scanning(Box<InvocationScan>),
    /// It ended, just before this offset, in an invocation that parses. What
    /// follows that close decides whether it stands.
    Closed(usize),
    /// It did not end in an invocation that parses and is followed like one.
    Rejected,
}

#[derive(Default)]
struct DeepSeekV41InvocationBoundary {
    /// The first-close reading, which every invocation gets.
    first: InvocationScan,
    /// End the first-close reading found, kept while `nested` may replace it.
    first_end: Option<ScanEnd>,
    nested: NestedReading,
    /// What follows the invocation close the nested reading ended at.
    nested_follower: DsmlInvokeFollower,
    /// The caller flushes at EOF, so an end may be held back until then.
    expects_flush: bool,
    /// A nested reading ran to the end of the stream for nothing. The
    /// invocations left in that stream keep the first-close reading: a second
    /// nested reading would walk the same bytes again. Survives `reset`.
    nested_spent: bool,
    guided_prefix_scan_from: usize,
    guided_prefix_payload_at: Option<usize>,
    guided_prefix_header_end: Option<usize>,
}

fn malformed_end(text: &str, start: usize, flush: bool) -> Option<ScanEnd> {
    flush
        .then(|| find_from(text, start, INVOKE_END))
        .flatten()
        .map(|at| ScanEnd::Closed(at + INVOKE_END.len()))
}

/// Whether the string value `candidate[value_start..value_end]` quotes `opener`.
fn value_quotes(candidate: &str, value_start: usize, value_end: usize, opener: &str) -> bool {
    let value = &candidate[value_start..value_end];
    count_boundary_bytes(value.len());
    value.contains(opener)
}

impl DeepSeekV41InvocationBoundary {
    /// End to commit for an invocation whose first-close reading stopped at
    /// `first`, a closer that a quoted opener precedes; `None` waits for more
    /// input.
    ///
    /// The nested reading replaces `first` when it ends in an invocation that
    /// parses and whose close is followed as the close of an invocation in a
    /// complete block is: by the next invocation or the block close. A close
    /// that a value or later text only quotes may be followed by anything,
    /// the end of the stream included, so that end confirms nothing. The
    /// nested reading gives way to `first` at once when it ends no later than
    /// the closer `first` stopped at, since it read nothing past that closer.
    /// In every other case `first` is committed at EOF: the nested reading
    /// has then read the rest of the stream, so it is not tried again there.
    fn nested_end(&mut self, candidate: &str, first: ScanEnd, flush: bool) -> Option<ScanEnd> {
        if matches!(self.nested, NestedReading::NotStarted) {
            #[cfg(test)]
            NESTED_READINGS.with(|started| started.set(started.get() + 1));
            self.nested = NestedReading::Scanning(Box::new(InvocationScan {
                quoted: Some(QuotedOpeners::default()),
                ..InvocationScan::default()
            }));
        }
        if let NestedReading::Scanning(scan) = &mut self.nested {
            match scan.end(candidate, flush) {
                Some(ScanEnd::Closed(end)) if end <= first.past_close() => return Some(first),
                Some(ScanEnd::UnclosedParameter(at)) if at < first.past_close() => {
                    return Some(first);
                }
                Some(ScanEnd::Closed(end))
                    if parse_invocation(&candidate[..end], false).is_ok() =>
                {
                    self.nested = NestedReading::Closed(end);
                }
                Some(_) => self.nested = NestedReading::Rejected,
                None => {}
            }
        }
        if let NestedReading::Closed(end) = self.nested {
            let close = end - INVOKE_END.len();
            let invocation =
                self.nested_follower
                    .follows(candidate, close, INVOKE_END, INVOKE_START);
            let block = self
                .nested_follower
                .follows(candidate, close, INVOKE_END, BLOCK_END);
            match (invocation, block) {
                (Some(true), _) | (_, Some(true)) => return Some(ScanEnd::Closed(end)),
                // Nothing has arrived after the close yet, or only the start
                // of a marker.
                (None, _) | (_, None) if !flush => return None,
                _ => self.nested = NestedReading::Rejected,
            }
        }
        flush.then(|| {
            self.nested_spent = true;
            first
        })
    }
}

impl InvokeBoundary for DeepSeekV41InvocationBoundary {
    fn owns_guided_prefix(&self) -> bool {
        true
    }

    fn guided_prefix_append(
        &mut self,
        candidate: &str,
        append: &str,
        context: GuidedInvokePrefixContext,
    ) -> Option<GuidedInvokePrefix> {
        let header = candidate.strip_prefix(INVOKE_START)?;
        if !context.outside_reasoning || context.followed_by_competing_marker {
            return Some(GuidedInvokePrefix::Strip(INVOKE_START.len()));
        }

        let append_start = candidate.len() - append.len();
        let scan_from = self
            .guided_prefix_scan_from
            .max(append_start.saturating_sub(INVOKE_START.len()));
        if self.guided_prefix_payload_at.is_none() {
            self.guided_prefix_payload_at = find_payload_from(header, scan_from);
        }
        if self.guided_prefix_header_end.is_none() {
            self.guided_prefix_header_end = find_from(header, scan_from, ">");
        }
        self.guided_prefix_scan_from = header.len();

        if self.guided_prefix_header_end.is_some_and(|header_end| {
            self.guided_prefix_payload_at
                .is_none_or(|payload| header_end < payload)
        }) {
            return Some(GuidedInvokePrefix::NoMatch);
        }
        if let Some(payload_at) = self.guided_prefix_payload_at {
            // A bare DSML header has no closing quote or `>` before guided JSON.
            // Stop at the payload opener: the first quote in a JSON key is payload
            // data, not the header terminator.
            return Some(if context.payload_is_empty {
                GuidedInvokePrefix::Match(INVOKE_START.len() + payload_at)
            } else {
                GuidedInvokePrefix::Strip(INVOKE_START.len() + payload_at)
            });
        }
        Some(GuidedInvokePrefix::Pending)
    }

    fn end_append(
        &mut self,
        candidate: &str,
        _append: &str,
        flush: bool,
        _tool_index: usize,
    ) -> Option<usize> {
        if self.expects_flush && !flush {
            // More input is still arriving, so this is not the stream whose
            // end spent the nested reading. Only a caller that flushes at EOF
            // shows this: a bare invocation is offered without `flush` there
            // too, in the middle of the drain that spent the reading.
            self.nested_spent = false;
        }
        let first = match self.first_end {
            Some(end) => end,
            None => self.first.end(candidate, flush)?,
        };
        // As with the INVOKE_END/BLOCK_END lookahead in `tool_calling::dsml`,
        // a closer inside a value is only a candidate. When a quoted opener
        // precedes the closer the first-close reading took, the nested reading
        // decides, provided the caller can wait for it. Every other invocation
        // commits at the first-close end, exactly as before.
        let end = if self.first.quoted_opener && self.expects_flush && !self.nested_spent {
            self.first_end = Some(first);
            self.nested_end(candidate, first, flush)?
        } else {
            first
        };
        match end {
            ScanEnd::Closed(end) => Some(end),
            ScanEnd::UnclosedParameter(at) => {
                tracing::warn!(
                    why = "dsml_unterminated_parameter_before_invoke",
                    skipped_bytes = at,
                    "Dropped an unclosed DSML parameter before the next invocation"
                );
                Some(at)
            }
        }
    }

    fn expect_flush(&mut self) {
        self.expects_flush = true;
    }

    fn opens(&self, _text: &str, _at: usize) -> bool {
        true
    }

    fn holdback(&self, _text: &str) -> usize {
        0
    }

    fn resync(&mut self, _text: &str, _flush: bool, _tool_index: usize) -> Option<usize> {
        None
    }

    fn reset(&mut self) {
        *self = Self {
            nested_spent: self.nested_spent,
            ..Self::default()
        };
    }
}

impl InvocationScan {
    /// End of the invocation under this reading, scanning appended bytes only.
    fn end(&mut self, candidate: &str, flush: bool) -> Option<ScanEnd> {
        loop {
            match self.position {
                InvocationPosition::Header => {
                    let Some(end) = find_from(candidate, self.scan_from, "\">") else {
                        self.scan_from = next_scan_start(candidate, 2);
                        return None;
                    };
                    self.scan_from = end + 2;
                    self.position = InvocationPosition::Body;
                }
                InvocationPosition::Body => {
                    let tail = &candidate[self.scan_from..];
                    let trimmed = tail.trim_start();
                    count_boundary_bytes(
                        tail.len() - trimmed.len() + usize::from(!trimmed.is_empty()),
                    );
                    self.scan_from = candidate.len() - trimmed.len();
                    let first = trimmed.chars().next()?;
                    if first == '{' {
                        self.json = JsonPrefixState::new(first);
                        self.scan_from += 1;
                        self.position = InvocationPosition::JsonValue;
                    } else {
                        self.position = InvocationPosition::BetweenParameters;
                    }
                }
                InvocationPosition::JsonValue => {
                    for ch in candidate[self.scan_from..].chars() {
                        count_boundary_bytes(ch.len_utf8());
                        self.scan_from += ch.len_utf8();
                        self.json.consume(ch);
                        if self.json.invalid || self.json.complete {
                            break;
                        }
                    }
                    if self.json.invalid {
                        self.position = InvocationPosition::InvalidParameter { scan_from: 0 };
                    } else if self.json.complete {
                        self.position = InvocationPosition::BetweenParameters;
                    } else {
                        return None;
                    }
                }
                InvocationPosition::BetweenParameters => {
                    let close = find_from(candidate, self.scan_from, INVOKE_END);
                    let parameter = find_from(candidate, self.scan_from, PARAMETER_START);
                    match (close, parameter) {
                        (Some(close), Some(parameter)) if parameter <= close => {
                            self.position = InvocationPosition::ParameterHeader {
                                start: parameter,
                                scan_from: parameter + PARAMETER_START.len(),
                            };
                        }
                        (Some(close), _) => {
                            return Some(ScanEnd::Closed(close + INVOKE_END.len()));
                        }
                        (None, Some(parameter)) => {
                            self.position = InvocationPosition::ParameterHeader {
                                start: parameter,
                                scan_from: parameter + PARAMETER_START.len(),
                            };
                        }
                        (None, None) => {
                            self.scan_from = next_scan_start(
                                candidate,
                                INVOKE_END.len().max(PARAMETER_START.len()),
                            );
                            return None;
                        }
                    }
                }
                InvocationPosition::ParameterHeader { start, scan_from } => {
                    let Some(header_end) = find_from(candidate, scan_from, "\">") else {
                        if flush {
                            return malformed_end(candidate, start, true);
                        }
                        self.position = InvocationPosition::ParameterHeader {
                            start,
                            scan_from: next_scan_start(candidate, 2),
                        };
                        return None;
                    };
                    let Some((_, string, value)) = parameter_header(&candidate[start..]) else {
                        self.position = InvocationPosition::InvalidParameter { scan_from: start };
                        continue;
                    };
                    let value_start = candidate.len() - value.len();
                    debug_assert!(value_start >= header_end + 2);
                    self.position = InvocationPosition::ParameterValue {
                        start,
                        value_start,
                        string,
                        scan_from: value_start,
                    };
                }
                InvocationPosition::ParameterValue {
                    start,
                    value_start,
                    string: true,
                    scan_from,
                } if self.quoted.is_some() => {
                    // Nested reading of a string value: a closer that pairs
                    // with an opener the value quoted is data.
                    let mut quoted = self.quoted.unwrap_or_default();
                    let mut at = scan_from;
                    let close = loop {
                        let Some(found) = candidate[at..].find('<').map(|offset| at + offset)
                        else {
                            count_boundary_bytes(candidate.len() - at);
                            at = candidate.len();
                            break None;
                        };
                        count_boundary_bytes(found + 1 - at);
                        let tail = &candidate[found..];
                        if tail.starts_with(PARAMETER_START) {
                            quoted.parameters += 1;
                            at = found + PARAMETER_START.len();
                        } else if tail.starts_with(INVOKE_START) {
                            quoted.invocations += 1;
                            at = found + INVOKE_START.len();
                        } else if tail.starts_with(PARAMETER_END) {
                            let Some(left) = quoted.parameters.checked_sub(1) else {
                                break Some(found);
                            };
                            quoted.parameters = left;
                            at = found + PARAMETER_END.len();
                        } else if tail.starts_with(INVOKE_END) {
                            if let Some(left) = quoted.invocations.checked_sub(1) {
                                quoted.invocations = left;
                                at = found + INVOKE_END.len();
                                continue;
                            }
                            // No quoted opener pairs with this close, so the
                            // first-close rule for it applies.
                            match self.following_invoke.follows(
                                candidate,
                                found,
                                INVOKE_END,
                                INVOKE_START,
                            ) {
                                Some(true) => return Some(ScanEnd::UnclosedParameter(found)),
                                None if !flush => {
                                    at = found;
                                    break None;
                                }
                                _ => at = found + INVOKE_END.len(),
                            }
                        } else if !flush
                            && [PARAMETER_START, INVOKE_START, PARAMETER_END, INVOKE_END]
                                .iter()
                                .any(|marker| marker.starts_with(tail))
                        {
                            // A marker that is still arriving.
                            at = found;
                            break None;
                        } else {
                            at = found + 1;
                        }
                    };
                    let Some(close) = close else {
                        self.quoted = Some(quoted);
                        self.position = InvocationPosition::ParameterValue {
                            start,
                            value_start,
                            string: true,
                            scan_from: at,
                        };
                        return None;
                    };
                    if quoted.invocations > 0 {
                        // This close sits inside an invocation the value
                        // quotes and pairs with no quoted parameter opener.
                        return Some(ScanEnd::UnclosedParameter(close));
                    }
                    self.quoted = Some(QuotedOpeners::default());
                    self.scan_from = close + PARAMETER_END.len();
                    self.position = InvocationPosition::BetweenParameters;
                }
                InvocationPosition::ParameterValue {
                    start,
                    value_start,
                    string,
                    scan_from,
                } => {
                    let prefix = "</｜DSML｜";
                    let boundary = if candidate[scan_from..].starts_with(prefix) {
                        Some(scan_from)
                    } else {
                        find_from(candidate, scan_from, prefix)
                    };
                    let Some(at) = boundary else {
                        if flush {
                            return malformed_end(candidate, start, true);
                        }
                        self.position = InvocationPosition::ParameterValue {
                            start,
                            value_start,
                            string,
                            scan_from: next_scan_start(candidate, prefix.len()),
                        };
                        return None;
                    };
                    let tail = &candidate[at..];
                    if tail.starts_with(PARAMETER_END) {
                        if string {
                            self.quoted_opener |=
                                value_quotes(candidate, value_start, at, PARAMETER_START);
                        }
                        self.scan_from = at + PARAMETER_END.len();
                        self.position = InvocationPosition::BetweenParameters;
                        continue;
                    }
                    if tail.starts_with(INVOKE_END) {
                        match self
                            .following_invoke
                            .follows(candidate, at, INVOKE_END, INVOKE_START)
                        {
                            Some(true) => {
                                // A value that quotes an invocation opener may
                                // quote this close and the opener after it too.
                                if string {
                                    self.quoted_opener |=
                                        value_quotes(candidate, value_start, at, INVOKE_START);
                                }
                                return Some(ScanEnd::UnclosedParameter(at));
                            }
                            None if !flush => {
                                self.position = InvocationPosition::ParameterValue {
                                    start,
                                    value_start,
                                    string,
                                    scan_from: at,
                                };
                                return None;
                            }
                            _ => {}
                        }
                        self.position = InvocationPosition::ParameterValue {
                            start,
                            value_start,
                            string,
                            scan_from: at + INVOKE_END.len(),
                        };
                        continue;
                    }
                    if !flush
                        && [PARAMETER_END, INVOKE_END]
                            .iter()
                            .any(|m| m.starts_with(tail))
                    {
                        self.position = InvocationPosition::ParameterValue {
                            start,
                            value_start,
                            string,
                            scan_from: at,
                        };
                        return None;
                    }
                    self.position = InvocationPosition::ParameterValue {
                        start,
                        value_start,
                        string,
                        scan_from: at + prefix.len(),
                    };
                }
                InvocationPosition::InvalidParameter { scan_from } => {
                    if let Some(close) = find_from(candidate, scan_from, INVOKE_END) {
                        return Some(ScanEnd::Closed(close + INVOKE_END.len()));
                    }
                    self.position = InvocationPosition::InvalidParameter {
                        scan_from: next_scan_start(candidate, INVOKE_END.len()),
                    };
                    return None;
                }
            }
        }
    }
}

pub(crate) fn invocation_boundary() -> Box<dyn InvokeBoundary> {
    Box::new(DeepSeekV41InvocationBoundary::default())
}

pub(crate) struct DeepSeekV41;

impl InvokeEmitter for DeepSeekV41 {
    fn parse_invoke(
        &mut self,
        invoke: &str,
        tool_index: usize,
    ) -> anyhow::Result<Option<ToolCallDelta>> {
        let (name, arguments) = parse_invocation(invoke, true)?;
        Ok(Some(ToolCallDelta {
            tool_index,
            name: Some(name.to_string()),
            arguments: arguments.json_text()?,
            complete: true,
        }))
    }

    fn defer_parse_error(&self, _invoke: &str, _error: &anyhow::Error) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unified::{
        InvalidGuidedPayloadPolicy, UnifiedEvent, UnifiedParserExt, UnifiedParserInit,
        UnifiedParserOutput, UnifiedParserStartingState, UnifiedToolOutputMode,
        create_unified_parser_for_family,
    };

    fn parse_chunks(input: &str, split: usize, init: UnifiedParserInit) -> UnifiedParserOutput {
        let mut parser = create_unified_parser_for_family("deepseek_v41", &[]).unwrap();
        assert!(parser.preserve_special_tokens());
        parser.initialize_request(init).unwrap();
        let mut output = UnifiedParserOutput::default();
        parser.parse_into(&input[..split], &mut output).unwrap();
        parser.parse_into(&input[split..], &mut output).unwrap();
        output.append(&mut parser.finish().unwrap());
        output
    }

    fn assert_every_split_with_init(
        input: &str,
        init: UnifiedParserInit,
        expected: Vec<UnifiedEvent>,
    ) {
        for split in (0..=input.len()).filter(|&i| input.is_char_boundary(i)) {
            assert_eq!(
                parse_chunks(input, split, init.clone()).assembled(),
                expected,
                "split {split}"
            );
        }
        let mut parser = deepseek_v41_unified(&[]);
        parser.initialize_request(init).unwrap();
        let mut output = UnifiedParserOutput::default();
        for ch in input.chars() {
            parser
                .parse_into(ch.encode_utf8(&mut [0; 4]), &mut output)
                .unwrap();
        }
        output.append(&mut parser.finish().unwrap());
        assert_eq!(output.assembled(), expected, "one character at a time");
    }

    fn assert_every_split(
        input: &str,
        state: UnifiedParserStartingState,
        expected: Vec<UnifiedEvent>,
    ) {
        assert_every_split_with_init(
            input,
            UnifiedParserInit {
                starting_state: state,
                ..Default::default()
            },
            expected,
        );
    }

    #[test]
    fn deepseek_v41_registration() {
        assert_every_split(
            "hello 世界",
            UnifiedParserStartingState::None,
            vec![UnifiedEvent::Text {
                text: "hello 世界".into(),
            }],
        );
    }

    #[test]
    fn invalid_plain_body_does_not_abort_following_empty_call() {
        let input = concat!(
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"bad\">not-json</｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"get_weather\"></｜DSML｜ invoke></｜DSML｜ calls>"
        );
        assert_every_split(
            input,
            UnifiedParserStartingState::None,
            vec![UnifiedEvent::ToolCall {
                name: "get_weather".into(),
                arguments: serde_json::json!({}),
            }],
        );
        let mut parser = deepseek_v41_unified(&[]);
        let mut output = UnifiedParserOutput::default();
        for chunk in [
            BLOCK_START,
            "<｜DSML｜ invoke name=\"bad\">",
            "not-json",
            INVOKE_END,
            BLOCK_END,
            BLOCK_START,
            "<｜DSML｜ invoke name=\"get_weather\">",
            INVOKE_END,
            BLOCK_END,
        ] {
            parser.parse_into(chunk, &mut output).unwrap();
        }
        assert_eq!(
            output.assembled(),
            vec![UnifiedEvent::ToolCall {
                name: "get_weather".into(),
                arguments: serde_json::json!({}),
            }],
            "the later call must reach the consumer before finish"
        );
        assert!(parser.finish().unwrap().is_empty());
    }

    const MALFORMED_BODIES: [&str; 5] = [
        "not-json",
        "{\"value\":é}",
        "<｜DSML｜ parameter name=\"value\" string=\"false\">invalid</｜DSML｜ parameter>",
        "<｜DSML｜ parameter name=\"value\" string=\"maybe\">1</｜DSML｜ parameter>",
        "<｜DSML｜ parameter name=\"x\" string=\"true\">first</｜DSML｜ parameter><｜DSML｜ parameter name=\"x\" string=\"true\">second</｜DSML｜ parameter>",
    ];

    #[test]
    fn malformed_invocations_recover_later_calls_across_states_and_blocks() {
        let valid = concat!(
            "<｜DSML｜ invoke name=\"get_weather\"></｜DSML｜ invoke>",
            "<｜DSML｜ invoke name=\"echo\"><｜DSML｜ parameter name=\"value\" string=\"true\">Café</｜DSML｜ parameter></｜DSML｜ invoke>"
        );
        let expected = vec![
            UnifiedEvent::ToolCall {
                name: "get_weather".into(),
                arguments: serde_json::json!({}),
            },
            UnifiedEvent::ToolCall {
                name: "echo".into(),
                arguments: serde_json::json!({"value":"Café"}),
            },
        ];
        for body in MALFORMED_BODIES {
            for separator in [String::new(), format!("{BLOCK_END}{BLOCK_START}")] {
                let input = format!(
                    "{BLOCK_START}{INVOKE_START}bad\">{body}{INVOKE_END}{separator}{valid}{BLOCK_END}"
                );
                for state in [
                    UnifiedParserStartingState::None,
                    UnifiedParserStartingState::Response,
                    UnifiedParserStartingState::Reasoning,
                ] {
                    let init = UnifiedParserInit {
                        starting_state: state,
                        ..Default::default()
                    };
                    assert_every_split_with_init(&input, init.clone(), expected.clone());
                    let mut parser = deepseek_v41_unified(&[]);
                    parser.initialize_request(init).unwrap();
                    let mut output = UnifiedParserOutput::default();
                    for ch in input.chars() {
                        parser
                            .parse_into(ch.encode_utf8(&mut [0; 4]), &mut output)
                            .unwrap();
                    }
                    assert_eq!(output.assembled(), expected, "before finish: {body}");
                    assert!(parser.finish().unwrap().is_empty());
                }
            }
        }
    }

    #[test]
    fn guided_json_still_rejects_native_output_without_promised_json() {
        let input = format!(
            "{BLOCK_START}{INVOKE_START}bad\">not-json{INVOKE_END}{INVOKE_START}get_weather\">{INVOKE_END}{BLOCK_END}"
        );
        for named_tool in [None, Some("get_weather".into())] {
            let mut parser = deepseek_v41_unified(&[]);
            parser
                .initialize_request(UnifiedParserInit {
                    tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool },
                    ..Default::default()
                })
                .unwrap();
            parser.push(&input).unwrap();
            let error = parser.finish().unwrap_err();
            assert!(error.to_string().contains("promised"), "{error}");
        }
    }

    #[test]
    fn malformed_invocation_boundary_work_remains_linear() {
        let mut previous = None;
        for length in [4096, 16384] {
            let input = format!(
                "{BLOCK_START}{INVOKE_START}bad\">{PARAMETER_START}value\" string=\"maybe\">{}{INVOKE_END}{INVOKE_START}get_weather\">{INVOKE_END}{BLOCK_END}",
                "x".repeat(length)
            );
            BOUNDARY_EXAMINED_BYTES.with(|counter| counter.set(0));
            let mut parser = deepseek_v41_unified(&[]);
            let mut output = UnifiedParserOutput::default();
            for ch in input.chars() {
                parser
                    .parse_into(ch.encode_utf8(&mut [0; 4]), &mut output)
                    .unwrap();
            }
            let examined = BOUNDARY_EXAMINED_BYTES.with(std::cell::Cell::get);
            assert!(examined < input.len() * 64, "examined {examined} bytes");
            if let Some(earlier) = previous {
                assert!(examined < earlier * 5);
            }
            previous = Some(examined);
            assert_eq!(
                output.assembled(),
                vec![UnifiedEvent::ToolCall {
                    name: "get_weather".into(),
                    arguments: serde_json::json!({})
                }]
            );
            assert!(parser.finish().unwrap().is_empty());
        }
    }

    #[test]
    fn legacy_spaced_dsml_projects_only_recovered_calls() {
        for body in MALFORMED_BODIES {
            let input = format!(
                "{BLOCK_START}{INVOKE_START}bad\">{body}{INVOKE_END}{INVOKE_START}get_weather\">{INVOKE_END}{BLOCK_END}"
            );
            for split in (0..=input.len()).filter(|&i| input.is_char_boundary(i)) {
                let mut parser = crate::create_tool_parser_for_family("deepseek_v4", &[]).unwrap();
                let mut output = parser.push(&input[..split]).unwrap();
                output.append(parser.push(&input[split..]).unwrap());
                output.append(parser.finish().unwrap());
                let output = output.coalesce_calls();
                assert!(output.normal_text.is_empty());
                assert_eq!(output.calls.len(), 1);
                assert_eq!(output.calls[0].name.as_deref(), Some("get_weather"));
                assert_eq!(output.calls[0].arguments, "{}");
                assert!(output.calls[0].complete);
            }
        }
    }

    #[test]
    fn reasoning_transition_and_multiple_calls() {
        let input = concat!(
            "Check the tools.\n</think>\n\n<｜DSML｜ calls>\n",
            "<｜DSML｜ invoke name=\"weather\">\n",
            "<｜DSML｜ parameter name=\"city\" string=\"true\">東京 &amp; \"Paris\"\\\n</｜DSML｜ parameter>\n",
            "<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n",
            "<｜DSML｜ parameter name=\"options\" string=\"false\">{\"x\":[true,null]}</｜DSML｜ parameter>\n",
            "</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"done\">\n</｜DSML｜ invoke>\n",
            "</｜DSML｜ calls>",
        );
        assert_every_split(
            input,
            UnifiedParserStartingState::Reasoning,
            vec![
                UnifiedEvent::Reasoning {
                    text: "Check the tools.\n".into(),
                },
                UnifiedEvent::ToolCall {
                    name: "weather".into(),
                    arguments: serde_json::json!({
                        "city": "東京 &amp; \"Paris\"\\\n", "days": 3, "options": {"x": [true, null]}
                    }),
                },
                UnifiedEvent::ToolCall {
                    name: "done".into(),
                    arguments: serde_json::json!({}),
                },
            ],
        );
    }

    #[test]
    fn json_invocation_bodies_preserve_values_and_literal_markers() {
        let arguments = serde_json::json!({
            "value": " café 🐈 </｜DSML｜ invoke> </｜DSML｜ calls> \\\"\n",
            "nested": {"values": [true, null, 42, -1.25e3]},
        });
        let input = format!(
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"inspect\">\n{arguments}\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"done\">{{}}</｜DSML｜ invoke>\n</｜DSML｜ calls>"
        );
        assert_every_split(
            &input,
            UnifiedParserStartingState::None,
            vec![
                UnifiedEvent::ToolCall {
                    name: "inspect".into(),
                    arguments,
                },
                UnifiedEvent::ToolCall {
                    name: "done".into(),
                    arguments: serde_json::json!({}),
                },
            ],
        );
    }

    #[test]
    fn tool_markup_inside_string_is_data() {
        let input = "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"text\" string=\"true\"><think>quoted</think> <｜DSML｜ calls></｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>";
        assert_every_split(
            input,
            UnifiedParserStartingState::None,
            vec![UnifiedEvent::ToolCall {
                name: "run".into(),
                arguments: serde_json::json!({"text": "<think>quoted</think> <｜DSML｜ calls>"}),
            }],
        );
    }

    #[test]
    fn closing_markers_and_whitespace_inside_strings_are_data() {
        let value = " X</｜DSML｜ calls>Y</｜DSML｜ invoke>Z\n ";
        let input = format!(
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"user name\" string=\"true\">{value}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
        );
        assert_every_split(
            &input,
            UnifiedParserStartingState::None,
            vec![UnifiedEvent::ToolCall {
                name: "run".into(),
                arguments: serde_json::json!({"user name":value}),
            }],
        );
    }

    #[test]
    fn incomplete_arguments_do_not_emit_calls() {
        for input in [
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"text\" string=\"true\">unfinished",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\">{\"text\":\"unfinished </｜DSML｜ invoke>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\">{\"text\":\"complete JSON, missing close\"}",
        ] {
            assert_every_split(input, UnifiedParserStartingState::None, vec![]);
        }
    }

    #[test]
    fn partial_plain_markers_and_open_reasoning_survive_eof() {
        for input in ["hello <", "hello <｜DS", "ordinary text\n", "你好"] {
            assert_every_split(
                input,
                UnifiedParserStartingState::None,
                vec![UnifiedEvent::Text { text: input.into() }],
            );
            assert_every_split(
                input,
                UnifiedParserStartingState::Reasoning,
                vec![UnifiedEvent::Reasoning { text: input.into() }],
            );
        }
    }

    #[test]
    fn calls_stream_at_each_invocation_close() {
        let mut parser = deepseek_v41_unified(&[]);
        assert!(parser.push("<｜DSML｜ calls><｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"text\" string=\"true\">hello").unwrap().is_empty());
        let events = parser
            .push("</｜DSML｜ parameter></｜DSML｜ invoke>")
            .unwrap();
        let output: UnifiedParserOutput = events.into_iter().collect();
        assert_eq!(
            output.assembled(),
            vec![UnifiedEvent::ToolCall {
                name: "run".into(),
                arguments: serde_json::json!({"text":"hello"}),
            }]
        );
        assert!(parser.push("</｜DSML｜ calls>").unwrap().is_empty());
    }

    #[test]
    fn invocation_requires_its_complete_closing_tag() {
        for suffix in ["", " invoke", " banana>"] {
            let input = format!("<｜DSML｜ calls><｜DSML｜ invoke name=\"run\"></｜DSML｜{suffix}");
            let mut parser = deepseek_v41_unified(&[]);
            assert!(parser.push(&input).unwrap().is_empty());
            assert!(parser.finish().unwrap().events.is_empty());
        }
    }

    #[test]
    fn invocation_boundary_scans_large_streamed_parameters_linearly() {
        let mut parser = deepseek_v41_unified(&[]);
        parser
            .push("<｜DSML｜ calls><｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"text\" string=\"true\">")
            .unwrap();
        BOUNDARY_EXAMINED_BYTES.with(|examined| examined.set(0));

        let value = "x".repeat(16 * 1024);
        for byte in value.as_bytes() {
            parser
                .push(std::str::from_utf8(std::slice::from_ref(byte)).unwrap())
                .unwrap();
        }
        let events = parser
            .push("</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>")
            .unwrap();
        let examined = BOUNDARY_EXAMINED_BYTES.with(std::cell::Cell::get);

        let output: UnifiedParserOutput = events.into_iter().collect();
        assert_eq!(
            output.assembled(),
            vec![UnifiedEvent::ToolCall {
                name: "run".into(),
                arguments: serde_json::json!({"text": value}),
            }]
        );
        assert!(
            examined < value.len() * PARAMETER_END.len() * 2,
            "boundary examined {examined} bytes for a {}-byte value",
            value.len()
        );
    }

    #[test]
    fn json_invocation_boundary_scans_incrementally() {
        let mut boundary = DeepSeekV41InvocationBoundary::default();
        let mut candidate = format!("{INVOKE_START}run\">{{\"text\":\"");
        assert_eq!(boundary.end_append(&candidate, &candidate, false, 0), None);
        BOUNDARY_EXAMINED_BYTES.with(|examined| examined.set(0));
        for _ in 0..16 * 1024 {
            candidate.push('x');
            assert_eq!(boundary.end_append(&candidate, "x", false, 0), None);
        }
        let tail = format!("\"}}{INVOKE_END}");
        candidate.push_str(&tail);
        assert_eq!(
            boundary.end_append(&candidate, &tail, false, 0),
            Some(candidate.len())
        );
        let examined = BOUNDARY_EXAMINED_BYTES.with(std::cell::Cell::get);
        assert!(examined < candidate.len() * 2, "examined {examined} bytes");
    }

    #[test]
    fn guided_bare_header_scans_streamed_name_linearly() {
        let mut boundary = DeepSeekV41InvocationBoundary::default();
        let context = GuidedInvokePrefixContext {
            outside_reasoning: true,
            payload_is_empty: true,
            followed_by_competing_marker: false,
        };
        let mut candidate = INVOKE_START.to_string();
        assert_eq!(
            boundary.guided_prefix_append(&candidate, INVOKE_START, context),
            Some(GuidedInvokePrefix::Pending)
        );
        BOUNDARY_EXAMINED_BYTES.with(|examined| examined.set(0));

        let name = "x".repeat(16 * 1024);
        for byte in name.bytes() {
            let append = std::str::from_utf8(std::slice::from_ref(&byte)).unwrap();
            candidate.push_str(append);
            assert_eq!(
                boundary.guided_prefix_append(&candidate, append, context),
                Some(GuidedInvokePrefix::Pending)
            );
        }
        let examined = BOUNDARY_EXAMINED_BYTES.with(std::cell::Cell::get);
        assert!(
            examined < name.len() * 4,
            "guided prefix examined {examined} bytes for a {}-byte name",
            name.len()
        );
    }

    #[test]
    fn unrecovered_malformed_invocation_is_an_error_without_tool_deltas() {
        for input in [
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"x\" string=\"true\">first</｜DSML｜ parameter><｜DSML｜ parameter name=\"x\" string=\"true\">second</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"value\" string=\"false\">invalid</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
        ] {
            for split in (0..=input.len()).filter(|&i| input.is_char_boundary(i)) {
                let mut parser = deepseek_v41_unified(&[]);
                let mut output = UnifiedParserOutput::default();
                let result = parser
                    .parse_into(&input[..split], &mut output)
                    .and_then(|()| parser.parse_into(&input[split..], &mut output))
                    .and_then(|()| parser.finish().map(|_| ()));
                assert!(result.is_err(), "split {split}");
                assert!(output.events.is_empty(), "split {split}");
            }
        }
    }

    #[test]
    fn closed_malformed_parameter_is_an_error_at_eof() {
        for input in [
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\">{\"value\":é}</｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\">{} trailing junk</｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"value\" string=\"maybe\">1</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"value\" string=\"false\">1</｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"value\" string=\"false\">{\"a\":}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"value\" string=\"false\">{\"a\":</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
        ] {
            for split in (0..=input.len()).filter(|&i| input.is_char_boundary(i)) {
                let mut parser = deepseek_v41_unified(&[]);
                let mut output = UnifiedParserOutput::default();
                let result = parser
                    .parse_into(&input[..split], &mut output)
                    .and_then(|()| parser.parse_into(&input[split..], &mut output))
                    .and_then(|()| parser.finish().map(|_| ()));
                assert!(result.is_err(), "split {split}");
                assert!(output.events.is_empty(), "split {split}");
            }
        }
    }

    /// Reset returns parser-owned bytes, a lifecycle result the Unified corpus cannot assert.
    #[test]
    fn reset_preserves_deferred_malformed_input() {
        let input = "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"value\" string=\"false\">{\"a\":</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>";
        for split in (0..=input.len()).filter(|&i| input.is_char_boundary(i)) {
            let mut parser = deepseek_v41_unified(&[]);
            let mut output = UnifiedParserOutput::default();
            parser.parse_into(&input[..split], &mut output).unwrap();
            parser.parse_into(&input[split..], &mut output).unwrap();
            assert!(parser.finish().is_err(), "split {split}");
            assert!(output.events.is_empty(), "split {split}");
            assert_eq!(parser.reset(), input, "reset split {split}");
        }
    }

    #[test]
    fn reset_preserves_multiple_malformed_invokes() {
        let first = concat!(
            "<｜DSML｜ calls>",
            "<｜DSML｜ invoke name=\"first\"><｜DSML｜ parameter name=\"value\" string=\"false\">{\"a\":</｜DSML｜ parameter></｜DSML｜ invoke>"
        );
        let second = concat!(
            "<｜DSML｜ invoke name=\"second\"><｜DSML｜ parameter name=\"value\" string=\"false\">{\"a\":}</｜DSML｜ parameter></｜DSML｜ invoke>",
            "</｜DSML｜ calls>"
        );
        for separator in ["", "\n", " \té"] {
            let input = format!("{first}{separator}{second}");
            for split in (0..=input.len()).filter(|&i| input.is_char_boundary(i)) {
                let mut parser = deepseek_v41_unified(&[]);
                let mut output = UnifiedParserOutput::default();
                let mut received = &input[..split];
                let mut result = parser.parse_into(received, &mut output);
                if result.is_ok() {
                    received = &input;
                    result = parser.parse_into(&input[split..], &mut output);
                }
                if result.is_ok() {
                    result = parser.finish().map(|_| ());
                }
                assert!(result.is_err(), "separator {separator:?}, split {split}");
                assert!(
                    output.events.is_empty(),
                    "separator {separator:?}, split {split}"
                );
                assert_eq!(
                    parser.reset(),
                    received,
                    "separator {separator:?}, split {split}"
                );
            }
        }
    }

    #[test]
    fn truncated_json_parameter_drops_bad_call_and_recovers_the_next_call() {
        let input = concat!(
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"bad\"><｜DSML｜ parameter name=\"value\" string=\"false\">{\"a\":</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"echo\"><｜DSML｜ parameter name=\"value\" string=\"true\">Café</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
        );
        for split in (0..=input.len()).filter(|&i| input.is_char_boundary(i)) {
            let mut parser = deepseek_v41_unified(&[]);
            let mut output = UnifiedParserOutput::default();
            parser.parse_into(&input[..split], &mut output).unwrap();
            parser.parse_into(&input[split..], &mut output).unwrap();
            output.append(&mut parser.finish().unwrap());
            assert_eq!(
                output.assembled(),
                vec![UnifiedEvent::ToolCall {
                    name: "echo".into(),
                    arguments: serde_json::json!({"value": "Café"}),
                }],
                "split {split}"
            );
        }
    }

    #[test]
    fn guided_output_uses_shared_decoder() {
        let mut parser = deepseek_v41_unified(&[]);
        parser
            .initialize_request(UnifiedParserInit {
                starting_state: UnifiedParserStartingState::Reasoning,
                tool_output_mode: UnifiedToolOutputMode::GuidedJson {
                    named_tool: Some("weather".into()),
                },
                ..Default::default()
            })
            .unwrap();
        assert_eq!(
            parser
                .parse_complete("checking weather</think>{\"city\":\"Paris\"}")
                .unwrap(),
            vec![
                UnifiedEvent::Reasoning {
                    text: "checking weather".into()
                },
                UnifiedEvent::ToolCall {
                    name: "weather".into(),
                    arguments: serde_json::json!({"city":"Paris"})
                },
            ]
        );
    }

    #[test]
    fn guided_bare_headers_do_not_consume_json_or_reasoning() {
        let payload = r#"[{"name":"get_weather","arguments":{"city":"Paris"}}]"#;
        let invalid_payloads = [
            (
                r#"[{"name":"get_weather","arguments":{"city": "#,
                r#"[{"name":"get_weather","arguments":{"city": "#,
            ),
            (r#"{"unexpected":"shape"}"#, r#"{"unexpected":"shape"}"#),
            (
                r#"[{"name":"get_weather","arguments":{"city":"Paris"}},{"arguments":{}}]"#,
                r#"[{"name":"get_weather","arguments":{"city":"Paris"}},{"arguments":{}}]"#,
            ),
        ];
        let init = UnifiedParserInit {
            tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
            invalid_guided_payload: InvalidGuidedPayloadPolicy::RecoverAsText,
            ..Default::default()
        };
        for (input, expected) in invalid_payloads {
            assert_every_split_with_init(
                &format!("{INVOKE_START}{input}"),
                init.clone(),
                vec![UnifiedEvent::Text {
                    text: expected.into(),
                }],
            );
        }
        assert_every_split_with_init(&format!("{INVOKE_START}>{payload}"), init.clone(), vec![]);
        assert_every_split_with_init(
            &format!("{INVOKE_START}<think>secret</think>{payload}"),
            init.clone(),
            vec![
                UnifiedEvent::Reasoning {
                    text: "secret".into(),
                },
                UnifiedEvent::ToolCall {
                    name: "get_weather".into(),
                    arguments: serde_json::json!({"city":"Paris"}),
                },
            ],
        );
        assert_every_split_with_init(
            &format!("<think>I'll use {INVOKE_START} next</think>{payload}"),
            init.clone(),
            vec![
                UnifiedEvent::Reasoning {
                    text: "I'll use  next".into(),
                },
                UnifiedEvent::ToolCall {
                    name: "get_weather".into(),
                    arguments: serde_json::json!({"city":"Paris"}),
                },
            ],
        );
        assert_every_split_with_init(
            &format!("<think>I'll call {INVOKE_START}get_weather</think>{payload}"),
            init,
            vec![
                UnifiedEvent::Reasoning {
                    text: "I'll call get_weather".into(),
                },
                UnifiedEvent::ToolCall {
                    name: "get_weather".into(),
                    arguments: serde_json::json!({"city":"Paris"}),
                },
            ],
        );
    }

    fn call(name: &str, arguments: serde_json::Value) -> UnifiedEvent {
        UnifiedEvent::ToolCall {
            name: name.into(),
            arguments,
        }
    }

    fn text(text: &str) -> UnifiedEvent {
        UnifiedEvent::Text { text: text.into() }
    }

    /// One `write` invocation whose `content` value is `value`, followed by an
    /// `i` parameter.
    fn write_invoke(value: &str) -> String {
        format!(
            "<｜DSML｜ invoke name=\"write\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">docs/format.md</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"content\" string=\"true\">{value}</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"i\" string=\"true\">doc</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n"
        )
    }

    /// [`write_invoke`] alone inside a complete calls block.
    fn write_call(value: &str) -> String {
        format!("<｜DSML｜ calls>\n{}</｜DSML｜ calls>", write_invoke(value))
    }

    fn write_arguments(value: &str) -> serde_json::Value {
        serde_json::json!({"path": "docs/format.md", "content": value, "i": "doc"})
    }

    /// A complete, well-formed calls block as a file would quote it.
    const QUOTED_BLOCK: &str = concat!(
        "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read\">\n",
        "<｜DSML｜ parameter name=\"path\" string=\"true\">app/main.py</｜DSML｜ parameter>\n",
        "</｜DSML｜ invoke>\n</｜DSML｜ calls>\n",
    );

    /// Asserts that `input` is an error at every split and emits no event.
    fn assert_error_at_every_split(input: &str) {
        for split in (0..=input.len()).filter(|&i| input.is_char_boundary(i)) {
            let mut parser = deepseek_v41_unified(&[]);
            let mut output = UnifiedParserOutput::default();
            let result = parser
                .parse_into(&input[..split], &mut output)
                .and_then(|()| parser.parse_into(&input[split..], &mut output))
                .and_then(|()| parser.finish().map(|_| ()));
            assert!(result.is_err(), "{input:?} split {split}");
            assert!(output.events.is_empty(), "{input:?} split {split}");
        }
    }

    #[test]
    fn literal_dsml_block_in_string_value_is_data() {
        // A file that documents the call syntax quotes a complete, well-formed
        // calls block. Its first `</｜DSML｜ parameter>` is data: taking it as
        // the close strands the rest of the block, the real close, and `i` in
        // the trailing text.
        let value = format!("# Format\n\n```\n{QUOTED_BLOCK}```\n\n<!-- END-OF-FILE-7f3a -->\n");
        assert_every_split(
            &format!("Writing it.\n\n{}", write_call(&value)),
            UnifiedParserStartingState::None,
            vec![text("Writing it."), call("write", write_arguments(&value))],
        );
    }

    #[test]
    fn mixed_dialect_literal_block_in_string_value_is_data() {
        // The shape a model actually emitted: the quoted example mixes the V4
        // openers with V4.1 parameter markup, and a second fenced example
        // quotes a bare block close.
        let value = concat!(
            "# DeepSeek Tool Call Format\n\nBelow is an example of a valid tool call:\n\n```\n",
            "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"read\">\n",
            "<｜DSML｜ parameter name=\"path\">app/main.py</｜DSML｜ parameter>\n",
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>\n```\n\n",
            "Below is a broken call that has only the closing tags:\n\n```\n</invoke>\n</｜DSML｜ calls>\n```\n\n",
            "<!-- END-OF-FILE-7f3a -->\n",
        );
        assert_every_split(
            &write_call(value),
            UnifiedParserStartingState::None,
            vec![call("write", write_arguments(value))],
        );
    }

    #[test]
    fn literal_dsml_block_before_a_later_call_is_data() {
        let value = concat!(
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read\">\n",
            "<｜DSML｜ parameter name=\"path\" string=\"true\">a.py</｜DSML｜ parameter>\n",
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>\n",
        );
        let input = format!(
            "<｜DSML｜ calls>\n{}<｜DSML｜ invoke name=\"done\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
            write_invoke(value)
        );
        assert_every_split(
            &input,
            UnifiedParserStartingState::None,
            vec![
                call("write", write_arguments(value)),
                call("done", serde_json::json!({})),
            ],
        );
    }

    #[test]
    fn quoted_blocks_anywhere_in_a_string_value_are_data() {
        // The quoted block ends the value, is quoted twice, or sits in the
        // last parameter of the call. On the first-close rule the second
        // quoted block became a real `read` call.
        let twice =
            format!("```\n{QUOTED_BLOCK}```\n\nA second example:\n\n```\n{QUOTED_BLOCK}```\n");
        for value in [format!("# Format\n\n```\n{QUOTED_BLOCK}"), twice] {
            assert_every_split(
                &write_call(&value),
                UnifiedParserStartingState::None,
                vec![call("write", write_arguments(&value))],
            );
            let last = format!(
                "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"write\">\n<｜DSML｜ parameter name=\"content\" string=\"true\">{value}</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
            );
            assert_every_split(
                &last,
                UnifiedParserStartingState::None,
                vec![call("write", serde_json::json!({"content": value}))],
            );
        }
    }

    #[test]
    fn quoted_parameterless_invocation_before_another_is_data() {
        // The first closer inside the value is an invocation close directly
        // followed by an invocation opener, which is also how an unclosed
        // parameter before the next real call looks. The value quoted the
        // opener that close pairs with, so the close is data and the call
        // ends at its own invocation close.
        let value = concat!(
            "```\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"list_files\">\n</｜DSML｜ invoke>\n",
            "<｜DSML｜ invoke name=\"read\">\n",
            "<｜DSML｜ parameter name=\"path\" string=\"true\">app/main.py</｜DSML｜ parameter>\n",
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>\n```\n",
        );
        assert_every_split(
            &write_call(value),
            UnifiedParserStartingState::None,
            vec![call("write", write_arguments(value))],
        );
    }

    #[test]
    fn guard_unclosed_parameter_still_recovers_the_next_invocation() {
        let next = "<｜DSML｜ invoke name=\"echo\"><｜DSML｜ parameter name=\"value\" string=\"true\">Café</｜DSML｜ parameter></｜DSML｜ invoke>";
        let want = vec![call("echo", serde_json::json!({"value": "Café"}))];
        // Guard: no invocation opener is quoted, so the recovery still commits
        // as soon as the next invocation starts, before EOF.
        let plain = format!(
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"bad\"><｜DSML｜ parameter name=\"x\" string=\"true\">unfinished</｜DSML｜ invoke>{next}"
        );
        let mut parser = deepseek_v41_unified(&[]);
        let output: UnifiedParserOutput = parser.push(&plain).unwrap().into_iter().collect();
        assert_eq!(output.assembled(), want);
        // Guard: the value quotes an invocation opener and the parameter is
        // still unclosed. Reading the close as data finds no end for the
        // call, so the recovery stands, now decided at EOF.
        let quoting = format!(
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"bad\"><｜DSML｜ parameter name=\"x\" string=\"true\">see <｜DSML｜ invoke name=\"q\"> here</｜DSML｜ invoke>{next}</｜DSML｜ calls>"
        );
        assert_every_split(&quoting, UnifiedParserStartingState::None, want);
    }

    #[test]
    fn lone_literal_parameter_close_in_string_value_is_data() {
        // Only one reading leaves well-formed markup after the close: the one
        // that keeps the quoted close inside the value.
        for value in [
            "the close tag is </｜DSML｜ parameter> here",
            "ends with a close tag </｜DSML｜ parameter>",
        ] {
            assert_every_split(
                &write_call(value),
                UnifiedParserStartingState::None,
                vec![call("write", write_arguments(value))],
            );
        }
    }

    #[test]
    fn guard_lone_literal_parameter_open_keeps_first_close() {
        // Guard: a quoted opener with no quoted close pairs with the real
        // close. Reading that close as data finds no end for the call, so the
        // first close stands.
        let value = "fragment <｜DSML｜ parameter name=\"x\" string=\"true\">tail";
        assert_every_split(
            &write_call(value),
            UnifiedParserStartingState::None,
            vec![call("write", write_arguments(value))],
        );
    }

    #[test]
    fn guard_plain_parameters_are_unchanged() {
        assert_every_split(
            &write_call("plain text\nwith lines"),
            UnifiedParserStartingState::None,
            vec![call("write", write_arguments("plain text\nwith lines"))],
        );
    }

    #[test]
    fn guard_stray_close_after_the_block_keeps_first_close() {
        // Guard: text after the block mentions a parameter close. It ends the
        // value under the nested reading, but no invocation close follows, so
        // the first close stands.
        //
        // Regression: when that text also mentions an invocation close, the
        // nested reading ended there, and the value took the rest of the
        // call, the block close and the text. Prose follows that close where
        // the next invocation or the block close would follow the call's own,
        // so the first close stands here too.
        //
        // Regression: the same when the stream ends at that mentioned close.
        // Nothing follows it, which confirms no reading, so the first close
        // stands.
        let value = "fragment <｜DSML｜ parameter name=\"x\" string=\"true\">tail";
        for after in [
            " Done; a value ends with </｜DSML｜ parameter> in this syntax.",
            " A value ends with </｜DSML｜ parameter>\n</｜DSML｜ invoke> in this syntax.",
            " A value ends with </｜DSML｜ parameter>\n</｜DSML｜ invoke>",
        ] {
            assert_every_split(
                &format!("{}{after}", write_call(value)),
                UnifiedParserStartingState::None,
                vec![call("write", write_arguments(value)), text(after)],
            );
        }
    }

    #[test]
    fn value_quoting_openers_only_does_not_take_the_next_call() {
        // Regression: the first value quotes an invocation opener and a
        // parameter opener and no close, and the second call quotes a lone
        // parameter close. The nested reading paired the first call's own
        // closes with the quoted openers and ended the value at the close of
        // the second call's `content`, so the first call took the second one
        // as text. That close sits inside the second invocation, which the
        // value would then quote without its close, so the first close
        // stands.
        let openers = "open <｜DSML｜ invoke name=\"x\"> then <｜DSML｜ parameter name=\"y\" string=\"true\">tail";
        let close = "the close tag is </｜DSML｜ parameter> here";
        assert_every_split(
            &format!(
                "<｜DSML｜ calls>\n{}{}</｜DSML｜ calls>",
                write_invoke(openers),
                write_invoke(close)
            ),
            UnifiedParserStartingState::None,
            vec![
                call("write", write_arguments(openers)),
                call("write", write_arguments(close)),
            ],
        );
    }

    #[test]
    fn guard_text_after_the_only_parameter_close_stays_an_error() {
        // Guard: the body has one close and text after it. No reading parses
        // it, so the call is rejected as under the first-close rule.
        assert_error_at_every_split(
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"text\" string=\"true\">a</｜DSML｜ parameter> b</｜DSML｜ invoke></｜DSML｜ calls>",
        );
    }

    #[test]
    fn malformed_parameter_header_after_a_close_stays_an_error() {
        // A model emitted `</｜DSML｜ parameter>` followed by a real parameter
        // header without its `string` attribute. The first-close rule rejects
        // the call; reading the close as quoted data instead would fold the
        // malformed header and its value into the previous string and drop
        // that parameter without any error.
        let close = "</｜DSML｜ parameter>";
        for header in [
            "<｜DSML｜ parameter name=\"content\">",
            "<｜DSML｜ parameter name=\"content\" string=\"maybe\">",
        ] {
            for before in [
                "write docs file",
                "a quoted close </｜DSML｜ parameter> then",
            ] {
                let invoke = format!(
                    "<｜DSML｜ invoke name=\"write\">\n<｜DSML｜ parameter name=\"i\" string=\"true\">{before}{close}\n{header}body{close}\n</｜DSML｜ invoke>"
                );
                assert!(DeepSeekV41.parse_invoke(&invoke, 0).is_err(), "{invoke:?}");
                assert_error_at_every_split(&format!(
                    "<｜DSML｜ calls>\n{invoke}\n</｜DSML｜ calls>"
                ));
            }
        }
    }

    #[test]
    fn quoted_parameter_named_like_a_real_one_is_data() {
        // The quoted example repeats the call's own `language` parameter, and
        // its `string="false"` twin quotes invalid JSON. Reading the quoted
        // close as structure yields a duplicate or invalid parameter, so only
        // the reading that keeps the example inside `code` parses.
        for (quoted, real) in [
            (
                "<｜DSML｜ parameter name=\"language\" string=\"true\">python</｜DSML｜ parameter>",
                "<｜DSML｜ parameter name=\"language\" string=\"true\">rust</｜DSML｜ parameter>",
            ),
            (
                "<｜DSML｜ parameter name=\"count\" string=\"false\">bad</｜DSML｜ parameter>",
                "<｜DSML｜ parameter name=\"language\" string=\"true\">rust</｜DSML｜ parameter>",
            ),
        ] {
            let code = format!("x</｜DSML｜ parameter>\n{quoted}\nmore");
            let input = format!(
                "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"exec\">\n<｜DSML｜ parameter name=\"code\" string=\"true\">{code}</｜DSML｜ parameter>\n{real}\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
            );
            assert_every_split(
                &input,
                UnifiedParserStartingState::None,
                vec![call(
                    "exec",
                    serde_json::json!({"code": code, "language": "rust"}),
                )],
            );
        }
    }

    #[test]
    fn quoted_call_reusing_the_parameter_names_is_data() {
        // The quoted example is a whole call to the same tool, so every one of
        // its parameters repeats a real name. Whichever real parameter holds
        // the example, the only reading with distinct names keeps the example
        // inside that value.
        let quoted = "Doc:\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"exec\">\n<｜DSML｜ parameter name=\"language\" string=\"true\">python</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"code\" string=\"true\">x</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\nend";
        let parameter = |name: &str, value: &str| {
            format!(
                "<｜DSML｜ parameter name=\"{name}\" string=\"true\">{value}</｜DSML｜ parameter>\n"
            )
        };
        for (language, code) in [("rust", quoted), (quoted, "y")] {
            for order in [["language", "code"], ["code", "language"]] {
                let value = |name: &str| if name == "language" { language } else { code };
                let input = format!(
                    "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"exec\">\n{}{}</｜DSML｜ invoke>\n</｜DSML｜ calls>",
                    parameter(order[0], value(order[0])),
                    parameter(order[1], value(order[1])),
                );
                assert_every_split(
                    &input,
                    UnifiedParserStartingState::None,
                    vec![call(
                        "exec",
                        serde_json::json!({"language": language, "code": code}),
                    )],
                );
            }
        }
    }

    #[test]
    fn repeated_parameter_is_not_read_as_quoted_data() {
        // A real parameter emitted twice is a model error. No reading may hide
        // it by folding the parameters between the two into one string value.
        let parameter = |name: &str, value: &str| {
            format!(
                "<｜DSML｜ parameter name=\"{name}\" string=\"true\">{value}</｜DSML｜ parameter>\n"
            )
        };
        for body in [
            [
                ("language", "python"),
                ("language", "python"),
                ("code", "x"),
            ],
            [
                ("language", "python"),
                ("code", "x"),
                ("language", "python"),
            ],
            [("code", "x"), ("language", "python"), ("language", "rust")],
        ] {
            let body: String = body
                .iter()
                .map(|(name, value)| parameter(name, value))
                .collect();
            let invoke = format!("<｜DSML｜ invoke name=\"exec\">\n{body}</｜DSML｜ invoke>");
            let error = DeepSeekV41.parse_invoke(&invoke, 0).unwrap_err();
            assert!(error.to_string().contains("duplicate"), "{error}");
            assert_error_at_every_split(&format!("<｜DSML｜ calls>\n{invoke}\n</｜DSML｜ calls>"));
        }
    }

    #[test]
    fn invocation_parse_matches_stream_for_quoted_markup() {
        // The emitter alone, given only the invocation, selects the same closes
        // as the streamed boundary did for the whole stream.
        for value in [
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">a.py</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n",
            "<｜DSML｜tool_calls>\n<｜DSML｜ parameter name=\"path\">a.py</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n",
            "the close tag is </｜DSML｜ parameter> here",
            "ends with a close tag </｜DSML｜ parameter>",
            "fragment <｜DSML｜ parameter name=\"x\" string=\"true\">tail",
            "plain text\nwith lines",
        ] {
            let delta = DeepSeekV41
                .parse_invoke(write_invoke(value).trim_end(), 0)
                .unwrap()
                .unwrap();
            assert_eq!(
                serde_json::from_str::<Value>(&delta.arguments).unwrap(),
                write_arguments(value),
                "{value:?}"
            );
            assert_every_split(
                &write_call(value),
                UnifiedParserStartingState::None,
                vec![call("write", write_arguments(value))],
            );
        }
    }

    #[test]
    fn call_quoting_an_unpaired_opener_is_committed_at_eof() {
        // Only the rest of the stream shows that no later close pairs with the
        // quoted opener, so that call is held until `finish`. A call without
        // one still streams at its close (`calls_stream_at_each_invocation_close`).
        let value = "fragment <｜DSML｜ parameter name=\"x\" string=\"true\">tail";
        let mut parser = deepseek_v41_unified(&[]);
        assert!(parser.push(&write_call(value)).unwrap().is_empty());
        let output: UnifiedParserOutput = parser.finish().unwrap().events.into_iter().collect();
        assert_eq!(
            output.assembled(),
            vec![call("write", write_arguments(value))]
        );
    }

    #[test]
    fn call_quoting_a_block_streams_at_its_invocation_close() {
        // Every close the quoted block holds pairs with an opener it quoted,
        // so the call is known at its own invocation close, before EOF.
        let value = format!("```\n{QUOTED_BLOCK}```\n");
        let mut parser = deepseek_v41_unified(&[]);
        let output: UnifiedParserOutput = parser
            .push(&write_call(&value))
            .unwrap()
            .into_iter()
            .collect();
        assert_eq!(
            output.assembled(),
            vec![call("write", write_arguments(&value))]
        );
        assert!(parser.finish().unwrap().is_empty());
    }

    #[test]
    fn call_quoting_a_block_without_a_calls_close_keeps_the_first_close() {
        // Guard: the stream ends after the invocation close, with no block
        // close. Nothing follows the close the nested reading ends at, so
        // nothing confirms it, and the call is read as under the first-close
        // rule: the quoted invocation close ends the call and the quoted
        // block close ends the block.
        let value = format!("```\n{QUOTED_BLOCK}```\n");
        assert_every_split(
            &format!("<｜DSML｜ calls>\n{}", write_invoke(&value)),
            UnifiedParserStartingState::None,
            vec![
                call(
                    "write",
                    serde_json::json!({
                        "path": "docs/format.md",
                        "content": "```\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">app/main.py",
                    }),
                ),
                text(
                    "\n```\n</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"i\" string=\"true\">doc</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n",
                ),
            ],
        );
    }

    #[test]
    fn limit_openers_in_one_call_and_closes_in_the_next_read_as_one_value() {
        // Limit: the first call's value mentions an invocation opener and a
        // parameter opener, and the second call's value mentions the two
        // closes. Byte for byte this is also one call whose value quotes two
        // complete invocations, and the grammar has no escape to tell the two
        // apart. The nested reading takes it as the one call. The first-close
        // reading emits the first call and rejects the second.
        let openers = "open <｜DSML｜ invoke name=\"x\"> then <｜DSML｜ parameter name=\"y\" string=\"true\">tail";
        let closes = "the close tags are </｜DSML｜ parameter> and </｜DSML｜ invoke> here";
        let invocations = format!("{}{}", write_invoke(openers), write_invoke(closes));
        let value = &invocations
            [invocations.find(openers).unwrap()..invocations.rfind(closes).unwrap() + closes.len()];
        assert_every_split(
            &format!("<｜DSML｜ calls>\n{invocations}</｜DSML｜ calls>"),
            UnifiedParserStartingState::None,
            vec![call("write", write_arguments(value))],
        );
    }

    /// A fenced example call to `search` with one parameter per name.
    fn quoted_search(names: &[&str]) -> String {
        let parameters: String = names
            .iter()
            .map(|name| {
                format!(
                    "<｜DSML｜ parameter name=\"{name}\" string=\"true\">v</｜DSML｜ parameter>\n"
                )
            })
            .collect();
        format!(
            "```\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"search\">\n{parameters}</｜DSML｜ invoke>\n</｜DSML｜ calls>\n```\n"
        )
    }

    #[test]
    fn quoted_call_with_many_parameters_is_data() {
        // Regression: the closes were found by a bounded search. A quoted call
        // with five parameters, or two quoted calls with three each, used up
        // its tries: the value was cut at the first quoted close and the
        // quoted parameters became arguments of the real call.
        let names = ["query", "glob", "type", "limit", "mode", "x"];
        for count in 1..=names.len() {
            let value = quoted_search(&names[..count]);
            assert_every_split(
                &write_call(&value),
                UnifiedParserStartingState::None,
                vec![call("write", write_arguments(&value))],
            );
        }
        let three = quoted_search(&names[..3]);
        let twice = format!("{three}\n{three}");
        assert_every_split(
            &write_call(&twice),
            UnifiedParserStartingState::None,
            vec![call("write", write_arguments(&twice))],
        );
    }

    #[test]
    fn many_quoted_blocks_in_one_value_are_data() {
        // Regression: a limit on the invocation closes tried made a value with
        // more than sixteen quoted blocks fall back to the first close, which
        // dispatched the quoted `read` calls.
        let value = QUOTED_BLOCK.repeat(17);
        assert_every_split(
            &write_call(&value),
            UnifiedParserStartingState::None,
            vec![call("write", write_arguments(&value))],
        );
        let value = QUOTED_BLOCK.repeat(400);
        let mut parser = deepseek_v41_unified(&[]);
        assert_eq!(
            parser.parse_complete(&write_call(&value)).unwrap(),
            vec![call("write", write_arguments(&value))]
        );
    }

    #[test]
    fn bare_invocation_quoting_an_opener_keeps_the_first_close() {
        // Regression: a bare invocation is not offered again at EOF. Held back
        // for the rest of the stream, it was never emitted. It commits at the
        // first-close end, as it did before quoted markup was resolved.
        let fragment = "fragment <｜DSML｜ parameter name=\"x\" string=\"true\">tail";
        let bare = format!(
            "I will write it.\n\n<｜DSML｜ invoke name=\"write\">\n<｜DSML｜ parameter name=\"content\" string=\"true\">{fragment}</｜DSML｜ parameter>\n</｜DSML｜ invoke>"
        );
        assert_every_split(
            &bare,
            UnifiedParserStartingState::None,
            vec![
                text("I will write it."),
                call("write", serde_json::json!({"content": fragment})),
            ],
        );
        // A bare invocation that quotes a whole block therefore still ends at
        // the first quoted close.
        let value = format!("```\n{QUOTED_BLOCK}```\n");
        let cut = "```\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">app/main.py";
        assert_every_split(
            &format!("I will write it.\n\n{}", write_invoke(&value).trim_end()),
            UnifiedParserStartingState::None,
            vec![
                text("I will write it."),
                call(
                    "write",
                    serde_json::json!({"path": "docs/format.md", "content": cut}),
                ),
                text(
                    "\n```\n</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"i\" string=\"true\">doc</｜DSML｜ parameter>\n</｜DSML｜ invoke>",
                ),
            ],
        );
    }

    #[test]
    fn two_calls_quoting_blocks_keep_both_values() {
        // Regression: the first call was resolved against the rest of the
        // stream, where the second call's quoted block looked like stranded
        // markup. The first call was cut at its first quoted close, and in one
        // calls block the second call was lost.
        let value = format!("```\n{QUOTED_BLOCK}```\n");
        let want = vec![
            call("write", write_arguments(&value)),
            call("write", write_arguments(&value)),
        ];
        assert_every_split(
            &format!(
                "<｜DSML｜ calls>\n{}{}</｜DSML｜ calls>",
                write_invoke(&value),
                write_invoke(&value)
            ),
            UnifiedParserStartingState::None,
            want.clone(),
        );
        let blocks = format!("{}\n\n{}", write_call(&value), write_call(&value));
        for split in (0..=blocks.len()).filter(|&i| blocks.is_char_boundary(i)) {
            let calls: Vec<UnifiedEvent> =
                parse_chunks(&blocks, split, UnifiedParserInit::default())
                    .assembled()
                    .into_iter()
                    .filter(|event| matches!(event, UnifiedEvent::ToolCall { .. }))
                    .collect();
            assert_eq!(calls, want, "split {split}");
        }
    }

    #[test]
    fn call_quoting_a_block_next_to_a_plain_call_keeps_both() {
        let value = format!("```\n{QUOTED_BLOCK}```\n");
        for (first, second) in [(value.as_str(), "plain"), ("plain", value.as_str())] {
            assert_every_split(
                &format!(
                    "<｜DSML｜ calls>\n{}{}</｜DSML｜ calls>",
                    write_invoke(first),
                    write_invoke(second)
                ),
                UnifiedParserStartingState::None,
                vec![
                    call("write", write_arguments(first)),
                    call("write", write_arguments(second)),
                ],
            );
        }
    }

    #[test]
    fn malformed_call_after_a_call_quoting_an_opener_stays_an_error() {
        // Regression: `write` quotes an opener, so its end was chosen against
        // the rest of the stream. The invalid `set` after it made every
        // reading but one incoherent, and that one folded `set` into the
        // `write` value and reported no error. `write` now ends where the
        // next invocation starts, and `set` is rejected as before.
        let fragment = "fragment <｜DSML｜ parameter name=\"x\" string=\"true\">tail";
        let input = format!(
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"write\">\n<｜DSML｜ parameter name=\"content\" string=\"true\">{fragment}</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"set\">\n<｜DSML｜ parameter name=\"n\" string=\"false\">oops</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
        );
        for split in (0..=input.len()).filter(|&i| input.is_char_boundary(i)) {
            let mut parser = deepseek_v41_unified(&[]);
            let mut output = UnifiedParserOutput::default();
            parser.parse_into(&input[..split], &mut output).unwrap();
            parser.parse_into(&input[split..], &mut output).unwrap();
            assert!(parser.finish().is_err(), "split {split}");
            assert_eq!(
                output.assembled(),
                vec![call("write", serde_json::json!({"content": fragment}))],
                "split {split}"
            );
        }
    }

    #[test]
    fn invalid_parameter_after_a_value_quoting_an_opener_stays_an_error() {
        // Regression: `mode` holds invalid JSON. Ending `content` at the close
        // of `mode` parsed, so `mode` was folded into the string and the
        // error was lost. A value may not end inside an opener it quoted.
        let fragment = "fragment <｜DSML｜ parameter name=\"x\" string=\"true\">tail";
        let invoke = format!(
            "<｜DSML｜ invoke name=\"write\">\n<｜DSML｜ parameter name=\"content\" string=\"true\">{fragment}</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"mode\" string=\"false\">overwrite</｜DSML｜ parameter>\n</｜DSML｜ invoke>"
        );
        assert!(DeepSeekV41.parse_invoke(&invoke, 0).is_err());
        assert_error_at_every_split(&format!("<｜DSML｜ calls>\n{invoke}\n</｜DSML｜ calls>"));
    }

    #[test]
    fn unpaired_quoted_opener_keeps_first_close_before_many_stray_closes() {
        // Thousands of invocation closes follow the block and none of them
        // ends a call. The nested reading passes them once and finds no end,
        // so the output matches the first-close rule.
        let value = "<｜DSML｜ parameter name=\"x\" string=\"true\">q";
        let tail = INVOKE_END.repeat(4096);
        let input = format!(
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"text\" string=\"true\">{value}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>{tail}"
        );
        BOUNDARY_EXAMINED_BYTES.with(|examined| examined.set(0));
        let mut parser = deepseek_v41_unified(&[]);
        let mut output = UnifiedParserOutput::default();
        for ch in input.chars() {
            parser
                .parse_into(ch.encode_utf8(&mut [0; 4]), &mut output)
                .unwrap();
        }
        output.append(&mut parser.finish().unwrap());
        let examined = BOUNDARY_EXAMINED_BYTES.with(std::cell::Cell::get);
        assert!(examined < input.len() * 8, "examined {examined} bytes");
        assert_eq!(
            output.assembled(),
            vec![call("run", serde_json::json!({"text": value})), text(&tail)]
        );
    }

    #[test]
    fn nested_reading_work_is_linear_over_many_quoting_calls() {
        // Regression: every call that quoted an opener was held to EOF and
        // then checked against the whole rest of the stream, which is
        // quadratic in the number of such calls. Each of these calls is
        // settled where the next invocation starts.
        let invoke = "<｜DSML｜ invoke name=\"f\"><｜DSML｜ parameter name=\"a\" string=\"true\"><｜DSML｜ parameter name=\"</｜DSML｜ parameter></｜DSML｜ invoke>";
        let mut previous = None;
        for count in [256, 1024] {
            let input = format!("<｜DSML｜ calls>{}</｜DSML｜ calls>", invoke.repeat(count));
            BOUNDARY_EXAMINED_BYTES.with(|examined| examined.set(0));
            let mut parser = deepseek_v41_unified(&[]);
            let mut output = UnifiedParserOutput::default();
            for ch in input.chars() {
                parser
                    .parse_into(ch.encode_utf8(&mut [0; 4]), &mut output)
                    .unwrap();
            }
            output.append(&mut parser.finish().unwrap());
            let examined = BOUNDARY_EXAMINED_BYTES.with(std::cell::Cell::get);
            assert!(examined < input.len() * 64, "examined {examined} bytes");
            if let Some(earlier) = previous {
                assert!(examined < earlier * 5, "examined {examined} bytes");
            }
            previous = Some(examined);
            assert_eq!(
                output.assembled(),
                vec![call("f", serde_json::json!({"a": PARAMETER_START})); count]
            );
        }
    }

    #[test]
    fn nested_reading_runs_to_the_end_of_a_stream_once() {
        // The text after each invocation keeps the nested reading of the first
        // one from being dropped where the next invocation starts, so it runs
        // to EOF and finds no end. The invocations after it are not read a
        // second time each: they keep the first-close reading.
        let invoke = "<｜DSML｜ invoke name=\"f\"><｜DSML｜ parameter name=\"a\" string=\"true\"><｜DSML｜ parameter name=\"</｜DSML｜ parameter></｜DSML｜ invoke>x";
        let input = format!("<｜DSML｜ calls>{}</｜DSML｜ calls>", invoke.repeat(512));
        for mut parser in both_dialect_owners() {
            NESTED_READINGS.with(|started| started.set(0));
            let _ = parser.parse_complete(&input);
            assert_eq!(NESTED_READINGS.with(std::cell::Cell::get), 1);
            // A stream that is still arriving is read afresh.
            let value = format!("```\n{QUOTED_BLOCK}```\n");
            let _ = parser.reset();
            let output: UnifiedParserOutput = parser
                .push(&write_call(&value))
                .unwrap()
                .into_iter()
                .collect();
            assert_eq!(
                output.assembled(),
                vec![call("write", write_arguments(&value))]
            );
        }
    }

    /// The V4.1 parser and the both-dialect parser behind the `deepseek_v4`
    /// tool selector, which delegates spaced invocations to the same boundary.
    fn both_dialect_owners() -> [Box<dyn UnifiedParser>; 2] {
        [
            deepseek_v41_unified(&[]),
            crate::unified::deepseek_v4::deepseek_dsml_unified(true),
        ]
    }

    #[test]
    fn nested_reading_is_not_restarted_after_a_bare_invocation_at_eof() {
        // Regression: a bare invocation is offered without `flush` even at
        // EOF. That was taken for input still arriving, so every quoting call
        // behind a bare invocation read the rest of the stream again, which
        // is quadratic in the number of such blocks.
        let block = "<｜DSML｜ calls><｜DSML｜ invoke name=\"f\"><｜DSML｜ parameter name=\"a\" string=\"true\"><｜DSML｜ invoke name=\"q\"><｜DSML｜ parameter name=\"</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls><｜DSML｜ invoke name=\"g\"></｜DSML｜ invoke>";
        for mut parser in both_dialect_owners() {
            NESTED_READINGS.with(|started| started.set(0));
            let _ = parser.parse_complete(&block.repeat(64));
            assert_eq!(NESTED_READINGS.with(std::cell::Cell::get), 1);
        }
    }

    #[test]
    fn reset_restarts_tool_indices() {
        let input =
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"done\"></｜DSML｜ invoke></｜DSML｜ calls>";
        let mut parser = deepseek_v41_unified(&[]);
        let first = parser.push(input).unwrap();
        parser.finish().unwrap();
        assert!(parser.reset().is_empty());
        assert_eq!(parser.push(input).unwrap(), first);
    }
}
