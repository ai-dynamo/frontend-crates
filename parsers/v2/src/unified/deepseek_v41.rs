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
const BEGIN_OF_SENTENCE: &str = "<｜begin▁of▁sentence｜>";

pub(crate) fn deepseek_v41_unified(_tools: &[Tool]) -> Box<dyn UnifiedParser> {
    let spec = WrappedBlockSpec {
        family: "deepseek_v41",
        block_starts: vec![BLOCK_START.into()],
        block_ends: vec![BLOCK_END.into()],
        invoke_start: INVOKE_START.into(),
        invoke_end: INVOKE_END.into(),
        // Consume stray protocol markers outside calls (including reasoning),
        // without touching marker literals owned by a valid argument payload.
        orphan_markers: vec![
            BLOCK_END.into(),
            INVOKE_END.into(),
            PARAMETER_END.into(),
            BEGIN_OF_SENTENCE.into(),
        ],
        // Hold partial markers until the next chunk so they cannot escape as
        // text before the orphan-marker handler sees the complete spelling.
        holdback_markers: vec![
            BLOCK_START.into(),
            BLOCK_END.into(),
            INVOKE_START.into(),
            INVOKE_END.into(),
            PARAMETER_END.into(),
            BEGIN_OF_SENTENCE.into(),
        ],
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
    let (string, value) = rest.strip_prefix(" string=\"")?.split_once("\">")?;
    let string = match string {
        "true" => true,
        "false" => false,
        _ => return None,
    };
    Some((name, string, value))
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
        scan_from: usize,
    },
    InvalidParameter {
        scan_from: usize,
    },
}

#[derive(Default)]
struct DeepSeekV41InvocationBoundary {
    position: InvocationPosition,
    scan_from: usize,
    json: JsonPrefixState,
    guided_prefix_scan_from: usize,
    guided_prefix_payload_at: Option<usize>,
    guided_prefix_header_end: Option<usize>,
    following_invoke: DsmlInvokeFollower,
}

impl DeepSeekV41InvocationBoundary {
    fn malformed_end(text: &str, start: usize, flush: bool) -> Option<usize> {
        flush
            .then(|| find_from(text, start, INVOKE_END))
            .flatten()
            .map(|at| at + INVOKE_END.len())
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
                        (Some(close), _) => return Some(close + INVOKE_END.len()),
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
                            return Self::malformed_end(candidate, start, true);
                        }
                        self.position = InvocationPosition::ParameterHeader {
                            start,
                            scan_from: next_scan_start(candidate, 2),
                        };
                        return None;
                    };
                    let Some((_, _, value)) = parameter_header(&candidate[start..]) else {
                        self.position = InvocationPosition::InvalidParameter { scan_from: start };
                        continue;
                    };
                    let value_start = candidate.len() - value.len();
                    debug_assert!(value_start >= header_end + 2);
                    self.position = InvocationPosition::ParameterValue {
                        start,
                        scan_from: value_start,
                    };
                }
                InvocationPosition::ParameterValue { start, scan_from } => {
                    let prefix = "</｜DSML｜";
                    let boundary = if candidate[scan_from..].starts_with(prefix) {
                        Some(scan_from)
                    } else {
                        find_from(candidate, scan_from, prefix)
                    };
                    let Some(at) = boundary else {
                        if flush {
                            return Self::malformed_end(candidate, start, true);
                        }
                        self.position = InvocationPosition::ParameterValue {
                            start,
                            scan_from: next_scan_start(candidate, prefix.len()),
                        };
                        return None;
                    };
                    let tail = &candidate[at..];
                    if tail.starts_with(PARAMETER_END) {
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
                                tracing::warn!(
                                    why = "dsml_unterminated_parameter_before_invoke",
                                    skipped_bytes = at,
                                    "Dropped an unclosed DSML parameter before the next invocation"
                                );
                                return Some(at);
                            }
                            None if !flush => {
                                self.position = InvocationPosition::ParameterValue {
                                    start,
                                    scan_from: at,
                                };
                                return None;
                            }
                            _ => {}
                        }
                        self.position = InvocationPosition::ParameterValue {
                            start,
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
                            scan_from: at,
                        };
                        return None;
                    }
                    self.position = InvocationPosition::ParameterValue {
                        start,
                        scan_from: at + prefix.len(),
                    };
                }
                InvocationPosition::InvalidParameter { scan_from } => {
                    if let Some(close) = find_from(candidate, scan_from, INVOKE_END) {
                        return Some(close + INVOKE_END.len());
                    }
                    self.position = InvocationPosition::InvalidParameter {
                        scan_from: next_scan_start(candidate, INVOKE_END.len()),
                    };
                    return None;
                }
            }
        }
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
        *self = Self::default();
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
        let (name, body) = invoke
            .strip_prefix(INVOKE_START)
            .and_then(|text| text.split_once("\">"))
            .context("invalid DeepSeek V4.1 invocation header")?;
        anyhow::ensure!(!name.is_empty(), "empty DeepSeek V4.1 tool name");
        let mut body = body
            .strip_suffix(INVOKE_END)
            .context("incomplete DeepSeek V4.1 invocation")?;
        if body.trim_start().starts_with('{') {
            let raw = serde_json::from_str::<Box<serde_json::value::RawValue>>(body)?;
            let arguments =
                parsed_json_object(raw.get()).context("invalid DeepSeek V4.1 JSON arguments")?;
            return Ok(Some(ToolCallDelta {
                tool_index,
                name: Some(name.to_string()),
                arguments: arguments.json_text()?,
                complete: true,
            }));
        }
        let mut arguments = ParsedObject::new();
        while !body.trim().is_empty() {
            let (name, string, value) = parameter_header(body.trim_start())
                .context("invalid DeepSeek V4.1 parameter header")?;
            let (raw, remainder) = value
                .split_once(PARAMETER_END)
                .context("incomplete DeepSeek V4.1 parameter")?;
            let value = if string {
                ParsedValue::from(Value::String(raw.to_string()))
            } else {
                let raw = serde_json::from_str::<Box<serde_json::value::RawValue>>(raw)?;
                parsed_json_literal(raw.get()).context("invalid DeepSeek V4.1 parameter JSON")?
            };
            anyhow::ensure!(
                arguments.insert(name.to_string(), value).is_none(),
                "duplicate DeepSeek V4.1 parameter {name:?}"
            );
            body = remainder;
        }
        Ok(Some(ToolCallDelta {
            tool_index,
            name: Some(name.to_string()),
            arguments: ParsedValue::Object(arguments).json_text()?,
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
