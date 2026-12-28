// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unified parser for the Gemma 4 grammar: the Gemma 4 tool grammar plus the
//! `<|channel>` reasoning channel, in ONE state machine.
//!
//! ```text
//! reasoning:  <|channel>thought\n … <channel|>
//! tool call:  <|tool_call>call:NAME{key:<|"|>value<|"|>}<tool_call|>
//! everything else: visible content
//! ```
//!
//! This file is only the grammar wiring. The scan core is the same
//! [`crate::tool_calling::scan::WrappedBlockScanner`] the tool-only
//! `Gemma4ToolStreamParser` runs on — block open/close, bare-`call:` recovery,
//! orphan-close stripping, chunk-boundary holdback and EOF recovery stay a single
//! implementation, so the unified path cannot quietly regress the tool handling
//! the tool-only suite already pins. Value typing likewise delegates to the
//! shared v1 batch parser, so a streamed argument object matches the batch one
//! exactly. The `UnifiedParser` impl itself is generic
//! ([`crate::unified::ScannerUnified`]).
//!
//! Gemma 4 was the hardest family to move because its END MARKER IS DATA: a
//! literal `<tool_call|>` inside a `<|"|>`-delimited string value is an argument
//! value, so the plain `find` every other wrapped family uses would cut the value
//! there (`I7`, case `7-2`). The scanner takes a grammar-aware
//! [`crate::tool_calling::scan::InvokeBoundary`] for exactly that; see
//! `tool_calling/gemma4.rs`.
//!
//! The reasoning side needed the other extension. Gemma 4's opener is a marker
//! PLUS a `thought\n` role label, and the label is OPTIONAL — folding it into
//! `start` parses the corpus but makes a bare `<|channel>` open nothing and leak
//! its markup as visible text. [`ReasoningSpec::start_label`] keeps the label
//! structural and optional (policy `P4`).
//!
//! What the unified path adds is ORDER: a thought between two calls is a second
//! thought in its own position instead of being hoisted into the first. Nesting
//! is asymmetric, exactly as for qwen3 — a call inside a thought is extracted and
//! the thought splits around it (`I3`, case `12-2`), while a channel marker
//! inside a quoted argument value is data and survives byte-exact (`I7`, case
//! `12-1`).

use crate::tool_calling::gemma4::{
    STRING_DELIM, TOOL_CALL_END, TOOL_CALL_START, gemma4_scanner_for_input,
    is_gemma_call_prefix_boundary,
};
use crate::tool_calling::scan::ReasoningSpec;
use crate::tool_calling::traits::Tool;
use crate::unified::{
    GuidedPrefix, GuidedPrefixContext, GuidedPrefixScanner, GuidedRouted, ScannerUnified,
    UnifiedParser, count_guided_prefix_bytes,
};

use crate::tool_calling::gemma4::is_call_name_char;

const REASONING_START: &str = "<|channel>";
const REASONING_END: &str = "<channel|>";
/// The role label the tokenizer writes inside the channel, analogous to the
/// `user\n` in `<|turn>user\n`. Structural, and stripped from the thought.
const REASONING_START_LABEL: &str = "thought\n";

/// Gemma's lexical `call:` prefix is guided syntax only before an otherwise empty
/// payload and only when it immediately introduces JSON. The generic guided parser
/// supplies the surrounding context; this family owns the literal spelling.
fn guided_call_prefix(context: GuidedPrefixContext<'_>) -> GuidedPrefix {
    if !is_gemma_call_prefix_boundary(context.text, context.at) {
        return GuidedPrefix::NoMatch;
    }

    let suffix = &context.text[context.at..];
    if suffix.len() < "call:".len() && "call:".starts_with(suffix) {
        return GuidedPrefix::Pending;
    }
    let Some(after_prefix) = suffix.strip_prefix("call:") else {
        return GuidedPrefix::NoMatch;
    };
    if let Some(disposition) = guided_prefix_context(context, after_prefix) {
        return disposition;
    }
    match after_prefix.as_bytes().first() {
        None => GuidedPrefix::Pending,
        Some(b'{') | Some(b'[') => GuidedPrefix::Match,
        Some(_) => {
            let name_len = after_prefix
                .char_indices()
                .find_map(|(at, ch)| (!is_call_name_char(ch)).then_some(at));
            match name_len {
                None => GuidedPrefix::Pending,
                Some(at) if at > 0 && after_prefix.as_bytes()[at] == b'[' => GuidedPrefix::Match,
                Some(_) => GuidedPrefix::NoMatch,
            }
        }
    }
}

fn guided_prefix_context(
    context: GuidedPrefixContext<'_>,
    after_prefix: &str,
) -> Option<GuidedPrefix> {
    if context.followed_by_competing_marker {
        return Some(GuidedPrefix::Strip("call:".len()));
    }
    if !context.outside_reasoning && after_prefix.chars().next().is_some_and(is_call_name_char) {
        return Some(GuidedPrefix::Strip("call:".len()));
    }
    if !context.outside_reasoning
        || !context.payload_is_empty
        || context.preceded_by_response_text
        || !context.text[..context.at].trim().is_empty()
    {
        return Some(GuidedPrefix::NoMatch);
    }
    None
}

#[derive(Default)]
struct GemmaGuidedPrefix {
    scan_from: usize,
    name_end: Option<usize>,
}

fn gemma_guided_prefix() -> Box<dyn GuidedPrefixScanner> {
    Box::new(GemmaGuidedPrefix::default())
}

impl GuidedPrefixScanner for GemmaGuidedPrefix {
    fn append(
        &mut self,
        candidate: &str,
        append: &str,
        context: GuidedPrefixContext<'_>,
    ) -> GuidedPrefix {
        if !is_gemma_call_prefix_boundary(context.text, context.at) {
            return GuidedPrefix::NoMatch;
        }
        let Some(after_prefix) = candidate.strip_prefix("call:") else {
            return guided_call_prefix(context);
        };
        if let Some(disposition) = guided_prefix_context(context, after_prefix) {
            return disposition;
        }
        if after_prefix.starts_with(['{', '[']) {
            return GuidedPrefix::Match;
        }
        if self.name_end.is_none() {
            let append_start = candidate.len() - append.len();
            let scan_from = self
                .scan_from
                .max(append_start.saturating_sub("call:".len()));
            let scanned = &after_prefix[scan_from..];
            count_guided_prefix_bytes(scanned.len());
            self.name_end = scanned
                .char_indices()
                .find_map(|(at, ch)| (!is_call_name_char(ch)).then_some(scan_from + at));
            self.scan_from = after_prefix.len();
        }
        match self.name_end {
            None => GuidedPrefix::Pending,
            Some(at) if at > 0 && after_prefix.as_bytes()[at] == b'[' => GuidedPrefix::Match,
            Some(_) => GuidedPrefix::NoMatch,
        }
    }

    fn reset(&mut self) {
        *self = Self::default();
    }
}

const TOOL_MARKERS: [&str; 4] = [
    TOOL_CALL_START,
    TOOL_CALL_END,
    "<|tool_response>",
    "<tool_response|>",
];

/// Special tokens that delimit Gemma 4 tool calls and responses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gemma4ToolMarkers([u32; 4]);

impl Gemma4ToolMarkers {
    /// The lookup must return IDs only for special tokens. A missing or
    /// duplicate ID makes the entire set unavailable.
    pub fn resolve(lookup: impl Fn(&str) -> Option<u32>) -> Option<Self> {
        let mut ids = [0; 4];
        for (i, marker) in TOOL_MARKERS.into_iter().enumerate() {
            let id = lookup(marker)?;
            if ids[..i].contains(&id) {
                return None;
            }
            ids[i] = id;
        }
        Some(Self(ids))
    }

    /// Call opener and closer, then response opener and closer.
    pub fn ids(self) -> [u32; 4] {
        self.0
    }

    /// Whether a nonempty text stop can match any part of a delimiter,
    /// including a match that extends into an adjacent token.
    pub fn overlaps_stop(stop: &str) -> bool {
        !stop.is_empty()
            && TOOL_MARKERS.iter().any(|&marker| {
                stop.contains(marker)
                    || marker.contains(stop)
                    || marker.char_indices().skip(1).any(|(i, _)| {
                        stop.ends_with(&marker[..i]) || stop.starts_with(&marker[i..])
                    })
            })
    }
}

/// Dedicated control IDs for Gemma 4 E2B.
pub const CONTROLS: &[(u32, &str)] = &[
    (100, REASONING_START),
    (101, REASONING_END),
    (48, TOOL_CALL_START),
    (49, TOOL_CALL_END),
    (52, STRING_DELIM),
];

/// Only whole controls in [`CONTROLS`] introduce markers. Text is literal.
pub fn with_decoded_pieces(tools: &[Tool]) -> Box<dyn UnifiedParser> {
    build(tools, CONTROLS)
}

pub(crate) fn gemma4_unified(tools: &[Tool]) -> Box<dyn UnifiedParser> {
    build(tools, &[])
}

fn build(tools: &[Tool], controls: &'static [(u32, &'static str)]) -> Box<dyn UnifiedParser> {
    // `preserve_special_tokens` must match the TOOL-ONLY parser for this same
    // grammar (`Gemma4ToolStreamParser` answers `true`): gemma4's markers ARE
    // tokenizer special tokens, so a host told `false` would strip them and the
    // calls would vanish on the unified path only.
    let mut parser = GuidedRouted::new(
        ScannerUnified::new(
            gemma4_scanner_for_input(tools, !controls.is_empty()).with_reasoning(ReasoningSpec {
                start: REASONING_START,
                end: REASONING_END,
                start_label: Some(REASONING_START_LABEL),
                // Gemma 4 emits its own `<|channel>`; the template does not pre-fill
                // one, so the stream starts in visible content (policy P5).
                forced_start: false,
                preserve_special_tokens: true,
            }),
        )
        .with_guided_prefix_policy(guided_call_prefix, gemma_guided_prefix),
    );
    parser.controls = controls;
    Box::new(parser)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool_calling::gemma4::{
        Gemma4ToolStreamParser, boundary_examined_bytes, reset_boundary_examined_bytes,
    };
    use crate::tool_calling::traits::ToolParser;
    use crate::unified::{
        DecodedPiece, InvalidGuidedPayloadPolicy, NativeToolCompletion, UnifiedEvent,
        UnifiedParserExt, UnifiedParserInit, UnifiedParserOutput, UnifiedParserStartingState,
        UnifiedToolOutputMode, assemble, guided_prefix_examined_bytes,
        reset_guided_prefix_examined_bytes,
    };

    #[test]
    fn tool_markers_require_four_distinct_special_ids() {
        let lookup = |marker: &str| match marker {
            "<|tool_call>" => Some(48),
            "<tool_call|>" => Some(49),
            "<|tool_response>" => Some(0),
            "<tool_response|>" => Some(51),
            _ => None,
        };
        let markers = Gemma4ToolMarkers::resolve(lookup).unwrap();
        assert_eq!(markers.ids(), [48, 49, 0, 51]);
        for id in markers.ids() {
            let missing = |s: &str| lookup(s).filter(|&other| other != id);
            assert!(Gemma4ToolMarkers::resolve(missing).is_none());
        }
        for duplicate in [48, 49, 0] {
            let alias = |s: &str| lookup(s).map(|n| if n == 51 { duplicate } else { n });
            assert!(Gemma4ToolMarkers::resolve(alias).is_none());
        }
    }

    #[test]
    fn tool_markers_overlap_stops_across_token_boundaries() {
        for stop in ["\n<|tool_", "call|>end", "tool_response", "end<|tool_call>"] {
            assert!(Gemma4ToolMarkers::overlaps_stop(stop), "{stop:?}");
        }
        for marker in TOOL_MARKERS {
            assert!(Gemma4ToolMarkers::overlaps_stop(marker));
            for (i, _) in marker.char_indices().skip(1) {
                let (prefix, suffix) = marker.split_at(i);
                assert!(Gemma4ToolMarkers::overlaps_stop(&format!("文{prefix}")));
                assert!(Gemma4ToolMarkers::overlaps_stop(&format!("{suffix}終")));
            }
        }
        for stop in ["END", "a<|tool_b", "終了", ""] {
            assert!(!Gemma4ToolMarkers::overlaps_stop(stop), "{stop:?}");
        }
    }

    fn weather_tools() -> Vec<Tool> {
        vec![Tool {
            name: "get_weather".to_string(),
            description: None,
            parameters: serde_json::json!({
                "type": "object",
                "properties": { "city": { "type": "string" } }
            }),
            strict: None,
        }]
    }

    fn tool(name: &str, key: &str) -> Tool {
        Tool {
            name: name.to_string(),
            description: None,
            parameters: serde_json::json!({
                "type": "object",
                "properties": { key: { "type": "string" } }
            }),
            strict: None,
        }
    }

    fn events(tools: &[Tool], chunks: &[&str]) -> Vec<UnifiedEvent> {
        let mut parser = gemma4_unified(tools);
        let mut deltas = Vec::new();
        for chunk in chunks {
            deltas.extend(parser.push(chunk).expect("push"));
        }
        deltas.extend(parser.finish().expect("finish").events);
        assemble(&deltas)
    }

    fn configured_events(
        tools: &[Tool],
        starting_state: UnifiedParserStartingState,
        tool_output_mode: UnifiedToolOutputMode,
        chunks: &[&str],
    ) -> Vec<UnifiedEvent> {
        let mut parser = gemma4_unified(tools);
        parser
            .initialize_request(UnifiedParserInit {
                starting_state,
                tool_output_mode,
                invalid_guided_payload: InvalidGuidedPayloadPolicy::RecoverAsText,
                ..UnifiedParserInit::default()
            })
            .expect("initialize");
        let mut deltas = Vec::new();
        for chunk in chunks {
            deltas.extend(parser.push(chunk).expect("push"));
        }
        deltas.extend(parser.finish().expect("finish").events);
        assemble(&deltas)
    }

    fn reasoning(text: &str) -> UnifiedEvent {
        UnifiedEvent::Reasoning { text: text.into() }
    }
    fn text(text: &str) -> UnifiedEvent {
        UnifiedEvent::Text { text: text.into() }
    }
    fn call(name: &str, arguments: serde_json::Value) -> UnifiedEvent {
        UnifiedEvent::ToolCall {
            name: name.into(),
            arguments,
        }
    }

    fn one_byte_events(
        tools: &[Tool],
        starting_state: UnifiedParserStartingState,
        tool_output_mode: UnifiedToolOutputMode,
        input: &str,
    ) -> Vec<UnifiedEvent> {
        let chunks = input
            .as_bytes()
            .iter()
            .map(|byte| std::str::from_utf8(std::slice::from_ref(byte)).expect("ASCII input"))
            .collect::<Vec<_>>();
        configured_events(tools, starting_state, tool_output_mode, &chunks)
    }

    #[test]
    fn decoded_guided_reasoning_keeps_a_quoted_call_prefix() {
        let mut parser = with_decoded_pieces(&[]);
        parser
            .initialize_request(UnifiedParserInit {
                starting_state: UnifiedParserStartingState::Reasoning,
                tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
                ..Default::default()
            })
            .expect("initialize");
        let mut out = UnifiedParserOutput::default();
        parser
            .parse_decoded_pieces_into(
                &[
                    DecodedPiece::Text("say `call:foo`"),
                    DecodedPiece::Control(101),
                    DecodedPiece::Text(r#"{"name":"lookup","arguments":{}}"#),
                ],
                &mut out,
            )
            .expect("pieces");
        out.append(&mut parser.finish().expect("finish"));
        assert_eq!(
            out.assembled(),
            [
                UnifiedEvent::Reasoning {
                    text: if crate::quote_aware_parsing() {
                        "say `call:foo`"
                    } else {
                        "say `foo`"
                    }
                    .into()
                },
                UnifiedEvent::ToolCall {
                    name: "lookup".into(),
                    arguments: serde_json::json!({}),
                },
            ]
        );
    }

    #[test]
    fn native_and_guided_boundary_scans_are_linear_across_one_byte_streams() {
        let native = "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>";
        let guided = "<|channel>thought\nprivate<channel|>[{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}]";

        reset_boundary_examined_bytes();
        let mut tool_only = Gemma4ToolStreamParser::new(&weather_tools());
        for byte in native.bytes() {
            tool_only
                .push(&char::from(byte).to_string())
                .expect("tool-only push");
        }
        tool_only.finish().expect("tool-only finish");
        assert!(
            boundary_examined_bytes() <= native.len() * 2,
            "tool-only boundary examined {} bytes for a {}-byte one-byte stream",
            boundary_examined_bytes(),
            native.len()
        );

        for (mode, input) in [
            (UnifiedToolOutputMode::Native, native),
            (
                UnifiedToolOutputMode::GuidedJson { named_tool: None },
                guided,
            ),
        ] {
            reset_boundary_examined_bytes();
            let _ = one_byte_events(
                &weather_tools(),
                UnifiedParserStartingState::None,
                mode,
                input,
            );
            assert!(
                boundary_examined_bytes() <= input.len() * 2,
                "boundary examined {} bytes for a {}-byte one-byte stream",
                boundary_examined_bytes(),
                input.len()
            );
        }
    }

    /// A conformance event cannot expose retained-scan work, so this drives the production path byte by byte.
    #[test]
    fn guided_bare_call_header_scans_each_name_byte_once() {
        let input = format!("<|tool_call>call:{}[", "a".repeat(4096));
        let mut parser = gemma4_unified(&weather_tools());
        parser
            .initialize_request(UnifiedParserInit {
                tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
                invalid_guided_payload: InvalidGuidedPayloadPolicy::RecoverAsText,
                ..UnifiedParserInit::default()
            })
            .expect("initialize");
        reset_guided_prefix_examined_bytes();
        for byte in input.bytes() {
            parser
                .push(std::str::from_utf8(std::slice::from_ref(&byte)).expect("ASCII input"))
                .expect("push");
        }
        let examined = guided_prefix_examined_bytes();
        assert!(
            examined > input.len() / 2,
            "the guided prefix was not exercised"
        );
        assert!(
            examined <= input.len() * 2,
            "guided prefix examined {examined} bytes for a {}-byte one-byte stream",
            input.len()
        );
    }

    #[test]
    fn guided_native_looking_candidates_scan_each_byte_once() {
        for payload_len in [8 * 1024, 16 * 1024, 32 * 1024] {
            let input = format!(
                "<|tool_call>call:get_weather{{city:<|\"|>{}}}",
                "x".repeat(payload_len)
            );

            reset_boundary_examined_bytes();
            let events = one_byte_events(
                &weather_tools(),
                UnifiedParserStartingState::None,
                UnifiedToolOutputMode::GuidedJson { named_tool: None },
                &input,
            );

            assert!(
                events.is_empty(),
                "incomplete native candidate must be retained"
            );
            assert!(
                boundary_examined_bytes() <= input.len() * 2,
                "guided boundary examined {} bytes for a {}-byte native-looking candidate",
                boundary_examined_bytes(),
                input.len()
            );
        }
    }

    #[test]
    fn one_byte_guided_stream_strips_native_envelope_before_reasoning() {
        let input = "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<|channel>thought\nprivate<channel|>[{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Rome\"}}]";
        assert_eq!(
            one_byte_events(
                &weather_tools(),
                UnifiedParserStartingState::None,
                UnifiedToolOutputMode::GuidedJson { named_tool: None },
                input,
            ),
            vec![
                text("call:get_weather{city:<|\"|>Paris<|\"|>}"),
                reasoning("private"),
                call("get_weather", serde_json::json!({"city": "Rome"})),
            ]
        );
    }

    #[test]
    fn reasoning_after_a_call_keeps_its_position() {
        // The defect the unified parser exists to fix: under the split, both
        // thoughts merge into one span ahead of the call.
        let out = events(
            &weather_tools(),
            &[
                "<|channel>thought\nLook it up.<channel|>",
                "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>",
                "<|channel>thought\nNow answer.<channel|>It's 18C.",
            ],
        );
        assert_eq!(
            out,
            vec![
                reasoning("Look it up."),
                call("get_weather", serde_json::json!({"city": "Paris"})),
                reasoning("Now answer."),
                text("It's 18C."),
            ]
        );
    }

    #[test]
    fn the_thought_role_label_is_structural_but_optional() {
        // P4: `thought\n` is tokenizer grammar, so it is stripped — but a channel
        // that opens WITHOUT it keeps every byte of the thought, including a first
        // word that merely starts like the label. Folding the label into `start`
        // would leave `<|channel>` opening nothing and leaking as text.
        assert_eq!(
            events(&weather_tools(), &["<|channel>thought\nstripped<channel|>"]),
            vec![reasoning("stripped")]
        );
        assert_eq!(
            events(&weather_tools(), &["<|channel>no label here<channel|>"]),
            vec![reasoning("no label here")]
        );
        assert_eq!(
            events(&weather_tools(), &["<|channel>thoughtful musing<channel|>"]),
            vec![reasoning("thoughtful musing")]
        );
    }

    #[test]
    fn a_label_split_across_chunks_never_leaks_and_never_eats_content() {
        // The undecided window: the buffer ends INSIDE `thought\n`, so the opener
        // cannot be classified yet and must be held rather than released as text.
        assert_eq!(
            events(
                &weather_tools(),
                &["<|channel>", "thou", "ght\nheld<channel|>"]
            ),
            vec![reasoning("held")]
        );
        assert_eq!(
            events(
                &weather_tools(),
                &["<|chan", "nel>thoug", "htful musing<channel|>"]
            ),
            vec![reasoning("thoughtful musing")]
        );
    }

    #[test]
    fn markers_split_across_chunks_never_leak() {
        // Every marker is cut in half at a chunk boundary, including the `<|"|>`
        // string delimiter and the asymmetric end marker.
        let out = events(
            &weather_tools(),
            &[
                "<|chan",
                "nel>thought\na<chann",
                "el|>go: <|tool",
                "_call>call:get_weather{city:<|",
                "\"|>Par",
                "is<|\"|",
                ">}<tool_cal",
                "l|>done",
            ],
        );
        assert_eq!(
            out,
            vec![
                reasoning("a"),
                text("go: "),
                call("get_weather", serde_json::json!({"city": "Paris"})),
                text("done"),
            ]
        );
    }

    #[test]
    fn unterminated_reasoning_is_promoted_at_finish() {
        // 10.d: not dropped, and not leaked as visible text.
        let out = events(
            &weather_tools(),
            &["<|channel>thought\nthinking but stream ends"],
        );
        assert_eq!(out, vec![reasoning("thinking but stream ends")]);
    }

    #[test]
    fn an_argument_value_may_contain_the_block_close_marker() {
        // 7-2 / I7 — the case that made gemma4 Tier C. `<tool_call|>` inside a
        // `<|"|>` string is DATA, so a plain `find` of the end marker would cut
        // the value here. The invoke scan resolves the real end instead.
        let out = events(
            &[tool("run", "cmd")],
            &["<|tool_call>call:run{cmd:<|\"|>git log }<tool_call|> --oneline<|\"|>}<tool_call|>"],
        );
        assert_eq!(
            out,
            vec![call(
                "run",
                serde_json::json!({"cmd": "git log }<tool_call|> --oneline"})
            )]
        );
    }

    #[test]
    fn reasoning_marker_inside_an_argument_is_data() {
        // 12-1 / I7: once a tool block is open, `<|channel>` is a value, not a
        // control token, and must survive byte-exact — role label and all.
        let out = events(
            &[tool("log", "note")],
            &[
                "<|tool_call>call:log{note:<|\"|><|channel>thought\nreconsider<channel|><|\"|>}<tool_call|>",
            ],
        );
        assert_eq!(
            out,
            vec![call(
                "log",
                serde_json::json!({"note": "<|channel>thought\nreconsider<channel|>"})
            )]
        );
    }

    #[test]
    fn reasoning_marker_inside_an_argument_is_data_at_every_split() {
        // 12-1 / I7 at every chunk boundary: once a tool block is open, a
        // `<|channel>` marker inside the argument string is data, byte-exact,
        // regardless of where the stream happens to be cut.
        let input = "<|tool_call>call:log{note:<|\"|><|channel>thought\nreconsider<channel|><|\"|>}<tool_call|>";
        let expected = vec![call(
            "log",
            serde_json::json!({"note": "<|channel>thought\nreconsider<channel|>"}),
        )];
        for split in input
            .char_indices()
            .map(|(index, _)| index)
            .chain(std::iter::once(input.len()))
        {
            assert_eq!(
                events(&[tool("log", "note")], &[&input[..split], &input[split..]]),
                expected,
                "split={split}"
            );
        }
    }

    #[test]
    fn tool_call_inside_reasoning_is_extracted_and_splits_the_thought() {
        // 12-2: tool structure dominates reasoning. A call the model emits inside
        // a thought is still a real call, so it surfaces as its own event and the
        // thought splits around it. Burying it would both drop the call and leak
        // `<|tool_call>` markup into the reasoning payload (`I3`).
        let out = events(
            &weather_tools(),
            &[
                "<|channel>thought\nI should check. <|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|> now answer<channel|>Done.",
            ],
        );
        assert_eq!(
            out,
            vec![
                reasoning("I should check. "),
                call("get_weather", serde_json::json!({"city": "Paris"})),
                reasoning(" now answer"),
                text("Done."),
            ]
        );
    }

    #[test]
    fn tool_call_inside_reasoning_is_extracted_at_every_split() {
        // 12-2 at every chunk boundary: a call emitted inside a thought is
        // extracted as its own event and the thought splits around it,
        // regardless of where the stream happens to be cut.
        let input = "<|channel>thought\nI should check. <|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|> now answer<channel|>Done.";
        let expected = vec![
            reasoning("I should check. "),
            call("get_weather", serde_json::json!({"city": "Paris"})),
            reasoning(" now answer"),
            text("Done."),
        ];
        for split in input
            .char_indices()
            .map(|(index, _)| index)
            .chain(std::iter::once(input.len()))
        {
            assert_eq!(
                events(&weather_tools(), &[&input[..split], &input[split..]]),
                expected,
                "split={split}"
            );
        }
    }

    #[test]
    fn narration_after_a_call_survives() {
        // The block IS the invoke, so closing the call must close the block. A
        // block left open would suppress every later text run as markup.
        let out = events(
            &weather_tools(),
            &["<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|> Let me know."],
        );
        assert_eq!(
            out,
            vec![
                call("get_weather", serde_json::json!({"city": "Paris"})),
                text(" Let me know."),
            ]
        );
    }

    #[test]
    fn orphan_close_is_stripped_not_leaked() {
        // 5.c / I3: a `<tool_call|>` with nothing open is malformed markup.
        let out = events(&weather_tools(), &["I will check that. <tool_call|>"]);
        assert_eq!(out, vec![text("I will check that. ")]);
    }

    #[test]
    fn a_duplicate_channel_opener_inside_a_thought_is_stripped_with_its_label() {
        // I3: a second `<|channel>` while one is already open is a duplicate
        // opener, not content — and its role label goes with it, or `thought\n`
        // lands in the reasoning payload.
        let out = events(
            &weather_tools(),
            &["<|channel>thought\na<|channel>thought\nb<channel|>tail"],
        );
        assert_eq!(out, vec![reasoning("ab"), text("tail")]);
    }

    #[test]
    fn truncated_tool_call_at_eof_keeps_preceding_output() {
        // 5.a / P2: drop the unrecoverable partial call, no error, no leaked markup.
        let out = events(
            &weather_tools(),
            &[
                "<|channel>thought\nok<channel|>Checking. <|tool_call>call:get_weather{city:<|\"|>Par",
            ],
        );
        assert_eq!(out, vec![reasoning("ok"), text("Checking. ")]);
    }

    #[test]
    fn truncated_tool_call_at_eof_keeps_preceding_output_at_every_split() {
        // 5.a / P2 at every chunk boundary: the unrecoverable partial call must
        // drop cleanly and the preceding reasoning/text must survive, no matter
        // where the stream happens to be cut.
        let input =
            "<|channel>thought\nok<channel|>Checking. <|tool_call>call:get_weather{city:<|\"|>Par";
        let expected = vec![reasoning("ok"), text("Checking. ")];
        for split in input
            .char_indices()
            .map(|(index, _)| index)
            .chain(std::iter::once(input.len()))
        {
            assert_eq!(
                events(&weather_tools(), &[&input[..split], &input[split..]]),
                expected,
                "split={split}"
            );
        }
    }

    #[test]
    fn a_complete_body_missing_its_close_marker_is_recovered_at_finish() {
        // 5-2: the body balanced; only the close never streamed. v1 parity says
        // recover it rather than drop it.
        let out = events(
            &weather_tools(),
            &["<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}"],
        );
        assert_eq!(
            out,
            vec![call("get_weather", serde_json::json!({"city": "Paris"}))]
        );
    }

    #[test]
    fn a_complete_body_missing_its_close_marker_is_recovered_at_every_split() {
        // 5-2 at every chunk boundary: the body balances but the close marker
        // never streams, so `finish` must recover it regardless of split point.
        let input = "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}";
        let expected = vec![call("get_weather", serde_json::json!({"city": "Paris"}))];
        for split in input
            .char_indices()
            .map(|(index, _)| index)
            .chain(std::iter::once(input.len()))
        {
            assert_eq!(
                events(&weather_tools(), &[&input[..split], &input[split..]]),
                expected,
                "split={split}"
            );
        }
    }

    #[test]
    fn eof_recovery_keeps_tool_markers_inside_a_valid_string_as_data() {
        let input = concat!(
            "<|tool_call>call:bad{value:<|\"|>unfinished}<tool_call|>",
            "<|tool_call>call:echo{value:<|\"|>quoted <|tool_call>call:fake{}<tool_call|><|\"|>}<tool_call|>",
        );
        let expected = vec![call(
            "echo",
            serde_json::json!({
                "value": "quoted <|tool_call>call:fake{}<tool_call|>"
            }),
        )];
        for split in 0..=input.len() {
            let mut parser = gemma4_unified(&[]);
            let mut deltas = parser.push(&input[..split]).expect("push");
            deltas.extend(parser.push(&input[split..]).expect("push"));
            assert!(
                !assemble(&deltas)
                    .iter()
                    .any(|event| matches!(event, UnifiedEvent::ToolCall { .. })),
                "ambiguous recovery emitted a call before EOF at split={split}"
            );
            deltas.extend(parser.finish().expect("finish").events);
            assert_eq!(assemble(&deltas), expected, "split={split}");
            assert_eq!(
                parser.native_tool_completion(),
                Some(NativeToolCompletion::IncompleteCall),
                "split={split}"
            );
        }
    }

    #[test]
    fn recovered_closed_call_is_emitted_before_finish() {
        let mut parser = gemma4_unified(&[]);
        let mut deltas = parser
            .push("<|tool_call>call:broken{note:<|\"|>x<|\"|>}")
            .expect("push");
        deltas.extend(
            parser
                .push("<|tool_call>call:echo{value:<|\"|>y<|\"|>}<tool_call|>")
                .expect("push"),
        );
        assert_eq!(
            assemble(&deltas),
            vec![call("echo", serde_json::json!({"value": "y"}))]
        );
        assert!(parser.finish().expect("finish").events.is_empty());
        assert_eq!(
            parser.native_tool_completion(),
            Some(NativeToolCompletion::IncompleteCall)
        );
    }

    #[test]
    fn later_balanced_call_with_trailing_whitespace_is_recovered_at_eof() {
        let input = concat!(
            "<|tool_call>call:broken{note:<|\"|>unterminated",
            "<|\"|>}<|tool_call>call:get_weather{city:<|\"|>NYC<|\"|>}   \n\t"
        );
        let expected = vec![
            call("get_weather", serde_json::json!({"city": "NYC"})),
            text("   \n\t"),
        ];
        for chunk_size in [1, 4, 16] {
            let chunks = input
                .as_bytes()
                .chunks(chunk_size)
                .map(|chunk| std::str::from_utf8(chunk).expect("ASCII test input"))
                .collect::<Vec<_>>();
            assert_eq!(
                events(&weather_tools(), &chunks),
                expected,
                "chunk_size={chunk_size}"
            );
        }
    }

    #[test]
    fn unterminated_string_does_not_discard_later_calls() {
        let input = concat!(
            "<|tool_call>call:bad{value:{x:<|\"|>unfinished}}<tool_call|>",
            "<|tool_call>call:echo{value:<|\"|>é<|\"|>}<tool_call|>",
            "<|tool_call>call:echo{value:<|\"|>Café<|\"|>}<tool_call|>",
        );
        let expected = vec![
            call("echo", serde_json::json!({"value": "é"})),
            call("echo", serde_json::json!({"value": "Café"})),
        ];
        for split in (0..=input.len()).filter(|&i| input.is_char_boundary(i)) {
            assert_eq!(
                events(&[], &[&input[..split], &input[split..]]),
                expected,
                "split={split}"
            );
        }
        let chunks: Vec<_> = input
            .char_indices()
            .map(|(i, c)| &input[i..i + c.len_utf8()])
            .collect();
        assert_eq!(events(&[], &chunks), expected);
    }

    #[test]
    fn eof_recovery_preserves_markers_inside_the_recovered_string() {
        let input = concat!(
            "<|tool_call>call:bad{value:<|\"|>unfinished}<tool_call|>",
            "<|tool_call>call:echo{value:<|\"|>quoted <|tool_call>call:fake{}<tool_call|><|\"|>}<tool_call|>",
        );
        let expected = vec![call(
            "echo",
            serde_json::json!({
                "value": "quoted <|tool_call>call:fake{}<tool_call|>"
            }),
        )];
        for split in 0..=input.len() {
            assert_eq!(
                events(&[], &[&input[..split], &input[split..]]),
                expected,
                "split={split}"
            );
        }
    }

    #[test]
    fn concatenated_calls_stay_separate_events() {
        // Gemma 4 concatenates calls with NO separator between them.
        let out = events(
            &[tool("f", "x"), tool("g", "y")],
            &[
                "<|tool_call>call:f{x:<|\"|>1<|\"|>}<tool_call|><|tool_call>call:g{y:<|\"|>2<|\"|>}<tool_call|>",
            ],
        );
        assert_eq!(
            out,
            vec![
                call("f", serde_json::json!({"x": "1"})),
                call("g", serde_json::json!({"y": "2"})),
            ]
        );
    }

    #[test]
    fn a_bare_call_without_its_opener_is_recovered_as_a_call() {
        // Gemma 4's missing-start recovery: the body is a call, not prose, so it
        // must not leak as visible text. Prose that merely contains the WORD
        // `call:` still reaches the user untouched.
        assert_eq!(
            events(
                &weather_tools(),
                &["I will check. call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>"],
            ),
            vec![
                text("I will check. "),
                call("get_weather", serde_json::json!({"city": "Paris"})),
            ]
        );
        assert_eq!(
            events(&weather_tools(), &["I will call: you tomorrow."]),
            vec![text("I will call: you tomorrow.")]
        );
    }

    #[test]
    fn a_bare_call_without_its_opener_is_recovered_at_every_split() {
        // Gemma 4's missing-start recovery at every chunk boundary: the prose
        // prefix stays text and the bare call body recovers as a call, no matter
        // where the stream happens to be cut.
        let input = "I will check. call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>";
        let expected = vec![
            text("I will check. "),
            call("get_weather", serde_json::json!({"city": "Paris"})),
        ];
        for split in input
            .char_indices()
            .map(|(index, _)| index)
            .chain(std::iter::once(input.len()))
        {
            assert_eq!(
                events(&weather_tools(), &[&input[..split], &input[split..]]),
                expected,
                "split={split}"
            );
        }
    }

    #[test]
    fn malformed_wrapper_recovery_is_chunk_invariant() {
        let cases = [
            (
                "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>} trailing </tool_call>",
                Vec::new(),
            ),
            (
                "for example, call:get_weather{city:<|\"|>Paris<|\"|>}",
                vec![text("for example, ")],
            ),
        ];
        for (input, expected) in cases {
            for split in input
                .char_indices()
                .map(|(index, _)| index)
                .chain(std::iter::once(input.len()))
            {
                assert_eq!(
                    events(&weather_tools(), &[&input[..split], &input[split..]]),
                    expected,
                    "input={input:?} split={split}"
                );
            }
        }
    }

    #[test]
    fn batch_and_stream_assemble_identically() {
        // I6, at the parser level: `parse_complete` routes through the same
        // push/finish lifecycle, so parity is structural.
        let input = "<|channel>thought\na<channel|>Here you go: <|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|><|channel>thought\nb<channel|>Done.";
        let batch = gemma4_unified(&weather_tools())
            .parse_complete(input)
            .expect("parse_complete");
        assert_eq!(batch, events(&weather_tools(), &[input]));
        assert_eq!(batch.len(), 5);
    }

    #[test]
    fn reasoning_prefill_classifies_leading_text_as_reasoning() {
        // 40.*: the prompt opened the channel AND wrote the role label, so the
        // stream begins mid-thought with neither marker nor label.
        let out = configured_events(
            &weather_tools(),
            UnifiedParserStartingState::Reasoning,
            UnifiedToolOutputMode::Native,
            &["hidden<chann", "el|>visible"],
        );
        assert_eq!(out, vec![reasoning("hidden"), text("visible")]);
    }

    #[test]
    fn reasoning_prefill_consumes_a_redundant_opener_with_its_label() {
        // 41.a: the backend re-emits the opener the prompt already wrote. Exactly
        // one echo is consumed — including `thought\n`, which is part of it.
        let out = configured_events(
            &weather_tools(),
            UnifiedParserStartingState::Reasoning,
            UnifiedToolOutputMode::Native,
            &[
                "<|channel>thought\nchecking weather<channel|>",
                "<|tool_call>call:get_weather{city:<|\"|>London<|\"|>}<tool_call|>",
            ],
        );
        assert_eq!(
            out,
            vec![
                reasoning("checking weather"),
                call("get_weather", serde_json::json!({"city": "London"})),
            ]
        );
    }

    #[test]
    fn response_prefill_does_not_interpret_channel_markers() {
        // 50.d — the only case where `starting_state=Response` is observable: the prompt
        // opened VISIBLE content, so this stream has no reasoning channel and the
        // channel markers are ordinary characters the user must see.
        let out = configured_events(
            &weather_tools(),
            UnifiedParserStartingState::Response,
            UnifiedToolOutputMode::Native,
            &["<|channel>thought\nliteral<channel|> then a call"],
        );
        assert_eq!(
            out,
            vec![text("<|channel>thought\nliteral<channel|> then a call")]
        );
    }

    #[test]
    fn guided_json_strips_the_channel_envelope_around_the_payload() {
        // 40.b: guided decoding is a BACKEND feature, so the payload is bare JSON
        // in every family — but the reasoning envelope around it is still the
        // family's own markers, which is all `GuidedState` needs.
        let out = configured_events(
            &weather_tools(),
            UnifiedParserStartingState::Reasoning,
            UnifiedToolOutputMode::GuidedJson { named_tool: None },
            &[
                "checking weather<channel|>[{\"name\": \"get_weather\", ",
                "\"arguments\": {\"city\": \"Paris\"}}]",
            ],
        );
        assert_eq!(
            out,
            vec![
                reasoning("checking weather"),
                call("get_weather", serde_json::json!({"city": "Paris"})),
            ]
        );
    }

    #[test]
    fn guided_json_named_choice_parses_a_bare_arguments_object() {
        // 30-1: a named choice constrains output to that tool's arguments alone.
        let out = configured_events(
            &weather_tools(),
            UnifiedParserStartingState::None,
            UnifiedToolOutputMode::GuidedJson {
                named_tool: Some("get_weather".to_string()),
            },
            &["{\"city\": ", "\"Paris\"}"],
        );
        assert_eq!(
            out,
            vec![call("get_weather", serde_json::json!({"city": "Paris"}))]
        );
    }

    #[test]
    fn guided_json_recovers_a_payload_that_is_not_a_call_as_text() {
        // 31-1 / P2: no `name`, so there is nothing to dispatch. Surface the bytes
        // rather than dropping them or erroring.
        let out = configured_events(
            &weather_tools(),
            UnifiedParserStartingState::None,
            UnifiedToolOutputMode::GuidedJson { named_tool: None },
            &["{\"unexpected\": \"shape\"}"],
        );
        assert_eq!(out, vec![text("{\"unexpected\": \"shape\"}")]);
    }

    /// gemma4's opener carries a `thought\n` ROLE LABEL. It is grammar, not
    /// thought, so it must never surface as reasoning — in EITHER request mode,
    /// at ANY chunk boundary.
    ///
    /// Enumerated from the property, not from a fix: every char-boundary split
    /// of a labelled opener, crossed with native and guided. Sampling splits is
    /// what let this defect reach the corpus in the first place.
    ///
    /// Negative control: make the guided drain consume `start.len()` instead of
    /// `reasoning_opener_len(..)` and every guided row here fails with
    /// `reasoning("thought\nchecking")`.
    #[test]
    fn a_role_label_is_never_thought_in_either_request_mode() {
        let tools = weather_tools();
        let cases = [
            (
                "<|channel>thought\nchecking<channel|><|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>",
                UnifiedToolOutputMode::Native,
            ),
            (
                "<|channel>thought\nchecking<channel|>[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}]",
                UnifiedToolOutputMode::GuidedJson { named_tool: None },
            ),
        ];
        for (input, mode) in cases {
            for split in 1..input.len() {
                if !input.is_char_boundary(split) {
                    continue;
                }
                let (head, tail) = input.split_at(split);
                let got = configured_events(
                    &tools,
                    UnifiedParserStartingState::None,
                    mode.clone(),
                    &[head, tail],
                );
                let reasoning: String = got
                    .iter()
                    .filter_map(|e| match e {
                        UnifiedEvent::Reasoning { text } => Some(text.as_str()),
                        _ => None,
                    })
                    .collect();
                assert_eq!(
                    reasoning, "checking",
                    "{mode:?} split at {split}: role label or thought text wrong; got {got:?}"
                );
            }
        }
    }
}
