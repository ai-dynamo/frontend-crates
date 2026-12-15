// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Ergo's single token-native state machine for reasoning, text and tool calls.
//!
//! CONTROL pieces disappear when decoded. Their printable spellings are ordinary
//! user text, so this parser never scans text for markers. Serving integrations
//! must supply already-decoded, stop-filtered pieces through
//! [`ErgoParser::parse_token_piece_into`]. It consumes those admitted bytes exactly
//! once, including intra-token stop trimming. The caller owns decoding, byte
//! fallback and stop filtering; this parser only interprets control identities.

use std::collections::BTreeMap;

use serde_json::value::RawValue;

use super::{
    ResponseFraming, UnifiedParser, UnifiedParserInit, UnifiedParserInputCapabilities,
    UnifiedParserOutput, UnifiedParserStartingState, UnifiedToolOutputMode,
};
use crate::tool_calling::traits::{Result, ToolCallDelta};

pub use dynamo_structural_tag::ergo::ErgoProtocol;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Text,
    Reasoning,
    Call,
}

/// One choice's complete Ergo parser. It emits calls only after their close ID.
pub struct ErgoParser {
    protocol: ErgoProtocol,
    mode: Mode,
    initial_mode: Mode,
    parse_tool_calls: bool,
    payload: String,
    next_tool_index: usize,
    ended: bool,
    // Initialization is only valid before any admitted piece, including empty text.
    started: bool,
}

impl ErgoParser {
    /// Use already decoded/stop-filtered pieces. Raw token chunks fail explicitly.
    pub fn from_decoded_pieces(protocol: ErgoProtocol, parse_tool_calls: bool) -> Result<Self> {
        protocol.validate()?;
        Ok(Self {
            protocol,
            mode: Mode::Reasoning,
            initial_mode: Mode::Reasoning,
            parse_tool_calls,
            payload: String::new(),
            next_tool_index: 0,
            ended: false,
            started: false,
        })
    }

    /// Consume one protocol identity and its exact admitted ordinary bytes.
    ///
    /// Any text carried by a CONTROL piece belongs to the channel *before* that
    /// boundary: a stop filter may be releasing earlier withheld text. The
    /// authoritative decoder must flush/reset its text context at boundaries and
    /// preserve ordering while a stop prefix is withheld. Never regenerate text
    /// from `token_id` after the stop filter has trimmed it.
    pub fn parse_token_piece_into(
        &mut self,
        token_id: u32,
        admitted_text: Option<&str>,
        output: &mut UnifiedParserOutput,
    ) -> Result<()> {
        self.started = true;
        if self.ended {
            return Ok(());
        }
        if let Some(text) = admitted_text {
            self.route_text(text, output);
        }
        self.advance_boundary(token_id, output)
    }

    /// Release previously withheld admitted bytes before consuming a boundary.
    /// The caller must keep this release in the original token/channel order.
    pub fn parse_text_piece_into(
        &mut self,
        admitted_text: &str,
        output: &mut UnifiedParserOutput,
    ) -> Result<()> {
        self.started = true;
        if !self.ended {
            self.route_text(admitted_text, output);
        }
        Ok(())
    }

    pub fn has_tool_calls(&self) -> bool {
        self.next_tool_index > 0
    }

    /// Whether an actual tool-call CONTROL token opened a frame that has not
    /// closed. Ordinary JSON text and literal CONTROL spellings do not qualify.
    ///
    /// Frontends may use this provenance when projecting an interrupted call.
    /// It does not change the native `finish()` policy, which emits the pending
    /// payload as text, or treat calls as tools when tool parsing is disabled.
    pub fn has_unterminated_tool_call(&self) -> bool {
        self.parse_tool_calls && self.mode == Mode::Call && !self.ended
    }

    pub fn ended(&self) -> bool {
        self.ended
    }

    fn route_text(&mut self, text: &str, output: &mut UnifiedParserOutput) {
        match self.mode {
            Mode::Reasoning => output.push_reasoning(text),
            Mode::Text => output.push_text(text),
            Mode::Call => self.payload.push_str(text),
        }
    }

    fn advance_boundary(&mut self, id: u32, output: &mut UnifiedParserOutput) -> Result<()> {
        if id == self.protocol.interaction_close || id == self.protocol.eos {
            self.finish_payload(output);
            self.ended = true;
        } else if self.mode == Mode::Reasoning {
            if id == self.protocol.reasoning_close {
                self.mode = Mode::Text;
            }
        } else if self.mode == Mode::Call {
            if id == self.protocol.tool_call_close {
                self.finish_call(output);
                self.mode = Mode::Text;
            }
        } else if id == self.protocol.reasoning_open {
            self.mode = Mode::Reasoning;
        } else if id == self.protocol.tool_call_open {
            self.mode = Mode::Call;
        }
        Ok(())
    }

    fn finish_payload(&mut self, output: &mut UnifiedParserOutput) {
        if self.mode == Mode::Call {
            output.push_text(std::mem::take(&mut self.payload));
        }
    }

    fn finish_call(&mut self, output: &mut UnifiedParserOutput) {
        let payload = std::mem::take(&mut self.payload);
        let call = self
            .parse_tool_calls
            .then(|| parse_call(&payload))
            .flatten();
        if let Some((name, arguments)) = call {
            output.push_call(ToolCallDelta {
                tool_index: self.next_tool_index,
                name: Some(name),
                // Keep original argument JSON bytes, as the v2 API promises.
                arguments,
                complete: true,
            });
            self.next_tool_index += 1;
        } else {
            output.push_text(payload);
        }
    }
}

fn parse_call(payload: &str) -> Option<(String, String)> {
    // Map deserialization accepts extra keys and last duplicate values, as the
    // native JSON decoder does. Raw arguments avoid reordering or rounding JSON.
    let fields: BTreeMap<String, Box<RawValue>> = serde_json::from_str(payload).ok()?;
    let name: String = serde_json::from_str(fields.get("name")?.get()).ok()?;
    let arguments = fields.get("arguments")?.get();
    // RawValue already validated one complete JSON value; its leading token
    // determines object shape without reparsing/rounding arbitrary numbers or
    // materializing a second copy of a large argument tree.
    arguments
        .trim_start()
        .starts_with('{')
        .then(|| (name, arguments.to_owned()))
}

impl UnifiedParser for ErgoParser {
    fn input_capabilities(&self) -> UnifiedParserInputCapabilities {
        UnifiedParserInputCapabilities {
            text: false,
            token_ids: false,
        }
    }

    fn has_pending_native_tool_call(&self) -> bool {
        self.has_unterminated_tool_call()
    }

    fn initialize_request(&mut self, init: UnifiedParserInit) -> Result<()> {
        anyhow::ensure!(
            !self.started && !self.ended,
            "Ergo parser must be initialized before generated output"
        );
        anyhow::ensure!(
            init.tool_output_mode == UnifiedToolOutputMode::Native,
            "Ergo requires native CONTROL-framed tools, not guided bare JSON"
        );
        self.mode = match init.starting_state {
            UnifiedParserStartingState::None | UnifiedParserStartingState::Reasoning => {
                Mode::Reasoning
            }
            UnifiedParserStartingState::Response => Mode::Text,
        };
        self.initial_mode = self.mode;
        Ok(())
    }

    fn set_response_framing(&mut self, _framing: ResponseFraming) -> Result<()> {
        // Printable CONTROL spellings are always text here, so a JSON answer
        // already keeps them. Only the timing rule applies.
        anyhow::ensure!(
            !self.started && !self.ended,
            "cannot set the response framing after parsing has started"
        );
        Ok(())
    }

    fn parse_into(&mut self, _delta: &str, _output: &mut UnifiedParserOutput) -> Result<()> {
        anyhow::bail!(
            "Ergo requires token identities; decoded text cannot preserve CONTROL framing"
        )
    }

    fn parse_token_ids_into(
        &mut self,
        _token_ids: &[u32],
        _output: &mut UnifiedParserOutput,
    ) -> Result<()> {
        anyhow::bail!("Ergo requires already-decoded, stop-filtered pieces with token identities")
    }

    fn finish(&mut self) -> Result<UnifiedParserOutput> {
        let mut output = UnifiedParserOutput::default();
        if !self.ended {
            self.finish_payload(&mut output);
            self.ended = true;
        }
        Ok(output)
    }

    fn reset(&mut self) -> String {
        let uncommitted = std::mem::take(&mut self.payload);
        self.mode = self.initial_mode;
        self.next_tool_index = 0;
        self.ended = false;
        self.started = false;
        uncommitted
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unified::{UnifiedEvent, UnifiedParserEvent};

    fn protocol() -> ErgoProtocol {
        ErgoProtocol {
            interaction_open: 7,
            interaction_close: 248,
            reasoning_open: 8,
            reasoning_close: 9,
            tool_call_open: 10,
            tool_call_close: 11,
            eos: 1,
        }
    }

    enum Piece {
        Text(String),
        Control(u32),
    }

    fn text_pieces(text: &str) -> Vec<Piece> {
        text.chars().map(|ch| Piece::Text(ch.to_string())).collect()
    }

    fn feed(parser: &mut ErgoParser, pieces: &[Piece], output: &mut UnifiedParserOutput) {
        for piece in pieces {
            match piece {
                Piece::Text(text) => parser.parse_text_piece_into(text, output).unwrap(),
                Piece::Control(id) => parser.parse_token_piece_into(*id, None, output).unwrap(),
            }
        }
    }

    fn parser(parse_tools: bool) -> ErgoParser {
        let mut parser = ErgoParser::from_decoded_pieces(protocol(), parse_tools).unwrap();
        parser
            .initialize_request(UnifiedParserInit {
                starting_state: UnifiedParserStartingState::Response,
                ..Default::default()
            })
            .unwrap();
        parser
    }

    fn parse(ids: &[Piece], step: usize, parse_tools: bool) -> UnifiedParserOutput {
        let mut parser = parser(parse_tools);
        let mut out = UnifiedParserOutput::default();
        for chunk in ids.chunks(step) {
            feed(&mut parser, chunk, &mut out);
        }
        out.append(&mut parser.finish().unwrap());
        out
    }

    #[test]
    fn all_chunk_sizes_preserve_reasoning_calls_and_text_order() {
        let mut ids = text_pieces("A");
        ids.push(Piece::Control(8));
        ids.extend(text_pieces("B"));
        ids.push(Piece::Control(9));
        ids.extend(text_pieces("C"));
        ids.push(Piece::Control(10));
        ids.extend(text_pieces(
            r#"{"name":"get_weather","arguments":{"city":"Paris","n":9007199254740993}}"#,
        ));
        ids.push(Piece::Control(11));
        ids.extend(text_pieces("D"));
        ids.push(Piece::Control(248));
        ids.extend(text_pieces("ignored"));
        let expected = vec![
            UnifiedEvent::Text { text: "A".into() },
            UnifiedEvent::Reasoning { text: "B".into() },
            UnifiedEvent::Text { text: "C".into() },
            UnifiedEvent::ToolCall {
                name: "get_weather".into(),
                arguments: serde_json::json!({"city":"Paris","n":9007199254740993u64}),
            },
            UnifiedEvent::Text { text: "D".into() },
        ];
        for size in 1..=ids.len() {
            assert_eq!(
                parse(&ids, size, true).assembled(),
                expected,
                "chunk size {size}"
            );
        }
    }

    #[test]
    fn unfinished_tool_call_state_requires_an_open_control_frame() {
        let payload = r#"{"name":"f","arguments":{"value":"cut"#;
        for parse_tools in [false, true] {
            for closed in [false, true] {
                let mut parser = parser(parse_tools);
                let mut output = UnifiedParserOutput::default();
                parser
                    .parse_token_piece_into(10, None, &mut output)
                    .unwrap();
                parser.parse_text_piece_into(payload, &mut output).unwrap();
                assert_eq!(parser.has_unterminated_tool_call(), parse_tools);
                if closed {
                    parser
                        .parse_token_piece_into(11, None, &mut output)
                        .unwrap();
                    assert!(!parser.has_unterminated_tool_call());
                }
                output.append(&mut parser.finish().unwrap());
                assert!(!parser.has_unterminated_tool_call());
                // Inspecting provenance leaves the native EOF fallback intact.
                assert_eq!(
                    output.assembled(),
                    vec![UnifiedEvent::Text {
                        text: payload.into()
                    }]
                );
            }
        }
        for text in [payload.to_owned(), format!("<ctrl3>{payload}")] {
            let mut parser = parser(true);
            let mut output = UnifiedParserOutput::default();
            parser.parse_text_piece_into(&text, &mut output).unwrap();
            assert!(!parser.has_unterminated_tool_call());
            output.append(&mut parser.finish().unwrap());
            assert_eq!(output.assembled(), vec![UnifiedEvent::Text { text }]);
        }
        let mut parser = parser(true);
        let mut output = UnifiedParserOutput::default();
        parser
            .parse_token_piece_into(10, None, &mut output)
            .unwrap();
        assert!(parser.has_unterminated_tool_call());
        parser.reset();
        assert!(!parser.has_unterminated_tool_call());
    }

    #[test]
    fn pending_tool_call_trait_tracks_admitted_frame_lifecycle() {
        for parse_tools in [false, true] {
            let mut parser = ErgoParser::from_decoded_pieces(protocol(), parse_tools).unwrap();
            parser
                .initialize_request(UnifiedParserInit {
                    starting_state: UnifiedParserStartingState::Response,
                    ..Default::default()
                })
                .unwrap();
            let mut output = UnifiedParserOutput::default();
            assert!(!UnifiedParser::has_pending_native_tool_call(&parser));

            parser
                .parse_token_piece_into(10, None, &mut output)
                .unwrap();
            assert_eq!(
                UnifiedParser::has_pending_native_tool_call(&parser),
                parse_tools,
            );
            parser
                .parse_text_piece_into(r#"{"name":"f","arguments":{}}"#, &mut output)
                .unwrap();
            parser
                .parse_token_piece_into(11, None, &mut output)
                .unwrap();
            assert!(!UnifiedParser::has_pending_native_tool_call(&parser));

            parser
                .parse_token_piece_into(10, None, &mut output)
                .unwrap();
            assert_eq!(
                UnifiedParser::has_pending_native_tool_call(&parser),
                parse_tools,
            );
            parser.finish().unwrap();
            assert!(!UnifiedParser::has_pending_native_tool_call(&parser));

            parser.reset();
            parser
                .parse_token_piece_into(10, None, &mut output)
                .unwrap();
            assert_eq!(
                UnifiedParser::has_pending_native_tool_call(&parser),
                parse_tools,
            );
            parser.reset();
            assert!(!UnifiedParser::has_pending_native_tool_call(&parser));
        }
    }

    #[test]
    fn malformed_incomplete_and_disabled_calls_preserve_payload_as_content() {
        for payload in [
            "not json",
            r#"{"name":"f","arguments":null}"#,
            r#"{"name":3,"arguments":{}}"#,
        ] {
            let mut ids = vec![Piece::Control(10)];
            ids.extend(text_pieces(payload));
            ids.push(Piece::Control(11));
            assert_eq!(
                parse(&ids, 1, true).assembled(),
                vec![UnifiedEvent::Text {
                    text: payload.into()
                }]
            );
        }
        let payload = r#"{"name":"f","arguments":{}}"#;
        let mut ids = vec![Piece::Control(10)];
        ids.extend(text_pieces(payload));
        assert_eq!(
            parse(&ids, 1, true).assembled(),
            vec![UnifiedEvent::Text {
                text: payload.into()
            }]
        );
        ids.push(Piece::Control(11));
        assert_eq!(
            parse(&ids, 1, false).assembled(),
            vec![UnifiedEvent::Text {
                text: payload.into()
            }]
        );
    }

    #[test]
    fn literal_markers_and_utf8_are_ordinary_text_at_every_split() {
        let text = "<ctrl3> café � 🦀";
        let ids = text_pieces(text);
        for size in 1..=ids.len() {
            assert_eq!(
                parse(&ids, size, true).assembled(),
                vec![UnifiedEvent::Text { text: text.into() }]
            );
        }
    }

    #[test]
    fn json_answer_keeps_literal_markers_under_either_response_framing() {
        let answer = r#"{"note":"<ctrl9>","more":["<ctrl8>"]}"#;
        let mut ids = vec![Piece::Control(8)];
        ids.extend(text_pieces("Plan."));
        ids.push(Piece::Control(9));
        ids.extend(text_pieces(answer));
        ids.push(Piece::Control(248));
        for framing in [ResponseFraming::Lenient, ResponseFraming::ConstrainedJson] {
            for size in 1..=ids.len() {
                let mut parser = parser(true);
                parser.set_response_framing(framing).unwrap();
                let mut out = UnifiedParserOutput::default();
                for chunk in ids.chunks(size) {
                    feed(&mut parser, chunk, &mut out);
                }
                // Request-scoped: rejected once input was admitted, accepted after reset.
                assert!(parser.set_response_framing(framing).is_err());
                out.append(&mut parser.finish().unwrap());
                assert_eq!(
                    out.assembled(),
                    vec![
                        UnifiedEvent::Reasoning {
                            text: "Plan.".into()
                        },
                        UnifiedEvent::Text {
                            text: answer.into()
                        },
                    ]
                );
                parser.reset();
                parser.set_response_framing(framing).unwrap();
            }
        }
    }

    #[test]
    fn valid_replacement_character_is_emitted_without_waiting_for_eof() {
        let mut parser = parser(true);
        let mut out = UnifiedParserOutput::default();
        parser.parse_text_piece_into("�", &mut out).unwrap();
        assert_eq!(
            out.assembled(),
            vec![UnifiedEvent::Text { text: "�".into() }]
        );
    }

    #[test]
    fn admitted_input_blocks_late_initialization_until_reset() {
        for token_piece in [false, true] {
            let mut parser = parser(true);
            let mut output = UnifiedParserOutput::default();
            if token_piece {
                parser
                    .parse_token_piece_into(35791, Some("b"), &mut output)
                    .unwrap();
            } else {
                parser.parse_text_piece_into("", &mut output).unwrap();
            }
            assert!(
                parser
                    .initialize_request(UnifiedParserInit::default())
                    .is_err()
            );
            parser.reset();
            parser
                .initialize_request(UnifiedParserInit {
                    starting_state: UnifiedParserStartingState::Response,
                    ..Default::default()
                })
                .unwrap();
            let mut fresh_output = UnifiedParserOutput::default();
            parser
                .parse_text_piece_into("fresh 🦀", &mut fresh_output)
                .unwrap();
            fresh_output.append(&mut parser.finish().unwrap());
            assert_eq!(
                fresh_output.assembled(),
                vec![UnifiedEvent::Text {
                    text: "fresh 🦀".into()
                }]
            );
            assert!(
                parser
                    .initialize_request(UnifiedParserInit::default())
                    .is_err()
            );
        }
    }

    #[test]
    fn truncated_reasoning_stays_reasoning_and_reset_is_fresh() {
        let mut parser = parser(true);
        let mut out = UnifiedParserOutput::default();
        parser.parse_token_piece_into(8, None, &mut out).unwrap();
        parser.parse_text_piece_into("thought", &mut out).unwrap();
        out.append(&mut parser.finish().unwrap());
        assert_eq!(
            out.assembled(),
            vec![UnifiedEvent::Reasoning {
                text: "thought".into()
            }]
        );
        assert_eq!(parser.reset(), "");
        out = UnifiedParserOutput::default();
        parser.parse_text_piece_into("answer", &mut out).unwrap();
        assert_eq!(
            out.assembled(),
            vec![UnifiedEvent::Text {
                text: "answer".into()
            }]
        );
    }

    #[test]
    fn call_is_not_emitted_before_close_and_raw_arguments_survive() {
        let mut parser = parser(true);
        let mut out = UnifiedParserOutput::default();
        let raw = r#"{ "z": 1, "a": "<ctrl4>" }"#;
        let payload = format!(r#"{{"name":"f","arguments":{raw}}}"#);
        parser.parse_token_piece_into(10, None, &mut out).unwrap();
        parser.parse_text_piece_into(&payload, &mut out).unwrap();
        assert!(out.is_empty());
        parser.parse_token_piece_into(11, None, &mut out).unwrap();
        assert!(
            matches!(&out.events[..], [UnifiedParserEvent::ToolCall(call)] if call.arguments == raw && call.complete)
        );
    }

    #[test]
    fn admitted_pieces_never_redecode_stop_trimmed_token_ids() {
        let mut parser = ErgoParser::from_decoded_pieces(protocol(), true).unwrap();
        parser
            .initialize_request(UnifiedParserInit {
                starting_state: UnifiedParserStartingState::Response,
                ..Default::default()
            })
            .unwrap();
        let mut out = UnifiedParserOutput::default();
        // The caller's stop filter admitted only 'b' from token 35791='boxes'.
        parser
            .parse_token_piece_into(35791, Some("b"), &mut out)
            .unwrap();
        out.append(&mut parser.finish().unwrap());
        assert_eq!(
            out.assembled(),
            vec![UnifiedEvent::Text { text: "b".into() }]
        );
        assert!(!parser.input_capabilities().text);
    }

    #[test]
    fn boundary_piece_releases_prior_text_before_changing_channel() {
        let mut parser = ErgoParser::from_decoded_pieces(protocol(), true).unwrap();
        let mut out = UnifiedParserOutput::default();
        parser
            .parse_token_piece_into(9, Some("held thought"), &mut out)
            .unwrap();
        parser.parse_text_piece_into("answer", &mut out).unwrap();
        assert_eq!(
            out.assembled(),
            vec![
                UnifiedEvent::Reasoning {
                    text: "held thought".into()
                },
                UnifiedEvent::Text {
                    text: "answer".into()
                },
            ]
        );
    }

    #[test]
    fn generic_text_and_raw_token_inputs_fail_without_consuming_admitted_state() {
        let mut parser = ErgoParser::from_decoded_pieces(protocol(), true).unwrap();
        let mut output = UnifiedParserOutput::default();
        let capabilities = parser.input_capabilities();
        assert!(!capabilities.text && !capabilities.token_ids);
        assert!(parser.parse_into("<ctrl3>", &mut output).is_err());
        for ids in [&[][..], &[10, 11][..]] {
            assert!(parser.parse_token_ids_into(ids, &mut output).is_err());
        }
        assert!(output.is_empty());
        // Rejected representations must not consume the fresh-request lifecycle.
        parser
            .initialize_request(UnifiedParserInit {
                starting_state: UnifiedParserStartingState::Response,
                ..Default::default()
            })
            .unwrap();
        parser
            .parse_text_piece_into("literal <ctrl3>", &mut output)
            .unwrap();
        assert_eq!(
            output.assembled(),
            vec![UnifiedEvent::Text {
                text: "literal <ctrl3>".into()
            }]
        );
        assert!(crate::create_unified_parser_for_family("ergo", &[]).is_err());
        assert_eq!(crate::canonical_unified_family("ergo"), Some("ergo"));
        assert!(crate::is_token_native_unified_family("ergo"));
    }
}
