// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Ergo's single token-native state machine for reasoning, text and tool calls.
//!
//! CONTROL pieces disappear when decoded. Their printable spellings are ordinary
//! user text, so this parser never scans text for markers. Serving integrations
//! with an authoritative decoder/stop filter should use
//! [`ErgoParser::parse_token_piece_into`]: it consumes the admitted bytes exactly
//! once, including intra-token stop trimming. Raw-ID users can supply a model
//! decoder with [`ErgoParser::with_decoder`]. Do not feed both representations.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde_json::value::RawValue;

use super::{
    UnifiedParser, UnifiedParserInit, UnifiedParserInputCapabilities, UnifiedParserOutput,
    UnifiedParserStartingState, UnifiedToolOutputMode,
};
use crate::tool_calling::traits::{Result, ToolCallDelta};

/// The protocol discovered and validated against one checkpoint's CONTROL pieces.
/// No token IDs are hardcoded: even a renamed checkpoint uses its own vocabulary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ErgoProtocol {
    pub interaction_open: u32,
    pub interaction_close: u32,
    pub reasoning_open: u32,
    pub reasoning_close: u32,
    pub tool_call_open: u32,
    pub tool_call_close: u32,
    pub eos: u32,
}

impl ErgoProtocol {
    pub fn validate(&self) -> Result<()> {
        let ids = [
            self.interaction_open,
            self.interaction_close,
            self.reasoning_open,
            self.reasoning_close,
            self.tool_call_open,
            self.tool_call_close,
            self.eos,
        ];
        anyhow::ensure!(
            ids.into_iter().collect::<BTreeSet<_>>().len() == ids.len(),
            "Ergo protocol requires distinct CONTROL and EOS ids"
        );
        Ok(())
    }

    pub fn is_boundary(&self, id: u32) -> bool {
        [
            self.interaction_open,
            self.interaction_close,
            self.reasoning_open,
            self.reasoning_close,
            self.tool_call_open,
            self.tool_call_close,
            self.eos,
        ]
        .contains(&id)
    }
}

type DecodeFn = dyn Fn(&[u32]) -> Result<String> + Send + Sync;
type ByteValueFn = dyn Fn(u32) -> Option<u8> + Send + Sync;

/// Stateless model-owned decoding callbacks for the optional raw-ID interface.
///
/// `byte_value` must identify SentencePiece BYTE pieces, not literal U+FFFD. This
/// lets the parser wait for truly incomplete UTF-8 without delaying a valid
/// replacement character merely because its decoded spelling is U+FFFD.
#[derive(Clone)]
pub struct ErgoDecoder {
    decode: Arc<DecodeFn>,
    byte_value: Arc<ByteValueFn>,
}

impl ErgoDecoder {
    pub fn new<D, B>(decode: D, byte_value: B) -> Self
    where
        D: Fn(&[u32]) -> Result<String> + Send + Sync + 'static,
        B: Fn(u32) -> Option<u8> + Send + Sync + 'static,
    {
        Self {
            decode: Arc::new(decode),
            byte_value: Arc::new(byte_value),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Text,
    Reasoning,
    Call,
}

/// One choice's complete Ergo parser. It emits calls only after their close ID.
pub struct ErgoParser {
    protocol: ErgoProtocol,
    decoder: Option<ErgoDecoder>,
    mode: Mode,
    initial_mode: Mode,
    parse_tool_calls: bool,
    payload: String,
    next_tool_index: usize,
    ended: bool,
    // Keep bounded preceding token context to retain SentencePiece word spaces.
    decode_context: Vec<u32>,
    pending_ids: Vec<u32>,
    pending_bytes: Vec<u8>,
    input_mode: Option<InputMode>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InputMode {
    Raw,
    Admitted,
}

impl ErgoParser {
    /// Use already decoded/stop-filtered pieces. Raw token chunks fail explicitly.
    pub fn from_decoded_pieces(protocol: ErgoProtocol, parse_tool_calls: bool) -> Result<Self> {
        protocol.validate()?;
        Ok(Self {
            protocol,
            decoder: None,
            mode: Mode::Reasoning,
            initial_mode: Mode::Reasoning,
            parse_tool_calls,
            payload: String::new(),
            next_tool_index: 0,
            ended: false,
            decode_context: Vec::new(),
            pending_ids: Vec::new(),
            pending_bytes: Vec::new(),
            input_mode: None,
        })
    }

    /// Decode raw IDs with this model's callbacks. This does not implement
    /// request stop strings. Serving callers that already filtered/trimmed text
    /// should use [`Self::from_decoded_pieces`] so removed bytes cannot return.
    pub fn with_decoder(
        protocol: ErgoProtocol,
        decoder: ErgoDecoder,
        parse_tool_calls: bool,
    ) -> Result<Self> {
        let mut parser = Self::from_decoded_pieces(protocol, parse_tool_calls)?;
        parser.decoder = Some(decoder);
        Ok(parser)
    }

    fn select_input(&mut self, mode: InputMode) -> Result<()> {
        anyhow::ensure!(
            self.input_mode.is_none_or(|previous| previous == mode),
            "Ergo raw token input cannot be mixed with already-decoded pieces"
        );
        self.input_mode = Some(mode);
        Ok(())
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
        self.select_input(InputMode::Admitted)?;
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
        self.select_input(InputMode::Admitted)?;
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

    fn flush_decode(&mut self, output: &mut UnifiedParserOutput) -> Result<()> {
        if !self.pending_ids.is_empty() {
            let decoder = self.decoder.as_ref().expect("raw input requires decoder");
            let before = (decoder.decode)(&self.decode_context)?;
            let mut ids = self.decode_context.clone();
            ids.extend_from_slice(&self.pending_ids);
            let decoded = (decoder.decode)(&ids)?;
            let text = decoded.strip_prefix(&before).ok_or_else(|| {
                anyhow::anyhow!("Ergo incremental decoder changed already-emitted text")
            })?;
            let text = text.to_owned();
            self.decode_context = ids[ids.len().saturating_sub(5)..].to_vec();
            self.pending_ids.clear();
            self.pending_bytes.clear();
            self.route_text(&text, output);
        }
        Ok(())
    }

    fn push_raw(&mut self, id: u32, output: &mut UnifiedParserOutput) -> Result<()> {
        if self.protocol.is_boundary(id) {
            self.flush_decode(output)?;
            self.decode_context.clear();
            return self.advance_boundary(id, output);
        }
        let byte_value = self
            .decoder
            .as_ref()
            .expect("raw input requires decoder")
            .byte_value
            .as_ref()(id);
        self.pending_ids.push(id);
        if let Some(byte) = byte_value {
            self.pending_bytes.push(byte);
            // Only a genuinely incomplete byte sequence is held. Literal U+FFFD
            // is a non-BYTE piece (or a complete three-byte sequence).
            if incomplete_utf8_suffix(&self.pending_bytes) {
                return Ok(());
            }
        }
        self.flush_decode(output)
    }
}

fn incomplete_utf8_suffix(mut bytes: &[u8]) -> bool {
    loop {
        match std::str::from_utf8(bytes) {
            Ok(_) => return false,
            Err(error) => match error.error_len() {
                None => return true,
                // An invalid prefix does not make a following, incomplete byte
                // sequence complete. Withhold that suffix until it is resolved.
                Some(len) => bytes = &bytes[error.valid_up_to() + len..],
            },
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
            token_ids: self.decoder.is_some(),
        }
    }

    fn initialize_request(&mut self, init: UnifiedParserInit) -> Result<()> {
        anyhow::ensure!(
            self.input_mode.is_none() && !self.ended,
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

    fn parse_into(&mut self, _delta: &str, _output: &mut UnifiedParserOutput) -> Result<()> {
        anyhow::bail!(
            "Ergo requires token identities; decoded text cannot preserve CONTROL framing"
        )
    }

    fn parse_token_ids_into(
        &mut self,
        token_ids: &[u32],
        output: &mut UnifiedParserOutput,
    ) -> Result<()> {
        anyhow::ensure!(
            self.decoder.is_some(),
            "Ergo raw input requires a model decoder"
        );
        self.select_input(InputMode::Raw)?;
        for &id in token_ids {
            if self.ended {
                break;
            }
            self.push_raw(id, output)?;
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<UnifiedParserOutput> {
        let mut output = UnifiedParserOutput::default();
        if !self.ended {
            if self.decoder.is_some() && self.input_mode == Some(InputMode::Raw) {
                self.flush_decode(&mut output)?;
                self.decode_context.clear();
            }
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
        self.decode_context.clear();
        self.pending_ids.clear();
        self.pending_bytes.clear();
        self.input_mode = None;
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

    fn decoder() -> ErgoDecoder {
        ErgoDecoder::new(
            |ids| {
                let bytes: Vec<u8> = ids
                    .iter()
                    .filter_map(|id| match id {
                        1000..=1255 => Some((id - 1000) as u8),
                        _ => None,
                    })
                    .collect();
                Ok(String::from_utf8_lossy(&bytes).into_owned())
            },
            |id| (1000..=1255).contains(&id).then(|| (id - 1000) as u8),
        )
    }

    fn encode(text: &str) -> Vec<u32> {
        text.as_bytes()
            .iter()
            .map(|b| 1000 + u32::from(*b))
            .collect()
    }

    fn parser(parse_tools: bool) -> ErgoParser {
        let mut parser = ErgoParser::with_decoder(protocol(), decoder(), parse_tools).unwrap();
        parser
            .initialize_request(UnifiedParserInit {
                starting_state: UnifiedParserStartingState::Response,
                ..Default::default()
            })
            .unwrap();
        parser
    }

    fn parse(ids: &[u32], step: usize, parse_tools: bool) -> UnifiedParserOutput {
        let mut parser = parser(parse_tools);
        let mut out = UnifiedParserOutput::default();
        for chunk in ids.chunks(step) {
            parser.parse_token_ids_into(chunk, &mut out).unwrap();
        }
        out.append(&mut parser.finish().unwrap());
        out
    }

    #[test]
    fn all_chunk_sizes_preserve_reasoning_calls_and_text_order() {
        let mut ids = encode("A");
        ids.push(8);
        ids.extend(encode("B"));
        ids.push(9);
        ids.extend(encode("C"));
        ids.push(10);
        ids.extend(encode(
            r#"{"name":"get_weather","arguments":{"city":"Paris","n":9007199254740993}}"#,
        ));
        ids.push(11);
        ids.extend(encode("D"));
        ids.push(248);
        ids.extend(encode("ignored"));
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
                parser.parse_token_ids_into(&[10], &mut output).unwrap();
                parser
                    .parse_token_ids_into(&encode(payload), &mut output)
                    .unwrap();
                assert_eq!(parser.has_unterminated_tool_call(), parse_tools);
                if closed {
                    parser.parse_token_ids_into(&[11], &mut output).unwrap();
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
            parser
                .parse_token_ids_into(&encode(&text), &mut output)
                .unwrap();
            assert!(!parser.has_unterminated_tool_call());
            output.append(&mut parser.finish().unwrap());
            assert_eq!(output.assembled(), vec![UnifiedEvent::Text { text }]);
        }
        let mut parser = parser(true);
        let mut output = UnifiedParserOutput::default();
        parser.parse_token_ids_into(&[10], &mut output).unwrap();
        assert!(parser.has_unterminated_tool_call());
        parser.reset();
        assert!(!parser.has_unterminated_tool_call());
    }

    #[test]
    fn malformed_incomplete_and_disabled_calls_preserve_payload_as_content() {
        for payload in [
            "not json",
            r#"{"name":"f","arguments":null}"#,
            r#"{"name":3,"arguments":{}}"#,
        ] {
            let mut ids = vec![10];
            ids.extend(encode(payload));
            ids.push(11);
            assert_eq!(
                parse(&ids, 1, true).assembled(),
                vec![UnifiedEvent::Text {
                    text: payload.into()
                }]
            );
        }
        let payload = r#"{"name":"f","arguments":{}}"#;
        let mut ids = vec![10];
        ids.extend(encode(payload));
        assert_eq!(
            parse(&ids, 1, true).assembled(),
            vec![UnifiedEvent::Text {
                text: payload.into()
            }]
        );
        ids.push(11);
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
        let ids = encode(text);
        for size in 1..=ids.len() {
            assert_eq!(
                parse(&ids, size, true).assembled(),
                vec![UnifiedEvent::Text { text: text.into() }]
            );
        }
    }

    #[test]
    fn valid_replacement_character_is_emitted_without_waiting_for_eof() {
        let mut parser = parser(true);
        let mut out = UnifiedParserOutput::default();
        parser.parse_token_ids_into(&encode("�"), &mut out).unwrap();
        assert_eq!(
            out.assembled(),
            vec![UnifiedEvent::Text { text: "�".into() }]
        );
    }

    #[test]
    fn invalid_bytes_before_an_incomplete_character_do_not_force_early_replacement() {
        // The first partial sequence becomes invalid when a new sequence opens;
        // the latter must still wait for its continuation bytes.
        let ids = [0xe2, 0x82, 0xe2, 0x82, 0xac].map(|byte| 1000 + byte);
        for size in 1..=ids.len() {
            assert_eq!(
                parse(&ids, size, true).assembled(),
                vec![UnifiedEvent::Text {
                    text: "�€".into()
                }],
            );
        }
    }

    #[test]
    fn truncated_reasoning_stays_reasoning_and_reset_is_fresh() {
        let mut parser = parser(true);
        let mut out = UnifiedParserOutput::default();
        parser.parse_token_ids_into(&[8], &mut out).unwrap();
        parser
            .parse_token_ids_into(&encode("thought"), &mut out)
            .unwrap();
        out.append(&mut parser.finish().unwrap());
        assert_eq!(
            out.assembled(),
            vec![UnifiedEvent::Reasoning {
                text: "thought".into()
            }]
        );
        assert_eq!(parser.reset(), "");
        out = UnifiedParserOutput::default();
        parser
            .parse_token_ids_into(&encode("answer"), &mut out)
            .unwrap();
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
        parser.parse_token_ids_into(&[10], &mut out).unwrap();
        parser
            .parse_token_ids_into(&encode(&payload), &mut out)
            .unwrap();
        assert!(out.is_empty());
        parser.parse_token_ids_into(&[11], &mut out).unwrap();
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
    fn representation_mixing_and_plain_text_input_fail_explicitly() {
        let mut parser = parser(true);
        let mut out = UnifiedParserOutput::default();
        assert!(parser.parse_into("<ctrl3>", &mut out).is_err());
        parser.parse_token_ids_into(&encode("a"), &mut out).unwrap();
        assert!(parser.parse_text_piece_into("b", &mut out).is_err());
        assert!(crate::create_unified_parser_for_family("ergo", &[]).is_err());
        assert_eq!(crate::canonical_unified_family("ergo"), Some("ergo"));
        assert!(crate::is_token_native_unified_family("ergo"));
    }
}
