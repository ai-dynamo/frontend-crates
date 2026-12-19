// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use anyhow::Result;
use dynamo_parsers_v2::unified::{
    DecodedPiece, InvalidGuidedPayloadPolicy, MalformedToolCall, MalformedToolCallPolicy,
    NativeToolCompletion, ToolCallPolicy, UnifiedEvent, UnifiedParser, UnifiedParserEvent,
    UnifiedParserInit, UnifiedParserOutput, UnifiedToolOutputMode, gemma4, kimi_k3,
};
use dynamo_tokenizers::{
    AdmittedPiece, DecodeResult, DecodeStream, Encoding, StopGate, StopGateDecision, StopGateStep,
    VisibleStop,
    traits::{Decoder, Encoder, Tokenizer},
};
use std::sync::Arc;

fn metaspace(id: u32) -> &'static str {
    match id {
        1 => "thought\n",
        2 => "hello",
        3 => "▁world",
        4 => "hello",
        5 => "<",
        6 => "|channel>thought\n",
        7 => "channel|>hello",
        8 => "call:run{cmd:",
        9 => "}",
        10 => "echo▁hi",
        11 => "!\n",
        12 => "\nmore",
        13 => "<|tool_call>",
        14 => "<tool_call|>",
        15 => "<|\"|>",
        _ => panic!("unexpected Gemma ID {id}"),
    }
}

fn bpe(id: u32) -> &'static [u8] {
    match id {
        1 => b"think",
        2 => b"\xe4",
        3 => b"\xbd\xa0",
        4 => b"<",
        5 => b"|open|>",
        6 => b"|close|>",
        7 => b"|sep|>",
        8 => b"call tool=\"run\" index=\"1\"",
        9 => b"argument key=\"cmd\" type=\"string\"",
        10 => b"echo hi",
        11 => b"!\n",
        12 => b"\nmore",
        13 => b"argument",
        14 => b"call",
        _ => panic!("unexpected Kimi ID {id}"),
    }
}

#[derive(Clone, Copy, Debug)]
enum Family {
    Gemma4,
    KimiK3,
}

impl Encoder for Family {
    fn encode(&self, _: &str) -> Result<Encoding> {
        unreachable!()
    }
}

impl Decoder for Family {
    fn decode(&self, ids: &[u32], _: bool) -> Result<DecodeResult> {
        Ok(match self {
            Self::Gemma4 => ids
                .iter()
                .map(|&id| metaspace(id))
                .collect::<String>()
                .replace('▁', " ")
                .into(),
            Self::KimiK3 => {
                let bytes = ids
                    .iter()
                    .flat_map(|&id| bpe(id))
                    .copied()
                    .collect::<Vec<_>>();
                String::from_utf8_lossy(&bytes).into_owned().into()
            }
        })
    }
}
impl Tokenizer for Family {}

impl Family {
    fn parser(self) -> Box<dyn UnifiedParser> {
        match self {
            Self::Gemma4 => gemma4::with_decoded_pieces(&[]),
            Self::KimiK3 => kimi_k3::with_decoded_pieces(),
        }
    }

    fn contributions(self, ids: &[u32]) -> impl Iterator<Item = (Option<u32>, String)> {
        let controls = match self {
            Self::Gemma4 => gemma4::CONTROLS,
            Self::KimiK3 => kimi_k3::CONTROLS,
        };
        let mut stream = DecodeStream::new(Arc::new(self), &[], false);
        ids.iter().enumerate().map(move |(i, &id)| {
            if let Some((_, marker)) = controls.iter().find(|(key, _)| *key == id) {
                stream = DecodeStream::new(Arc::new(self), &[], false);
                (Some(id), marker.to_string())
            } else {
                let mut text = stream.step(id).unwrap().unwrap_or_default();
                if ids
                    .get(i + 1)
                    .is_none_or(|next| controls.iter().any(|(key, _)| key == next))
                    && let Some(tail) = stream.finish().unwrap()
                {
                    text.push_str(&tail);
                }
                (None, text)
            }
        })
    }
}

fn feed(
    parser: &mut dyn UnifiedParser,
    step: &StopGateStep,
    out: &mut UnifiedParserOutput,
) -> Result<()> {
    let pieces: Vec<_> = step
        .pieces
        .iter()
        .map(|piece| match piece {
            AdmittedPiece::Control(id) => DecodedPiece::Control(*id),
            AdmittedPiece::Text(text) => DecodedPiece::Text(text),
        })
        .collect();
    parser.parse_decoded_pieces_into(&pieces, out)
}

fn parse(family: Family, mode: UnifiedToolOutputMode, ids: &[u32]) -> Vec<UnifiedEvent> {
    let mut parser = family.parser();
    parser
        .initialize_request(UnifiedParserInit {
            tool_output_mode: mode,
            invalid_guided_payload: InvalidGuidedPayloadPolicy::RecoverAsText,
            ..Default::default()
        })
        .unwrap();
    let mut out = UnifiedParserOutput::default();
    let mut gate = StopGate::new([] as [&str; 0]).unwrap();
    for token in family.contributions(ids) {
        feed(&mut *parser, &gate.push([token]), &mut out).unwrap();
    }
    out.append(&mut parser.finish().unwrap());
    out.assembled()
}

#[test]
fn same_text_different_ids() {
    for (family, control, literal, thought) in [
        (
            Family::Gemma4,
            &[100, 1, 2, 3, 101, 4][..],
            &[5, 6, 2, 3, 5, 7][..],
            "hello world",
        ),
        (
            Family::KimiK3,
            &[163587, 1, 163589, 2, 3, 163588, 1, 163589],
            &[4, 5, 1, 4, 7, 2, 3, 4, 6, 1, 4, 7],
            "你",
        ),
    ] {
        let decoded = |ids: &[u32]| {
            family
                .contributions(ids)
                .map(|(_, text)| text)
                .collect::<String>()
        };
        let text = decoded(control);
        assert_eq!(text, decoded(literal));
        for mode in [
            UnifiedToolOutputMode::Native,
            UnifiedToolOutputMode::GuidedJson { named_tool: None },
        ] {
            let a = parse(family, mode.clone(), control);
            let b = parse(family, mode.clone(), literal);
            println!("{family:?} {mode:?} {text:?} => {a:?} vs {b:?}");
            let mut expected = vec![UnifiedEvent::Reasoning {
                text: thought.into(),
            }];
            if matches!(family, Family::Gemma4) {
                expected.push(UnifiedEvent::Text {
                    text: "hello".into(),
                });
            }
            assert_eq!(a, expected);
            assert_eq!(b, [UnifiedEvent::Text { text: text.clone() }]);
        }
    }
}

fn delta(out: &UnifiedParserOutput, expected: &str) {
    let [UnifiedParserEvent::ToolCall(call)] = out.events.as_slice() else {
        panic!("{out:?}")
    };
    assert_eq!(call.arguments, expected);
    assert!(!call.complete);
}

#[test]
fn kimi_buffered_utf8_and_control_cuts() {
    let family = Family::KimiK3;
    assert_eq!(
        parse(family, UnifiedToolOutputMode::Native, &[2]),
        [UnifiedEvent::Text { text: "�".into() }]
    );
    for (ids, stop, token_idx, byte_offset, expected) in [
        (&[2, 3][..], "你", 1, 0, ""),
        (&[163587][..], "open", 0, 2, "<|"),
    ] {
        let mut parser = family.parser();
        let mut gate = StopGate::new([stop]).unwrap();
        let mut out = UnifiedParserOutput::default();
        for token in family.contributions(ids) {
            feed(&mut *parser, &gate.push([token]), &mut out).unwrap();
        }
        let end = gate.finish();
        assert_eq!(
            end.decision,
            StopGateDecision::Cut(VisibleStop {
                token_idx,
                byte_offset
            })
        );
        feed(&mut *parser, &end, &mut out).unwrap();
        out.append(&mut parser.finish().unwrap());
        let mut visible = UnifiedParserOutput::default();
        visible.push_text(expected);
        assert_eq!(out.events, visible.events);
    }
}

#[test]
fn reject_preserves_uncommitted_input() {
    for (family, ids, stop) in [
        (Family::KimiK3, &[163587, 8][..], None),
        (
            Family::KimiK3,
            &[163587, 8, 163589, 10, 163587, 8, 163589, 163588, 14, 163589],
            None,
        ),
        (Family::Gemma4, &[48], None),
        (
            Family::KimiK3,
            &[
                163587, 8, 163589, 163587, 9, 163589, 10, 163588, 13, 163589, 163588, 14, 163589,
            ],
            Some("<|close|>call<|sep|>"),
        ),
    ] {
        let mut parser = family.parser();
        parser
            .set_tool_call_policy(ToolCallPolicy {
                malformed: MalformedToolCallPolicy::Reject,
                ..Default::default()
            })
            .unwrap();
        let tokens: Vec<_> = family.contributions(ids).collect();
        let raw = tokens
            .iter()
            .map(|(_, text)| text.as_str())
            .collect::<String>();
        let step = StopGate::new(stop).unwrap().push(tokens);
        if stop.is_some() {
            assert!(matches!(step.decision, StopGateDecision::Cut(_)));
        }
        let mut out = UnifiedParserOutput::default();
        let error = feed(&mut *parser, &step, &mut out)
            .and_then(|_| parser.finish())
            .unwrap_err();
        assert!(error.is::<MalformedToolCall>());
        assert!(
            !out.iter()
                .any(|e| matches!(e, UnifiedParserEvent::ToolCall(c) if c.complete))
        );
        assert_eq!(
            parser.reset(),
            stop.and_then(|s| raw.strip_suffix(s)).unwrap_or(&raw)
        );
    }
}

#[test]
fn stop_before_close() {
    for (family, header, close) in [
        (Family::Gemma4, &[48, 8, 52][..], &[52, 9, 49][..]),
        (
            Family::KimiK3,
            &[163587, 8, 163589, 163587, 9, 163589],
            &[163588, 13, 163589, 163588, 14, 163589],
        ),
    ] {
        let uncut = [header, &[10, 11], close].concat();
        assert_eq!(
            parse(family, UnifiedToolOutputMode::Native, &uncut),
            [UnifiedEvent::ToolCall {
                name: "run".into(),
                arguments: serde_json::json!({"cmd":"echo hi!\n"}),
            }]
        );
        let close_id = match family {
            Family::Gemma4 => 49,
            Family::KimiK3 => 163588,
        };
        let raw = [header, &[10, 11, 12, close_id]].concat();
        let start = header.len();
        for malformed in [
            MalformedToolCallPolicy::Drop,
            MalformedToolCallPolicy::Reject,
        ] {
            let mut parser = family.parser();
            parser
                .set_tool_call_policy(ToolCallPolicy {
                    malformed,
                    ..Default::default()
                })
                .unwrap();
            let mut gate = StopGate::new(["\n\n"]).unwrap();
            let output_ids = raw.clone();
            let mut out = UnifiedParserOutput::default();
            let mut decoded = family.contributions(&output_ids);
            let opened = gate.push(decoded.by_ref().take(start));
            feed(&mut *parser, &opened, &mut out).unwrap();
            delta(&out, "{\"cmd\":\"");
            let cut = VisibleStop {
                token_idx: start + 1,
                byte_offset: 1,
            };
            for (range, decision, expected) in [
                (start..start + 1, StopGateDecision::Continue, "echo hi"),
                (start + 1..start + 2, StopGateDecision::Cut(cut), "!"),
            ] {
                let step = gate.push(decoded.by_ref().take(2));
                assert_eq!(step.token_range, range);
                assert_eq!(step.decision, decision);
                let mut out = UnifiedParserOutput::default();
                feed(&mut *parser, &step, &mut out).unwrap();
                delta(&out, expected);
                println!("{family:?} {malformed:?} {step:?} {:?}", out.events);
            }
            assert!(gate.finish().token_range.is_empty());
            assert!(parser.has_pending_native_tool_call());
            let finish = match malformed {
                MalformedToolCallPolicy::Drop => {
                    let tail = parser.finish().unwrap();
                    assert!(
                        tail.events
                            .iter()
                            .all(|e| matches!(e, UnifiedParserEvent::ToolCallAbandoned { .. }))
                    );
                    assert_eq!(
                        parser.native_tool_completion(),
                        Some(NativeToolCompletion::IncompleteCall)
                    );
                    "IncompleteCall"
                }
                MalformedToolCallPolicy::Reject => {
                    assert!(parser.finish().unwrap_err().is::<MalformedToolCall>());
                    "MalformedToolCall"
                }
            };
            assert_eq!(output_ids, raw);
            let recovered = parser.reset();
            if malformed == MalformedToolCallPolicy::Reject {
                assert!(recovered.ends_with("echo hi!"));
            }
            let mut reused = UnifiedParserOutput::default();
            let step = StopGate::new([] as [&str; 0])
                .unwrap()
                .push(family.contributions(&uncut));
            feed(&mut *parser, &step, &mut reused).unwrap();
            reused.append(&mut parser.finish().unwrap());
            assert!(
                matches!(reused.events.last(), Some(UnifiedParserEvent::ToolCall(call)) if call.complete)
            );
            println!("{family:?} {malformed:?} finish={finish} raw={output_ids:?}");
        }
    }
}

#[test]
fn gemma_consecutive_calls() {
    let mut parser = Family::Gemma4.parser();
    for (index, (value, cmd)) in [(10, "echo hi"), (2, "hello")].into_iter().enumerate() {
        let mut out = UnifiedParserOutput::default();
        let mut gate = StopGate::new([] as [&str; 0]).unwrap();
        for token in Family::Gemma4.contributions(&[48, 8, 52, value, 52, 9, 49]) {
            feed(&mut *parser, &gate.push([token]), &mut out).unwrap();
        }
        assert!(out.iter().all(|event| matches!(
            event, UnifiedParserEvent::ToolCall(call) if call.tool_index == index
        )));
        assert_eq!(
            out.assembled(),
            [UnifiedEvent::ToolCall {
                name: "run".into(),
                arguments: serde_json::json!({"cmd": cmd}),
            }]
        );
    }
    assert!(parser.finish().unwrap().is_empty());
}

#[test]
fn gemma_literal_wrapper_and_metaspace_cut() {
    let family = Family::Gemma4;
    let literal = [13, 8, 15, 2, 15, 9, 14];
    assert_eq!(
        parse(family, UnifiedToolOutputMode::Native, &literal),
        [UnifiedEvent::Text {
            text: "<|tool_call>call:run{cmd:<|\"|>hello<|\"|>}<tool_call|>".into()
        }]
    );

    let mut gate = StopGate::new([" hi"]).unwrap();
    let stop = gate.push(family.contributions(&[10]));
    assert_eq!(
        stop.decision,
        StopGateDecision::Cut(VisibleStop {
            token_idx: 0,
            byte_offset: 4
        })
    );
    let mut parser = family.parser();
    let mut out = UnifiedParserOutput::default();
    feed(&mut *parser, &stop, &mut out).unwrap();
    out.append(&mut parser.finish().unwrap());
    assert_eq!(out.events, [UnifiedParserEvent::Text("echo".into())]);
}
