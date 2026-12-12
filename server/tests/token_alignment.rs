// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use anyhow::Result;
use dynamo_parsers_v2::unified::{
    InvalidGuidedPayloadPolicy, MalformedToolCall, MalformedToolCallPolicy, NativeToolCompletion,
    OrdinaryDecoder, TokenDecoder, ToolCallPolicy, UnifiedEvent, UnifiedParser, UnifiedParserEvent,
    UnifiedParserInit, UnifiedParserOutput, UnifiedToolOutputMode, gemma4, kimi_k3,
};
use dynamo_tokenizers::{StopGate, StopGateDecision, VisibleStop};

const GEMMA: [(u32, &str); 5] = [
    (100, "<|channel>"),
    (101, "<channel|>"),
    (48, "<|tool_call>"),
    (49, "<tool_call|>"),
    (52, "<|\"|>"),
];
const KIMI: [(u32, &str); 4] = [
    (163587, "<|open|>"),
    (163588, "<|close|>"),
    (163589, "<|sep|>"),
    (163586, "<|end_of_msg|>"),
];

// Small ordinary vocabularies with checkpoint control IDs.
#[derive(Default)]
struct Metaspace {
    started: bool,
}

impl OrdinaryDecoder for Metaspace {
    fn push(&mut self, id: u32, text: &mut String) -> Result<()> {
        let piece = match id {
            1 => "▁thought\n",
            2 => "hello",
            3 => "▁world",
            4 => "▁hello",
            5 => "<",
            6 => "|channel>thought\n",
            7 => "channel|>hello",
            8 => "call:run{cmd:",
            9 => "}",
            10 => "▁echo▁hi",
            11 => "!\n",
            12 => "\nmore",
            13 => "<|tool_call>",
            14 => "<tool_call|>",
            15 => "<|\"|>",
            _ => anyhow::bail!("unexpected Gemma ID {id}"),
        };
        let piece = if self.started {
            piece
        } else {
            piece.strip_prefix('▁').unwrap_or(piece)
        };
        self.started = true;
        text.push_str(&piece.replace('▁', " "));
        Ok(())
    }

    fn finish_span(&mut self, _: &mut String) -> Result<()> {
        self.started = false;
        Ok(())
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

impl Family {
    fn decoder(self) -> TokenDecoder {
        match self {
            Self::Gemma4 => TokenDecoder::new(GEMMA, Metaspace::default()),
            Self::KimiK3 => TokenDecoder::byte_bpe(KIMI, |id, bytes| {
                bytes.extend_from_slice(bpe(id));
                Ok(())
            }),
        }
    }

    fn parser(self) -> Box<dyn UnifiedParser> {
        match self {
            Self::Gemma4 => gemma4::with_token_decoder(&[], self.decoder()),
            Self::KimiK3 => kimi_k3::with_token_decoder(self.decoder()),
        }
    }

    fn decode(self, ids: &[u32]) -> Vec<String> {
        let mut decoder = self.decoder();
        ids.iter()
            .map(|&id| {
                let mut text = String::new();
                if let Some(marker) = decoder.step(id, &mut text).unwrap() {
                    text.push_str(marker);
                }
                text
            })
            .collect()
    }
}

fn parse(family: Family, mode: UnifiedToolOutputMode, ids: &[u32]) -> Vec<UnifiedEvent> {
    let mut parser = family.parser();
    assert!(parser.input_capabilities().token_ids);
    parser
        .initialize_request(UnifiedParserInit {
            tool_output_mode: mode,
            invalid_guided_payload: InvalidGuidedPayloadPolicy::RecoverAsText,
            ..Default::default()
        })
        .unwrap();
    let mut out = UnifiedParserOutput::default();
    for id in ids {
        parser.parse_token_ids_into(&[*id], &mut out).unwrap();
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
        let text = family.decode(control).concat();
        assert_eq!(text, family.decode(literal).concat());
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
            let close_id = match family {
                Family::Gemma4 => 49,
                Family::KimiK3 => 163588,
            };
            let raw = [header, &[10, 11, 12, close_id]].concat();
            let decoded = family.decode(&raw);
            let output_ids = raw.clone();
            let start = header.len();
            let mut out = UnifiedParserOutput::default();
            let opened = gate.push(&decoded[..start]);
            parser
                .parse_token_ids_into(&output_ids[opened.token_range], &mut out)
                .unwrap();
            delta(&out, "{\"cmd\":\"");
            let cut = VisibleStop {
                token_idx: start + 1,
                byte_offset: 1,
            };
            let mut visible = String::new();
            for (batch, expected) in [(start..start + 2, "echo hi"), (start + 2..start + 4, "!")] {
                let step = gate.push(&decoded[batch.clone()]);
                let mut released = step.token_range.clone();
                let mut out = UnifiedParserOutput::default();
                match step.decision {
                    StopGateDecision::Continue => {
                        assert_eq!(released, start..start + 1);
                        parser
                            .parse_token_ids_into(&output_ids[released.clone()], &mut out)
                            .unwrap();
                        visible.push_str(&decoded[released].concat());
                    }
                    StopGateDecision::Cut(stop) => {
                        assert_eq!(stop, cut);
                        assert_eq!(released, start + 1..cut.token_idx + 1);
                        let id = output_ids[released.next().unwrap()];
                        parser
                            .parse_token_prefix_into(id, stop.byte_offset, &mut out)
                            .unwrap();
                        visible.push_str(&decoded[stop.token_idx][..stop.byte_offset]);
                    }
                }
                delta(&out, expected);
                println!(
                    "{family:?} {malformed:?} batch={batch:?} {step:?} {:?}",
                    out.events
                );
            }
            assert_eq!(visible, "echo hi!");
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
            parser.reset();
            let mut reused = UnifiedParserOutput::default();
            parser.parse_token_ids_into(&uncut, &mut reused).unwrap();
            reused.append(&mut parser.finish().unwrap());
            assert!(
                matches!(reused.events.last(), Some(UnifiedParserEvent::ToolCall(call)) if call.complete)
            );
            println!(
                "{family:?} {malformed:?} finish={finish} visible={visible:?} raw={output_ids:?}"
            );
        }
    }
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
    let stop = gate.push(family.decode(&[10]));
    assert_eq!(
        stop.decision,
        StopGateDecision::Cut(VisibleStop {
            token_idx: 0,
            byte_offset: 4
        })
    );
    let mut parser = family.parser();
    let mut out = UnifiedParserOutput::default();
    parser.parse_token_prefix_into(10, 4, &mut out).unwrap();
    assert!(parser.parse_token_ids_into(&[49], &mut out).is_err());
    out.append(&mut parser.finish().unwrap());
    assert_eq!(out.events, [UnifiedParserEvent::Text("echo".into())]);
}
