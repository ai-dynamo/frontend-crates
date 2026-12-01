// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Model-bound token fixtures cannot pass through the context-free text corpus.
use dynamo_parsers_v2::{
    UnifiedEvent, UnifiedParser, UnifiedParserInit, UnifiedParserOutput,
    UnifiedParserStartingState, assemble,
    unified::ergo::{ErgoParser, ErgoProtocol},
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Protocol {
    interaction_open: u32,
    interaction_close: u32,
    reasoning_open: u32,
    reasoning_close: u32,
    tool_call_open: u32,
    tool_call_close: u32,
    eos: u32,
}
#[derive(Deserialize)]
struct Fixture {
    family: String,
    protocol: Protocol,
    cases: Vec<Case>,
}
#[derive(Deserialize)]
struct Case {
    id: String,
    parse_tools: bool,
    pieces: Vec<(u32, Option<String>)>,
    golden: Vec<UnifiedEvent>,
    events_before_finish: Option<usize>,
}

#[test]
fn model_bound_ergo_admitted_piece_contract() {
    let fixture: Fixture =
        serde_json::from_str(include_str!("../fixtures-token-context/ergo.json")).unwrap();
    assert_eq!(fixture.family, "ergo");
    let p = fixture.protocol;
    let protocol = ErgoProtocol {
        interaction_open: p.interaction_open,
        interaction_close: p.interaction_close,
        reasoning_open: p.reasoning_open,
        reasoning_close: p.reasoning_close,
        tool_call_open: p.tool_call_open,
        tool_call_close: p.tool_call_close,
        eos: p.eos,
    };
    for case in fixture.cases {
        let mut parser = ErgoParser::from_decoded_pieces(protocol, case.parse_tools).unwrap();
        parser
            .initialize_request(UnifiedParserInit {
                starting_state: UnifiedParserStartingState::Response,
                ..Default::default()
            })
            .unwrap();
        let mut output = UnifiedParserOutput::default();
        for (id, text) in case.pieces {
            parser
                .parse_token_piece_into(id, text.as_deref(), &mut output)
                .unwrap();
        }
        if let Some(count) = case.events_before_finish {
            assert_eq!(output.events.len(), count, "{}", case.id);
        }
        output.events.extend(parser.finish().unwrap().events);
        assert_eq!(assemble(&output.events), case.golden, "{}", case.id);
    }
}
