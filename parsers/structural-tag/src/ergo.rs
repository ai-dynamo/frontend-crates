// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Ergo's native token-triggered grammar, independent of request policy.
//! Callers select tools and resolve schema strictness before constructing it.

use std::collections::BTreeSet;

use anyhow::{Result, ensure};
use serde_json::{Value, json};

use crate::Tool;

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

/// Build the post-reasoning suffix using actual checkpoint CONTROL identities.
/// The worker's native reasoner owns the preceding reasoning boundary.
/// Argument schemas retain their property order unless the caller explicitly
/// opts into [`structural_tag_with_argument_order`].
pub fn structural_tag(
    protocol: &ErgoProtocol,
    all_special_ids: &[u32],
    tools: &[Tool<'_>],
    require_call: bool,
    allow_parallel: bool,
) -> Result<Value> {
    structural_tag_with_argument_order(
        protocol,
        all_special_ids,
        tools,
        require_call,
        allow_parallel,
        false,
    )
}

/// Build with an explicit argument-property ordering policy.
///
/// `any_order` weakens backend JSON Schema validation, including duplicate and
/// required-property checks, and must be an explicit caller opt-in.
pub fn structural_tag_with_argument_order(
    protocol: &ErgoProtocol,
    all_special_ids: &[u32],
    tools: &[Tool<'_>],
    require_call: bool,
    allow_parallel: bool,
    any_order: bool,
) -> Result<Value> {
    protocol.validate()?;
    ensure!(
        !tools.is_empty(),
        "Ergo tool grammar requires selected tools"
    );
    let specials: BTreeSet<_> = all_special_ids.iter().copied().collect();
    for id in [
        protocol.interaction_open,
        protocol.interaction_close,
        protocol.reasoning_open,
        protocol.reasoning_close,
        protocol.tool_call_open,
        protocol.tool_call_close,
        protocol.eos,
    ] {
        ensure!(
            specials.contains(&id),
            "Ergo grammar protocol id {id} is absent from the tokenizer's special ids"
        );
    }
    let exclude_tokens: Vec<_> = specials
        .into_iter()
        .filter(|id| {
            ![
                protocol.tool_call_open,
                protocol.interaction_close,
                protocol.eos,
            ]
            .contains(id)
        })
        .collect();
    let tags: Result<Vec<_>> = tools.iter().map(|tool| {
        let name_json = serde_json::to_string(tool.name)?;
        Ok(json!({
            "type": "tag",
            "begin": {"type": "token", "token": protocol.tool_call_open},
            "content": {
                "type": "sequence",
                "elements": [
                    {"type": "const_string", "value": format!("{{\"name\":{name_json},\"arguments\":")},
                    {
                        "type": "json_schema",
                        "json_schema": tool.parameters,
                        "any_order": any_order,
                        "max_whitespace_cnt": 4,
                    },
                    {"type": "const_string", "value": "}"},
                ],
            },
            "end": {"type": "token", "token": protocol.tool_call_close},
        }))
    }).collect();
    Ok(json!({
        "type": "structural_tag",
        "format": {
            "type": "token_triggered_tags",
            "trigger_tokens": [protocol.tool_call_open],
            "tags": tags?,
            "exclude_tokens": exclude_tokens,
            "at_least_one": require_call,
            "stop_after_first": !allow_parallel,
        },
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ergo_native_grammar_preserves_resolved_schema_and_token_boundaries() {
        let protocol = ErgoProtocol {
            interaction_open: 7,
            interaction_close: 248,
            reasoning_open: 8,
            reasoning_close: 9,
            tool_call_open: 10,
            tool_call_close: 11,
            eos: 1,
        };
        let schema = json!({"type":"object", "properties":{"city":{"const":"Paris"}}});
        let tools = [Tool {
            name: "get_weather",
            parameters: &schema,
        }];
        let ids = [0, 1, 7, 8, 9, 10, 11, 248];
        let tag = structural_tag(&protocol, &ids, &tools, true, false).unwrap();
        assert_eq!(tag["format"]["trigger_tokens"], json!([10]));
        assert_eq!(
            tag["format"]["tags"][0]["begin"],
            json!({"type":"token", "token":10})
        );
        assert_eq!(
            tag["format"]["tags"][0]["content"]["elements"][1]["json_schema"],
            schema
        );
        assert_eq!(tag["format"]["at_least_one"], true);
        assert_eq!(tag["format"]["stop_after_first"], true);
        assert_eq!(
            tag["format"]["tags"][0]["content"]["elements"][1]["any_order"],
            false
        );
        let reordered =
            structural_tag_with_argument_order(&protocol, &ids, &tools, true, false, true).unwrap();
        assert_eq!(
            reordered["format"]["tags"][0]["content"]["elements"][1]["any_order"],
            true
        );
        assert!(structural_tag(&protocol, &[], &tools, true, false).is_err());
        assert!(structural_tag(&protocol, &ids, &[], true, false).is_err());
        assert!(
            ErgoProtocol {
                eos: 10,
                ..protocol
            }
            .validate()
            .is_err()
        );
    }
}
