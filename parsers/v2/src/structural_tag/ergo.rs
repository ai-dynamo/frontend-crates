// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Model-bound Ergo CONTROL-ID tool grammar.
//!
//! This deliberately builds token-triggered nodes rather than pretending a
//! printable marker string is a token. The existing structural-tag JSON
//! transport carries this value to the installed native XGrammar compiler.

use std::collections::BTreeSet;

use anyhow::{Result, ensure};
use serde_json::{Value, json};

use super::{StructuralTagContext, StructuralTagSchemaMode, StructuralTagToolChoice};
use crate::unified::ergo::ErgoProtocol;

/// Build the native post-reasoning suffix grammar for one Ergo request.
///
/// The native reasoner owns thinking and activates this suffix after its real
/// reasoning-close ID. Callers must configure that gate from the request's
/// native thinking policy. Auto calls are constrained even when not strict;
/// `strict` controls the argument schema, not whether call names are bounded.
/// `all_special_ids` comes from the same validated tokenizer as `protocol`.
pub fn build_ergo_structural_tag(
    protocol: &ErgoProtocol,
    all_special_ids: &[u32],
    context: &StructuralTagContext<'_>,
) -> Result<Option<Value>> {
    protocol.validate()?;
    if context.tool_choice == StructuralTagToolChoice::None {
        return Ok(None);
    }
    let selected_name = match context.tool_choice {
        StructuralTagToolChoice::Named(name) => Some(name),
        _ => None,
    };
    let selected: Vec<_> = context
        .tools
        .iter()
        .filter(|tool| selected_name.is_none_or(|name| tool.name == name))
        .collect();
    if selected.is_empty() {
        ensure!(
            context.tool_choice == StructuralTagToolChoice::Auto,
            "Ergo required/named tool choice has no matching tool definition"
        );
        return Ok(None);
    }
    ensure!(
        context.structured_output_schema.is_none(),
        "Ergo tools combined with a structured response schema are not supported"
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
    // Between calls only another call or a turn ending can be structural.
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
    let mut tags = Vec::with_capacity(selected.len());
    for tool in selected {
        let strict =
            context.schema_mode == StructuralTagSchemaMode::Strict || tool.strict.unwrap_or(false);
        let empty_schema = tool.parameters.is_null()
            || tool.parameters == Value::Bool(false)
            || tool
                .parameters
                .as_object()
                .is_some_and(|map| map.is_empty());
        let arguments_schema = if strict && !empty_schema {
            tool.parameters.clone()
        } else {
            json!({"type": "object"})
        };
        let name_json = serde_json::to_string(&tool.name)?;
        tags.push(json!({
            "type": "tag",
            "begin": {"type": "token", "token": protocol.tool_call_open},
            "content": {
                "type": "sequence",
                "elements": [
                    {"type": "const_string", "value": format!("{{\"name\":{name_json},\"arguments\":")},
                    {
                        "type": "json_schema",
                        "json_schema": arguments_schema,
                        "any_order": true,
                        "max_whitespace_cnt": 4,
                    },
                    {"type": "const_string", "value": "}"},
                ],
            },
            "end": {"type": "token", "token": protocol.tool_call_close},
        }));
    }
    Ok(Some(json!({
        "type": "structural_tag",
        "format": {
            "type": "token_triggered_tags",
            "trigger_tokens": [protocol.tool_call_open],
            "tags": tags,
            "exclude_tokens": exclude_tokens,
            "at_least_one": context.tool_choice != StructuralTagToolChoice::Auto,
            "stop_after_first": context.parallel_tool_calls == Some(false),
        },
    })))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Tool;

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

    fn tools() -> Vec<Tool> {
        vec![
            Tool {
                name: "get_weather".into(),
                description: None,
                parameters: json!({
                    "type":"object", "properties":{"city":{"type":"string","enum":["Paris","Tokyo"]}},
                    "required":["city"], "additionalProperties":false,
                }),
                strict: Some(true),
            },
            Tool {
                name: "other".into(),
                description: None,
                parameters: json!({"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]}),
                strict: Some(false),
            },
        ]
    }

    fn context<'a>(
        tools: &'a [Tool],
        choice: StructuralTagToolChoice<'a>,
    ) -> StructuralTagContext<'a> {
        StructuralTagContext {
            tool_choice: choice,
            tools,
            parallel_tool_calls: None,
            schema_mode: StructuralTagSchemaMode::Auto,
            structured_output_schema: None,
            starts_in_reasoning: true,
        }
    }

    #[test]
    fn auto_uses_true_ids_and_original_strict_schema() {
        let tools = tools();
        let tag = build_ergo_structural_tag(
            &protocol(),
            &[0, 1, 2, 3, 7, 8, 9, 10, 11, 248],
            &context(&tools, StructuralTagToolChoice::Auto),
        )
        .unwrap()
        .unwrap();
        let format = &tag["format"];
        assert_eq!(format["type"], "token_triggered_tags");
        assert_eq!(format["trigger_tokens"], json!([10]));
        assert_eq!(format["exclude_tokens"], json!([0, 2, 3, 7, 8, 9, 11]));
        assert_eq!(format["at_least_one"], false);
        assert_eq!(format["stop_after_first"], false);
        assert_eq!(
            format["tags"][0]["begin"],
            json!({"type":"token","token":10})
        );
        assert_eq!(format["tags"][0]["end"], json!({"type":"token","token":11}));
        assert_eq!(
            format["tags"][0]["content"]["elements"][0]["value"],
            r#"{"name":"get_weather","arguments":"#
        );
        assert_eq!(
            format["tags"][0]["content"]["elements"][1]["json_schema"],
            tools[0].parameters
        );
        assert_eq!(
            format["tags"][1]["content"]["elements"][1]["json_schema"],
            json!({"type":"object"})
        );
        assert_eq!(
            format["tags"][0]["content"]["elements"][1]["any_order"],
            true
        );
        assert_eq!(
            format["tags"][0]["content"]["elements"][1]["max_whitespace_cnt"],
            4
        );
    }

    #[test]
    fn named_required_none_and_parallel_policy_match_native() {
        let tools = tools();
        let specials = [1, 7, 8, 9, 10, 11, 248];
        let mut named = context(&tools, StructuralTagToolChoice::Named("other"));
        named.parallel_tool_calls = Some(false);
        named.schema_mode = StructuralTagSchemaMode::Strict;
        let tag = build_ergo_structural_tag(&protocol(), &specials, &named)
            .unwrap()
            .unwrap();
        assert_eq!(tag["format"]["tags"].as_array().unwrap().len(), 1);
        assert_eq!(tag["format"]["at_least_one"], true);
        assert_eq!(tag["format"]["stop_after_first"], true);
        assert_eq!(
            tag["format"]["tags"][0]["content"]["elements"][1]["json_schema"],
            tools[1].parameters
        );
        let required = context(&tools, StructuralTagToolChoice::Required);
        assert_eq!(
            build_ergo_structural_tag(&protocol(), &specials, &required)
                .unwrap()
                .unwrap()["format"]["at_least_one"],
            true
        );
        assert!(
            build_ergo_structural_tag(
                &protocol(),
                &specials,
                &context(&tools, StructuralTagToolChoice::None)
            )
            .unwrap()
            .is_none()
        );
        assert!(
            build_ergo_structural_tag(
                &protocol(),
                &specials,
                &context(&tools, StructuralTagToolChoice::Named("absent"))
            )
            .is_err()
        );
    }

    #[test]
    fn empty_auto_is_unconstrained_and_incompatible_composition_is_explicit() {
        let tools = tools();
        let specials = [1, 7, 8, 9, 10, 11, 248];
        assert!(
            build_ergo_structural_tag(
                &protocol(),
                &specials,
                &context(&[], StructuralTagToolChoice::Auto)
            )
            .unwrap()
            .is_none()
        );
        let schema = json!({"type":"object"});
        let mut ctx = context(&tools, StructuralTagToolChoice::Auto);
        ctx.structured_output_schema = Some(&schema);
        assert!(build_ergo_structural_tag(&protocol(), &specials, &ctx).is_err());
        assert!(
            build_ergo_structural_tag(
                &protocol(),
                &[],
                &context(&tools, StructuralTagToolChoice::Auto)
            )
            .is_err()
        );
    }
}
