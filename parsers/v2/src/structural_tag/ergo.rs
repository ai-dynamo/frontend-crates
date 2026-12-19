// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Model-bound Ergo CONTROL-ID tool grammar.
//!
//! This deliberately builds token-triggered nodes rather than pretending a
//! printable marker string is a token. The existing structural-tag JSON
//! transport carries this value to the installed native XGrammar compiler.

use anyhow::{Result, ensure};
use serde_json::{Value, json};

use super::policy::{
    ResolvedToolCalling, ToolCallingMode, declared_tool_schema, resolve_tool_calling,
};
use super::{StructuralTagContext, StructuralTagOptions, StructuralTagSchemaMode};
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
    build_ergo_structural_tag_with_options(
        protocol,
        all_special_ids,
        context,
        &StructuralTagOptions::default(),
    )
}

/// Build Ergo's native suffix with the shared argument-ordering option.
///
/// Other options do not change this model-bound suffix: the worker's native
/// reasoner owns its reasoning boundary and CONTROL exclusions are required.
pub fn build_ergo_structural_tag_with_options(
    protocol: &ErgoProtocol,
    all_special_ids: &[u32],
    context: &StructuralTagContext<'_>,
    options: &StructuralTagOptions,
) -> Result<Option<Value>> {
    protocol.validate()?;
    let policy = match resolve_tool_calling(context)? {
        ResolvedToolCalling::Disabled => return Ok(None),
        ResolvedToolCalling::Enabled(policy) => policy,
    };
    if policy.tools.is_empty() {
        return Ok(None);
    }
    ensure!(
        context.structured_output_schema.is_none(),
        "Ergo tools combined with a structured response schema are not supported"
    );
    // Resolve request policy here; the shared native grammar owns only the
    // model wire format, following the Kimi builders' layering.
    let schemas: Vec<_> = policy
        .tools
        .iter()
        .map(|tool| {
            let strict = policy.schema_mode == StructuralTagSchemaMode::Strict
                || tool.strict.unwrap_or(false);
            let empty_schema = tool.parameters.is_null()
                || tool.parameters == Value::Bool(false)
                || tool
                    .parameters
                    .as_object()
                    .is_some_and(|map| map.is_empty());
            if strict && !empty_schema {
                // The native builder validates finite values before giving
                // local references the backend's literal pointer spelling.
                declared_tool_schema(tool, policy.schema_mode)
            } else {
                json!({"type": "object"})
            }
        })
        .collect();
    let tools: Vec<_> = policy
        .tools
        .iter()
        .zip(&schemas)
        .map(|(tool, parameters)| dynamo_structural_tag::Tool {
            name: &tool.name,
            parameters,
        })
        .collect();
    dynamo_structural_tag::ergo::structural_tag_with_argument_order(
        protocol,
        all_special_ids,
        &tools,
        policy.mode != ToolCallingMode::Auto,
        !policy.stop_after_first(),
        options.tool_arguments_any_order,
    )
    .map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Tool;
    use crate::structural_tag::StructuralTagToolChoice;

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
            false
        );
        assert_eq!(
            format["tags"][0]["content"]["elements"][1]["max_whitespace_cnt"],
            4
        );
    }

    #[test]
    fn named_required_none_and_parallel_policy() {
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

    #[test]
    fn named_choice_stops_after_one_call_for_every_parallel_setting() {
        let tools = tools();
        let specials = [1, 7, 8, 9, 10, 11, 248];
        for parallel in [None, Some(true), Some(false)] {
            let mut named = context(&tools, StructuralTagToolChoice::Named("get_weather"));
            named.parallel_tool_calls = parallel;
            let tag = build_ergo_structural_tag(&protocol(), &specials, &named)
                .unwrap()
                .unwrap();
            assert_eq!(tag["format"]["at_least_one"], true);
            assert_eq!(
                tag["format"]["stop_after_first"], true,
                "a named choice permits exactly one call, parallel={parallel:?}"
            );
            assert_eq!(tag["format"]["tags"].as_array().unwrap().len(), 1);
        }
    }

    #[test]
    fn strict_local_refs_are_canonicalized_without_changing_the_tool_schema() {
        let mut tools = [Tool {
            name: "get_weather".into(),
            description: None,
            parameters: json!({
                "type": "object",
                "properties": {"city": {"$ref": "#/$defs/registry~1Model~0v1%20name"}},
                "required": ["city"],
                "additionalProperties": false,
                "$defs": {"registry/Model~v1 name": {"const": "Paris"}},
            }),
            strict: Some(true),
        }];
        let original = tools[0].parameters.clone();
        for (strict, schema_mode) in [
            (Some(true), StructuralTagSchemaMode::Auto),
            (Some(false), StructuralTagSchemaMode::Strict),
        ] {
            tools[0].strict = strict;
            let mut ctx = context(&tools, StructuralTagToolChoice::Auto);
            ctx.schema_mode = schema_mode;
            let tag = build_ergo_structural_tag(&protocol(), &[1, 7, 8, 9, 10, 11, 248], &ctx)
                .unwrap()
                .unwrap();
            let schema = &tag["format"]["tags"][0]["content"]["elements"][1]["json_schema"];
            assert_eq!(
                schema["properties"]["city"]["$ref"],
                "#/$defs/registry_Model_v1_name"
            );
            assert_eq!(
                schema["$defs"]["registry_Model_v1_name"],
                json!({"const": "Paris"})
            );
            assert_eq!(tools[0].parameters, original);
        }
    }

    #[test]
    fn strict_grammar_retains_default_property_validation() {
        let tools = tools();
        let tag = build_ergo_structural_tag(
            &protocol(),
            &[1, 7, 8, 9, 10, 11, 248],
            &context(&tools, StructuralTagToolChoice::Auto),
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            tag["format"]["tags"][0]["content"]["elements"][1]["any_order"], false,
            "reordered arguments weaken validation and require an explicit opt-in"
        );
    }

    #[test]
    fn auto_and_required_preserve_parallel_call_policy() {
        let tools = tools();
        let specials = [1, 7, 8, 9, 10, 11, 248];
        for choice in [
            StructuralTagToolChoice::Auto,
            StructuralTagToolChoice::Required,
        ] {
            for parallel in [None, Some(true), Some(false)] {
                let mut ctx = context(&tools, choice);
                ctx.parallel_tool_calls = parallel;
                let tag = build_ergo_structural_tag(&protocol(), &specials, &ctx)
                    .unwrap()
                    .unwrap();
                assert_eq!(
                    tag["format"]["at_least_one"],
                    choice == StructuralTagToolChoice::Required
                );
                assert_eq!(tag["format"]["stop_after_first"], parallel == Some(false));
            }
        }
    }

    #[test]
    fn argument_reordering_requires_explicit_opt_in() {
        let tools = tools();
        for any_order in [false, true] {
            let options = StructuralTagOptions {
                tool_arguments_any_order: any_order,
                ..Default::default()
            };
            let tag = build_ergo_structural_tag_with_options(
                &protocol(),
                &[1, 7, 8, 9, 10, 11, 248],
                &context(&tools, StructuralTagToolChoice::Auto),
                &options,
            )
            .unwrap()
            .unwrap();
            for tool in tag["format"]["tags"].as_array().unwrap() {
                assert_eq!(tool["content"]["elements"][1]["any_order"], any_order);
            }
        }
    }

    #[test]
    fn unsafe_root_union_is_checked_only_for_enforced_selected_tools() {
        let mut tools = tools();
        tools[1].parameters = json!({"type":"object", "oneOf":[
            {"type":"object", "properties":{"city":{"type":"string"}}, "required":["city"]},
            {"type":"object", "properties":{"city":{"const":"Paris"}}, "required":["city"]}
        ]});
        let original = tools[1].parameters.clone();
        let specials = [1, 7, 8, 9, 10, 11, 248];
        let auto = context(&tools, StructuralTagToolChoice::Auto);
        let tag = build_ergo_structural_tag(&protocol(), &specials, &auto)
            .unwrap()
            .unwrap();
        assert_eq!(
            tag["format"]["tags"][1]["content"]["elements"][1]["json_schema"],
            json!({"type":"object"}),
            "a nonstrict tool retains its generic object fallback"
        );

        let mut enforced = context(&tools, StructuralTagToolChoice::Auto);
        enforced.schema_mode = StructuralTagSchemaMode::Strict;
        assert!(build_ergo_structural_tag(&protocol(), &specials, &enforced).is_err());

        tools[1].strict = Some(true);
        assert!(
            build_ergo_structural_tag(
                &protocol(),
                &specials,
                &context(&tools, StructuralTagToolChoice::Auto)
            )
            .is_err()
        );
        let named = build_ergo_structural_tag(
            &protocol(),
            &specials,
            &context(&tools, StructuralTagToolChoice::Named("get_weather")),
        )
        .unwrap()
        .unwrap();
        assert_eq!(named["format"]["tags"].as_array().unwrap().len(), 1);
        assert_eq!(
            tools[1].parameters, original,
            "tool selection and validation leave the caller's schema intact"
        );
    }

    #[test]
    fn empty_and_nonstrict_schemas_keep_the_native_object_fallback() {
        let schemas = [
            (Value::Null, Some(true)),
            (Value::Bool(false), Some(true)),
            (json!({}), Some(true)),
            (json!({"type": "object", "required": ["city"]}), Some(false)),
        ];
        for (parameters, strict) in schemas {
            let tools = [Tool {
                name: "get_weather".into(),
                description: None,
                parameters,
                strict,
            }];
            let tag = build_ergo_structural_tag(
                &protocol(),
                &[1, 7, 8, 9, 10, 11, 248],
                &context(&tools, StructuralTagToolChoice::Auto),
            )
            .unwrap()
            .unwrap();
            assert_eq!(
                tag["format"]["tags"][0]["content"]["elements"][1]["json_schema"],
                json!({"type": "object"})
            );
        }
    }
}
