// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Ergo's native token-triggered grammar, independent of request policy.
//! Callers select tools and resolve schema strictness before constructing it.

use std::collections::BTreeSet;

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

use crate::schema::{canonicalize_local_refs, local_validator};
use crate::{Tool, open_arrays_without_items};

const MAX_FINITE_ARGUMENT_VALUES: usize = 256;

/// XGrammar 0.2.8 gives `enum`/`const` precedence over sibling constraints.
/// Lower finite roots only after validating their values against the complete
/// original schema. In particular, `type: object` must not admit a scalar enum
/// member that the token-native parser would return as ordinary response text.
fn object_argument_schema(schema: &Value) -> Result<Value> {
    if schema.get("enum").is_some() || schema.get("const").is_some() {
        ensure!(
            schema
                .get("enum")
                .and_then(Value::as_array)
                .is_none_or(|values| values.len() <= MAX_FINITE_ARGUMENT_VALUES),
            "Ergo finite argument enum exceeds {MAX_FINITE_ARGUMENT_VALUES} values"
        );
        let validator = local_validator(schema)
            .context("Ergo cannot safely validate this finite tool argument schema")?;
        let candidates = if let Some(value) = schema.get("const") {
            std::slice::from_ref(value)
        } else {
            schema["enum"]
                .as_array()
                .context("Ergo argument enum must be an array")?
                .as_slice()
        };
        let values: Vec<_> = candidates
            .iter()
            .filter(|value| value.is_object() && validator.is_valid(value))
            .cloned()
            .collect();
        ensure!(
            !values.is_empty(),
            "Ergo tool argument schema has no valid object values"
        );
        // The finite language now contains exactly the representable values;
        // forwarding the other keywords would reintroduce backend intersections.
        return Ok(json!({"type":"object", "enum":values}));
    }

    let mut schema = canonicalize_local_refs(schema.clone());
    if schema == Value::Bool(true) {
        schema = json!({"type":"object"});
    }
    if let Some(object) = schema.as_object_mut() {
        object.entry("type").or_insert_with(|| json!("object"));
    }
    ensure!(
        object_root_is_supported(&schema, &schema, 0, &mut 4096),
        "Ergo requires object tool arguments; this root schema cannot be safely enforced"
    );
    Ok(open_arrays_without_items(schema))
}

/// Follow only root-position backend branches. XGrammar 0.2.8 treats `oneOf`
/// as `anyOf` and ignores assertion siblings of `anyOf` and `$ref`. Reject those
/// languages unless the finite-value path above has validated and lowered them.
/// Nested property schemas remain untouched. Unsupported intersections,
/// reference cycles and over-budget graphs fail rather than widen the grammar.
fn object_root_is_supported(
    root: &Value,
    node: &Value,
    depth: usize,
    remaining: &mut usize,
) -> bool {
    if depth > 64 || *remaining == 0 {
        return false;
    }
    *remaining -= 1;
    let Some(object) = node.as_object() else {
        return false;
    };
    if [
        "enum",
        "const",
        "oneOf",
        "allOf",
        "not",
        "if",
        "then",
        "else",
        "$dynamicRef",
        "$recursiveRef",
        "$id",
        "id",
    ]
    .iter()
    .any(|keyword| object.contains_key(*keyword))
    {
        return false;
    }
    if object
        .get("type")
        .is_some_and(|kind| kind.as_str() != Some("object"))
    {
        return false;
    }
    if let Some(selector) = ["$ref", "anyOf"]
        .into_iter()
        .find(|keyword| object.contains_key(*keyword))
    {
        // Neither backend branch grammar intersects sibling assertions such as
        // `required` or `additionalProperties`. Wrapping a union in `$ref` must
        // not bypass this check. Only the redundant object type, definitions,
        // and annotations may accompany either selector.
        if object.keys().any(|keyword| {
            keyword != selector
                && !matches!(
                    keyword.as_str(),
                    "type"
                        | "$defs"
                        | "definitions"
                        | "$schema"
                        | "$comment"
                        | "title"
                        | "description"
                        | "default"
                        | "examples"
                        | "deprecated"
                        | "readOnly"
                        | "writeOnly"
                )
        }) {
            return false;
        }
    }
    let mut constrained = object.get("type").is_some();
    if let Some(reference) = object.get("$ref") {
        // References already have the backend's literal segment spelling. Do
        // not JSON-Pointer decode them again (notably `~0` and `~1`).
        let target = reference.as_str().and_then(|reference| {
            if reference == "#" {
                Some(root)
            } else {
                reference
                    .strip_prefix("#/")?
                    .split('/')
                    .try_fold(root, |node, key| node.get(key))
            }
        });
        if !target
            .is_some_and(|target| object_root_is_supported(root, target, depth + 1, remaining))
        {
            return false;
        }
        constrained = true;
    }
    if let Some(branches) = object.get("anyOf") {
        let Some(branches) = branches.as_array().filter(|branches| !branches.is_empty()) else {
            return false;
        };
        if !branches
            .iter()
            .all(|branch| object_root_is_supported(root, branch, depth + 1, remaining))
        {
            return false;
        }
        constrained = true;
    }
    constrained
}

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
        let parameters = object_argument_schema(tool.parameters)
            .with_context(|| format!("invalid Ergo arguments for tool {:?}", tool.name))?;
        Ok(json!({
            "type": "tag",
            "begin": {"type": "token", "token": protocol.tool_call_open},
            "content": {
                "type": "sequence",
                "elements": [
                    {"type": "const_string", "value": format!("{{\"name\":{name_json},\"arguments\":")},
                    {
                        "type": "json_schema",
                        "json_schema": parameters,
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

    fn grammar_argument_schema(schema: &Value) -> Result<Value> {
        let before = schema.clone();
        let result = structural_tag(
            &protocol(),
            &[0, 1, 7, 8, 9, 10, 11, 248],
            &[Tool {
                name: "get_weather",
                parameters: schema,
            }],
            true,
            false,
        );
        assert_eq!(schema, &before, "grammar construction changed the request");
        result.map(|tag| tag["format"]["tags"][0]["content"]["elements"][1]["json_schema"].clone())
    }

    #[test]
    fn ergo_native_grammar_preserves_resolved_schema_and_token_boundaries() {
        let protocol = protocol();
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

    #[test]
    fn finite_roots_exclude_nonobjects() {
        let schema = json!({"type":"object", "additionalProperties":false,
                            "enum":["Paris", {}, null, [], 42]});
        assert_eq!(
            grammar_argument_schema(&schema).unwrap(),
            json!({"type":"object", "enum":[{}]})
        );
    }

    #[test]
    fn finite_objects_obey_required_properties_and_sibling_constraints() {
        let schema = json!({
            "type":"object", "properties":{"city":{"const":"Paris"}},
            "required":["city"], "additionalProperties":false,
            "enum":["Paris", {}, {"city":"Paris"}, {"city":"Rome"},
                    {"city":"Paris","extra":true}]
        });
        assert_eq!(
            grammar_argument_schema(&schema).unwrap(),
            json!({"type":"object", "enum":[{"city":"Paris"}]})
        );
    }

    #[test]
    fn finite_const_roots_keep_only_satisfiable_objects() {
        assert_eq!(
            grammar_argument_schema(&json!({"type":"object", "const":{"city":"Paris"}})).unwrap(),
            json!({"type":"object", "enum":[{"city":"Paris"}]})
        );
        for schema in [
            json!({"type":"object", "const":"Paris"}),
            json!({"type":"object", "enum":["Paris", null, []]}),
            json!({"type":"object", "required":["city"], "const":{}}),
            json!({"type":"object", "const":{"city":"Paris"}, "enum":[{"city":"Rome"}]}),
        ] {
            assert!(grammar_argument_schema(&schema).is_err(), "{schema}");
        }
    }

    #[test]
    fn finite_argument_enum_budget_accepts_the_boundary_and_rejects_the_next_value() {
        let values: Vec<_> = (0..256).map(|value| json!({"value":value})).collect();
        let mut schema = json!({"type":"object", "enum":values});
        assert_eq!(grammar_argument_schema(&schema).unwrap(), schema);
        schema["enum"]
            .as_array_mut()
            .unwrap()
            .push(json!({"value":256}));
        for has_const in [false, true] {
            if has_const {
                schema["const"] = json!({"value":0});
            }
            let error = grammar_argument_schema(&schema).unwrap_err();
            assert!(
                format!("{error:#}").contains("finite argument enum exceeds 256 values"),
                "{error:#}"
            );
        }
    }

    #[test]
    fn nested_scalar_constraints_are_not_argument_roots() {
        let schema = json!({"type":"object", "properties":{
            "city":{"type":"string", "enum":["Paris","Tokyo"]},
            "count":{"const":2}, "items":{"type":"array", "items":{"enum":[null,1]}}
        }});
        assert_eq!(grammar_argument_schema(&schema).unwrap(), schema);
        assert_eq!(
            grammar_argument_schema(&json!(true)).unwrap(),
            json!({"type":"object"})
        );
        assert!(grammar_argument_schema(&json!(false)).is_err());
    }

    #[test]
    fn finite_object_values_preserve_literal_ref_data() {
        let value = json!({"$ref":"https://example.invalid/literal-data"});
        let schema = json!({"type":"object", "properties":{"$ref":{"type":"string"}},
                            "required":["$ref"], "additionalProperties":false,
                            "enum":[value]});
        assert_eq!(
            grammar_argument_schema(&schema).unwrap(),
            json!({"type":"object", "enum":[value]})
        );
    }

    #[test]
    fn known_object_references_and_plain_anyof_remain_supported() {
        let referenced = json!({"$defs":{"Args":{"type":"object",
            "properties":{"city":{"type":"string"}}}}, "$ref":"#/$defs/Args"});
        let mut expected = referenced.clone();
        expected["type"] = json!("object");
        assert_eq!(grammar_argument_schema(&referenced).unwrap(), expected);
        let schema = json!({"type":"object", "anyOf":[
            {"type":"object","properties":{"city":{"type":"string"}},"required":["city"]},
            {"type":"object","properties":{"count":{"type":"integer"}},"required":["count"]}
        ]});
        assert_eq!(grammar_argument_schema(&schema).unwrap(), schema);
    }

    #[test]
    fn root_anyof_rejects_assertion_siblings_including_through_references() {
        for (keyword, value) in [
            ("required", json!(["country"])),
            ("properties", json!({"city":{"const":"Paris"}})),
            ("additionalProperties", json!(false)),
            ("minProperties", json!(2)),
            ("maxProperties", json!(1)),
            ("dependentRequired", json!({"city":["country"]})),
            ("$ref", json!("#/$defs/Args")),
        ] {
            let mut schema = json!({"type":"object", "anyOf":[{"type":"object"}],
                "$defs":{"Args":{"type":"object"}}});
            schema[keyword] = value;
            assert!(grammar_argument_schema(&schema).is_err(), "{schema}");
            let referenced = json!({"$defs":{"Union":schema}, "$ref":"#/$defs/Union"});
            assert!(
                grammar_argument_schema(&referenced).is_err(),
                "{referenced}"
            );
        }
    }

    #[test]
    fn ambiguous_or_unsupported_root_languages_fail_before_generation() {
        for schema in [
            json!({"type":"array", "items":{"type":"object"}}),
            json!({"type":["object","null"]}),
            json!({"type":"object", "anyOf":[{"type":"string"},{"type":"object"}]}),
            json!({"type":"object", "allOf":[{"required":["city"]}]}),
            json!({"$defs":{"Args":{"type":"object","enum":["Paris",{}]}}, "$ref":"#/$defs/Args"}),
            json!({"$ref":"https://example.invalid/arguments"}),
            json!({"$ref":"#/$defs/Missing"}),
        ] {
            assert!(grammar_argument_schema(&schema).is_err(), "{schema}");
        }
    }

    #[test]
    fn reference_cycles_and_root_graph_budgets_fail_before_generation() {
        for schema in [
            json!({"$ref":"#"}),
            json!({"$defs":{"A":{"$ref":"#/$defs/B"}, "B":{"$ref":"#/$defs/A"}},
                   "$ref":"#/$defs/A"}),
            json!({"type":"object","enum":[{}], "$defs":{"Loop":{"allOf":[{"$ref":"#/$defs/Loop"}]}}}),
        ] {
            assert!(grammar_argument_schema(&schema).is_err(), "{schema}");
        }
        let mut deep = json!({"type":"object"});
        for _ in 0..65 {
            deep = json!({"type":"object", "anyOf":[deep]});
        }
        assert!(grammar_argument_schema(&deep).is_err());
        let wide = json!({"type":"object", "anyOf":vec![json!({"type":"object"});4096]});
        assert!(grammar_argument_schema(&wide).is_err());
    }
}
