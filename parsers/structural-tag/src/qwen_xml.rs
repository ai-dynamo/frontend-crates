// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Add the template-native empty Qwen call without changing parameter framing.

use serde_json::{Value, json};

use crate::format::{ConstStringFormat, Format, OrFormat, SequenceFormat, TagFormat};
use crate::schema::local_validator;

/// Whether the effective argument schema accepts `{}`. Invalid, cyclic,
/// externally referenced, scope-changing, or over-budget schemas retain the old
/// grammar rather than bypassing validation. Ordinary acyclic document-local
/// references and compositions are validated against the complete schema.
fn allows_empty_arguments(schema: &Value) -> bool {
    match schema {
        Value::Bool(allow) => *allow,
        _ => local_validator(schema).is_some_and(|validator| validator.is_valid(&json!({}))),
    }
}

/// Preserve the original body + closing delimiter as one branch, adding only
/// the native empty close when the schema permits it. The common opening tag
/// already ends in a newline; a native empty call needs no second newline.
/// The legacy branch deliberately keeps its required leading closing newline.
///
/// `schema` must be policy-resolved but retain its original JSON Schema reference
/// spelling. Backend-canonicalized references use literal path segments; passing
/// them here would decode JSON Pointer escapes a second time and can select a
/// different target. The tag's argument body still uses the backend spelling.
pub fn with_native_empty_call(mut tag: TagFormat, schema: &Value) -> TagFormat {
    if !tag.begin.ends_with('\n') || !allows_empty_arguments(schema) {
        return tag;
    }
    let Some(native_close) = tag.end.strip_prefix('\n') else {
        return tag;
    };
    tag.content = Box::new(Format::Or(OrFormat {
        elements: vec![
            Format::ConstString(ConstStringFormat {
                value: native_close.to_string(),
            }),
            Format::Sequence(SequenceFormat {
                elements: vec![
                    *tag.content,
                    Format::ConstString(ConstStringFormat {
                        value: std::mem::take(&mut tag.end),
                    }),
                ],
            }),
        ],
    }));
    tag
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{MAX_SCHEMA_DEPTH, safe_to_validate};

    #[test]
    fn empty_branch_obeys_the_complete_schema() {
        for (schema, expected) in [
            (json!(true), true),
            (json!(false), false),
            (json!({}), true),
            (
                json!({"type":"object", "properties":{"city":{"type":"string"}}}),
                true,
            ),
            (
                json!({"type":"object", "properties":{"city":{"type":"string"}}, "required":["city"]}),
                false,
            ),
            (json!({"type":"object", "minProperties":1}), false),
            (json!({"$ref":"#"}), false),
            (json!({"type":"object", "enum":[{}]}), true),
            (json!({"type":"object", "enum":[{"city":"Paris"}]}), false),
            (
                json!({"$defs":{"args":{"type":"object","required":["city"]}}, "$ref":"#/$defs/args"}),
                false,
            ),
            (
                json!({"$defs":{"args":{"type":"object","properties":{}}}, "$ref":"#/$defs/args"}),
                true,
            ),
            (
                json!({"allOf":[{"type":"object"},{"minProperties":1}]}),
                false,
            ),
            (json!({"anyOf":[{"type":"string"},{"type":"object"}]}), true),
            (
                json!({"oneOf":[{"type":"object"},{"type":"object"}]}),
                false,
            ),
            (json!({"not":{"type":"object"}}), false),
            (
                json!({"if":{"type":"object"},"then":{"required":["city"]}}),
                false,
            ),
            (json!({"$ref":"https://example.invalid/args"}), false),
            (json!({"$ref":"file:///nonexistent/args.json"}), false),
            (json!({"type":"not-a-type"}), false),
        ] {
            assert_eq!(allows_empty_arguments(&schema), expected, "{schema}");
        }
    }

    #[test]
    fn cyclic_references_and_unknown_scopes_keep_the_legacy_grammar() {
        for schema in [
            json!({"$defs":{"args":{"allOf":[{"$ref":"#/$defs/args"}]}},"$ref":"#/$defs/args"}),
            json!({"type":"object","$defs":{"args":{"type":"object","allOf":[{"$ref":"#/$defs/args"}]}},"$ref":"#/$defs/args"}),
            json!({"$defs":{"args":{"not":{"$ref":"#/$defs/args"}}},"$ref":"#/$defs/args"}),
            json!({"$defs":{"a":{"$ref":"#/$defs/b"},"b":{"$ref":"#/$defs/a"}},"$ref":"#/$defs/a"}),
            json!({"$dynamicRef":"#node"}),
            json!({"$recursiveRef":"#"}),
            json!({"$id":"https://example.invalid/schema","type":"object"}),
            json!({"$anchor":"node","type":"object"}),
            json!({"$defs":{"a b":{"type":"object"}},"$ref":"#/$defs/a%20b"}),
        ] {
            assert!(!safe_to_validate(&schema), "{schema}");
            assert!(!allows_empty_arguments(&schema), "{schema}");
            let tag = TagFormat {
                begin: "<tool_call>\n<function=f>\n".to_string(),
                content: Box::new(Format::JsonSchema(crate::format::JsonSchemaFormat {
                    json_schema: schema.clone(),
                    style: crate::format::JsonSchemaStyle::QwenXml,
                    max_whitespace_cnt: None,
                })),
                end: "\n</function>\n</tool_call>".to_string(),
            };
            let before = serde_json::to_value(&tag).unwrap();
            assert_eq!(
                serde_json::to_value(with_native_empty_call(tag, &schema)).unwrap(),
                before
            );
        }
    }

    #[test]
    fn schema_guard_bounds_depth_and_aggregate_dag_expansion() {
        let mut deep = json!({"type":"object"});
        for _ in 0..=MAX_SCHEMA_DEPTH {
            deep = json!({"allOf":[deep]});
        }
        assert!(!safe_to_validate(&deep));
        assert!(!allows_empty_arguments(&deep));

        // A tiny graph can expand exponentially when each reference appears
        // twice. Revisits deliberately consume budget rather than being
        // memoized away, bounding the validator's prospective expansion too.
        let mut definitions = serde_json::Map::new();
        definitions.insert("leaf".into(), json!({"type":"object"}));
        let mut previous = "leaf".to_string();
        for index in 0..14 {
            let name = format!("n{index}");
            let reference = format!("#/$defs/{previous}");
            definitions.insert(
                name.clone(),
                json!({"allOf":[{"$ref":reference},{"$ref":reference}]}),
            );
            previous = name;
        }
        let dag = json!({"$defs":definitions,"$ref":format!("#/$defs/{previous}")});
        assert!(!safe_to_validate(&dag));
        assert!(!allows_empty_arguments(&dag));
        assert!(allows_empty_arguments(
            &json!({"$defs":{"a":{"type":"object"}},"allOf":[{"$ref":"#/$defs/a"},{"$ref":"#/$defs/a"}]})
        ));
    }

    #[test]
    fn legacy_parameter_branch_is_preserved_verbatim() {
        let tag = TagFormat {
            begin: "<tool_call>\n<function=f>\n".to_string(),
            content: Box::new(Format::JsonSchema(crate::format::JsonSchemaFormat {
                json_schema: json!(true),
                style: crate::format::JsonSchemaStyle::QwenXml,
                max_whitespace_cnt: None,
            })),
            end: "\n</function>\n</tool_call>".to_string(),
        };
        let original = serde_json::to_value(&tag).unwrap();
        let actual = serde_json::to_value(with_native_empty_call(tag, &json!(true))).unwrap();
        assert_eq!(actual["begin"], original["begin"]);
        assert_eq!(actual["end"], "");
        assert_eq!(
            actual["content"]["elements"][0]["value"],
            "</function>\n</tool_call>"
        );
        assert_eq!(
            actual["content"]["elements"][1]["elements"][0],
            original["content"]
        );
        assert_eq!(
            actual["content"]["elements"][1]["elements"][1]["value"],
            original["end"]
        );
    }
}
