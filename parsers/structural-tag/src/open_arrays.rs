// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeSet, HashSet, VecDeque};

use serde_json::{Map, Value};

use crate::format::Format;
use crate::schema::{
    DEFINITION_KEYS, KeywordKind, Path, keyword_kind, local_ref_targets, schema_object_at_mut,
};

const MAX_DEPTH: usize = 64;
const MAX_WORK: usize = 65_536;
const MAX_REF_BYTES: usize = 4096;

/// Spell open array tails explicitly so grammar backends do not close them.
pub fn open_arrays_without_items(mut schema: Value) -> Value {
    open_array_items(&mut schema);
    schema
}

fn open_array_items(schema: &mut Value) {
    let Some(paths) = Survey::collect(schema) else {
        return;
    };
    for path in paths {
        schema_object_at_mut(schema, &path)
            .expect("surveyed schema object")
            .insert("items".to_owned(), Value::Object(Map::new()));
    }
}

struct Visit<'a> {
    fields: &'a Map<String, Value>,
    path: Path,
    protected: bool,
    depth: usize,
}

struct Survey<'a> {
    pending: VecDeque<Visit<'a>>,
    visited: HashSet<(*const Value, bool)>,
    remaining: usize,
}

impl<'a> Survey<'a> {
    fn collect(root: &'a Value) -> Option<BTreeSet<Path>> {
        let mut survey = Self {
            pending: VecDeque::new(),
            visited: HashSet::new(),
            remaining: MAX_WORK,
        };
        survey.enqueue(root, Vec::new(), false, 0)?;
        let mut unprotected_candidates = BTreeSet::new();
        let mut protected_nodes = BTreeSet::new();
        while let Some(Visit {
            fields,
            path,
            protected,
            depth,
        }) = survey.pending.pop_front()
        {
            // Adding `items: {}` marks the tail as evaluated, bypassing `unevaluatedItems`.
            let next_protected = protected || fields.contains_key("unevaluatedItems");
            if next_protected {
                protected_nodes.insert(path.clone());
            } else if survey.is_candidate(fields)? {
                unprotected_candidates.insert(path.clone());
            }

            if let Some(reference) = fields.get("$ref") {
                let reference = reference
                    .as_str()
                    .filter(|text| text.len() <= MAX_REF_BYTES)?;
                for (target_path, target) in local_ref_targets(root, reference)? {
                    survey.enqueue(target, target_path, next_protected, depth + 1)?;
                }
            }
            for (keyword, child) in fields {
                survey.spend(1)?;
                if DEFINITION_KEYS.contains(&keyword.as_str()) {
                    continue;
                }
                let protected = next_protected
                    && matches!(
                        keyword.as_str(),
                        "allOf"
                            | "anyOf"
                            | "oneOf"
                            | "not"
                            | "if"
                            | "then"
                            | "else"
                            | "dependentSchemas"
                            | "dependencies"
                    );
                match keyword_kind(keyword, child) {
                    KeywordKind::Schema => {
                        survey.enqueue(child, below(&path, keyword, None), protected, depth + 1)?;
                    }
                    KeywordKind::SchemaList => {
                        if let Some(entries) = child.as_array() {
                            for (index, entry) in entries.iter().enumerate() {
                                survey.enqueue(
                                    entry,
                                    below(&path, keyword, Some(index.to_string())),
                                    protected,
                                    depth + 1,
                                )?;
                            }
                        }
                    }
                    KeywordKind::SchemaMap => {
                        if let Some(entries) = child.as_object() {
                            for (name, entry) in entries {
                                survey.enqueue(
                                    entry,
                                    below(&path, keyword, Some(name.clone())),
                                    protected,
                                    depth + 1,
                                )?;
                            }
                        }
                    }
                    KeywordKind::Instance | KeywordKind::Unknown => {}
                }
            }
        }
        unprotected_candidates.retain(|path| !protected_nodes.contains(path));
        Some(unprotected_candidates)
    }

    fn is_candidate(&mut self, fields: &Map<String, Value>) -> Option<bool> {
        let prefix_items = fields.get("prefixItems").is_some_and(Value::is_array);
        if fields.contains_key("items") || (prefix_items && fields.contains_key("additionalItems"))
        {
            return Some(false);
        }
        Some(match fields.get("type") {
            None => prefix_items,
            Some(Value::Array(types)) => {
                self.spend(types.len())?;
                types.iter().any(|kind| kind == "array")
            }
            Some(kind) => kind == "array",
        })
    }

    fn spend(&mut self, work: usize) -> Option<()> {
        self.remaining = self.remaining.checked_sub(work)?;
        Some(())
    }

    fn enqueue(
        &mut self,
        node: &'a Value,
        path: Path,
        protected: bool,
        depth: usize,
    ) -> Option<()> {
        self.spend(1)?;
        let Some(fields) = node.as_object() else {
            return Some(());
        };
        if !self.visited.insert((std::ptr::from_ref(node), protected)) {
            return Some(());
        }
        if depth > MAX_DEPTH || path.len() > MAX_DEPTH {
            return None;
        }
        self.pending.push_back(Visit {
            fields,
            path,
            protected,
            depth,
        });
        Some(())
    }
}

fn below(path: &[String], keyword: &str, entry: Option<String>) -> Path {
    let mut child = path.to_vec();
    child.push(keyword.to_owned());
    child.extend(entry);
    child
}

/// Normalize the JSON Schema leaves of a shared structural-tag format.
pub fn open_embedded_arrays(format: &mut Format) {
    match format {
        Format::JsonSchema(schema) => open_array_items(&mut schema.json_schema),
        Format::Tag(tag) => open_embedded_arrays(&mut tag.content),
        Format::TriggeredTags(tags) => {
            for tag in &mut tags.tags {
                open_embedded_arrays(&mut tag.content);
            }
        }
        Format::TagsWithSeparator(tags) => {
            for tag in &mut tags.tags {
                open_embedded_arrays(&mut tag.content);
            }
        }
        Format::Sequence(sequence) => {
            for element in &mut sequence.elements {
                open_embedded_arrays(element);
            }
        }
        Format::Or(or) => {
            for element in &mut or.elements {
                open_embedded_arrays(element);
            }
        }
        Format::Optional(optional) => open_embedded_arrays(&mut optional.content),
        Format::Star(star) => open_embedded_arrays(&mut star.content),
        Format::AnyTokens(_) | Format::AnyText(_) | Format::ConstString(_) | Format::Regex(_) => {}
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn opens_only_explicit_arrays_and_implicit_tuples() {
        for schema in [
            json!({"type":"array"}),
            json!({"type":["array","null"]}),
            json!({"type":"array","prefixItems":[{}]}),
            json!({"prefixItems":[{}]}),
            json!({"type":"array","maxItems":2}),
            json!({"type":"array","additionalItems":false}),
        ] {
            let mut expected = schema.clone();
            expected["items"] = json!({});
            let normalized = open_arrays_without_items(schema);
            assert_eq!(normalized, expected);
            assert_eq!(open_arrays_without_items(normalized), expected);
        }
        for schema in [
            json!({}),
            json!(true),
            json!(false),
            json!({"maxItems":2,"minItems":1}),
            json!({"type":"object","prefixItems":[{}]}),
            json!({"type":"array","items":false}),
            json!({"type":"array","items":true}),
            json!({"type":"array","items":{"type":"string"}}),
            json!({"type":"array","items":[{}],"additionalItems":false}),
            json!({"type":"array","prefixItems":[{}],"additionalItems":false}),
            json!({"type":"array","unevaluatedItems":false}),
        ] {
            assert_eq!(open_arrays_without_items(schema.clone()), schema);
        }
    }

    #[test]
    fn walks_same_instance_applicators_with_protection() {
        let array = json!({"type":"array", "prefixItems":[{"type":"string"}]});
        for (keyword, child, target) in [
            ("allOf", json!([array]), "/allOf/0"),
            ("anyOf", json!([array]), "/anyOf/0"),
            ("oneOf", json!([array]), "/oneOf/0"),
            ("not", array.clone(), "/not"),
            ("if", array.clone(), "/if"),
            ("then", array.clone(), "/then"),
            ("else", array.clone(), "/else"),
            (
                "dependentSchemas",
                json!({"arr":array}),
                "/dependentSchemas/arr",
            ),
            (
                "dependencies",
                json!({"arr":array,"names":["arr"]}),
                "/dependencies/arr",
            ),
        ] {
            let mut schema = json!({keyword:child});
            let mut expected = schema.clone();
            expected.pointer_mut(target).unwrap()["items"] = json!({});
            assert_eq!(
                open_arrays_without_items(schema.clone()),
                expected,
                "{keyword}"
            );
            schema["unevaluatedItems"] = json!(false);
            assert_eq!(
                open_arrays_without_items(schema.clone()),
                schema,
                "{keyword}"
            );
        }
        let schema = json!({"unevaluatedItems":false,"allOf":[{"type":"array"}]});
        assert_eq!(open_arrays_without_items(schema.clone()), schema);
    }

    #[test]
    fn child_instance_applicators_reset_protection() {
        let array = json!({"type":"array"});
        for (keyword, child, target) in [
            ("properties", json!({"enum":array}), "/properties/enum"),
            (
                "patternProperties",
                json!({".*":array}),
                "/patternProperties/.*",
            ),
            (
                "additionalProperties",
                array.clone(),
                "/additionalProperties",
            ),
            ("propertyNames", array.clone(), "/propertyNames"),
            ("items", array.clone(), "/items"),
            ("items", json!([array]), "/items/0"),
            ("additionalItems", array.clone(), "/additionalItems"),
            ("prefixItems", json!([array]), "/prefixItems/0"),
            ("contains", array.clone(), "/contains"),
            (
                "unevaluatedProperties",
                array.clone(),
                "/unevaluatedProperties",
            ),
            ("contentSchema", array.clone(), "/contentSchema"),
        ] {
            let schema = json!({"unevaluatedItems":false,"allOf":[{keyword:child}]});
            let mut expected = schema.clone();
            expected.pointer_mut(&format!("/allOf/0{target}")).unwrap()["items"] = json!({});
            assert_eq!(open_arrays_without_items(schema), expected, "{keyword}");
        }
        assert_eq!(
            open_arrays_without_items(json!({"type":"array","unevaluatedItems":array})),
            json!({"type":"array","unevaluatedItems":{"type":"array","items":{}}}),
        );
    }

    #[test]
    fn ignores_literal_values_and_dead_definitions() {
        let literal = json!({"type":"array","$ref":"#not-a-real-target"});
        let schema = json!({"type":"array","const":literal,"enum":[literal],
            "default":literal,"examples":[literal],"$defs":{"unused":literal},
            "definitions":{"unused":{"type":"array"}}});
        let mut expected = schema.clone();
        expected["items"] = json!({});
        assert_eq!(open_arrays_without_items(schema), expected);
    }

    #[test]
    fn shared_reference_target_is_vetoed_in_both_visit_orders() {
        let unrestricted = json!({"$ref":"#/$defs/labels"});
        let restricted = json!({"$ref":"#/$defs/labels","unevaluatedItems":false});
        for branches in [
            [unrestricted.clone(), restricted.clone()],
            [restricted, unrestricted],
        ] {
            let schema = json!({"$defs":{"labels":{"type":"array"}}, "anyOf":branches});
            assert_eq!(open_arrays_without_items(schema.clone()), schema);
        }
        // A reference and an ordinary child edge can name the same array index.
        let schema = json!({"prefixItems":[{"type":"array"}], "unevaluatedItems":false,
            "$ref":"#/prefixItems/00"});
        assert_eq!(open_arrays_without_items(schema.clone()), schema);
    }

    #[test]
    fn follows_both_pointer_spellings_and_non_definition_targets() {
        let schema = json!({
            "properties":{"labels":{"$ref":"#/components/schemas/Labels"},
                          "alias":{"$ref":"#/definitions/a%20b"},
                          "escaped":{"$ref":"#/definitions/a~1b~0c"},
                          "copy":{"$ref":"#/properties/enum"},
                          "enum":{"type":"array"}},
            "components":{"schemas":{"Labels":{"type":"array"}}},
            "definitions":{"a b":{"type":"array"}, "a%20b":{"type":"array"},
                           "a/b~c":{"type":"array"}},
        });
        let mut expected = schema.clone();
        expected["components"]["schemas"]["Labels"]["items"] = json!({});
        expected["properties"]["enum"]["items"] = json!({});
        for key in ["a b", "a%20b", "a/b~c"] {
            expected["definitions"][key]["items"] = json!({});
        }
        assert_eq!(open_arrays_without_items(schema), expected);
    }

    #[test]
    fn cycles_terminate_without_losing_protection() {
        let schema = json!({"type":"array", "$ref":"#"});
        assert_eq!(
            open_arrays_without_items(schema),
            json!({"type":"array", "$ref":"#", "items":{}})
        );
        let schema = json!({"$ref":"#/$defs/a","$defs":{
            "a":{"type":"array","$ref":"#/$defs/b"},
            "b":{"unevaluatedItems":false,"$ref":"#/$defs/a"},
        }});
        assert_eq!(open_arrays_without_items(schema.clone()), schema);
    }

    #[test]
    fn unsafe_references_cancel_the_whole_rewrite() {
        for reference in [
            json!(12),
            json!("other.json#/Labels"),
            json!("#missing-anchor"),
            json!("#/$defs/missing"),
            json!("#/const"),
            json!("#/default"),
            json!("#/enum/0"),
            json!("#/examples/0"),
        ] {
            let literal = json!({"type":"array"});
            let schema = json!({"type":"array","const":literal,"default":literal,
                "enum":[literal],"examples":[literal],"allOf":[{"$ref":reference}]});
            assert_eq!(
                open_arrays_without_items(schema.clone()),
                schema,
                "{reference}"
            );
        }
    }

    #[test]
    fn budget_exhaustion_cancels_even_previously_found_rewrites() {
        let mut deep = json!({});
        for _ in 0..MAX_DEPTH {
            deep = json!({"not":deep});
        }
        let key = "a".repeat(MAX_REF_BYTES);
        let long_ref = json!({"type":"array","$ref":format!("#/$defs/{key}"),
            "$defs":{key:{"type":"array"}}});
        let mut aliases = Map::new();
        for index in 0..MAX_DEPTH {
            aliases.insert(
                index.to_string(),
                json!({"$ref":format!("#/$defs/{}", index + 1)}),
            );
        }
        aliases.insert(MAX_DEPTH.to_string(), json!({"type":"array"}));
        let long_chain = json!({"type":"array", "$ref":"#/$defs/0", "$defs":aliases});
        for schema in [
            json!({"type":"array", "not":deep}),
            json!({"type":"array", "anyOf":vec![true; MAX_WORK]}),
            long_ref,
            long_chain,
        ] {
            assert_eq!(open_arrays_without_items(schema.clone()), schema);
        }
    }
}
