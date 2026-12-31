// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

use serde_json::{Map, Value};

use crate::format::Format;
use crate::schema::{DEFINITION_KEYS, KeywordKind, Path, keyword_kind, local_ref_targets};

const MAX_DEPTH: usize = 64;
const MAX_WORK: usize = 65_536;
const MAX_REF_BYTES: usize = 4096;

/// Spell open array tails explicitly so grammar backends do not close them.
pub fn open_arrays_without_items(mut schema: Value) -> Value {
    open_array_items(&mut schema);
    schema
}

pub(crate) fn opened_schema(schema: &Value) -> Cow<'_, Value> {
    let Some(survey) = Survey::collect(schema) else {
        return Cow::Borrowed(schema);
    };
    let rewrite = survey.into_rewrite(std::convert::identity);
    let mut opened = schema.clone();
    rewrite.apply(&mut opened);
    Cow::Owned(opened)
}

fn open_array_items(schema: &mut Value) {
    if let Some(survey) = Survey::collect(schema) {
        let rewrite: Rewrite<'static> = survey.into_rewrite(|key| Cow::Owned(key.into_owned()));
        rewrite.apply(schema);
    }
}

type PathId = usize;
const ROOT: PathId = 0;

enum Segment<'a> {
    Key(Cow<'a, str>),
    Index(usize),
}

struct PathNode<'a> {
    edge: Option<(PathId, Segment<'a>)>,
    len: usize,
}

#[derive(Default)]
struct Rewrite<'a> {
    open_items: bool,
    children: Vec<(Segment<'a>, Rewrite<'a>)>,
}

impl Rewrite<'_> {
    fn apply(self, node: &mut Value) {
        if self.open_items {
            node.as_object_mut()
                .expect("surveyed schema object")
                .insert("items".to_owned(), Value::Object(Map::new()));
        }
        for (segment, rewrite) in self.children {
            let child = match segment {
                Segment::Key(key) => node.get_mut(key.as_ref()),
                Segment::Index(index) => node.get_mut(index),
            };
            rewrite.apply(child.expect("surveyed rewrite path"));
        }
    }
}

struct Visit<'a> {
    fields: &'a Map<String, Value>,
    path: PathId,
    protected: bool,
    depth: usize,
}

struct Survey<'a> {
    paths: Vec<PathNode<'a>>,
    path_ids: HashMap<*const Value, PathId>,
    pending: VecDeque<Visit<'a>>,
    visited: HashSet<(PathId, bool)>,
    candidates: BTreeSet<PathId>,
    remaining: usize,
}

impl<'a> Survey<'a> {
    fn collect(root: &'a Value) -> Option<Self> {
        root.as_object()?;
        let mut survey = Self {
            paths: vec![PathNode { edge: None, len: 0 }],
            path_ids: HashMap::from([(std::ptr::from_ref(root), ROOT)]),
            pending: VecDeque::new(),
            visited: HashSet::new(),
            candidates: BTreeSet::new(),
            remaining: MAX_WORK,
        };
        survey.enqueue(root, false, 0, |_| Some(ROOT))?;
        let mut protected_nodes = HashSet::new();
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
                protected_nodes.insert(path);
            } else if survey.is_candidate(fields)? {
                survey.candidates.insert(path);
            }

            if let Some(reference) = fields.get("$ref") {
                let reference = reference
                    .as_str()
                    .filter(|text| text.len() <= MAX_REF_BYTES)?;
                for (target_path, target) in local_ref_targets(root, reference)? {
                    survey.enqueue(target, next_protected, depth + 1, |survey| {
                        survey.intern_ref_path(root, target_path, target)
                    })?;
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
                let segment = Segment::Key(Cow::Borrowed(keyword));
                match keyword_kind(keyword, child) {
                    KeywordKind::Schema => {
                        survey.enqueue(child, protected, depth + 1, |survey| {
                            Some(survey.intern(path, segment, child))
                        })?;
                    }
                    KeywordKind::SchemaList => {
                        if let Some(entries) = child.as_array() {
                            let container = survey.intern(path, segment, child);
                            for (index, entry) in entries.iter().enumerate() {
                                survey.enqueue(entry, protected, depth + 1, |survey| {
                                    Some(survey.intern(container, Segment::Index(index), entry))
                                })?;
                            }
                        }
                    }
                    KeywordKind::SchemaMap => {
                        if let Some(entries) = child.as_object() {
                            let container = survey.intern(path, segment, child);
                            for (name, entry) in entries {
                                survey.enqueue(entry, protected, depth + 1, |survey| {
                                    let segment = Segment::Key(Cow::Borrowed(name));
                                    Some(survey.intern(container, segment, entry))
                                })?;
                            }
                        }
                    }
                    KeywordKind::Instance | KeywordKind::Unknown => {}
                }
            }
        }
        survey
            .candidates
            .retain(|path| !protected_nodes.contains(path));
        (!survey.candidates.is_empty()).then_some(survey)
    }

    fn intern(&mut self, parent: PathId, segment: Segment<'a>, node: &'a Value) -> PathId {
        // Ordinary edges and references share the identity of the immutable value.
        *self
            .path_ids
            .entry(std::ptr::from_ref(node))
            .or_insert_with(|| {
                let id = self.paths.len();
                self.paths.push(PathNode {
                    edge: Some((parent, segment)),
                    len: self.paths[parent].len + 1,
                });
                id
            })
    }

    fn intern_ref_path(
        &mut self,
        root: &'a Value,
        path: Path,
        target: &'a Value,
    ) -> Option<PathId> {
        if let Some(&id) = self.path_ids.get(&std::ptr::from_ref(target)) {
            return Some(id);
        }
        if path.len() > MAX_DEPTH {
            return None;
        }
        let mut parent = ROOT;
        let mut node = root;
        for key in path {
            let (segment, child) = match node {
                Value::Object(fields) => {
                    let child = &fields[&key];
                    (Segment::Key(Cow::Owned(key)), child)
                }
                Value::Array(entries) => {
                    let index: usize = key.parse().expect("resolved reference index");
                    (Segment::Index(index), &entries[index])
                }
                _ => unreachable!("resolved reference path"),
            };
            parent = self.intern(parent, segment, child);
            node = child;
        }
        Some(parent)
    }

    fn into_rewrite<'key>(
        self,
        keep_key: impl Fn(Cow<'a, str>) -> Cow<'key, str>,
    ) -> Rewrite<'key> {
        let mut retained = Vec::new();
        retained.resize_with(self.paths.len(), || None);
        for path in self.candidates {
            retained[path] = Some(Rewrite {
                open_items: true,
                children: Vec::new(),
            });
        }
        // Every parent precedes its children, so only active subtrees move up.
        for (id, path) in self.paths.into_iter().enumerate().rev() {
            if let Some((parent, segment)) = path.edge
                && let Some(rewrite) = retained[id].take()
            {
                let segment = match segment {
                    Segment::Key(key) => Segment::Key(keep_key(key)),
                    Segment::Index(index) => Segment::Index(index),
                };
                retained[parent]
                    .get_or_insert_with(Rewrite::default)
                    .children
                    .push((segment, rewrite));
            }
        }
        retained[ROOT].take().expect("surviving rewrite candidate")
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
        protected: bool,
        depth: usize,
        path: impl FnOnce(&mut Self) -> Option<PathId>,
    ) -> Option<()> {
        self.spend(1)?;
        let Some(fields) = node.as_object() else {
            return Some(());
        };
        let path = path(self)?;
        if !self.visited.insert((path, protected)) {
            return Some(());
        }
        if depth > MAX_DEPTH || self.paths[path].len > MAX_DEPTH {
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

/// Normalize the JSON Schema leaves of a shared structural-tag format.
pub fn open_embedded_arrays(format: &mut Format) {
    format.visit_json_schemas(&mut |schema| open_array_items(&mut schema.json_schema));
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
    fn opened_schema_borrows_on_no_change_or_abort() {
        for schema in [
            json!(true),
            json!({"type":"array", "items":{}}),
            json!({"type":"array", "unevaluatedItems":false}),
            json!({"type":"array", "allOf":[{"$ref":"#missing"}]}),
        ] {
            assert!(
                matches!(opened_schema(&schema), Cow::Borrowed(value) if std::ptr::eq(value, &schema))
            );
        }
    }

    #[test]
    fn wide_schema_shares_long_key_across_branches() {
        const BRANCHES: usize = 4096;
        let name = "x".repeat(64 * 1024);
        let schema = json!({"properties":{(name.as_str()):{
            "anyOf": vec![json!({"type":"array"}); BRANCHES]
        }}});
        let survey = Survey::collect(&schema).unwrap();
        assert_eq!(survey.paths.len(), BRANCHES + 4);
        let mut long_keys = survey.paths.iter().filter_map(|path| match &path.edge {
            Some((_, Segment::Key(key))) if key.len() == name.len() => Some(key),
            _ => None,
        });
        assert!(matches!(long_keys.next(), Some(Cow::Borrowed(key)) if *key == name.as_str()));
        assert!(long_keys.next().is_none());
        drop(survey);

        let opened = open_arrays_without_items(schema);
        let branches = opened["properties"][name.as_str()]["anyOf"]
            .as_array()
            .unwrap();
        assert_eq!(branches.len(), BRANCHES);
        for branch in branches {
            assert_eq!(branch["items"], json!({}));
        }
    }

    #[test]
    fn opens_embedded_arrays_in_memory() {
        use crate::format::{JsonSchemaFormat, JsonSchemaStyle, OptionalFormat, TagFormat};

        let mut format = Format::Tag(TagFormat {
            begin: "<args>".into(),
            content: Box::new(Format::Optional(OptionalFormat {
                content: Box::new(Format::JsonSchema(JsonSchemaFormat {
                    json_schema: json!({"type":"array", "maxItems":2}),
                    style: JsonSchemaStyle::Json,
                })),
            })),
            end: "</args>".into(),
        });
        open_embedded_arrays(&mut format);
        let Format::Tag(tag) = format else {
            panic!("expected a tag");
        };
        let Format::Optional(optional) = *tag.content else {
            panic!("expected optional content");
        };
        let Format::JsonSchema(leaf) = *optional.content else {
            panic!("expected a JSON schema");
        };
        assert_eq!(
            leaf.json_schema,
            json!({"type":"array", "maxItems":2, "items":{}})
        );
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
        let schema = json!({"prefixItems":[{"type":"array"}, {"type":"array"}],
            "unevaluatedItems":false, "$ref":"#/prefixItems/00"});
        let mut expected = schema.clone();
        expected["prefixItems"][1]["items"] = json!({});
        assert_eq!(open_arrays_without_items(schema), expected);

        let schema = json!({"properties":{"0":{"type":"array"}, "00":{"type":"array"}},
            "unevaluatedItems":false, "$ref":"#/properties/00"});
        let mut expected = schema.clone();
        expected["properties"]["0"]["items"] = json!({});
        assert_eq!(open_arrays_without_items(schema), expected);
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
