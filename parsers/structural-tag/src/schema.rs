// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Canonical local `$ref` targets for grammar backends.
//!
//! JSON Schema spells a `$ref` as a URI fragment: percent-encoded, then
//! JSON-Pointer-escaped (`~1` is `/`, `~0` is `~`). XGrammar's schema converter
//! (0.2.8, `json_schema_converter.cc`) resolves a local reference by literal
//! segment lookup instead: `#/$defs/registry~1Model~0v1%20name` looks for a key
//! spelled exactly `registry~1Model~0v1%20name`, finds nothing, and the whole
//! structural tag fails to compile — the request is rejected. A literal space or
//! `~` in a key resolves; a `/` cannot be expressed at all.
//!
//! [`canonicalize_local_refs`] rewrites the schema into the spelling the
//! converter resolves: every local `$ref` is decoded to literal segments, and a
//! `$defs` / `definitions` entry (at the root or in any subschema) whose name is
//! not a plain identifier is renamed to one, with its references following.
//! Definition names never reach the generated arguments, so the rename is
//! invisible to the model and the caller.
//!
//! The transform is all-or-nothing: the schema is analysed in full before
//! anything is rewritten, a definition is renamed only when every reference
//! that resolves to it today can be rewritten, and a schema too large or too
//! deep to analyse completely is returned exactly as written. Only
//! schema-valued keyword positions are read: an object inside `const`, `enum`,
//! `default` or `examples` is argument data and is never touched, and a
//! property named `$ref` or `$defs` is a name, not a keyword.
//!
//! Deliberate exception: when a `$ref` points INTO such literal data (a backend
//! then reads the literal as a schema, including any `$ref` it spells), the
//! schema is returned exactly as written, even if it also carries unrelated
//! escaped references. Renaming a definition the literal references would
//! break the literal's resolution, and rewriting the literal would change the
//! argument value; neither is acceptable, so the mixed case keeps today's
//! behaviour and is simply not canonicalized.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use anyhow::{Context, Result, ensure};
use serde_json::Value;

use crate::format::Format;

// A validator must use the original JSON Schema reference spelling, before
// canonicalize_local_refs rewrites it for a grammar backend.
pub(crate) use local_validation::local_validator;
#[cfg(test)]
pub(crate) use local_validation::{MAX_SCHEMA_DEPTH, safe_to_validate};

mod local_validation {
    use jsonschema::{Registry, Validator};
    use serde_json::{Value, json};
    use std::collections::HashSet;
    use std::fmt::Write;

    const GLM_SCHEMA_URI: &str = "https://tool-schema.invalid/root";
    pub(super) const GLM_DRAFT: &str = "https://json-schema.org/draft/2020-12/schema";

    struct NoExternalSchemas;

    pub(crate) const MAX_SCHEMA_DEPTH: usize = 64;
    const MAX_SCHEMA_VISITS: usize = 4096;
    const MAX_LOCAL_REFERENCE_LEN: usize = 4096;

    /// JSON Schema validators can recurse without consuming instance data when a
    /// local reference loops through applicators such as `allOf` or `not`. Reject
    /// those graphs before invoking the validator. This is a bounded structural
    /// guard, not a second schema evaluator: unknown reference scopes and graphs
    /// beyond the budget are declined before validator construction.
    struct SchemaGuard<'a> {
        root: &'a Value,
        remaining: usize,
        active: HashSet<usize>,
        has_refs: bool,
    }

    impl<'a> SchemaGuard<'a> {
        fn new(root: &'a Value) -> Self {
            Self {
                root,
                remaining: MAX_SCHEMA_VISITS,
                active: HashSet::new(),
                has_refs: false,
            }
        }

        fn spend(&mut self) -> bool {
            let Some(remaining) = self.remaining.checked_sub(1) else {
                return false;
            };
            self.remaining = remaining;
            true
        }

        fn visit(&mut self, schema: &'a Value, depth: usize) -> bool {
            if depth > MAX_SCHEMA_DEPTH || !self.spend() {
                return false;
            }
            let id = schema as *const Value as usize;
            if !self.active.insert(id) {
                return false;
            }
            let safe = self.visit_contents(schema, depth);
            self.active.remove(&id);
            safe
        }

        fn visit_contents(&mut self, schema: &'a Value, depth: usize) -> bool {
            let object = match schema {
                Value::Bool(_) => return true,
                Value::Object(object) => object,
                _ => return false,
            };
            // These keywords change how a reference resolves. Only document-local
            // JSON Pointers with an unchanged scope are proved safe here.
            if [
                "$id",
                "id",
                "$anchor",
                "$dynamicAnchor",
                "$dynamicRef",
                "$recursiveAnchor",
                "$recursiveRef",
            ]
            .iter()
            .any(|keyword| object.contains_key(*keyword))
            {
                return false;
            }
            for (keyword, value) in object {
                if !self.spend() {
                    return false;
                }
                let safe = match keyword.as_str() {
                    "$ref" => {
                        self.has_refs = true;
                        let Some(reference) = value.as_str() else {
                            return false;
                        };
                        let Some(pointer) = reference.strip_prefix('#') else {
                            return false;
                        };
                        if reference.len() > MAX_LOCAL_REFERENCE_LEN
                            || (!pointer.is_empty() && !pointer.starts_with('/'))
                            || pointer.contains('%')
                        {
                            return false;
                        }
                        let mut chars = pointer.chars();
                        while let Some(character) = chars.next() {
                            if character == '~' && !matches!(chars.next(), Some('0' | '1')) {
                                return false;
                            }
                        }
                        let Some(target) = self.root.pointer(pointer) else {
                            return false;
                        };
                        self.visit(target, depth + 1)
                    }
                    "$defs" | "definitions" | "properties" | "patternProperties"
                    | "dependentSchemas" => {
                        let Some(children) = value.as_object() else {
                            return false;
                        };
                        children.values().all(|child| self.visit(child, depth + 1))
                    }
                    "allOf" | "anyOf" | "oneOf" | "prefixItems" => {
                        let Some(children) = value.as_array() else {
                            return false;
                        };
                        children.iter().all(|child| self.visit(child, depth + 1))
                    }
                    "items" if value.is_array() => value
                        .as_array()
                        .unwrap()
                        .iter()
                        .all(|child| self.visit(child, depth + 1)),
                    "additionalProperties"
                    | "unevaluatedProperties"
                    | "propertyNames"
                    | "items"
                    | "additionalItems"
                    | "contains"
                    | "not"
                    | "if"
                    | "then"
                    | "else"
                    | "unevaluatedItems"
                    | "contentSchema" => self.visit(value, depth + 1),
                    "dependencies" => {
                        let Some(children) = value.as_object() else {
                            return false;
                        };
                        children.values().all(|child| {
                            self.spend() && (child.is_array() || self.visit(child, depth + 1))
                        })
                    }
                    _ => true,
                };
                if !safe {
                    return false;
                }
            }
            true
        }
    }

    pub(crate) fn safe_to_validate(schema: &Value) -> bool {
        SchemaGuard::new(schema).visit(schema, 0)
    }

    pub(super) fn glm_validator<'a>(
        root: &'a Value,
        node: &'a Value,
        path: &[String],
        registry: &mut Option<Registry<'a>>,
    ) -> Option<Validator> {
        let mut guard = SchemaGuard::new(root);
        if !guard.visit(node, 0) {
            return None;
        }
        let options = jsonschema::options().with_retriever(NoExternalSchemas);
        if path.is_empty() || !guard.has_refs {
            return options.build(node).ok();
        }
        if registry.is_none() {
            *registry = Some(
                Registry::new()
                    .retriever(NoExternalSchemas)
                    .add(GLM_SCHEMA_URI, root)
                    .ok()?
                    .prepare()
                    .ok()?,
            );
        }
        let pointer = path
            .iter()
            .fold(jsonschema::paths::Location::new(), |p, key| {
                p.join(key.as_str())
            });
        let mut reference = format!("{GLM_SCHEMA_URI}#");
        for byte in pointer.as_str().bytes() {
            if byte.is_ascii_alphanumeric() || b"-._~/".contains(&byte) {
                reference.push(char::from(byte));
            } else {
                write!(reference, "%{byte:02X}").unwrap();
            }
        }
        options
            .with_registry(registry.as_ref()?)
            .build(&json!({"$ref": reference}))
            .ok()
    }

    impl jsonschema::Retrieve for NoExternalSchemas {
        fn retrieve(
            &self,
            _uri: &jsonschema::Uri<String>,
        ) -> Result<Value, Box<dyn std::error::Error + Send + Sync>> {
            Err("external schemas are not retrieved during grammar construction".into())
        }
    }

    /// Build a validator only for bounded, document-local schema graphs.
    /// Invalid, cyclic, external, or scope-changing schemas are declined.
    pub(crate) fn local_validator(schema: &Value) -> Option<jsonschema::Validator> {
        if !safe_to_validate(schema) {
            return None;
        }
        jsonschema::options()
            .with_retriever(NoExternalSchemas)
            .build(schema)
            .ok()
    }
}

/// Keys that hold reusable definitions, at the root or inside a subschema.
const DEFINITION_KEYS: [&str; 2] = ["$defs", "definitions"];

/// Deeper schemas are returned as written (a grammar backend bounds them too).
const MAX_DEPTH: usize = 64;

/// Larger schemas (by node count) are returned as written.
const MAX_NODES: usize = 1 << 16;

/// Rewrite local `$ref` targets into the literal spelling grammar backends
/// resolve, renaming definition keys that cannot be referenced literally.
///
/// Non-local references (`http://…`, `other.json#/…`), references with an
/// invalid percent escape or a stray `~`, and references whose decoded segment
/// still contains a `/` outside a renamed definition are left exactly as written,
/// and a definition such a reference resolves to by literal lookup keeps its
/// name. A schema the bounded analysis cannot finish is returned unchanged.
pub fn canonicalize_local_refs(mut schema: Value) -> Value {
    if !schema.is_object() {
        return schema;
    }
    let Some(plan) = Plan::analyze(&schema) else {
        return schema;
    };
    plan.apply(&mut schema);
    schema
}

/// A pointer path from the root, one decoded key or array index per segment.
type Path = Vec<String>;

/// Every `$ref` site and definition container in the schema.
#[derive(Default)]
struct Survey {
    /// `(path to the definitions map, its keys)`.
    containers: Vec<(Path, Vec<String>)>,
    /// `(path of the object holding the `$ref`, raw text, decoded local
    /// segments)` for every string `$ref`, each site exactly once.
    refs: Vec<(Path, String, Option<Path>)>,
    /// Schema objects already visited, so a reference target reached twice is
    /// surveyed once and its `$ref` site recorded once.
    visited: BTreeSet<Path>,
    skip_unreferenced_defs: bool,
}

impl Survey {
    fn collect(schema: &Value, skip_unreferenced_defs: bool) -> Option<Self> {
        let mut survey = Self {
            skip_unreferenced_defs,
            ..Self::default()
        };
        let mut budget = MAX_NODES;
        survey.walk(schema, &mut Vec::new(), &mut budget)?;
        // A grammar backend follows a local `$ref` wherever it points, so a
        // target under an instance-valued or unknown keyword is a live schema.
        // Two targets matter: the decoded one (where the reference will point
        // once rewritten) and the literal one (where the backend resolves the
        // text as written, which is what a retained reference keeps using).
        // Walking a target can surface more references; loop until none is new.
        let mut next = 0;
        while next < survey.refs.len() {
            let (_, raw, decoded) = &survey.refs[next];
            let mut targets: Vec<Path> = Vec::new();
            if let Some(decoded) = decoded {
                targets.push(decoded.clone());
            }
            if let Some(literal) = literal_segments(raw) {
                targets.push(literal);
            }
            next += 1;
            for target in targets {
                if survey.visited.contains(&target) {
                    continue;
                }
                let Some(node) = node_at(schema, &target) else {
                    continue;
                };
                if !node.is_object() {
                    continue;
                }
                // A reference into literal data (`const`, `enum`, `default`,
                // `examples`) makes that literal a live schema for the backend
                // while its bytes stay argument data for the model. The two
                // cannot both hold once anything in the schema is renamed, so
                // the whole schema is returned as written (deliberate exception;
                // see the module docs). Proposed by keivenchang on #516.
                if !is_schema_position(schema, &target) {
                    if skip_unreferenced_defs {
                        continue;
                    }
                    return None;
                }
                let mut path = target.clone();
                survey.walk(node, &mut path, &mut budget)?;
            }
        }
        Some(survey)
    }

    /// Visit one schema. Only schema-valued keyword positions are entered;
    /// instance data (`const`, `enum`, `default`, `examples`, unknown keywords)
    /// is never read as a schema unless a `$ref` names it (see [`Self::collect`]).
    fn walk(&mut self, schema: &Value, path: &mut Path, budget: &mut usize) -> Option<()> {
        if path.len() > MAX_DEPTH {
            return None;
        }
        *budget = budget.checked_sub(1)?;
        let Value::Object(map) = schema else {
            return Some(());
        };
        if !self.visited.insert(path.clone()) {
            return Some(());
        }
        if let Some(Value::String(reference)) = map.get("$ref") {
            self.refs
                .push((path.clone(), reference.clone(), decode_local_ref(reference)));
        }
        for (key, child) in map {
            match keyword_kind(key, child) {
                KeywordKind::Instance | KeywordKind::Unknown => {}
                KeywordKind::Schema => {
                    path.push(key.clone());
                    self.walk(child, path, budget)?;
                    path.pop();
                }
                KeywordKind::SchemaList => {
                    let Some(items) = child.as_array() else {
                        continue;
                    };
                    path.push(key.clone());
                    for (index, item) in items.iter().enumerate() {
                        path.push(index.to_string());
                        self.walk(item, path, budget)?;
                        path.pop();
                    }
                    path.pop();
                }
                KeywordKind::SchemaMap => {
                    let Some(entries) = child.as_object() else {
                        continue;
                    };
                    let definitions = DEFINITION_KEYS.contains(&key.as_str());
                    if definitions && self.skip_unreferenced_defs {
                        continue;
                    }
                    path.push(key.clone());
                    if definitions {
                        self.containers
                            .push((path.clone(), entries.keys().cloned().collect()));
                    }
                    for (name, entry) in entries {
                        path.push(name.clone());
                        self.walk(entry, path, budget)?;
                        path.pop();
                    }
                    path.pop();
                }
            }
        }
        Some(())
    }
}

/// How a keyword's value relates to the schema that holds it.
#[derive(Clone, Copy)]
enum KeywordKind {
    /// Literal instance data: never a schema, even when a `$ref` points into
    /// it (`const`, `enum`, `default`, `examples`, `$ref` itself).
    Instance,
    /// A keyword this module does not know (an annotation or an extension).
    /// Not entered by the keyword walk, but a `$ref` that names a value under
    /// it is followed, because a grammar backend follows it too.
    Unknown,
    /// One subschema.
    Schema,
    /// An array of subschemas.
    SchemaList,
    /// Names mapped to subschemas; the names are data, not keywords.
    SchemaMap,
}

/// Classify a keyword per JSON Schema (draft 2020-12 plus the draft-04/07
/// spellings tool schemas still use). Unknown keywords are annotations.
fn keyword_kind(key: &str, value: &Value) -> KeywordKind {
    match key {
        "properties" | "patternProperties" | "$defs" | "definitions" | "dependentSchemas" => {
            KeywordKind::SchemaMap
        }
        // Draft-07 `dependencies` mixes schemas with property-name arrays; only
        // its object entries are schemas, which `walk` already requires.
        "dependencies" => KeywordKind::SchemaMap,
        "allOf" | "anyOf" | "oneOf" | "prefixItems" => KeywordKind::SchemaList,
        // Draft-04/07 tuple form of `items` is a list; otherwise one schema.
        "items" => {
            if value.is_array() {
                KeywordKind::SchemaList
            } else {
                KeywordKind::Schema
            }
        }
        "additionalProperties"
        | "additionalItems"
        | "unevaluatedProperties"
        | "unevaluatedItems"
        | "contains"
        | "propertyNames"
        | "not"
        | "if"
        | "then"
        | "else"
        | "contentSchema" => KeywordKind::Schema,
        "const" | "enum" | "default" | "examples" | "$ref" => KeywordKind::Instance,
        _ => KeywordKind::Unknown,
    }
}

/// Lower finite `allOf` intersections that XGrammar cannot enforce in `glm_xml`.
pub fn normalize_glm_all_of(mut schema: Value) -> Result<Value> {
    if !schema.is_object() {
        return Ok(schema);
    }
    let Some(survey) = Survey::collect(&schema, true) else {
        ensure!(
            !contains_reachable_all_of(&schema),
            "GLM schema exceeds the allOf analysis budget"
        );
        return Ok(schema);
    };
    let mut edits = Vec::new();
    {
        let mut registry = None;
        let mut standard_dialect = None;
        let mut unevaluated = None;
        // Descendants precede their parents, but each proof sees the original document.
        for path in survey.visited.iter().rev() {
            let node = node_at(&schema, path).unwrap();
            let Some(branches) = node.get("allOf").and_then(Value::as_array) else {
                continue;
            };
            let location = || format!("GLM allOf at #/{}", path.join("/"));
            ensure!(
                !branches.contains(&Value::Bool(false)),
                "{} contains an unsatisfiable false branch",
                location()
            );
            let Some(candidates) = conjunctive_candidates(node) else {
                if branches.contains(&Value::Bool(true)) {
                    edits.push((path, None));
                }
                continue;
            };
            ensure!(
                *standard_dialect.get_or_insert_with(|| survey.visited.iter().all(|path| {
                    node_at(&schema, path)
                        .unwrap()
                        .get("$schema")
                        .is_none_or(|draft| {
                            draft.as_str().is_some_and(|draft| {
                                draft.trim_end_matches('#') == local_validation::GLM_DRAFT
                            })
                        })
                })),
                "{} uses a schema dialect that cannot be validated safely",
                location()
            );
            const MAX_CANDIDATES: usize = 256;
            ensure!(
                candidates.len() <= MAX_CANDIDATES,
                "{} exceeds {MAX_CANDIDATES} finite candidates",
                location()
            );
            let validator = local_validation::glm_validator(&schema, node, path, &mut registry)
                .with_context(|| format!("{} cannot be validated safely", location()))?;
            let mut values = Vec::new();
            for candidate in candidates {
                if validator.is_valid(candidate)
                    && !values
                        .iter()
                        .any(|value| jsonschema::json::cmp::equal(value, candidate))
                {
                    values.push(candidate.clone());
                }
            }
            ensure!(
                !values.is_empty(),
                "{} has no valid finite candidates",
                location()
            );
            // An enclosing unevaluated* assertion can observe annotations lost by this rewrite.
            if values
                .iter()
                .any(|value| value.is_object() || value.is_array())
            {
                let sensitive = unevaluated.get_or_insert_with(|| {
                    survey
                        .visited
                        .iter()
                        .filter(|path| {
                            let node = node_at(&schema, path).unwrap();
                            node.get("unevaluatedProperties").is_some()
                                || node.get("unevaluatedItems").is_some()
                        })
                        .collect::<Vec<_>>()
                });
                ensure!(
                    sensitive.iter().all(|other| other.starts_with(path)),
                    "{} cannot preserve unevaluated array or object constraints",
                    location()
                );
            }
            let finite = if values.len() == 1 {
                ("const", values.pop().unwrap())
            } else {
                ("enum", Value::Array(values))
            };
            edits.push((path, Some(finite)));
        }
    }
    if !edits.is_empty() && !survey.refs.is_empty() {
        let refs = Survey::collect(&schema, false)
            .context("GLM allOf cannot preserve local references")?;
        ensure!(
            refs.visited.iter().all(|path| {
                let node = node_at(&schema, path).unwrap();
                ["$id", "id", "$anchor", "$dynamicAnchor", "$recursiveAnchor"]
                    .iter()
                    .all(|keyword| node.get(keyword).is_none())
            }),
            "GLM allOf cannot preserve scoped references"
        );
        let targets: BTreeSet<_> = refs
            .refs
            .into_iter()
            .flat_map(|(_, raw, decoded)| decoded.into_iter().chain(literal_segments(&raw)))
            .collect();
        for (path, finite) in &edits {
            // Removing a branch or shifting an array index must not retarget a pointer.
            let loses_target = targets
                .range((*path).clone()..)
                .take_while(|target| target.starts_with(path))
                .any(|target| {
                    target.get(path.len()).is_some_and(|key| {
                        if finite.is_some() {
                            !keep_glm_keyword(key)
                        } else {
                            key == "allOf"
                        }
                    })
                });
            ensure!(
                !loses_target,
                "GLM allOf at #/{} contains a local reference target",
                path.join("/")
            );
        }
    }
    for (path, finite) in edits {
        let object = node_at_mut(&mut schema, path)
            .unwrap()
            .as_object_mut()
            .unwrap();
        if let Some((keyword, value)) = finite {
            object.retain(|key, _| keep_glm_keyword(key));
            object.insert(keyword.into(), value);
        } else if let Some(Value::Array(branches)) = object.get_mut("allOf") {
            branches.retain(|branch| branch != &Value::Bool(true));
            if branches.is_empty() {
                object.remove("allOf");
            }
        }
    }
    Ok(schema)
}

fn contains_reachable_all_of(schema: &Value) -> bool {
    let mut pending = vec![schema];
    let mut visited: HashSet<*const Value> = HashSet::new();
    while let Some(node) = pending.pop() {
        if !visited.insert(std::ptr::from_ref(node)) {
            continue;
        }
        let Value::Object(fields) = node else {
            continue;
        };
        if fields.contains_key("allOf") {
            return true;
        }
        if let Some(reference) = fields.get("$ref").and_then(Value::as_str) {
            for path in decode_local_ref(reference)
                .into_iter()
                .chain(literal_segments(reference))
            {
                if let Some(target) = schema_position_at(schema, &path)
                    && target.is_object()
                {
                    pending.push(target);
                }
            }
        }
        for (key, child) in fields {
            match keyword_kind(key, child) {
                KeywordKind::Schema if child.is_object() => pending.push(child),
                KeywordKind::SchemaList => {
                    if let Some(items) = child.as_array() {
                        pending.extend(items.iter().filter(|item| item.is_object()));
                    }
                }
                KeywordKind::SchemaMap if !DEFINITION_KEYS.contains(&key.as_str()) => {
                    if let Some(entries) = child.as_object() {
                        pending.extend(entries.values().filter(|entry| entry.is_object()));
                    }
                }
                _ => {}
            }
        }
    }
    false
}

fn conjunctive_candidates(node: &Value) -> Option<&[Value]> {
    if let Some(value) = node.get("const") {
        return Some(std::slice::from_ref(value));
    }
    if let Some(values) = node.get("enum").and_then(Value::as_array) {
        return Some(values);
    }
    node.get("allOf")?
        .as_array()?
        .iter()
        .find_map(conjunctive_candidates)
}

fn keep_glm_keyword(key: &str) -> bool {
    DEFINITION_KEYS.contains(&key)
        || matches!(
            key,
            "$schema"
                | "$comment"
                | "title"
                | "description"
                | "default"
                | "examples"
                | "deprecated"
                | "readOnly"
                | "writeOnly"
        )
}

/// Definition renames, keyed by container path and original name.
type Renames = BTreeMap<(Path, String), String>;

/// What to change, decided before anything is touched.
struct Plan {
    renames: Renames,
    /// Every decodable `$ref` site as `(path of the holding object, raw text)`;
    /// each is rewritten once, from its original spelling.
    sites: Vec<(Path, String)>,
}

impl Plan {
    fn analyze(schema: &Value) -> Option<Self> {
        let survey = Survey::collect(schema, false)?;

        // Start from every definition that cannot be referenced literally, then
        // withdraw a rename while some reference that is kept as written passes
        // through that definition by literal lookup (an invalid escape, or a
        // decoded `/` outside a renamed key): a retained reference anywhere on a
        // definition's path pins that definition. Each round only removes
        // candidates, so this terminates.
        let mut candidates: BTreeSet<(Path, String)> = survey
            .containers
            .iter()
            .flat_map(|(path, keys)| {
                keys.iter()
                    .filter(|key| !is_plain_identifier(key))
                    .map(|key| (path.clone(), key.clone()))
            })
            .collect();
        loop {
            let pinned: Vec<(Path, String)> = survey
                .refs
                .iter()
                .filter(|(_, raw, decoded)| {
                    !rewritable(decoded.as_deref(), &survey.containers, &candidates) && raw != "#"
                })
                .flat_map(|(_, raw, _)| literal_targets(raw, &survey.containers))
                .filter(|target| candidates.contains(target))
                .collect();
            if pinned.is_empty() {
                break;
            }
            for target in pinned {
                candidates.remove(&target);
            }
        }

        let mut renames = Renames::new();
        for (path, keys) in &survey.containers {
            let mut taken: BTreeSet<String> = keys.iter().cloned().collect();
            for key in keys {
                if !candidates.contains(&(path.clone(), key.clone())) {
                    continue;
                }
                let base: String = key
                    .chars()
                    .map(|c| if is_plain_char(c) { c } else { '_' })
                    .collect();
                let mut candidate = base.clone();
                let mut suffix = 2;
                while taken.contains(&candidate) {
                    candidate = format!("{base}_{suffix}");
                    suffix += 1;
                }
                taken.insert(candidate.clone());
                renames.insert((path.clone(), key.clone()), candidate);
            }
        }
        let sites = survey
            .refs
            .into_iter()
            .filter(|(_, _, decoded)| decoded.is_some())
            .map(|(site, raw, _)| (site, raw))
            .collect();
        Some(Self { renames, sites })
    }

    fn apply(&self, schema: &mut Value) {
        // Deepest container first: every path here is an ORIGINAL pointer path,
        // and renaming an ancestor definition would make the path to a container
        // nested inside it unresolvable.
        let mut containers: Vec<Path> = self
            .renames
            .keys()
            .map(|(path, _)| path.clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        containers.sort_by_key(|path| std::cmp::Reverse(path.len()));
        // Each surveyed site is rewritten exactly once from its original text, so
        // a site reachable through several references (an ancestor target and the
        // site itself) is never decoded twice.
        for (site, raw) in &self.sites {
            let Some(canonical) = self.canonical_ref(raw, &containers) else {
                continue;
            };
            if let Some(Value::Object(map)) = node_at_mut(schema, site) {
                map.insert("$ref".to_string(), Value::String(canonical));
            }
        }
        for path in &containers {
            let Some(Value::Object(definitions)) = node_at_mut(schema, path) else {
                continue;
            };
            let entries = std::mem::take(definitions);
            for (name, definition) in entries {
                let name = self
                    .renames
                    .get(&(path.clone(), name.clone()))
                    .cloned()
                    .unwrap_or(name);
                definitions.insert(name, definition);
            }
        }
    }

    /// The literal-segment spelling of a local reference, or `None` when it is
    /// not local, cannot be decoded, would still hold a `/`, or would not change.
    fn canonical_ref(&self, reference: &str, containers: &[Path]) -> Option<String> {
        let original = decode_local_ref(reference)?;
        // Every container is matched against the ORIGINAL decoded segments, so a
        // definition nested inside a renamed definition is still found and
        // renamed in the same pass.
        let mut segments = original.clone();
        for path in containers {
            if original.len() > path.len()
                && original[..path.len()] == path[..]
                && let Some(renamed) = self
                    .renames
                    .get(&(path.clone(), original[path.len()].clone()))
            {
                segments[path.len()] = renamed.clone();
            }
        }
        if segments.iter().any(|segment| segment.contains('/')) {
            return None;
        }
        let canonical = format!("#/{}", segments.join("/"));
        (canonical != reference).then_some(canonical)
    }
}

/// Whether a reference will be rewritten once `candidates` are renamed: it
/// decodes, and every decoded `/` sits in a key position that is being renamed.
fn rewritable(
    decoded: Option<&[String]>,
    containers: &[(Path, Vec<String>)],
    candidates: &BTreeSet<(Path, String)>,
) -> bool {
    let Some(segments) = decoded else {
        return false;
    };
    segments.iter().enumerate().all(|(index, segment)| {
        !segment.contains('/')
            || containers.iter().any(|(path, _)| {
                path.len() == index
                    && segments[..index] == path[..]
                    && candidates.contains(&(path.clone(), segment.clone()))
            })
    })
}

/// The segments a backend looks up for a reference kept as written: the raw
/// text split on `/`, with no decoding at all.
fn literal_segments(raw: &str) -> Option<Path> {
    Some(
        raw.strip_prefix("#/")?
            .split('/')
            .map(str::to_string)
            .collect(),
    )
}

/// Every definition a reference left as written passes through by literal
/// segment lookup: the one it names and each ancestor definition on its path.
fn literal_targets(raw: &str, containers: &[(Path, Vec<String>)]) -> Vec<(Path, String)> {
    let Some(segments) = literal_segments(raw) else {
        return Vec::new();
    };
    containers
        .iter()
        .filter(|(path, keys)| {
            segments.len() > path.len()
                && segments[..path.len()] == path[..]
                && keys.contains(&segments[path.len()])
        })
        .map(|(path, _)| (path.clone(), segments[path.len()].clone()))
        .collect()
}

/// Whether the value at `path` may be read as a schema: the path must not pass
/// through literal instance data (`const`, `enum`, `default`, `examples`), whose
/// contents are argument values the model must reproduce, not constraints.
/// Unknown keywords are passable, because a backend follows a `$ref` into them.
fn is_schema_position(root: &Value, path: &[String]) -> bool {
    schema_position_at(root, path).is_some()
}

fn schema_position_at<'a>(root: &'a Value, path: &[String]) -> Option<&'a Value> {
    let mut node = root;
    let mut index = 0;
    while let Some(key) = path.get(index) {
        let child = node.as_object()?.get(key)?;
        match keyword_kind(key, child) {
            KeywordKind::Instance => return None,
            KeywordKind::Schema | KeywordKind::Unknown => {
                node = child;
                index += 1;
            }
            KeywordKind::SchemaList | KeywordKind::SchemaMap => {
                // The container itself is not a schema; its next segment is.
                node = child_at(child, path.get(index + 1)?)?;
                index += 2;
            }
        }
    }
    Some(node)
}

fn child_at<'a>(node: &'a Value, segment: &str) -> Option<&'a Value> {
    match node {
        Value::Object(map) => map.get(segment),
        Value::Array(items) => items.get(segment.parse::<usize>().ok()?),
        _ => None,
    }
}

fn node_at<'a>(root: &'a Value, path: &[String]) -> Option<&'a Value> {
    path.iter()
        .try_fold(root, |node, segment| child_at(node, segment))
}

fn node_at_mut<'a>(root: &'a mut Value, path: &[String]) -> Option<&'a mut Value> {
    path.iter().try_fold(root, |node, segment| match node {
        Value::Object(map) => map.get_mut(segment),
        Value::Array(items) => items.get_mut(segment.parse::<usize>().ok()?),
        _ => None,
    })
}

/// Canonicalize every JSON schema embedded in an already-built format tree.
///
/// For a grammar that resolves references itself before emitting JSON schema
/// nodes (Kimi K3 inlines string arguments from the escaped `$ref` spelling),
/// the tool schema must reach that grammar as written; only the schemas it
/// hands on to the backend are canonicalized, here, afterwards.
pub fn canonicalize_embedded_schemas(format: &mut Format) {
    match format {
        Format::JsonSchema(schema) => {
            let json_schema = std::mem::take(&mut schema.json_schema);
            schema.json_schema = canonicalize_local_refs(json_schema);
        }
        Format::Tag(tag) => canonicalize_embedded_schemas(&mut tag.content),
        Format::TriggeredTags(tags) => {
            for tag in &mut tags.tags {
                canonicalize_embedded_schemas(&mut tag.content);
            }
        }
        Format::TagsWithSeparator(tags) => {
            for tag in &mut tags.tags {
                canonicalize_embedded_schemas(&mut tag.content);
            }
        }
        Format::Sequence(sequence) => {
            for element in &mut sequence.elements {
                canonicalize_embedded_schemas(element);
            }
        }
        Format::Or(or) => {
            for element in &mut or.elements {
                canonicalize_embedded_schemas(element);
            }
        }
        Format::Optional(optional) => canonicalize_embedded_schemas(&mut optional.content),
        Format::Star(star) => canonicalize_embedded_schemas(&mut star.content),
        Format::AnyTokens(_) | Format::AnyText(_) | Format::ConstString(_) | Format::Regex(_) => {}
    }
}

/// A definition name a grammar backend resolves verbatim and a URI fragment
/// carries without escaping.
fn is_plain_identifier(name: &str) -> bool {
    !name.is_empty() && name.chars().all(is_plain_char)
}

fn is_plain_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-')
}

/// The decoded segments of a local reference (`#/a/b`), or `None` when the
/// reference is not local or holds an invalid escape.
fn decode_local_ref(reference: &str) -> Option<Path> {
    let fragment = reference.strip_prefix('#')?;
    // URI percent-decoding precedes JSON Pointer's `~0`/`~1` decoding.
    let pointer = percent_decode(fragment)?;
    let path = pointer.strip_prefix('/')?;
    path.split('/').map(unescape_pointer_segment).collect()
}

/// Decode `%XX` escapes; `None` on a malformed escape or invalid UTF-8.
fn percent_decode(text: &str) -> Option<String> {
    if !text.contains('%') {
        return Some(text.to_string());
    }
    let mut bytes = text.bytes();
    let mut decoded = Vec::with_capacity(text.len());
    while let Some(byte) = bytes.next() {
        decoded.push(if byte == b'%' {
            let high = char::from(bytes.next()?).to_digit(16)?;
            let low = char::from(bytes.next()?).to_digit(16)?;
            ((high << 4) | low) as u8
        } else {
            byte
        });
    }
    String::from_utf8(decoded).ok()
}

/// RFC 6901: `~1` is `/`, `~0` is `~`; any other `~` is malformed.
fn unescape_pointer_segment(segment: &str) -> Option<String> {
    let mut out = String::with_capacity(segment.len());
    let mut chars = segment.chars();
    while let Some(c) = chars.next() {
        if c != '~' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('0') => out.push('~'),
            Some('1') => out.push('/'),
            _ => return None,
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn normalizes_every_glm_matrix_all_of_constant_as_a_string() {
        for value in [
            "auto",
            "\"hello\"",
            "{\"x\":1}",
            "[1,2]",
            "42",
            "true",
            "null",
            "  spaced  ",
            "café",
            "&lt;",
        ] {
            let schema = json!({"type": "object", "properties": {"value": {
                "allOf": [{"const": value}, {"minLength": 0}]
            }}});
            assert_eq!(
                normalize_glm_all_of(schema).unwrap()["properties"]["value"],
                json!({"const": value})
            );
        }
    }

    #[test]
    fn finds_candidates_in_either_order_and_in_required_conjunctions() {
        for schema in [
            json!({"allOf": [{"minLength": 0}, {"const": "auto"}]}),
            json!({"const": "auto", "allOf": [true, {"minLength": 0}]}),
            json!({"allOf": [{"allOf": [{"const": "auto"}, {"minLength": 0}]}, {"type": "string"}]}),
        ] {
            assert_eq!(
                normalize_glm_all_of(schema).unwrap(),
                json!({"const": "auto"})
            );
        }
    }

    #[test]
    fn filters_finite_candidates_against_the_whole_conjunction() {
        for (schema, expected) in [
            (
                json!({"description": "Mode", "type": "string", "maxLength": 4,
                    "allOf": [{"enum": ["slow", "fast", "slow", 42, "s", "longer", "else"]},
                              {"minLength": 4, "pattern": "^[fs]"}]}),
                json!({"description": "Mode", "enum": ["slow", "fast"]}),
            ),
            (
                json!({"type": "integer", "exclusiveMinimum": 2, "exclusiveMaximum": 8,
                    "allOf": [{"enum": [2, 3, 4, 6, 8, 10]}, {"multipleOf": 2, "maximum": 9}]}),
                json!({"enum": [4, 6]}),
            ),
            (
                json!({"minItems": 2, "uniqueItems": true, "allOf": [
                    {"enum": [[1], [1, 1], [1, 2], [1, 2, 3]]}, {"maxItems": 2}]}),
                json!({"const": [1, 2]}),
            ),
            (
                json!({"required": ["x"], "allOf": [
                    {"enum": [{}, {"x": 1}, {"x": 1, "extra": true}, {"x": "1"}]},
                    {"properties": {"x": {"type": "integer"}}, "additionalProperties": false}]}),
                json!({"const": {"x": 1}}),
            ),
            (
                json!({"allOf": [{"enum": ["auto", 2, {}]}],
                    "oneOf": [{"type": "string"}, {"const": "auto"}, {"type": "integer"}]}),
                json!({"const": 2}),
            ),
        ] {
            assert_eq!(
                normalize_glm_all_of(schema.clone()).unwrap(),
                expected,
                "{schema}"
            );
        }
    }

    #[test]
    fn rejects_unsatisfiable_and_unprovable_finite_conjunctions() {
        for schema in [
            json!({"allOf": [{"const": "auto"}, {"minLength": 10}]}),
            json!({"allOf": [{"const": "a"}, {"const": "b"}]}),
            json!({"allOf": [{"const": "42"}, {"type": "integer"}]}),
            json!({"allOf": [true, false]}),
            json!({"allOf": [{"const": "auto"}, {"$ref": "#/$defs/Missing"}]}),
            json!({"allOf": [{"const": "auto"}, {"$dynamicRef": "#mode"}]}),
        ] {
            assert!(normalize_glm_all_of(schema.clone()).is_err(), "{schema}");
        }
    }

    #[test]
    fn keeps_nonfinite_conjunctions_and_strips_only_true() {
        for branch in [
            json!({"minLength": 1}),
            json!({"anyOf": [{"const": "x"}, {"type": "integer"}]}),
            json!({"oneOf": [{"enum": ["x"]}, {"type": "integer"}]}),
            json!({"not": {"const": "x"}}),
        ] {
            let expected = json!({"allOf": [branch, {"maxLength": 5}]});
            let schema = json!({"allOf": [true, branch, {"maxLength": 5}]} );
            assert_eq!(normalize_glm_all_of(schema).unwrap(), expected);
        }
        assert_eq!(
            normalize_glm_all_of(json!({"allOf": [true, true]})).unwrap(),
            json!({})
        );
    }

    #[test]
    fn proves_local_refs_in_the_original_schema_and_preserves_targets() {
        let schema = json!({
            "$defs": {"Length~1": {"minLength": 4}},
            "properties": {
                "value": {"allOf": [{"enum": ["no", "auto"]}, {"$ref": "#/$defs/Length~01"}]},
                "copy": {"$ref": "#/$defs/Length~01"}
            }
        });
        let mut expected = schema.clone();
        expected["properties"]["value"] = json!({"const": "auto"});
        assert_eq!(normalize_glm_all_of(schema).unwrap(), expected);
    }

    #[test]
    fn validates_all_of_at_escaped_property_paths() {
        let schema = json!({
            "$defs": {"Min": {"minLength": 4}, "Max": {"maxLength": 3}},
            "properties": {
                "a/b": {"allOf": [{"enum": ["no", "auto"]}, {"$ref": "#/$defs/Min"}]},
                "a~b": {"allOf": [{"enum": ["no", "auto"]}, {"$ref": "#/$defs/Max"}]},
                "a~1b": {"const": "wrong"},
                "a~0b": {"const": "wrong"}
            }
        });
        let mut expected = schema.clone();
        expected["properties"]["a/b"] = json!({"const": "auto"});
        expected["properties"]["a~b"] = json!({"const": "no"});
        assert_eq!(normalize_glm_all_of(schema).unwrap(), expected);
    }

    #[test]
    fn normalizes_all_of_only_in_reachable_definitions() {
        for key in DEFINITION_KEYS {
            for branches in [
                json!([false]),
                json!([{"const": "auto"}, {"minLength": 10}]),
            ] {
                let mut schema = json!({"type": "object", key: {"Unused": {"allOf": branches}}});
                assert_eq!(normalize_glm_all_of(schema.clone()).unwrap(), schema);

                let target = format!("#/{key}/Used");
                schema[key]["Used"] = json!({"allOf": branches});
                schema[key]["Alias"] = json!({"$ref": target});
                for reference in [target.clone(), format!("#/{key}/Alias")] {
                    schema["properties"]["mode"] = json!({"$ref": reference});
                    let error = normalize_glm_all_of(schema.clone())
                        .unwrap_err()
                        .to_string();
                    assert!(error.contains(&target), "{reference}: {error}");
                }
            }
        }
    }

    #[test]
    fn oversized_schemas_without_all_of_are_returned_unchanged() {
        let mut deep = json!({"type": "integer"});
        for _ in 0..=MAX_DEPTH {
            deep = json!({"items": deep});
        }
        let wide = json!({"anyOf": vec![json!({}); MAX_NODES]});
        let assert_budget_error = |schema| {
            let error = normalize_glm_all_of(schema).unwrap_err().to_string();
            assert!(error.contains("analysis budget"), "{error}");
        };
        for mut schema in [deep, wide] {
            assert!(Survey::collect(&schema, true).is_none());
            assert_eq!(normalize_glm_all_of(schema.clone()).unwrap(), schema);

            schema["const"] = json!({"allOf": [false]});
            schema["$ref"] = json!("#/const");
            schema["$defs"] = json!({"Unused": {"allOf": [false]}});
            schema["definitions"] = json!({"Unused": {"allOf": [false]}});
            schema["properties"] = json!({"allOf": {"type": "string"}});
            assert_eq!(normalize_glm_all_of(schema.clone()).unwrap(), schema);

            let mut active = schema.clone();
            active["allOf"] = json!([false]);
            assert_budget_error(active);

            let mut referenced = schema.clone();
            referenced["$ref"] = json!("#/$defs/Used");
            referenced["$defs"]["Used"] = json!({"allOf": [false]});
            assert_budget_error(referenced);

            if schema.get("anyOf").is_some() {
                schema["anyOf"][MAX_NODES - 1]["allOf"] = json!([false]);
            } else {
                let mut leaf = &mut schema;
                for _ in 0..=MAX_DEPTH {
                    leaf = &mut leaf["items"];
                }
                leaf["allOf"] = json!([false]);
            }
            assert_budget_error(schema);
        }
    }

    #[test]
    fn reachable_all_of_matches_survey() {
        let all_of = json!({"allOf": [false]});
        let cycle = json!({
            "$ref": "#/$defs/A",
            "$defs": {"A": {"$ref": "#/$defs/B"}, "B": {"$ref": "#/$defs/A"}}
        });
        let mut cycle_with_all_of = cycle.clone();
        cycle_with_all_of["$defs"]["B"]["allOf"] = json!([false]);

        for (schema, expected) in [
            (
                json!({"$ref": "#/custom/$defs/Used", "custom": {"$defs": {"Used": all_of}}}),
                true,
            ),
            (json!({"$ref": "#/custom%ZZ", "custom%ZZ": all_of}), true),
            (
                json!({"$ref": "#/custom%20name", "custom name": all_of, "custom%20name": {}}),
                true,
            ),
            (
                json!({"$ref": "#/custom%20name", "custom name": {}, "custom%20name": all_of}),
                true,
            ),
            (
                json!({"$ref": "#/properties", "properties": {"allOf": {"type": "string"}}}),
                false,
            ),
            (json!({"$ref": "#"}), false),
            (json!({"$ref": "#", "items": all_of}), true),
            (cycle, false),
            (cycle_with_all_of, true),
        ] {
            let survey = Survey::collect(&schema, true).unwrap();
            let surveyed = survey
                .visited
                .iter()
                .any(|path| node_at(&schema, path).unwrap().get("allOf").is_some());
            assert_eq!(surveyed, expected, "{schema}");
            assert_eq!(contains_reachable_all_of(&schema), surveyed, "{schema}");
        }
    }

    #[test]
    fn fails_closed_when_lowering_would_remove_a_local_pointer_target() {
        let mut schema = json!({
            "$defs": {"Mode": {"allOf": [{"const": "auto", "$defs": {"Length": {"minLength": 0}}}]}},
            "properties": {"value": {"$ref": "#/$defs/Mode/allOf/0/$defs/Length"}}
        });
        assert_eq!(normalize_glm_all_of(schema.clone()).unwrap(), schema);
        schema["properties"]["mode"] = json!({"$ref": "#/$defs/Mode"});
        let error = normalize_glm_all_of(schema).unwrap_err().to_string();
        assert!(
            error.contains("contains a local reference target"),
            "{error}"
        );
    }

    #[test]
    fn normalizes_only_schema_positions() {
        let literal = json!({"allOf": [false]});
        let schema = json!({"properties": {
            "single": {"const": literal, "default": literal, "examples": [literal]},
            "multiple": {"allOf": [{"enum": [literal, 5]}, {"type": "object"}]}
        }});
        let mut expected = schema.clone();
        expected["properties"]["multiple"] = json!({"const": literal});
        assert_eq!(normalize_glm_all_of(schema).unwrap(), expected);
    }

    fn issue_schema() -> Value {
        json!({
            "type": "object",
            "properties": {"model_name": {"$ref": "#/$defs/registry~1Model~0v1%20name"}},
            "$defs": {"registry/Model~v1 name": {"type": "string"}},
            "required": ["model_name"]
        })
    }

    #[test]
    fn escaped_definition_is_renamed_and_its_reference_follows() {
        // ai-dynamo/dynamo#17661: the spelling XGrammar 0.2.8 compiles.
        assert_eq!(
            canonicalize_local_refs(issue_schema()),
            json!({
                "type": "object",
                "properties": {"model_name": {"$ref": "#/$defs/registry_Model_v1_name"}},
                "$defs": {"registry_Model_v1_name": {"type": "string"}},
                "required": ["model_name"]
            })
        );
    }

    #[test]
    fn plain_schema_is_unchanged() {
        let schema = json!({
            "type": "object",
            "properties": {"city": {"$ref": "#/$defs/City"}, "n": {"type": "integer"}},
            "$defs": {"City": {"type": "string"}, "my-def.v1": {"type": "boolean"}},
            "required": ["city"],
            "additionalProperties": false
        });
        assert_eq!(canonicalize_local_refs(schema.clone()), schema);
        for literal in [json!(true), json!(null), json!([1, 2]), json!("x")] {
            assert_eq!(canonicalize_local_refs(literal.clone()), literal);
        }
    }

    #[test]
    fn definitions_container_is_handled_like_defs() {
        let schema = json!({
            "type": "object",
            "properties": {"c": {"$ref": "#/definitions/Caf%C3%A9%20Menu"}},
            "definitions": {"Café Menu": {"type": "string"}}
        });
        assert_eq!(
            canonicalize_local_refs(schema),
            json!({
                "type": "object",
                "properties": {"c": {"$ref": "#/definitions/Caf__Menu"}},
                "definitions": {"Caf__Menu": {"type": "string"}}
            })
        );
    }

    #[test]
    fn percent_encoded_container_and_escapes_decode_to_the_renamed_key() {
        // `%24defs` / `%7E1` spell `$defs` / `~1`; the key itself is renamed because
        // it holds a `/`.
        let schema = json!({
            "$defs": {"A/B~C": {"type": "integer"}},
            "properties": {"v": {"$ref": "#/%24defs/A%7E1B%7E0C"}}
        });
        assert_eq!(
            canonicalize_local_refs(schema),
            json!({
                "$defs": {"A_B_C": {"type": "integer"}},
                "properties": {"v": {"$ref": "#/$defs/A_B_C"}}
            })
        );
    }

    #[test]
    fn nested_definition_containers_are_renamed_with_their_full_path() {
        // JSON Schema allows `$defs` inside a subschema; the rename is keyed by the
        // container's pointer path, not only the root.
        let schema = json!({
            "type": "object",
            "properties": {
                "outer": {
                    "type": "object",
                    "$defs": {"a/b": {"type": "integer"}, "Plain": {"type": "string"}},
                    "properties": {
                        "n": {"$ref": "#/properties/outer/$defs/a~1b"},
                        "s": {"$ref": "#/properties/outer/$defs/Plain"}
                    }
                },
                "list": {"anyOf": [{"definitions": {"x y": {"type": "boolean"}}}]},
                "flag": {"$ref": "#/properties/list/anyOf/0/definitions/x%20y"}
            }
        });
        assert_eq!(
            canonicalize_local_refs(schema),
            json!({
                "type": "object",
                "properties": {
                    "outer": {
                        "type": "object",
                        "$defs": {"a_b": {"type": "integer"}, "Plain": {"type": "string"}},
                        "properties": {
                            "n": {"$ref": "#/properties/outer/$defs/a_b"},
                            "s": {"$ref": "#/properties/outer/$defs/Plain"}
                        }
                    },
                    "list": {"anyOf": [{"definitions": {"x_y": {"type": "boolean"}}}]},
                    "flag": {"$ref": "#/properties/list/anyOf/0/definitions/x_y"}
                }
            })
        );
    }

    #[test]
    fn a_definition_keeps_its_name_while_an_unrewritable_reference_resolves_to_it() {
        // `#/$defs/Bad%ZZ` cannot be decoded, but XGrammar resolves it by literal
        // lookup today; renaming its target would make it dangle. The sibling with
        // only decodable references is still renamed.
        let schema = json!({
            "$defs": {"Bad%ZZ": {"type": "string"}, "x y": {"type": "integer"}},
            "properties": {
                "a": {"$ref": "#/$defs/Bad%ZZ"},
                "b": {"$ref": "#/$defs/x%20y"},
                "c": {"$ref": "#/$defs/x y"}
            }
        });
        assert_eq!(
            canonicalize_local_refs(schema),
            json!({
                "$defs": {"Bad%ZZ": {"type": "string"}, "x_y": {"type": "integer"}},
                "properties": {
                    "a": {"$ref": "#/$defs/Bad%ZZ"},
                    "b": {"$ref": "#/$defs/x_y"},
                    "c": {"$ref": "#/$defs/x_y"}
                }
            })
        );
    }

    #[test]
    fn non_local_and_malformed_references_are_left_alone() {
        let schema = json!({
            "$defs": {"Ok": {"type": "string"}},
            "properties": {
                "b": {"$ref": "#/$defs/Ok~"},
                "c": {"$ref": "https://example.com/schema.json#/$defs/Remote%20X"},
                "d": {"$ref": "other.json#/x"},
                "e": {"$ref": "#"},
                "f": {"$ref": 7}
            }
        });
        assert_eq!(canonicalize_local_refs(schema.clone()), schema);
    }

    #[test]
    fn references_nested_inside_definitions_and_arrays_are_rewritten() {
        let schema = json!({
            "type": "object",
            "properties": {"c": {"$ref": "#/$defs/a~1b"}},
            "$defs": {
                "a/b": {
                    "type": "object",
                    "properties": {"d": {"anyOf": [{"$ref": "#/$defs/x%20y"}, {"type": "null"}]}}
                },
                "x y": {"type": "integer"}
            }
        });
        assert_eq!(
            canonicalize_local_refs(schema),
            json!({
                "type": "object",
                "properties": {"c": {"$ref": "#/$defs/a_b"}},
                "$defs": {
                    "a_b": {
                        "type": "object",
                        "properties": {"d": {"anyOf": [{"$ref": "#/$defs/x_y"}, {"type": "null"}]}}
                    },
                    "x_y": {"type": "integer"}
                }
            })
        );
    }

    #[test]
    fn renamed_keys_do_not_collide_with_existing_or_each_other() {
        let schema = json!({
            "$defs": {"a b": {"type": "string"}, "a_b": {"type": "integer"}, "a/b": {"type": "boolean"}},
            "properties": {
                "x": {"$ref": "#/$defs/a%20b"},
                "y": {"$ref": "#/$defs/a_b"},
                "z": {"$ref": "#/$defs/a~1b"}
            }
        });
        let canonical = canonicalize_local_refs(schema);
        let defs = canonical["$defs"].as_object().unwrap();
        assert_eq!(defs.len(), 3);
        assert_eq!(defs["a_b"], json!({"type": "integer"}));
        let target = |name: &str| {
            canonical["properties"][name]["$ref"]
                .as_str()
                .unwrap()
                .to_string()
        };
        let (x, z) = (target("x"), target("z"));
        assert_eq!(target("y"), "#/$defs/a_b");
        assert_ne!(x, z);
        assert_eq!(defs[&x["#/$defs/".len()..]], json!({"type": "string"}));
        assert_eq!(defs[&z["#/$defs/".len()..]], json!({"type": "boolean"}));
    }

    #[test]
    fn a_decoded_slash_outside_a_definition_keeps_the_authored_text() {
        let schema = json!({
            "properties": {"a/b": {"type": "integer"}, "c": {"$ref": "#/properties/a~1b"}}
        });
        assert_eq!(canonicalize_local_refs(schema.clone()), schema);
    }

    #[test]
    fn a_schema_too_deep_to_analyse_is_returned_unchanged() {
        // The reference sits beyond the depth bound; renaming its target while
        // leaving it as written would break a schema XGrammar resolves today.
        let mut deep = json!({"$ref": "#/$defs/a b"});
        for _ in 0..(MAX_DEPTH + 40) {
            deep = json!({"items": deep});
        }
        let schema = json!({"$defs": {"a b": {"type": "integer"}}, "properties": {"deep": deep}});
        assert_eq!(canonicalize_local_refs(schema.clone()), schema);
    }

    #[test]
    fn a_schema_too_large_to_analyse_is_returned_unchanged() {
        let branches: Vec<Value> = (0..MAX_NODES).map(|_| json!({"type": "integer"})).collect();
        let schema = json!({
            "$defs": {"a b": {"type": "integer"}},
            "properties": {
                "big": {"anyOf": branches},
                "z": {"$ref": "#/$defs/a b"}
            }
        });
        assert_eq!(canonicalize_local_refs(schema.clone()), schema);
    }

    #[test]
    fn instance_valued_keywords_are_argument_data_not_schemas() {
        // Objects under `const`, `enum`, `default` and `examples` are values the
        // model must produce; a `$defs` or `$ref` spelled inside them is data.
        let schema = json!({
            "type": "object",
            "$defs": {"a b": {"type": "integer"}},
            "properties": {
                "p": {"const": {"$defs": {"a b": 1}, "$ref": "#/$defs/a%20b"}},
                "q": {"enum": [{"$ref": "#/$defs/a~1b"}, {"$defs": {"x/y": true}}]},
                "r": {"type": "object", "default": {"$defs": {"q/r": {}}}},
                "s": {"examples": [{"$ref": "#/%24defs/a%20b"}]},
                "t": {"$ref": "#/$defs/a%20b"}
            }
        });
        let mut expected = schema.clone();
        expected["$defs"] = json!({"a_b": {"type": "integer"}});
        expected["properties"]["t"] = json!({"$ref": "#/$defs/a_b"});
        assert_eq!(canonicalize_local_refs(schema), expected);
    }

    #[test]
    fn a_literal_reference_inside_instance_data_does_not_pin_a_definition() {
        // The `const` object spells `#/$defs/a b` but is not a reference, so the
        // definition is still renamed for the real reference.
        let schema = json!({
            "$defs": {"a b": {"type": "integer"}},
            "properties": {
                "p": {"const": {"$ref": "#/$defs/a b"}},
                "t": {"$ref": "#/$defs/a b"}
            }
        });
        assert_eq!(
            canonicalize_local_refs(schema),
            json!({
                "$defs": {"a_b": {"type": "integer"}},
                "properties": {
                    "p": {"const": {"$ref": "#/$defs/a b"}},
                    "t": {"$ref": "#/$defs/a_b"}
                }
            })
        );
    }

    #[test]
    fn property_names_that_spell_keywords_are_names() {
        // `properties.$ref` and `properties.$defs` are argument names: the first
        // is not a reference, the second is not a definition container, so the
        // non-identifier property under it is not renamed. A reference into it
        // is still decoded to the literal spelling.
        let schema = json!({
            "type": "object",
            "$defs": {"x y": {"type": "boolean"}},
            "properties": {
                "$ref": {"type": "string"},
                "$defs": {
                    "type": "object",
                    "properties": {"a b": {"type": "integer"}}
                },
                "copy": {"$ref": "#/properties/%24defs/properties/a%20b"},
                "flag": {"$ref": "#/$defs/x%20y"}
            }
        });
        assert_eq!(
            canonicalize_local_refs(schema),
            json!({
                "type": "object",
                "$defs": {"x_y": {"type": "boolean"}},
                "properties": {
                    "$ref": {"type": "string"},
                    "$defs": {
                        "type": "object",
                        "properties": {"a b": {"type": "integer"}}
                    },
                    "copy": {"$ref": "#/properties/$defs/properties/a b"},
                    "flag": {"$ref": "#/$defs/x_y"}
                }
            })
        );
    }

    #[test]
    fn a_reference_target_under_an_unknown_keyword_is_followed() {
        // PR #516 review: XGrammar follows `#/custom` wherever it points, so the
        // reference inside `custom` is live and must be rewritten with the rename.
        let schema = json!({
            "type": "object",
            "$defs": {"a b": {"type": "integer"}},
            "properties": {"v": {"$ref": "#/custom"}},
            "custom": {"$ref": "#/$defs/a b"},
            "required": ["v"]
        });
        assert_eq!(
            canonicalize_local_refs(schema),
            json!({
                "type": "object",
                "$defs": {"a_b": {"type": "integer"}},
                "properties": {"v": {"$ref": "#/custom"}},
                "custom": {"$ref": "#/$defs/a_b"},
                "required": ["v"]
            })
        );
    }

    #[test]
    fn a_reference_into_literal_data_leaves_the_literal_unchanged() {
        // PR #516 review: `value.$ref` points INTO `metadata.const`. The const is
        // the argument the model must reproduce, so the definitions spelled
        // inside it are data and are not renamed, even though they are reached.
        let schema = json!({
            "type": "object",
            "properties": {
                "metadata": {"const": {"type": "integer", "$defs": {"a b": {"type": "integer"}}}},
                "value": {"$ref": "#/properties/metadata/const"}
            },
            "required": ["metadata", "value"]
        });
        assert_eq!(canonicalize_local_refs(schema.clone()), schema);

        // A chained reference into a `default` target, next to an unrelated
        // escaped reference: the mixed schema is left whole (deliberate exception,
        // module docs). Renaming `x y` would strand the `$ref` the `default`
        // literal spells, which the backend reads once `c` points at it. (A
        // target inside `enum` behaves the same; XGrammar cannot index arrays in
        // pointers, so that shape is not probed against the backend.)
        let schema = json!({
            "type": "object",
            "$defs": {"x y": {"type": "integer"}},
            "properties": {
                "c": {"$ref": "#/properties/d/default"},
                "d": {"type": "object", "default": {"$ref": "#/$defs/x y"}},
                "e": {"enum": [{"$defs": {"p q": true}}]},
                "f": {"$ref": "#/$defs/x%20y"}
            },
            "required": ["c", "d", "e"]
        });
        assert_eq!(canonicalize_local_refs(schema.clone()), schema);
        for shape in ["enum", "examples"] {
            let schema = json!({
                "$defs": {"x y": {"type": "integer"}},
                "properties": {
                    "c": {"$ref": format!("#/properties/d/{shape}/0")},
                    "d": {shape: [{"$ref": "#/$defs/x y"}]},
                    "f": {"$ref": "#/$defs/x%20y"}
                }
            });
            assert_eq!(canonicalize_local_refs(schema.clone()), schema, "{shape}");
        }
    }

    #[test]
    fn a_literal_that_references_a_renamed_definition_keeps_the_whole_schema() {
        // PR #516 review (keivenchang): the literal `$ref` stays unchanged but
        // its external definition `a b` was renamed, so XGrammar rejected the
        // result. The schema is now returned as written.
        let schema = json!({
            "type": "object",
            "$defs": {"a b": {"type": "integer"}},
            "properties": {
                "metadata": {"const": {"$ref": "#/$defs/a b"}},
                "value": {"$ref": "#/properties/metadata/const"}
            },
            "required": ["metadata", "value"]
        });
        assert_eq!(canonicalize_local_refs(schema.clone()), schema);
    }

    #[test]
    fn literals_beside_escaped_references_still_canonicalize_when_nothing_points_at_them() {
        // Counterfactual to the exception: the same literals, but no `$ref`
        // targets them, so they are plain argument data and the escaped
        // references around them are canonicalized as usual.
        let schema = json!({
            "$defs": {"x y": {"type": "integer"}},
            "properties": {
                "a": {"$ref": "#/x-target"},
                "d": {"type": "object", "default": {"$ref": "#/$defs/x y"}},
                "e": {"enum": [{"$defs": {"p q": true}}]},
                "f": {"$ref": "#/$defs/x%20y"}
            },
            "x-target": {
                "$ref": "#/$defs/x%20y",
                "const": {"$defs": {"k l": 1}, "$ref": "#/$defs/x y"},
                "examples": [{"$ref": "#/$defs/x y"}]
            }
        });
        let mut expected = schema.clone();
        expected["$defs"] = json!({"x_y": {"type": "integer"}});
        expected["properties"]["f"] = json!({"$ref": "#/$defs/x_y"});
        expected["x-target"]["$ref"] = json!("#/$defs/x_y");
        assert_eq!(canonicalize_local_refs(schema), expected);
    }

    #[test]
    fn a_retained_reference_pins_every_definition_on_its_path() {
        // PR #516 review (rmccorm4): the undecodable reference is kept, so the
        // nested `Bad%ZZ` it reaches by literal lookup keeps its name too; only
        // the first ancestor used to be checked.
        let schema = json!({
            "type": "object",
            "$defs": {"Outer": {"$defs": {"Bad%ZZ": {"type": "integer"}}}},
            "properties": {"value": {"$ref": "#/$defs/Outer/$defs/Bad%ZZ"}},
            "required": ["value"]
        });
        assert_eq!(canonicalize_local_refs(schema.clone()), schema);

        // A non-plain ancestor on the same retained path is pinned as well.
        let schema = json!({
            "$defs": {"Out er": {"$defs": {"Bad%ZZ": {"type": "integer"}}, "x y": true}},
            "properties": {
                "value": {"$ref": "#/$defs/Out er/$defs/Bad%ZZ"},
                "other": {"$ref": "#/$defs/Out%20er/x%20y"}
            }
        });
        let mut expected = schema.clone();
        expected["properties"]["other"] = json!({"$ref": "#/$defs/Out er/x y"});
        assert_eq!(canonicalize_local_refs(schema), expected);
    }

    #[test]
    fn the_literal_target_of_an_undecodable_reference_is_surveyed() {
        // PR #516 review (rmccorm4): XGrammar resolves `#/custom%ZZ` literally, so
        // the `$ref` inside that target is live and follows the rename.
        let schema = json!({
            "type": "object",
            "$defs": {"a b": {"type": "integer"}},
            "properties": {"v": {"$ref": "#/custom%ZZ"}},
            "custom%ZZ": {"$ref": "#/$defs/a b"},
            "required": ["v"]
        });
        assert_eq!(
            canonicalize_local_refs(schema),
            json!({
                "type": "object",
                "$defs": {"a_b": {"type": "integer"}},
                "properties": {"v": {"$ref": "#/custom%ZZ"}},
                "custom%ZZ": {"$ref": "#/$defs/a_b"},
                "required": ["v"]
            })
        );
    }

    #[test]
    fn a_definition_nested_in_a_renamed_definition_is_renamed_too() {
        // PR #516 review (rmccorm4): container matching uses the original decoded
        // segments and renames are applied deepest-first, so both levels change.
        let schema = json!({
            "type": "object",
            "$defs": {"outer name": {"$defs": {"a/b": {"type": "integer"}}}},
            "properties": {"value": {"$ref": "#/$defs/outer%20name/$defs/a~1b"}},
            "required": ["value"]
        });
        assert_eq!(
            canonicalize_local_refs(schema),
            json!({
                "type": "object",
                "$defs": {"outer_name": {"$defs": {"a_b": {"type": "integer"}}}},
                "properties": {"value": {"$ref": "#/$defs/outer_name/$defs/a_b"}},
                "required": ["value"]
            })
        );
    }

    #[test]
    fn a_site_reachable_through_two_references_is_decoded_once() {
        // PR #516 review: `child` is reachable through `#/custom` and directly
        // through `#/custom/properties/child`. Rewriting it once per route decoded
        // `#/x%2520y` twice, to `#/x y` (a string), instead of once, to `#/x%20y`
        // (the integer the schema declares). The result must not depend on
        // whether the direct route (`a`) is present.
        let schema = |with_a: bool| {
            let mut properties = json!({"b": {"$ref": "#/custom"}});
            if with_a {
                properties["a"] = json!({"$ref": "#/custom/properties/child"});
            }
            json!({
                "type": "object",
                "properties": properties,
                "custom": {"type": "object", "properties": {"child": {"$ref": "#/x%2520y"}}},
                "x%20y": {"type": "integer"},
                "x y": {"type": "string"},
                "required": ["b"]
            })
        };
        for with_a in [true, false] {
            let canonical = canonicalize_local_refs(schema(with_a));
            assert_eq!(
                canonical["custom"]["properties"]["child"]["$ref"], "#/x%20y",
                "with_a={with_a}: {canonical}"
            );
            let mut expected = schema(with_a);
            expected["custom"]["properties"]["child"]["$ref"] = json!("#/x%20y");
            assert_eq!(canonical, expected, "with_a={with_a}");
        }
    }

    #[test]
    fn followed_targets_contribute_definitions_and_chained_references() {
        // The target under `x-extra` holds its own definitions and a second hop;
        // all of it is schema once referenced. The unreferenced `x-other` is data.
        let schema = json!({
            "properties": {"v": {"$ref": "#/x-extra/inner"}},
            "x-extra": {"inner": {
                "$defs": {"p q": {"$ref": "#/x-extra/inner/$defs/r~1s"}, "r/s": {"type": "integer"}},
                "$ref": "#/x-extra/inner/$defs/p%20q"
            }},
            "x-other": {"$defs": {"m n": true}, "$ref": "#/x-other/$defs/m%20n"}
        });
        assert_eq!(
            canonicalize_local_refs(schema),
            json!({
                "properties": {"v": {"$ref": "#/x-extra/inner"}},
                "x-extra": {"inner": {
                    "$defs": {"p_q": {"$ref": "#/x-extra/inner/$defs/r_s"}, "r_s": {"type": "integer"}},
                    "$ref": "#/x-extra/inner/$defs/p_q"
                }},
                "x-other": {"$defs": {"m n": true}, "$ref": "#/x-other/$defs/m%20n"}
            })
        );
    }

    #[test]
    fn embedded_schemas_in_a_format_tree_are_canonicalized() {
        let leaf = |schema: Value| {
            Format::JsonSchema(crate::format::JsonSchemaFormat {
                json_schema: schema,
                style: crate::format::JsonSchemaStyle::Json,
            })
        };
        let mut format = Format::Sequence(crate::format::SequenceFormat {
            elements: vec![
                Format::Tag(crate::format::TagFormat {
                    begin: "<a>".into(),
                    content: Box::new(leaf(issue_schema())),
                    end: "</a>".into(),
                }),
                Format::Optional(crate::format::OptionalFormat {
                    content: Box::new(Format::Or(crate::format::OrFormat {
                        elements: vec![leaf(json!(true)), leaf(issue_schema())],
                    })),
                }),
                Format::ConstString(crate::format::ConstStringFormat { value: "x".into() }),
            ],
        });
        canonicalize_embedded_schemas(&mut format);
        let text = serde_json::to_string(&format).unwrap();
        assert_eq!(
            text.matches("#/$defs/registry_Model_v1_name").count(),
            2,
            "{text}"
        );
        assert!(!text.contains("registry~1Model"), "{text}");
    }

    #[test]
    fn every_schema_valued_keyword_position_is_canonicalized() {
        let reference = json!({"$ref": "#/$defs/a%20b"});
        let schema = json!({
            "$defs": {"a b": {"type": "integer"}},
            "properties": {"p": reference},
            "patternProperties": {"^x": reference},
            "additionalProperties": reference,
            "items": [reference],
            "prefixItems": [reference],
            "contains": reference,
            "propertyNames": reference,
            "not": reference,
            "if": reference, "then": reference, "else": reference,
            "allOf": [reference], "anyOf": [reference], "oneOf": [reference],
            "dependentSchemas": {"p": reference},
            "dependencies": {"p": reference, "q": ["p"]},
            "unevaluatedProperties": reference,
            "unevaluatedItems": reference,
            "contentSchema": reference
        });
        let canonical = canonicalize_local_refs(schema);
        assert_eq!(canonical["$defs"], json!({"a_b": {"type": "integer"}}));
        let text = canonical.to_string();
        assert!(!text.contains("a%20b"), "{text}");
        assert_eq!(text.matches("#/$defs/a_b").count(), 19, "{text}");
        assert_eq!(canonical["dependencies"]["q"], json!(["p"]));
    }
}
