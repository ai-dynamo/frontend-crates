// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde_json::Value;
use std::borrow::Cow;
use std::cell::{OnceCell, RefCell};
use std::collections::HashMap;
use std::ops::Deref;
use std::sync::Arc;

// How `$ref` resolves inside one tool-parameter schema. A fragment reference
// resolves against the nearest enclosing schema that declares an `$id`, or the
// root when there is none; a reference naming an `$id` resolves inside the
// schema that declares it. The resources are found once, on first use, by one
// uncapped pass over the schema positions, so one scope should serve a whole
// tool call, and a parser that keeps its tools can keep the index across calls
// (`RefScope::index`, `RefScope::with_index`). Resources are kept as JSON
// Pointers rather than borrows, which lets a scope shared for the root also
// serve schemas composed from copies.
#[derive(Debug)]
pub(crate) struct RefScope<'a> {
    root: &'a Value,
    resources: OnceCell<Arc<SchemaIndex>>,
    // The resource of each node inside a live `Composed` schema, which has no
    // position in the root. Entries leave when their `Composed` is dropped.
    copies: RefCell<HashMap<*const Value, usize>>,
}

// The `$id` resources of one root schema. Node addresses are kept as integers,
// so an index can be shared across threads with the tools it was built from;
// it is valid only while that root stays where it was.
#[derive(Debug)]
pub(crate) struct SchemaIndex {
    // The address of the root the index describes.
    root: usize,
    // Each resource's JSON Pointer from the root; the root itself is first.
    pointers: Vec<String>,
    // `$id` values as written, including the root's, mapped to their resources.
    ids: HashMap<String, usize>,
    // Absolute JSON pointers by resource and plain name. None marks a duplicate.
    anchors: Anchors,
    // The enclosing resource of each schema-position node, by address, recorded
    // only when the root embeds another resource; otherwise every node belongs
    // to the root.
    enclosing: HashMap<usize, usize>,
}

type Resources = SchemaIndex;
type Anchors = HashMap<usize, HashMap<String, Option<String>>>;

fn address(node: &Value) -> usize {
    std::ptr::from_ref(node) as usize
}

impl<'a> RefScope<'a> {
    pub(crate) fn new(root: &'a Value) -> Self {
        Self {
            root,
            resources: OnceCell::new(),
            copies: RefCell::default(),
        }
    }

    // A scope that reuses `index`, built earlier for this same root. An index
    // built for another root is ignored.
    pub(crate) fn with_index(root: &'a Value, index: Arc<SchemaIndex>) -> Self {
        let scope = Self::new(root);
        if index.root == address(root) {
            let _ = scope.resources.set(index);
        }
        scope
    }

    // This root's index, built now if no walk has needed it yet.
    pub(crate) fn index(&self) -> Arc<SchemaIndex> {
        Arc::clone(self.resources.get_or_init(|| Arc::new(self.build())))
    }

    pub(crate) fn root(&self) -> &'a Value {
        self.root
    }

    // The schema `reference`, written on the schema `from`, points to; None
    // when it cannot be resolved locally. `from` is a node of the root or of a
    // live `Composed` schema; any other copy resolves its fragment references
    // only when the root embeds no other resource.
    pub(crate) fn resolve(&self, from: &Value, reference: &str) -> Option<&'a Value> {
        let (uri, fragment) = reference.split_once('#').unwrap_or((reference, ""));
        let resources = self.resources();
        let resource = if !uri.is_empty() {
            *resources.ids.get(uri)?
        } else if resources.pointers.len() > 1 {
            self.resource_of(resources, from)?
        } else {
            0
        };
        let fragment = decode_fragment(fragment)?;
        if fragment.is_empty() || fragment.starts_with('/') {
            return resolve_pointer(self.root.pointer(&resources.pointers[resource])?, &fragment);
        }
        let pointer = resources.anchors.get(&resource)?.get(fragment.as_ref())?;
        self.root.pointer(pointer.as_deref()?)
    }

    // `{keyword: [copies of schemas]}`, whose nodes resolve references against
    // the resources of the nodes they were copied from while it lives.
    pub(crate) fn compose(&self, keyword: &str, schemas: &[&Value]) -> Composed<'_, 'a> {
        let value = Box::new(serde_json::json!({ keyword: schemas }));
        let resources = self.resources();
        let mut nodes = Vec::new();
        if resources.pointers.len() > 1
            && let Some(copies) = value.get(keyword).and_then(Value::as_array)
        {
            for (copy, original) in copies.iter().zip(schemas) {
                // A copy has the original's structure, so both walks visit
                // corresponding nodes in the same order.
                let mut originals = Vec::new();
                visit_schemas(original, None, |node, _| originals.push(node));
                visit_schemas(copy, None, |node, _| nodes.push(std::ptr::from_ref(node)));
                let start = nodes.len() - originals.len();
                for (node, original) in nodes[start..].iter().zip(originals) {
                    if let Some(resource) = self.resource_of(resources, original) {
                        self.copies.borrow_mut().insert(*node, resource);
                    }
                }
            }
        }
        Composed {
            scope: self,
            value,
            nodes,
        }
    }

    // Whether two nodes resolve fragment references in the same resource. A
    // node whose resource is unknown matches none.
    pub(crate) fn same_resource(&self, a: &Value, b: &Value) -> bool {
        let resources = self.resources();
        resources.pointers.len() == 1
            || matches!(
                (self.resource_of(resources, a), self.resource_of(resources, b)),
                (Some(a), Some(b)) if a == b
            )
    }

    fn resource_of(&self, resources: &Resources, node: &Value) -> Option<usize> {
        match resources.enclosing.get(&address(node)) {
            Some(resource) => Some(*resource),
            None => self.copies.borrow().get(&std::ptr::from_ref(node)).copied(),
        }
    }

    fn resources(&self) -> &Resources {
        self.resources.get_or_init(|| Arc::new(self.build()))
    }

    fn build(&self) -> SchemaIndex {
        let mut anchors = HashMap::new();
        let pointers = visit_schemas(self.root, Some(&mut anchors), |_, _| {});
        let mut ids = HashMap::new();
        for (index, pointer) in pointers.iter().enumerate() {
            if let Some(id) = self
                .root
                .pointer(pointer)
                .and_then(|resource| resource.get("$id"))
                .and_then(Value::as_str)
            {
                ids.entry(id.to_string()).or_insert(index);
            }
        }
        let mut enclosing = HashMap::new();
        if pointers.len() > 1 {
            visit_schemas(self.root, None, |node, resource| {
                enclosing.insert(address(node), resource);
            });
        }
        SchemaIndex {
            root: address(self.root),
            pointers,
            ids,
            anchors,
            enclosing,
        }
    }
}

// A schema `RefScope::compose` built. Its nodes resolve references through the
// scope until it is dropped.
pub(crate) struct Composed<'s, 'a> {
    scope: &'s RefScope<'a>,
    value: Box<Value>,
    nodes: Vec<*const Value>,
}

impl Deref for Composed<'_, '_> {
    type Target = Value;

    fn deref(&self) -> &Value {
        &self.value
    }
}

impl Drop for Composed<'_, '_> {
    fn drop(&mut self) {
        let mut copies = self.scope.copies.borrow_mut();
        for node in &self.nodes {
            copies.remove(node);
        }
    }
}

// One step from a parent schema to a child: the keyword, then the property name
// or array index when the keyword holds several schemas.
struct Step<'v> {
    parent: usize,
    keyword: &'v str,
    member: Option<Member<'v>>,
}

enum Member<'v> {
    Name(&'v str),
    Index(usize),
}

// Calls `visit` with every object schema reachable through schema keywords and
// the index of the resource enclosing it, and returns each resource's JSON
// Pointer, the root's first. Iterative, so deep schemas cannot exhaust the stack.
fn visit_schemas<'v>(
    root: &'v Value,
    mut anchors: Option<&mut Anchors>,
    mut visit: impl FnMut(&'v Value, usize),
) -> Vec<String> {
    let mut pointers = vec![String::new()];
    let mut steps: Vec<Step<'v>> = Vec::new();
    // Each pending schema, its enclosing resource, and the step that reached it.
    let mut pending = vec![(root, 0, None)];
    while let Some((schema, resource, step)) = pending.pop() {
        let Some(node) = schema.as_object() else {
            continue;
        };
        let resource = match step {
            Some(step) if node.get("$id").and_then(Value::as_str).is_some() => {
                pointers.push(pointer(&steps, step));
                pointers.len() - 1
            }
            _ => resource,
        };
        if let Some(index) = anchors.as_deref_mut()
            && let Some(name) = node.get("$anchor").and_then(Value::as_str)
            && valid_anchor(name)
        {
            index
                .entry(resource)
                .or_default()
                .entry(name.to_owned())
                .and_modify(|target| *target = None)
                .or_insert_with(|| Some(step.map_or_else(String::new, |at| pointer(&steps, at))));
        }
        visit(schema, resource);
        for (keyword, value) in node {
            let mut child = |member, schema| {
                steps.push(Step {
                    parent: step.unwrap_or(usize::MAX),
                    keyword: keyword.as_str(),
                    member,
                });
                pending.push((schema, resource, Some(steps.len() - 1)));
            };
            match (keyword.as_str(), value) {
                (
                    "properties" | "patternProperties" | "$defs" | "definitions"
                    | "dependentSchemas" | "dependencies",
                    Value::Object(children),
                ) => {
                    for (name, schema) in children {
                        child(Some(Member::Name(name)), schema);
                    }
                }
                ("allOf" | "anyOf" | "oneOf" | "prefixItems" | "items", Value::Array(children)) => {
                    for (index, schema) in children.iter().enumerate() {
                        child(Some(Member::Index(index)), schema);
                    }
                }
                (
                    "items"
                    | "additionalItems"
                    | "additionalProperties"
                    | "not"
                    | "if"
                    | "then"
                    | "else"
                    | "contains"
                    | "propertyNames"
                    | "unevaluatedItems"
                    | "unevaluatedProperties",
                    schema,
                ) => child(None, schema),
                _ => {}
            }
        }
    }
    pointers
}

// The JSON Pointer of the schema `steps[step]` reached.
fn pointer(steps: &[Step<'_>], mut step: usize) -> String {
    let mut tokens = Vec::new();
    while let Some(current) = steps.get(step) {
        if let Some(member) = &current.member {
            tokens.push(match member {
                Member::Name(name) => escape(name),
                Member::Index(index) => index.to_string(),
            });
        }
        tokens.push(escape(current.keyword));
        step = current.parent;
    }
    tokens
        .iter()
        .rev()
        .fold(String::new(), |mut pointer, token| {
            pointer.push('/');
            pointer.push_str(token);
            pointer
        })
}

fn escape(token: &str) -> String {
    token.replace('~', "~0").replace('/', "~1")
}

// JSON Schema 2020-12 plain-name fragments.
fn valid_anchor(name: &str) -> bool {
    let mut bytes = name.bytes();
    matches!(bytes.next(), Some(b'a'..=b'z' | b'A'..=b'Z' | b'_'))
        && bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

// URI percent-decoding precedes both anchor lookup and JSON Pointer decoding.
fn decode_fragment(fragment: &str) -> Option<Cow<'_, str>> {
    if !fragment.contains('%') {
        return Some(Cow::Borrowed(fragment));
    }
    let mut bytes = fragment.bytes();
    let mut result = Vec::with_capacity(fragment.len());
    while let Some(byte) = bytes.next() {
        result.push(if byte == b'%' {
            let high = char::from(bytes.next()?).to_digit(16)?;
            let low = char::from(bytes.next()?).to_digit(16)?;
            ((high << 4) | low) as u8
        } else {
            byte
        });
    }
    String::from_utf8(result).ok().map(Cow::Owned)
}

// Resolves a JSON Pointer fragment inside one resource. A pointer that passes
// through an embedded resource or a dynamic reference scope is left unresolved.
fn resolve_pointer<'a>(resource: &'a Value, pointer: &str) -> Option<&'a Value> {
    let mut bytes = pointer.bytes();
    while let Some(byte) = bytes.next() {
        if byte == b'~' && !matches!(bytes.next(), Some(b'0' | b'1')) {
            return None;
        }
    }
    for (end, _) in pointer.char_indices().filter(|(_, ch)| *ch == '/').skip(1) {
        let step = resource.pointer(&pointer[..end])?;
        if ["$id", "$dynamicRef", "$recursiveRef"]
            .iter()
            .any(|keyword| step.get(*keyword).and_then(Value::as_str).is_some())
        {
            return None;
        }
    }
    let target = resource.pointer(pointer)?;
    matches!(target, Value::Bool(_) | Value::Object(_)).then_some(target)
}

#[cfg(test)]
mod tests {
    use super::RefScope;
    use serde_json::json;

    #[test]
    fn anchors_are_local_to_the_selected_resource() {
        let root = json!({
            "$defs": {
                "count": {"$anchor": "batchSize", "type": "integer"},
                "inner": {"$id": "urn:inner", "$defs": {
                    "size": {"$anchor": "batchSize", "type": "string"},
                    "other": {"$anchor": "private", "type": "boolean"}
                }}
            },
            "properties": {"batch_size": {"$ref": "#batchSize"}}
        });
        let scope = RefScope::new(&root);
        let inner = &root["$defs"]["inner"];
        let target = &inner["$defs"]["size"];
        assert_eq!(
            scope.resolve(&root, "#batch%53ize"),
            Some(&root["$defs"]["count"])
        );
        assert_eq!(scope.resolve(inner, "#batchSize"), Some(target));
        assert_eq!(scope.resolve(&root, "urn:inner#batchSize"), Some(target));
        assert_eq!(scope.resolve(&root, "#private"), None);
        assert_eq!(scope.resolve(&root, "urn:missing#batchSize"), None);
        assert_eq!(scope.resolve(&root, "#batchsize"), None);
        let copy = scope.compose("anyOf", &[inner]);
        assert_eq!(scope.resolve(&copy["anyOf"][0], "#batchSize"), Some(target));
    }

    #[test]
    fn unresolved_anchors_never_guess_a_target() {
        let root = json!({
            "$anchor": "root",
            "examples": [{"$anchor": "example"}],
            "default": {"$anchor": "data"},
            "$defs": {
                "one": {"$anchor": "same", "type": "string"},
                "two": {"$anchor": "same", "type": "number"},
                "bad": {"$anchor": "1bad", "type": "integer"}
            }
        });
        let scope = RefScope::new(&root);
        assert_eq!(scope.resolve(&root, "#root"), Some(&root));
        for name in ["#same", "#example", "#data", "#1bad", "#root%", "#root%FF"] {
            assert_eq!(scope.resolve(&root, name), None, "{name}");
        }
    }

    #[test]
    fn fragments_resolve_against_the_enclosing_resource() {
        let root = json!({
            "$defs": {"T": {"type": "integer"}},
            "properties": {
                "inner": {
                    "$id": "https://example.test/inner",
                    "$defs": {"T": {"type": "string"}},
                    "properties": {"x": {"$ref": "#/$defs/T"}}
                },
                "outer": {"$ref": "#/$defs/T"},
                "named": {"$ref": "https://example.test/inner#/$defs/T"},
                "missing": {"$ref": "https://example.test/other#/$defs/T"}
            }
        });
        let scope = RefScope::new(&root);
        let properties = &root["properties"];
        let inner = &properties["inner"]["properties"]["x"];
        let resolve =
            |from: &serde_json::Value| scope.resolve(from, from["$ref"].as_str().unwrap());
        assert_eq!(resolve(inner), Some(&json!({"type": "string"})));
        assert_eq!(
            resolve(&properties["outer"]),
            Some(&json!({"type": "integer"}))
        );
        assert_eq!(
            resolve(&properties["named"]),
            Some(&json!({"type": "string"}))
        );
        assert_eq!(resolve(&properties["missing"]), None);
        // A copy has no position in the root, which embeds another resource.
        assert_eq!(resolve(&inner.clone()), None);
        // A pointer from the root does not pass into the embedded resource.
        assert_eq!(scope.resolve(&root, "#/properties/inner/$defs/T"), None);
    }

    #[test]
    fn composed_copies_resolve_while_they_live() {
        let root = json!({
            "$defs": {"T": {"type": "integer"}},
            "properties": {
                "x": {"$ref": "#/$defs/T"},
                "inner": {"$id": "https://example.test/inner"}
            }
        });
        let scope = RefScope::new(&root);
        let composed = scope.compose("allOf", &[&root["properties"]["x"]]);
        assert_eq!(
            scope.resolve(&composed["allOf"][0], "#/$defs/T"),
            Some(&json!({"type": "integer"}))
        );
        drop(composed);
        assert!(scope.copies.borrow().is_empty());
    }

    #[test]
    fn without_nested_resources_every_fragment_uses_the_root() {
        let root = json!({"$id": "https://example.test/root", "$defs": {"T": {"type": "integer"}}});
        let scope = RefScope::new(&root);
        let copy = json!({"$ref": "#/$defs/T"});
        assert_eq!(
            scope.resolve(&copy, "#/$defs/T"),
            Some(&json!({"type": "integer"}))
        );
        assert_eq!(
            scope.resolve(&copy, "https://example.test/root#/$defs/T"),
            Some(&json!({"type": "integer"}))
        );
    }
}
