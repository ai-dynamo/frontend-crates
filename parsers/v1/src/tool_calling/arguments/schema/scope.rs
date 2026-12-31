// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde_json::Value;
use std::cell::OnceCell;
use std::collections::HashMap;

pub(crate) struct RefScope<'a> {
    root: &'a Value,
    resources: OnceCell<Resources<'a>>,
}

struct Resources<'a> {
    ids: HashMap<&'a str, &'a Value>,
    enclosing: Option<HashMap<*const Value, &'a Value>>,
}

impl<'a> RefScope<'a> {
    pub(crate) fn new(root: &'a Value) -> Self {
        Self {
            root,
            resources: OnceCell::new(),
        }
    }

    pub(crate) fn root(&self) -> &'a Value {
        self.root
    }

    pub(crate) fn resolve(&self, from: &Value, reference: &str) -> Option<&'a Value> {
        let (uri, fragment) = reference.split_once('#').unwrap_or((reference, ""));
        let resources = self.resources.get_or_init(|| self.index_resources());
        let resource = if !uri.is_empty() {
            *resources.ids.get(uri)?
        } else if let Some(enclosing) = &resources.enclosing {
            *enclosing.get(&std::ptr::from_ref(from))?
        } else {
            self.root
        };
        resolve_pointer(resource, fragment)
    }

    fn index_resources(&self) -> Resources<'a> {
        let mut ids = HashMap::new();
        let mut nested = false;
        visit_schemas(self.root, |schema, _| {
            if let Some(id) = schema.get("$id").and_then(Value::as_str) {
                ids.entry(id).or_insert(schema);
                nested |= !std::ptr::eq(schema, self.root);
            }
        });
        // With no embedded resource, every fragment uses the root.
        let enclosing = nested.then(|| {
            let mut enclosing = HashMap::new();
            visit_schemas(self.root, |schema, resource| {
                enclosing.insert(std::ptr::from_ref(schema), resource);
            });
            enclosing
        });
        Resources { ids, enclosing }
    }
}

// Schema maps and instance data are not themselves schema nodes.
fn visit_schemas<'a>(root: &'a Value, mut visit: impl FnMut(&'a Value, &'a Value)) {
    let mut pending = vec![(root, root)];
    while let Some((schema, parent_resource)) = pending.pop() {
        let Some(node) = schema.as_object() else {
            continue;
        };
        let resource = if node.get("$id").is_some_and(Value::is_string) {
            schema
        } else {
            parent_resource
        };
        visit(schema, resource);
        for (keyword, value) in node {
            match (keyword.as_str(), value) {
                (
                    "properties" | "patternProperties" | "$defs" | "definitions"
                    | "dependentSchemas" | "dependencies",
                    Value::Object(children),
                ) => pending.extend(children.values().map(|child| (child, resource))),
                ("allOf" | "anyOf" | "oneOf" | "prefixItems" | "items", Value::Array(children)) => {
                    pending.extend(children.iter().map(|child| (child, resource)));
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
                    child,
                ) => pending.push((child, resource)),
                _ => {}
            }
        }
    }
}

pub(crate) fn has_unsupported_schema_ref_scope(schema: &Value) -> bool {
    ["$id", "$dynamicRef", "$recursiveRef"]
        .iter()
        .any(|keyword| schema.get(*keyword).and_then(Value::as_str).is_some())
}

pub(crate) fn resolve_local_schema_ref<'a>(reference: &str, root: &'a Value) -> Option<&'a Value> {
    resolve_pointer(root, reference.strip_prefix('#')?)
}

fn resolve_pointer<'a>(resource: &'a Value, fragment: &str) -> Option<&'a Value> {
    // Decode the URI fragment before interpreting the JSON Pointer escapes.
    let decoded;
    let pointer = if fragment.contains('%') {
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
        decoded = String::from_utf8(result).ok()?;
        decoded.as_str()
    } else {
        fragment
    };
    let mut bytes = pointer.bytes();
    while let Some(byte) = bytes.next() {
        if byte == b'~' && !matches!(bytes.next(), Some(b'0' | b'1')) {
            return None;
        }
    }
    for (end, _) in pointer.char_indices().filter(|(_, ch)| *ch == '/').skip(1) {
        if has_unsupported_schema_ref_scope(resource.pointer(&pointer[..end])?) {
            return None;
        }
    }
    let target = resource.pointer(pointer)?;
    matches!(target, Value::Bool(_) | Value::Object(_)).then_some(target)
}
