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
    canonical_ids: HashMap<String, Option<&'a Value>>,
    raw_ids: HashMap<&'a str, Option<&'a Value>>,
    roots: Vec<Resource<'a>>,
    enclosing: Option<HashMap<*const Value, usize>>,
}

struct Resource<'a> {
    schema: &'a Value,
    base: Option<String>,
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
        let resource = if split_scheme(uri).0.is_some() {
            *resources.canonical_ids.get(&resolve_uri("", uri)?)?
        } else {
            let index = match &resources.enclosing {
                Some(enclosing) => *enclosing.get(&std::ptr::from_ref(from))?,
                None => 0,
            };
            let enclosing = &resources.roots[index];
            if uri.is_empty() {
                Some(enclosing.schema)
            } else if let Some(key) = resolve_uri(enclosing.base.as_deref().unwrap_or(""), uri) {
                *resources.canonical_ids.get(&key)?
            } else {
                *resources.raw_ids.get(uri)?
            }
        }?;
        resolve_pointer(resource, fragment)
    }

    fn index_resources(&self) -> Resources<'a> {
        let mut canonical_ids = HashMap::new();
        let mut raw_ids = HashMap::new();
        let mut roots = vec![Resource {
            schema: self.root,
            base: None,
        }];
        visit_schemas(self.root, |schema, parent| {
            let Some(id) = schema.get("$id").and_then(Value::as_str) else {
                return parent;
            };
            let (id, fragment) = id.split_once('#').unwrap_or((id, ""));
            if !fragment.is_empty() {
                return parent;
            }
            let base = resolve_uri(roots[parent].base.as_deref().unwrap_or(""), id);
            if let Some(key) = &base {
                canonical_ids
                    .entry(key.clone())
                    .and_modify(|target| *target = None)
                    .or_insert(Some(schema));
            } else {
                raw_ids
                    .entry(id)
                    .and_modify(|target| *target = None)
                    .or_insert(Some(schema));
            }
            let resource = Resource { schema, base };
            if std::ptr::eq(schema, self.root) {
                roots[0] = resource;
                0
            } else {
                let index = roots.len();
                roots.push(resource);
                index
            }
        });
        // Only embedded resources require tracking where each schema is enclosed.
        let enclosing = (roots.len() > 1).then(|| {
            let mut enclosing: HashMap<_, _> = roots
                .iter()
                .enumerate()
                .skip(1)
                .map(|(index, resource)| (std::ptr::from_ref(resource.schema), index))
                .collect();
            visit_schemas(self.root, |schema, parent| {
                *enclosing
                    .entry(std::ptr::from_ref(schema))
                    .or_insert(parent)
            });
            enclosing
        });
        Resources {
            canonical_ids,
            raw_ids,
            roots,
            enclosing,
        }
    }
}

// Schema maps and instance data are not themselves schema nodes.
fn visit_schemas<'a>(root: &'a Value, mut visit: impl FnMut(&'a Value, usize) -> usize) {
    let mut pending = vec![(root, 0)];
    while let Some((schema, parent_resource)) = pending.pop() {
        let Some(node) = schema.as_object() else {
            continue;
        };
        let resource = visit(schema, parent_resource);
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

struct Uri<'a> {
    scheme: Option<&'a str>,
    authority: Option<&'a str>,
    path: &'a str,
    query: Option<&'a str>,
}

impl<'a> Uri<'a> {
    fn parse(uri: &'a str) -> Self {
        let (scheme, rest) = split_scheme(uri);
        let (path, query) = rest
            .split_once('?')
            .map_or((rest, None), |(path, query)| (path, Some(query)));
        let (authority, path) = if let Some(rest) = path.strip_prefix("//") {
            let (authority, path) = rest.split_at(rest.find('/').unwrap_or(rest.len()));
            (Some(authority), path)
        } else {
            (None, path)
        };
        Self {
            scheme,
            authority,
            path,
            query,
        }
    }

    fn hierarchical_scheme(&self) -> Option<&'a str> {
        self.scheme
            .filter(|_| self.authority.is_some() || self.path.starts_with('/'))
    }
}

fn split_scheme(uri: &str) -> (Option<&str>, &str) {
    if let Some((scheme, rest)) = uri.split_once(':')
        && let Some((first, tail)) = scheme.as_bytes().split_first()
        && first.is_ascii_alphabetic()
        && tail
            .iter()
            .all(|&byte| byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'-' | b'.'))
    {
        return (Some(scheme), rest);
    }
    (None, uri)
}

// RFC 3986 section 5.2, applied to fragmentless resource keys.
fn resolve_uri(base: &str, reference: &str) -> Option<String> {
    let reference = Uri::parse(reference);
    let (scheme, authority, path, query) =
        if reference.scheme.is_some() || reference.authority.is_some() {
            let scheme = reference
                .scheme
                .or_else(|| Uri::parse(base).hierarchical_scheme())?;
            (
                scheme,
                reference.authority,
                remove_dot_segments(reference.path),
                reference.query,
            )
        } else {
            let base = Uri::parse(base);
            let scheme = base.hierarchical_scheme()?;
            let (path, query) = if reference.path.is_empty() {
                (base.path.to_owned(), reference.query.or(base.query))
            } else if reference.path.starts_with('/') {
                (remove_dot_segments(reference.path), reference.query)
            } else {
                let directory = base.path.rfind('/').map_or("/", |at| &base.path[..=at]);
                (
                    remove_dot_segments(&format!("{directory}{}", reference.path)),
                    reference.query,
                )
            };
            (scheme, base.authority, path, query)
        };
    let mut uri = scheme.to_ascii_lowercase();
    uri.push(':');
    if let Some(authority) = authority {
        uri.push_str("//");
        uri.push_str(authority);
    }
    uri.push_str(&path);
    if let Some(query) = query {
        uri.push('?');
        uri.push_str(query);
    }
    Some(uri)
}

fn remove_dot_segments(path: &str) -> String {
    let Some(rest) = path.strip_prefix('/') else {
        return path.to_owned();
    };
    let mut output = String::with_capacity(path.len());
    let mut segments = rest.split('/').peekable();
    while let Some(segment) = segments.next() {
        match segment {
            "." | ".." => {
                if segment == ".." {
                    // Each reverse search scans only the segment it removes.
                    output.truncate(output.rfind('/').unwrap_or(0));
                }
                if segments.peek().is_none() {
                    output.push('/');
                }
            }
            _ => {
                output.push('/');
                output.push_str(segment);
            }
        }
    }
    output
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn relative_ids_and_refs_use_the_enclosing_resource() {
        let root = json!({
            "$id": "https://example.org/root",
            "$defs": {
                "a": {
                    "$id": "nested/",
                    "$ref": "shared",
                    "$defs": {"text": {"$id": "shared", "type": "string"}}
                },
                "z": {"$id": "shared", "type": "integer"}
            }
        });
        let scope = RefScope::new(&root);
        let defs = &root["$defs"];
        let nested = &defs["a"];
        assert_eq!(scope.resolve(&root, "nested/"), Some(nested));
        assert_eq!(
            scope.resolve(nested, nested["$ref"].as_str().unwrap()),
            Some(&nested["$defs"]["text"])
        );
        assert_eq!(scope.resolve(&root, "shared"), Some(&defs["z"]));
    }

    #[test]
    fn root_only_scope_uses_the_root_id_as_its_base() {
        let root = json!({
            "$id": "https://example.org/root/schema.json#",
            "$defs": {"T": {"type": "string"}}
        });
        let scope = RefScope::new(&root);
        let ty = &root["$defs"]["T"];
        for reference in ["schema.json#/$defs/T", "/root/schema.json#/$defs/T"] {
            assert_eq!(scope.resolve(ty, reference), Some(ty));
        }
        assert!(scope.resources.get().unwrap().enclosing.is_none());
    }

    #[test]
    fn only_schema_ids_without_nonempty_fragments_set_bases() {
        let root = json!({
            "$id": "https://example.org/root",
            "$defs": {
                "nested": {
                    "$id": "nested/#",
                    "$defs": {
                        "T": {"type": "string"},
                        "plain": {"$id": "#anchor"},
                        "full": {"$id": "https://example.org/elsewhere#anchor"}
                    },
                    "examples": [{"$id": "https://example.org/example"}]
                },
                "elsewhere": {"$id": "https://example.org/elsewhere", "type": "boolean"}
            }
        });
        let scope = RefScope::new(&root);
        let defs = &root["$defs"];
        let nested = &defs["nested"]["$defs"];
        for name in ["plain", "full"] {
            let from = &nested[name];
            assert_eq!(scope.resolve(from, "#/$defs/T"), Some(&nested["T"]));
            assert_eq!(scope.resolve(from, "./#/$defs/T"), Some(&nested["T"]));
        }
        assert_eq!(
            scope.resolve(&root, "https://example.org/elsewhere"),
            Some(&defs["elsewhere"])
        );
        assert!(
            scope
                .resolve(&root, "https://example.org/example")
                .is_none()
        );
    }

    #[test]
    fn raw_ids_are_only_used_without_a_hierarchical_base() {
        let root = json!({
            "$defs": {
                "legacy": {"$id": "shared#", "$defs": {"T": {"type": "integer"}}},
                "nested": {
                    "$id": "https://example.org/nested/",
                    "$defs": {"T": {"$id": "canonical", "type": "string"}}
                }
            }
        });
        let scope = RefScope::new(&root);
        let nested = &root["$defs"]["nested"];
        assert_eq!(
            scope.resolve(&root, "shared#/$defs/T"),
            Some(&root["$defs"]["legacy"]["$defs"]["T"])
        );
        assert!(scope.resolve(nested, "shared").is_none());
        assert!(scope.resolve(&root, "canonical").is_none());
        let copy = nested.clone();
        assert!(scope.resolve(&copy, "canonical").is_none());
        assert!(scope.resolve(&copy, "#/$defs/T").is_none());
        assert_eq!(
            scope.resolve(&copy, "https://example.org/nested/canonical"),
            Some(&nested["$defs"]["T"])
        );
    }

    #[test]
    fn duplicate_canonical_and_raw_ids_are_ambiguous() {
        let root = json!({
            "$id": "https://example.org/root",
            "$defs": {
                "a": {"$id": "shared", "type": "string"},
                "b": {"$id": "./nested/../shared#", "type": "integer"},
                "opaque": {
                    "$id": "urn:example:scope",
                    "$defs": {
                        "legacy_a": {"$id": "shared", "type": "boolean"},
                        "legacy_b": {"$id": "shared#", "type": "null"},
                        "unique": {"$id": "unique", "type": "array"}
                    }
                }
            }
        });
        let scope = RefScope::new(&root);
        let opaque = &root["$defs"]["opaque"];
        assert!(scope.resolve(&root, "shared").is_none());
        assert!(scope.resolve(&root, "https://example.org/shared").is_none());
        assert!(scope.resolve(opaque, "shared").is_none());
        assert_eq!(
            scope.resolve(opaque, "unique"),
            Some(&opaque["$defs"]["unique"])
        );
    }

    #[test]
    fn uri_resolution_preserves_paths_queries_and_opaque_ids() {
        let base = "https://example.org/a/root?old";
        for (base, reference, expected) in [
            ("https://example.org", "a/./b/../", "https://example.org/a/"),
            (base, "../c/.", "https://example.org/c/"),
            (base, "../c/d/..", "https://example.org/c/"),
            (base, "../c", "https://example.org/c"),
            (base, "", base),
            (base, "?", "https://example.org/a/root?"),
            (base, "?q=/../x", "https://example.org/a/root?q=/../x"),
            (base, "//example.test/a//b/.", "https://example.test/a//b/"),
            (
                "",
                "HTTPS://example.org/a/../%2E",
                "https://example.org/%2E",
            ),
            ("", "urn:example:foo/../bar", "urn:example:foo/../bar"),
        ] {
            assert_eq!(
                resolve_uri(base, reference).as_deref(),
                Some(expected),
                "{base:?} + {reference:?}"
            );
        }
        assert_eq!(resolve_uri("urn:example:scope", "relative"), None);
        assert_eq!(resolve_uri("", "1example:relative"), None);
    }
}
