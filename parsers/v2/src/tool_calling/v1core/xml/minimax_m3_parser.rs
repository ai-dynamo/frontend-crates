// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{HashMap, HashSet},
    ops::Deref,
    rc::Rc,
    sync::{Arc, OnceLock},
};

use serde_json::Value;

use super::super::ToolDefinition;
use super::super::config::MiniMaxM3ParserConfig;
use crate::tool_calling::arguments::schema::scope::{
    Composed, RefScope, SchemaIndex, visit_schemas,
};
use crate::tool_calling::arguments::schema::{MAX_SCHEMA_WORK, literals_contradict_type};
use crate::tool_calling::arguments::{
    MAX_SCHEMA_DEPTH, NativeText, ParsedObject, ParsedValue, SchemaFacts, coerce_integral_number,
    normalize_decimal_spelling, parsed_json_literal, raw_number_literal,
};

// Builds the marker that introduces an individual function invocation before attributes.
fn invoke_start(config: &MiniMaxM3ParserConfig) -> String {
    format!("{}<invoke", config.namespace_token)
}

// Builds the marker that closes an individual function invocation.
fn invoke_end(config: &MiniMaxM3ParserConfig) -> String {
    format!("{}</invoke>", config.namespace_token)
}

// Builds the shared namespace prefix that starts any M3 XML-ish tag.
fn parameter_start(config: &MiniMaxM3ParserConfig) -> String {
    format!("{}<", config.namespace_token)
}

// The tools of one parser, each with its schema index built on first use and
// kept, so streamed tags and parameters do not walk the whole schema again.
#[derive(Default)]
pub(crate) struct M3Tools {
    tools: Arc<[ToolDefinition]>,
    indexes: Box<[OnceLock<Arc<SchemaIndex>>]>,
}

impl M3Tools {
    pub(crate) fn new(tools: Arc<[ToolDefinition]>) -> Self {
        let indexes = tools.iter().map(|_| OnceLock::new()).collect();
        Self { tools, indexes }
    }

    fn scope(&self, name: &str) -> Option<Rc<RefScope<'_>>> {
        let root = get_arguments_config(name, Some(&self.tools))?;
        let position = self.tools.iter().position(|tool| tool.name == name)?;
        let index = self.indexes[position].get_or_init(|| RefScope::new(root).index());
        Some(Rc::new(RefScope::with_index(root, Arc::clone(index))))
    }

    /// Type a scanner-delimited invocation without interpreting argument text as
    /// outer framing. Return JSON in source order for append-only streaming deltas.
    pub(crate) fn parse_invoke(
        &self,
        invoke: &str,
        config: &MiniMaxM3ParserConfig,
    ) -> anyhow::Result<Option<(String, String)>> {
        let Some(header) = invoke.strip_prefix(&invoke_start(config)) else {
            return Ok(None);
        };
        let Some(end) = header.find('>') else {
            return Ok(None);
        };
        let Some(name) = parse_invoke_name(&header[..end]).filter(|name| !name.is_empty()) else {
            return Ok(None);
        };
        let Some(body) = header[end + 1..].strip_suffix(&invoke_end(config)) else {
            return Ok(None);
        };
        let scope = self
            .scope(&name)
            .unwrap_or_else(|| Rc::new(RefScope::new(&NO_SCHEMA)));
        let mut parameters = parse_parameters_in(body, config, &scope)?;
        let mut arguments = String::from("{");
        for (parameter, _) in parameter_values(body, config, &scope) {
            if let Some(value) = parameters.remove(parameter) {
                if arguments.len() > 1 {
                    arguments.push(',');
                }
                arguments.push_str(&serde_json::to_string(parameter)?);
                arguments.push(':');
                arguments.push_str(&serde_json::to_string(&value)?);
            }
        }
        arguments.push('}');
        Ok(Some((name, arguments)))
    }

    /// Appends `null` for omitted keys that are required and provably nullable
    /// (M3 omits null args).
    pub(crate) fn append_required_nulls(
        &self,
        name: &str,
        arguments: String,
    ) -> anyhow::Result<String> {
        match self.scope(name) {
            Some(scope) => append_required_nulls_in(arguments, &scope),
            None => Ok(arguments),
        }
    }

    pub(crate) fn path_kind(&self, name: &str, path: &[String]) -> M3ParameterKind {
        self.scope(name)
            .map_or(M3ParameterKind::Buffered, |scope| path_kind(&scope, path))
    }
}

static NO_SCHEMA: Value = Value::Null;

fn append_required_nulls_in(arguments: String, scope: &Rc<RefScope<'_>>) -> anyhow::Result<String> {
    let root = scope.root();
    let Some(required) = root.get("required").and_then(Value::as_array) else {
        return Ok(arguments);
    };
    // Raw values: arguments may carry integers beyond 64 bits that `Value` rejects.
    let Ok(present) =
        serde_json::from_str::<HashMap<String, Box<serde_json::value::RawValue>>>(&arguments)
    else {
        return Ok(arguments);
    };
    let mut missing = Vec::new();
    for key in required.iter().filter_map(Value::as_str) {
        if present.contains_key(key) || missing.contains(&key) {
            continue;
        }
        let Some(schema) = parameter_schema_in(scope, key) else {
            continue;
        };
        let mut walker = SchemaFacts::shared(scope);
        if walker.permits_null(&schema) == Some(true) && !walker.exhausted {
            missing.push(key);
        }
    }
    if missing.is_empty() {
        return Ok(arguments);
    }
    let mut arguments = arguments;
    let close = arguments
        .pop()
        .filter(|close| *close == '}')
        .ok_or_else(|| anyhow::anyhow!("arguments are not a JSON object"))?;
    for key in missing {
        if arguments.len() > 1 {
            arguments.push(',');
        }
        arguments.push_str(&serde_json::to_string(key)?);
        arguments.push_str(":null");
    }
    arguments.push(close);
    Ok(arguments)
}

// Reads the `name` attribute from `<invoke ...>` using vLLM-compatible quoting variants.
pub(crate) fn parse_invoke_name(tag_attrs: &str) -> Option<String> {
    let attrs = tag_attrs.trim_start();
    let after_name = attrs.strip_prefix("name")?.trim_start();
    let value = after_name.strip_prefix('=')?.trim_start();

    if let Some(value) = value.strip_prefix('"') {
        return value.find('"').map(|end| value[..end].trim().to_string());
    }
    if let Some(value) = value.strip_prefix('\'') {
        return value.find('\'').map(|end| value[..end].trim().to_string());
    }

    let end = value.find(char::is_whitespace).unwrap_or(value.len());
    if end == 0 || value[..end].contains(['\'', '"']) {
        None
    } else {
        Some(value[..end].trim().to_string())
    }
}

// Iterate complete top-level parameter bodies once, respecting same-name nesting.
fn parameter_values<'a>(
    body: &'a str,
    config: &MiniMaxM3ParserConfig,
    scope: &Rc<RefScope<'_>>,
) -> Vec<(&'a str, &'a str)> {
    let parameter_start = parameter_start(config);
    let close_tags = match_close_tags(body, &config.namespace_token, scope);
    let mut values = Vec::new();
    let mut cursor = 0;
    while let Some(start_rel) = body[cursor..].find(parameter_start.as_str()) {
        let start = cursor + start_rel + parameter_start.len();
        if body[start..].starts_with('/') {
            cursor = start + 1;
            continue;
        }

        let Some(name_end_rel) = body[start..].find('>') else {
            break;
        };
        let parameter_name = &body[start..start + name_end_rel];
        if parameter_name.is_empty() {
            cursor = start + name_end_rel + 1;
            continue;
        }

        let value_start = start + name_end_rel + 1;
        let parameter_end = format!("{}</{}>", config.namespace_token, parameter_name);
        let Some(value_end) = close_tags.get(&value_start).copied().or_else(|| {
            body[value_start..]
                .find(parameter_end.as_str())
                .map(|rel| value_start + rel)
        }) else {
            break;
        };
        values.push((parameter_name, &body[value_start..value_end]));
        cursor = value_end + parameter_end.len();
    }
    values
}

// Extracts MiniMax M3 parameter tags, where each parameter name is the tag name itself.
#[cfg(test)]
fn parse_parameters(
    function_name: &str,
    body: &str,
    config: &MiniMaxM3ParserConfig,
    tools: Option<&[ToolDefinition]>,
) -> anyhow::Result<ParsedObject> {
    let root_schema = get_arguments_config(function_name, tools).unwrap_or(&NO_SCHEMA);
    parse_parameters_in(body, config, &Rc::new(RefScope::new(root_schema)))
}

// One scope serves the whole call, so its `$id` resources are found once.
fn parse_parameters_in(
    body: &str,
    config: &MiniMaxM3ParserConfig,
    scope: &Rc<RefScope<'_>>,
) -> anyhow::Result<ParsedObject> {
    let mut parameters = ParsedObject::new();

    for (parameter_name, raw_value) in parameter_values(body, config, scope) {
        let schema = parameter_schema_in(scope, parameter_name);
        let value =
            parse_parameter_value(parameter_name, raw_value, schema.as_deref(), scope, config);
        insert_parameter(&mut parameters, parameter_name.to_string(), value);
    }

    Ok(parameters)
}

// A parameter's schema: one declaration borrowed from the tool schema, or
// several composed into one.
enum ParameterSchema<'s, 'a> {
    Borrowed(&'a Value),
    Composed(Composed<'s, 'a>),
}

impl Deref for ParameterSchema<'_, '_> {
    type Target = Value;

    fn deref(&self) -> &Value {
        match self {
            Self::Borrowed(schema) => schema,
            Self::Composed(schema) => schema,
        }
    }
}

fn parameter_schema_in<'s, 'a>(
    scope: &'s Rc<RefScope<'a>>,
    name: &str,
) -> Option<ParameterSchema<'s, 'a>> {
    let root = scope.root();
    let (required, alternatives) = SchemaFacts::shared(scope).parameter_schemas(name);
    if required.len() > 1 {
        return Some(ParameterSchema::Composed(scope.compose("allOf", &required)));
    }
    match (required.first(), alternatives.as_slice()) {
        (Some(schema), _) => Some(ParameterSchema::Borrowed(schema)),
        (None, []) => root
            .get("properties")
            .filter(|value| value.is_object())
            .unwrap_or(root)
            .get(name)
            .map(ParameterSchema::Borrowed),
        (None, [schema]) => Some(ParameterSchema::Borrowed(schema)),
        (None, _) => Some(ParameterSchema::Composed(
            scope.compose("anyOf", &alternatives),
        )),
    }
}

/// Native XML does not encode whether a scalar-looking value was a string.
/// Use the same bounded schema interpretation as the parser when deciding if
/// guided generation needs JSON to preserve that distinction. Any schema whose
/// null cannot be proven or excluded stays on JSON, since the parser keeps `null`
/// as text unless null is proven; so does a string that may be null. So does a
/// literal that contradicts its declared type: the grammar would force the
/// literal's bytes, which the parser types by the declared type.
pub(crate) fn native_types_require_json(root: &Value, schema: &Value) -> bool {
    let mut walker = SchemaFacts::new(root);
    let null = walker.permits_null(schema);
    let string = walker.has_type(Some(schema), "string");
    let mixed = string
        && (null != Some(false)
            || ["integer", "number", "boolean", "object", "array"]
                .iter()
                .any(|kind| walker.has_type(Some(schema), kind)));
    mixed || null.is_none() || literals_contradict_type(schema) || walker.exhausted
}

/// Nested XML identifies an object or an array, but not which union alternative
/// it belongs to. `object_children` types a child through a union only when
/// exactly one alternative can describe an object, and `array_items` combines the
/// `items` of every alternative that can describe an array. Report unions the
/// native grammar would render as nested tags but the parser could not type, so
/// the builder keeps them on the JSON path.
pub(crate) fn native_union_children_ambiguous(root: &Value, schema: &Value) -> bool {
    let mut walker = SchemaFacts::new(root);
    // Empty objects and arrays have identical native tags, including when the
    // alternatives are expressed as a type list or reached through a reference.
    if walker.has_type(Some(schema), "object") && walker.has_type(Some(schema), "array") {
        return true;
    }
    let Some(object) = schema.as_object() else {
        return false;
    };
    for keyword in ["anyOf", "oneOf"] {
        let Some(branches) = object.get(keyword).and_then(Value::as_array) else {
            continue;
        };
        let objects = branches
            .iter()
            .filter(|branch| walker.may_describe_object(branch))
            .count();
        let arrays = branches
            .iter()
            .filter(|branch| !walker.array_items(branch).is_empty())
            .count();
        if objects > 1 || arrays > 1 {
            return true;
        }
        // Keep implicit object/array shapes on the same conservative path.
        if objects >= 1 && arrays >= 1 {
            return true;
        }
    }
    walker.exhausted
}

#[derive(Clone, Copy)]
pub(crate) enum M3ParameterKind {
    LiteralString,
    Typed,
    // Repeated array tags and unknown-schema tags can aggregate earlier values.
    Buffered,
}

/// Use the value converter's schema lookup to classify raw tag ownership and
/// whether a completed parameter is stable enough for append-only output.
fn path_kind(scope: &Rc<RefScope<'_>>, path: &[String]) -> M3ParameterKind {
    if path.len() > MAX_SCHEMA_DEPTH {
        return M3ParameterKind::Buffered;
    }
    let Some(first) = path.first() else {
        return M3ParameterKind::Buffered;
    };
    let Some(schema) = parameter_schema_in(scope, first) else {
        return M3ParameterKind::Buffered;
    };
    if path.len() == 1 {
        return schema_kind(scope, &schema);
    }
    // Nested tags only decide ownership: a tag owns its text exactly when the
    // nested parser treats it as a literal string, i.e. some child schema is one.
    let mut schemas = vec![&*schema];
    for tag in &path[1..] {
        schemas = child_schemas(scope, &schemas, tag);
        if schemas.is_empty() {
            return M3ParameterKind::Buffered;
        }
    }
    if schemas
        .iter()
        .any(|&schema| is_literal_string(Some(schema), scope))
    {
        M3ParameterKind::LiteralString
    } else {
        M3ParameterKind::Buffered
    }
}

fn schema_kind<'a>(scope: &Rc<RefScope<'a>>, schema: &'a Value) -> M3ParameterKind {
    let mut walker = SchemaFacts::shared(scope);
    let string = walker.has_type(Some(schema), "string");
    let object = walker.has_type(Some(schema), "object");
    let array = walker.has_type(Some(schema), "array");
    let scalar = walker.has_type(Some(schema), "integer")
        || walker.has_type(Some(schema), "number")
        || walker.has_type(Some(schema), "boolean");
    if string && !object && !array && !walker.exhausted {
        return M3ParameterKind::LiteralString;
    }
    if !array && (object || scalar) && !walker.exhausted {
        M3ParameterKind::Typed
    } else {
        M3ParameterKind::Buffered
    }
}

// Maps each tag's value start to its matching same-name close tag. Nested objects render
// recursively, so a child may reuse its parent's tag name; a per-name stack pairs them in
// one pass. Unbalanced openers have no entry, and callers fall back to the first close tag.
fn match_close_tags(
    body: &str,
    namespace_token: &str,
    scope: &Rc<RefScope<'_>>,
) -> HashMap<usize, usize> {
    let mut open: HashMap<&str, Vec<usize>> = HashMap::new();
    let mut matched = HashMap::new();
    let mut path = Vec::new();
    let mut cursor = 0;
    while let Some(tag_rel) = body[cursor..].find(namespace_token) {
        let tag_start = cursor + tag_rel;
        cursor = tag_start + namespace_token.len();
        let Some(tag) = body[cursor..].strip_prefix('<') else {
            continue;
        };
        let Some(name_end) = tag.find('>') else {
            break;
        };
        match tag[..name_end].strip_prefix('/') {
            Some(name) => {
                if let Some(at) = path.iter().rposition(|part| part == name) {
                    path.truncate(at);
                }
                if let Some(value_start) = open.get_mut(name).and_then(Vec::pop) {
                    matched.insert(value_start, tag_start);
                }
            }
            None => {
                let name = &tag[..name_end];
                let value_start = cursor + name_end + 2;
                path.push(name.to_string());
                if matches!(path_kind(scope, &path), M3ParameterKind::LiteralString) {
                    let close = format!("{namespace_token}</{name}>");
                    if let Some(at) = body[value_start..].find(&close) {
                        let at = value_start + at;
                        matched.insert(value_start, at);
                        cursor = at + close.len();
                        path.pop();
                        continue;
                    }
                }
                open.entry(name).or_default().push(value_start);
            }
        }
    }
    matched
}

// Preserves duplicate XML tags by collecting repeated values into arrays.
fn insert_parameter(parameters: &mut ParsedObject, key: String, value: ParsedValue) {
    if let Some(existing) = parameters.remove(&key) {
        let mut values = match existing {
            ParsedValue::Array(values) => values,
            ParsedValue::Json(Value::Array(values)) => {
                values.into_iter().map(ParsedValue::from).collect()
            }
            ParsedValue::RawJson(raw) if raw.get().trim_start().starts_with('[') => {
                serde_json::from_str::<Vec<Box<serde_json::value::RawValue>>>(raw.get())
                    .expect("validated raw array")
                    .into_iter()
                    .map(ParsedValue::RawJson)
                    .collect()
            }
            existing => vec![existing],
        };
        values.push(value);
        parameters.insert(key, ParsedValue::Array(values));
    } else {
        parameters.insert(key, value);
    }
}

// Chooses scalar conversion or nested XML parsing based on whether the value contains M3 tags.
fn parse_parameter_value<'a>(
    name: &str,
    raw: &str,
    schema: Option<&'a Value>,
    scope: &Rc<RefScope<'a>>,
    config: &MiniMaxM3ParserConfig,
) -> ParsedValue {
    let mut walker = SchemaFacts::shared(scope);
    let literal_string = walker.has_type(schema, "string")
        && !walker.has_type(schema, "object")
        && !walker.has_type(schema, "array");
    if !literal_string && raw.contains(parameter_start(config).as_str()) {
        parse_nested_in(raw, schema, scope, config)
    } else if literal_string
        && let Some(value) = nested_markup_as_json_text(
            name,
            false,
            raw,
            &schema.into_iter().collect::<Vec<_>>(),
            scope,
            config,
        )
    {
        value
    } else {
        convert_scalar_value_in(raw, schema, scope)
    }
}

// The declared string type wins, but namespace markers are special tokens and
// must not reach the client: a string body made only of balanced nested tags
// becomes the JSON text of the value those tags spell. The rewrite applies only
// when no schema that could apply to the value constrains the string's content,
// so it cannot break a `const`, `pattern`, length, or similar constraint,
// wherever it is declared. `array_element` says the value is placed into an
// array, where item schemas apply whatever its tag is called.
fn nested_markup_as_json_text<'a>(
    name: &str,
    array_element: bool,
    raw: &str,
    schemas: &[&'a Value],
    scope: &Rc<RefScope<'a>>,
    config: &MiniMaxM3ParserConfig,
) -> Option<ParsedValue> {
    // Text before the first marker would be lost.
    if !raw
        .trim_start()
        .starts_with(config.namespace_token.as_str())
    {
        return None;
    }
    let mut work = 0;
    if !schemas
        .iter()
        .all(|schema| string_content_unconstrained(schema, scope, 0, &mut work))
        || !named_string_content_unconstrained(name, array_element, scope)
    {
        return None;
    }
    nested_markup_json(raw, &config.namespace_token)
        .map(|json| ParsedValue::from(Value::String(json)))
}

// Keywords whose schemas describe the elements of an array.
const ITEM_KEYWORDS: [&str; 5] = [
    "items",
    "prefixItems",
    "additionalItems",
    "unevaluatedItems",
    "contains",
];

// The schema a fragment reference points to. Other references resolve here by
// their written `$id`, not against the declaring base, so they count as unknown.
fn fragment_target<'a>(scope: &RefScope<'a>, from: &Value, reference: &Value) -> Option<&'a Value> {
    reference
        .as_str()
        .filter(|reference| reference.starts_with('#'))
        .and_then(|reference| scope.resolve(from, reference))
}

// True when `schema` says nothing about a string's content, through `$ref` and
// every `allOf`/`anyOf`/`oneOf` branch, nor about its elements when repeated
// tags collect the value into an array. Fragment references resolve in the
// resource that declares them; other, unresolvable, dynamic, or over-budget
// schemas count as constrained.
fn string_content_unconstrained(
    schema: &Value,
    scope: &RefScope<'_>,
    depth: usize,
    work: &mut usize,
) -> bool {
    const CONTENT_KEYWORDS: [&str; 14] = [
        "const",
        "enum",
        "pattern",
        "format",
        "minLength",
        "maxLength",
        "contentEncoding",
        "contentMediaType",
        "not",
        "if",
        "$dynamicRef",
        "$recursiveRef",
        // Draft 3 applicators this check does not read.
        "extends",
        "disallow",
    ];
    *work += 1;
    if depth > MAX_SCHEMA_DEPTH || *work > MAX_SCHEMA_WORK {
        return false;
    }
    let Some(object) = schema.as_object() else {
        return schema != &Value::Bool(false);
    };
    if CONTENT_KEYWORDS.iter().any(|key| object.contains_key(*key)) {
        return false;
    }
    if let Some(reference) = object.get("$ref") {
        let Some(target) = fragment_target(scope, schema, reference) else {
            return false;
        };
        if !string_content_unconstrained(target, scope, depth + 1, work) {
            return false;
        }
    }
    ["allOf", "anyOf", "oneOf"].iter().all(|key| {
        object
            .get(*key)
            .and_then(Value::as_array)
            .is_none_or(|branches| {
                branches
                    .iter()
                    .all(|branch| string_content_unconstrained(branch, scope, depth + 1, work))
            })
    }) && ITEM_KEYWORDS.iter().all(|key| match object.get(*key) {
        Some(Value::Array(schemas)) => schemas
            .iter()
            .all(|schema| string_content_unconstrained(schema, scope, depth + 1, work)),
        Some(schema) => string_content_unconstrained(schema, scope, depth + 1, work),
        None => true,
    })
}

// True when no schema anywhere in the tool schema that could describe a value
// named `name` constrains string content: every `properties.<name>`,
// `patternProperties`, and object-valued `additionalProperties` or
// `unevaluatedProperties`, plus every item schema for `<item>` or an array
// element. Schema lookup skips ambiguous `anyOf`/`oneOf` branches, so this
// ignores where the declarations sit. A structured `const`/`enum` (which can pin
// a nested string), `uniqueItems` (two bodies can share one JSON text), Draft 3
// applicators and dialect, an `$id` or Draft 4 `id` below the root (dialects
// disagree on how it scopes references), a reference
// this walk cannot follow to a schema it visits, and over-budget checks count as
// constrained.
fn named_string_content_unconstrained(
    name: &str,
    array_element: bool,
    scope: &RefScope<'_>,
) -> bool {
    let structured = |value: &Value| value.is_object() || value.is_array();
    let mut unconstrained = true;
    let mut work = 0;
    let mut visited = HashSet::new();
    let mut targets = Vec::new();
    visit_schemas(scope.root(), |node, _| {
        visited.insert(std::ptr::from_ref(node));
        let Some(object) = node.as_object().filter(|_| unconstrained) else {
            return;
        };
        if let Some(reference) = object.get("$ref") {
            match fragment_target(scope, node, reference) {
                // The walk visits object schemas only; `true` allows anything.
                Some(Value::Bool(true)) => {}
                Some(target @ Value::Object(_)) => targets.push(std::ptr::from_ref(target)),
                _ => {
                    unconstrained = false;
                    return;
                }
            }
        }
        if ["$dynamicRef", "$recursiveRef", "extends", "disallow"]
            .iter()
            .any(|key| object.contains_key(*key))
            || object
                .get("$schema")
                .and_then(Value::as_str)
                .is_some_and(|dialect| dialect.contains("draft-03"))
            || object
                .get("type")
                .and_then(Value::as_array)
                .is_some_and(|types| types.iter().any(Value::is_object))
            || ((object.contains_key("$id") || object.get("id").is_some_and(Value::is_string))
                && !std::ptr::eq(node, scope.root()))
            || object.get("const").is_some_and(structured)
            || object
                .get("enum")
                .and_then(Value::as_array)
                .is_some_and(|values| values.iter().any(structured))
            || object.get("uniqueItems") == Some(&Value::Bool(true))
        {
            unconstrained = false;
            return;
        }
        let mut candidates: Vec<&Value> = object
            .get("properties")
            .and_then(|properties| properties.get(name))
            .into_iter()
            .chain(
                object
                    .get("patternProperties")
                    .and_then(Value::as_object)
                    .into_iter()
                    .flat_map(|patterns| patterns.values()),
            )
            .chain(
                ["additionalProperties", "unevaluatedProperties"]
                    .iter()
                    .filter_map(|key| object.get(*key))
                    .filter(|schema| schema.is_object()),
            )
            .collect();
        if name == "item" || array_element {
            for key in ITEM_KEYWORDS {
                match object.get(key) {
                    Some(Value::Array(schemas)) => candidates.extend(schemas),
                    Some(schema) => candidates.push(schema),
                    None => {}
                }
            }
        }
        unconstrained = candidates
            .iter()
            .all(|schema| string_content_unconstrained(schema, scope, 0, &mut work));
    });
    // A target outside the schema keywords, such as under `x-defs`, was never
    // checked.
    unconstrained && targets.iter().all(|target| visited.contains(target))
}

// The JSON text of the value a body made only of namespace-prefixed elements
// spells, when it represents the body without loss: balanced elements with only
// whitespace outside them, no element holding both text and child elements,
// repeated names only as adjacent siblings (each run grouped into an array),
// and nesting within `MAX_SCHEMA_DEPTH`. Elements whose children are all
// `<item>` are lists, as the renderer writes them; other children form objects
// in source order. Leaves keep their exact text. Anything else stays literal
// string data.
fn nested_markup_json(raw: &str, namespace_token: &str) -> Option<String> {
    #[derive(Default)]
    struct Element<'s> {
        name: &'s str,
        // Text after the start tag: the value of a leaf, formatting otherwise.
        text: &'s str,
        // Each child's name and JSON text.
        children: Vec<(&'s str, String)>,
        names: HashSet<&'s str>,
    }
    impl Element<'_> {
        fn into_json(self) -> String {
            if self.children.is_empty() {
                return serde_json::to_string(self.text).expect("a string serializes");
            }
            let list = self.children.iter().all(|(name, _)| *name == "item");
            let mut json = String::from(if list { "[" } else { "{" });
            let mut children = self.children.into_iter().peekable();
            while let Some((name, value)) = children.next() {
                if json.len() > 1 {
                    json.push(',');
                }
                if list {
                    json.push_str(&value);
                    continue;
                }
                json.push_str(&serde_json::to_string(name).expect("a string serializes"));
                json.push(':');
                // Names repeat only as adjacent siblings, so each run is one key.
                if children.peek().is_some_and(|(next, _)| *next == name) {
                    json.push('[');
                    json.push_str(&value);
                    while let Some((_, next)) = children.next_if(|(next, _)| *next == name) {
                        json.push(',');
                        json.push_str(&next);
                    }
                    json.push(']');
                } else {
                    json.push_str(&value);
                }
            }
            json.push(if list { ']' } else { '}' });
            json
        }
    }
    // Text before the first marker would be lost.
    if !raw.trim_start().starts_with(namespace_token) {
        return None;
    }
    // The first entry stands for the parameter body itself.
    let mut open = vec![Element::default()];
    for chunk in raw.split(namespace_token).skip(1) {
        let tag = chunk.strip_prefix('<')?;
        let end = tag.find('>')?;
        let (name, text) = (&tag[..end], &tag[end + 1..]);
        if let Some(name) = name.strip_prefix('/') {
            // Text after a closing tag sits beside its siblings.
            if open.len() == 1 || !text.trim().is_empty() {
                return None;
            }
            let closed = open.pop().filter(|element| element.name == name)?;
            open.last_mut()?.children.push((name, closed.into_json()));
        } else if name.trim().is_empty() || open.len() > MAX_SCHEMA_DEPTH {
            return None;
        } else {
            let parent = open.last_mut()?;
            // The parent's own text precedes its first child.
            if (parent.children.is_empty() && !parent.text.trim().is_empty())
                || (parent.children.last().map(|(last, _)| *last) != Some(name)
                    && !parent.names.insert(name))
            {
                return None;
            }
            open.push(Element {
                name,
                text,
                ..Element::default()
            });
        }
    }
    let body = open.pop().filter(|_| open.is_empty())?;
    (!body.children.is_empty()).then(|| body.into_json())
}

fn is_literal_string<'a>(schema: Option<&'a Value>, scope: &Rc<RefScope<'a>>) -> bool {
    let mut walker = SchemaFacts::shared(scope);
    walker.has_type(schema, "string")
        && !walker.has_type(schema, "object")
        && !walker.has_type(schema, "array")
        && !walker.exhausted
}

// Parses nested parameter bodies such as arrays of `<item>` objects into JSON values.
#[cfg(test)]
fn parse_nested_minimax_xml(
    raw: &str,
    schema: Option<&Value>,
    root_schema: &Value,
    config: &MiniMaxM3ParserConfig,
) -> ParsedValue {
    parse_nested_in(raw, schema, &Rc::new(RefScope::new(root_schema)), config)
}

fn parse_nested_in<'a>(
    raw: &str,
    schema: Option<&'a Value>,
    scope: &Rc<RefScope<'a>>,
    config: &'a MiniMaxM3ParserConfig,
) -> ParsedValue {
    let chunks: Vec<&str> = raw.split(config.namespace_token.as_str()).collect();
    let leading_text = chunks.first().copied().unwrap_or_default();
    let root_value = if schema
        .is_some_and(|schema| SchemaFacts::shared(scope).may_describe_array(schema))
        && chunks
            .get(1)
            .is_some_and(|chunk| chunk.starts_with("<item>"))
    {
        Some(StackValue::Array(Vec::new()))
    } else {
        Some(StackValue::Object(ParsedObject::new()))
    };
    let mut stack = vec![StackItem {
        tag: None,
        value: root_value,
        // Whitespace-only leading text is pretty-print formatting, not a value:
        // treat it as empty so it never becomes a spurious `$text` / array item.
        texts: if leading_text.trim().is_empty() {
            Vec::new()
        } else {
            vec![leading_text.to_string()]
        },
        schema: schema.into_iter().collect(),
        scope: Rc::clone(scope),
        array_parent_schemas: None,
        config,
    }];

    for (chunk_index, chunk) in chunks.iter().enumerate().skip(1) {
        // Strings in this format are unescaped, including namespace/tag-looking
        // bytes. Only their own closing tag changes the nested parse stack.
        if let Some(item) = stack.last_mut()
            && let Some(tag) = &item.tag
            && item
                .schema
                .iter()
                .any(|schema| is_literal_string(Some(schema), scope))
            && !chunk.starts_with(&format!("</{tag}>"))
        {
            item.append_text(&config.namespace_token);
            item.append_text(chunk);
            continue;
        }
        if chunk.starts_with("</") {
            let (tag, trailing_text) = split_end_tag_chunk(chunk);
            while stack.len() > 1 {
                let item = stack.pop().expect("stack has child item");
                let matched = item.tag.as_deref() == Some(tag.as_str());
                stack
                    .last_mut()
                    .expect("stack has parent item")
                    .append(item);
                if matched {
                    break;
                }
            }
            // Skip whitespace-only formatting between tags; otherwise it would
            // append a spurious array element (or `$text`) to the parent node.
            if !trailing_text.trim().is_empty() {
                stack
                    .last_mut()
                    .expect("stack has current item")
                    .append_text(trailing_text);
            }
        } else if chunk.starts_with('<') {
            let (tag, trailing_text) = split_start_tag_chunk(chunk);
            if tag.is_empty() {
                continue;
            }
            let child_schemas = child_schemas(
                scope,
                &stack.last().expect("stack has current item").schema,
                tag.as_str(),
            );
            let child_value = if SchemaFacts::shared(scope)
                .may_describe_array_constraints(&child_schemas)
                && chunks
                    .get(chunk_index + 1)
                    .is_some_and(|next| next.starts_with("<item>"))
            {
                Some(StackValue::Array(Vec::new()))
            } else {
                None
            };
            // Whitespace before a child tag is formatting; before `</tag>` (or at the end of a
            // truncated value) it is the leaf value.
            let closes_leaf = chunks
                .get(chunk_index + 1)
                .is_none_or(|next| next.starts_with("</"));
            let array_parent_schemas = if tag == "item" {
                Some(stack.last().expect("stack has current item").schema.clone())
            } else {
                None
            };
            stack.push(StackItem {
                tag: Some(tag),
                value: child_value,
                texts: if trailing_text.is_empty()
                    || (trailing_text.trim().is_empty()
                        && !closes_leaf
                        && !child_schemas
                            .iter()
                            .any(|schema| is_literal_string(Some(schema), scope)))
                {
                    Vec::new()
                } else {
                    vec![trailing_text.to_string()]
                },
                schema: child_schemas,
                scope: Rc::clone(scope),
                array_parent_schemas,
                config,
            });
        } else if !chunk.trim().is_empty() {
            stack
                .last_mut()
                .expect("stack has current item")
                .append_text(chunk);
        }
    }

    while stack.len() > 1 {
        let item = stack.pop().expect("stack has child item");
        stack
            .last_mut()
            .expect("stack has parent item")
            .append(item);
    }

    stack.pop().expect("root item exists").into_value(false)
}

// Splits a start-tag chunk into its tag name and any text after `>`.
fn split_start_tag_chunk(chunk: &str) -> (String, &str) {
    let Some(gt) = chunk.find('>') else {
        return (chunk.trim_start_matches('<').to_string(), "");
    };
    (chunk[1..gt].to_string(), &chunk[gt + 1..])
}

// Splits an end-tag chunk into its tag name and any text after `>`.
fn split_end_tag_chunk(chunk: &str) -> (String, &str) {
    let Some(gt) = chunk.find('>') else {
        return (chunk.trim_start_matches("</").to_string(), "");
    };
    (chunk[2..gt].to_string(), &chunk[gt + 1..])
}

#[derive(Debug)]
enum StackValue {
    Object(ParsedObject),
    Array(Vec<ParsedValue>),
}

#[derive(Debug)]
struct StackItem<'a> {
    tag: Option<String>,
    value: Option<StackValue>,
    texts: Vec<String>,
    schema: Vec<&'a Value>,
    scope: Rc<RefScope<'a>>,
    array_parent_schemas: Option<Vec<&'a Value>>,
    config: &'a MiniMaxM3ParserConfig,
}

impl<'a> StackItem<'a> {
    // Converts a stack node into the JSON value it represents; `array_element`
    // says it is placed into an array.
    fn into_value(self, array_element: bool) -> ParsedValue {
        match self.value {
            None => {
                let text = self.texts.join("");
                if let Some(name) = self.tag.as_deref()
                    && text
                        .trim_start()
                        .starts_with(self.config.namespace_token.as_str())
                    && self
                        .schema
                        .iter()
                        .any(|schema| is_literal_string(Some(schema), &self.scope))
                    && let Some(value) = nested_markup_as_json_text(
                        name,
                        array_element,
                        &text,
                        &self.schema,
                        &self.scope,
                        self.config,
                    )
                {
                    return value;
                }
                if let Some(parent_schemas) = &self.array_parent_schemas {
                    convert_array_item_scalar(&text, parent_schemas, &self.schema, &self.scope)
                } else {
                    convert_scalar_value_with_schemas(&text, &self.schema, &self.scope)
                }
            }
            Some(StackValue::Object(mut map)) => {
                if !self.texts.is_empty() {
                    let mut text_key = "$text".to_string();
                    while map.contains_key(&text_key) {
                        text_key = format!("${text_key}");
                    }
                    map.insert(
                        text_key,
                        ParsedValue::from(Value::String(self.texts.join(""))),
                    );
                }
                ParsedValue::Object(map)
            }
            Some(StackValue::Array(values)) => ParsedValue::Array(values),
        }
    }

    // Attaches a completed child node to the current object, array, or implicit object.
    fn append(&mut self, item: StackItem) {
        let key = item.tag.clone().unwrap_or_default();
        let value = item.into_value(matches!(self.value, Some(StackValue::Array(_))));
        match self.value.as_mut() {
            None => {
                let mut map = ParsedObject::new();
                map.insert(key, value);
                self.value = Some(StackValue::Object(map));
            }
            Some(StackValue::Object(map)) => insert_parameter(map, key, value),
            Some(StackValue::Array(values)) => values.push(value),
        }
    }

    // Adds text to the current node, coercing array items through item schema when available.
    fn append_text(&mut self, text: &str) {
        if let Some(StackValue::Array(values)) = self.value.as_mut() {
            let item_schemas = self
                .schema
                .iter()
                .flat_map(|schema| SchemaFacts::shared(&self.scope).array_items(schema))
                .collect::<Vec<_>>();
            values.push(convert_array_item_scalar(
                text,
                &self.schema,
                &item_schemas,
                &self.scope,
            ));
        } else {
            self.texts.push(text.to_string());
        }
    }
}

// `<item>` reads array items when the parents declare any; other tags read object members.
fn child_schemas<'a>(scope: &Rc<RefScope<'a>>, parents: &[&'a Value], tag: &str) -> Vec<&'a Value> {
    let mut schemas = SchemaFacts::shared(scope);
    if tag == "item" {
        let items = parents
            .iter()
            .flat_map(|schema| schemas.array_items(schema))
            .collect::<Vec<_>>();
        if !items.is_empty() {
            return items;
        }
    }

    parents
        .iter()
        .flat_map(|schema| schemas.object_children(schema, tag))
        .collect()
}

// Looks up the selected tool's parameter schema so parsed strings can be type-coerced.
fn get_arguments_config<'a>(
    func_name: &str,
    tools: Option<&'a [ToolDefinition]>,
) -> Option<&'a Value> {
    let tools = tools?;
    if let Some(tool) = tools.iter().find(|tool| tool.name == func_name) {
        return tool.parameters.as_ref();
    }
    tracing::warn!("Tool '{}' is not defined in the tools list.", func_name);
    None
}

// Converts a scalar XML text value into the schema-expected JSON type when possible.
// Values are literal text: the chat template renders `{{ val }}` unescaped.
#[cfg(test)]
fn convert_scalar_value(raw: &str, schema: Option<&Value>, root_schema: &Value) -> ParsedValue {
    convert_scalar_value_in(raw, schema, &Rc::new(RefScope::new(root_schema)))
}

fn convert_scalar_value_in<'a>(
    raw: &str,
    schema: Option<&'a Value>,
    scope: &Rc<RefScope<'a>>,
) -> ParsedValue {
    let mut schemas = SchemaFacts::shared(scope);
    let value = raw.to_string();
    let trimmed = value.trim();

    // Without a schema we cannot know the intended type, so preserve the literal
    // text (including the string "null") instead of inventing a JSON null.
    let Some(schema) = schema else {
        return ParsedValue::from(Value::String(value));
    };

    // Only collapse the literal "null" into JSON null when the schema actually
    // permits null. A `string`-typed parameter keeps the literal value "null".
    if trimmed.eq_ignore_ascii_case("null") {
        return if schemas.permits_null(schema) == Some(true) {
            ParsedValue::from(Value::Null)
        } else {
            ParsedValue::from(Value::String(value))
        };
    }

    // An admitted JSON value falls through to the typed conversions below.
    if schemas.native_text_type(schema, raw) == Some(NativeText::String)
        || SchemaFacts::shared(scope).has_explicit_type(&[schema], "enum")
    {
        return ParsedValue::from(Value::String(value));
    }
    if schemas.has_type(Some(schema), "integer")
        && let Some(parsed) = coerce_integral_number(trimmed)
    {
        return parsed;
    }
    if schemas.has_type(Some(schema), "number")
        && (schemas.has_type(Some(schema), "integer") || coerce_integral_number(trimmed).is_none())
        && let Some(number) = coerce_integral_number(trimmed)
            .or_else(|| raw_number_literal(trimmed))
            .or_else(|| normalize_decimal_spelling(trimmed))
    {
        return number;
    }
    if schemas.has_type(Some(schema), "boolean") {
        match trimmed.to_ascii_lowercase().as_str() {
            "true" | "1" => return ParsedValue::from(Value::Bool(true)),
            "false" | "0" => return ParsedValue::from(Value::Bool(false)),
            _ => {}
        }
    }
    if schemas.has_type(Some(schema), "object") {
        if trimmed.is_empty() {
            return ParsedValue::Object(ParsedObject::new());
        }
        if let Some(json) = parsed_json_literal(trimmed) {
            return json;
        }
    }
    if schemas.has_type(Some(schema), "array") {
        if trimmed.is_empty() {
            return ParsedValue::Array(Vec::new());
        }
        if let Some(json) = parsed_json_literal(trimmed) {
            return json;
        }
    }

    ParsedValue::from(Value::String(value))
}

fn convert_array_item_scalar<'a>(
    raw: &str,
    array_schemas: &[&'a Value],
    item_schemas: &[&'a Value],
    scope: &Rc<RefScope<'a>>,
) -> ParsedValue {
    let value = raw.to_string();
    let trimmed = value.trim();
    let mut facts = SchemaFacts::shared(scope);

    if trimmed.eq_ignore_ascii_case("null") {
        return if facts.array_item_permits_null(array_schemas) {
            ParsedValue::from(Value::Null)
        } else {
            ParsedValue::from(Value::String(value))
        };
    }

    // When every item must satisfy the same item schemas, an item converts like
    // a scalar parameter with their intersection, so `<item>42</item>` and a
    // bare `42` agree: a JSON reading under `["string", "integer"]`, and the
    // text when only a string fits. Array alternatives and array-wide
    // constraints tie items to each other, so those items keep the
    // conversions below.
    if let Some(items) = facts.intersected_item_schemas(array_schemas) {
        let decision = match items.as_slice() {
            [] => None,
            [schema] => facts.native_text_type(schema, raw),
            _ => facts.native_text_type(&scope.compose("allOf", &items), raw),
        };
        match decision {
            Some(NativeText::Json(_)) => {
                return convert_scalar_value_with_schemas(raw, &items, scope);
            }
            Some(NativeText::String) => return ParsedValue::from(Value::String(value)),
            None => {}
        }
    }

    // An array's anyOf/oneOf item schemas are alternatives, unlike the
    // intersection used for sibling constraints on one selected property.
    if facts.has_array_item_type(array_schemas, "string") {
        return ParsedValue::from(Value::String(value));
    }
    if facts.has_array_item_type(array_schemas, "integer")
        && let Some(integer) = coerce_integral_number(trimmed)
    {
        return integer;
    }
    if facts.has_array_item_type(array_schemas, "number")
        && let Some(number) = coerce_integral_number(trimmed)
            .or_else(|| raw_number_literal(trimmed))
            .or_else(|| normalize_decimal_spelling(trimmed))
    {
        return number;
    }
    if facts.has_array_item_type(array_schemas, "boolean") {
        return match trimmed.to_ascii_lowercase().as_str() {
            "true" | "1" => ParsedValue::from(Value::Bool(true)),
            "false" | "0" => ParsedValue::from(Value::Bool(false)),
            _ => ParsedValue::from(Value::String(value)),
        };
    }

    convert_scalar_value_with_schemas(raw, item_schemas, scope)
}

fn convert_scalar_value_with_schemas<'a>(
    raw: &str,
    schemas: &[&'a Value],
    scope: &Rc<RefScope<'a>>,
) -> ParsedValue {
    match schemas {
        [] => convert_scalar_value_in(raw, None, scope),
        [schema] => convert_scalar_value_in(raw, Some(schema), scope),
        _ => convert_scalar_value_in(raw, Some(&scope.compose("allOf", schemas)), scope),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool_calling::arguments::MAX_SCHEMA_WORK;
    use serde_json::json;

    #[test]
    fn unquoted_invoke_names_reject_escaped_quotation() {
        for attrs in [
            r#"name=\"lookup\""#,
            r#"name=\'lookup\'"#,
            r#"name=lookup"bad"#,
            "name=lookup'bad",
        ] {
            assert_eq!(parse_invoke_name(attrs), None, "{attrs}");
        }
        for attrs in [
            r#"name="外部.lookup-v2""#,
            r#"name='外部.lookup-v2'"#,
            "name=外部.lookup-v2",
        ] {
            assert_eq!(
                parse_invoke_name(attrs).as_deref(),
                Some("外部.lookup-v2"),
                "{attrs}"
            );
        }
        assert_eq!(
            parse_invoke_name(r#"name="it's.valid""#).as_deref(),
            Some("it's.valid")
        );
    }

    #[test]
    fn scalar_hints_preserve_explicit_and_composed_types() {
        for (schema, raw, expected) in [
            (
                json!({"anyOf": [{"const": "42"}, {"type": "integer"}]}),
                "42",
                "42",
            ),
            (
                json!({"anyOf": [{"const": "{\"x\":1}"}, {"type": "object"}]}),
                "{\"x\":1}",
                "{\"x\":1}",
            ),
            (
                json!({"allOf": [{"type": "integer"}, {"anyOf": [{"const": "auto"}, {"type": "integer"}]}]}),
                "42",
                "42",
            ),
            (
                json!({"allOf": [{"type": "integer"}, {"oneOf": [{"const": "auto"}, {"type": "integer"}]}]}),
                "42",
                "42",
            ),
            (
                json!({"type": "number", "anyOf": [{"type": "integer"}]}),
                "2.5",
                "\"2.5\"",
            ),
            (
                json!({"type": "number", "anyOf": [{"type": "string"}]}),
                "42",
                "\"42\"",
            ),
            (
                json!({"type": "string", "anyOf": [{"type": "number"}]}),
                "42",
                "\"42\"",
            ),
        ] {
            assert_eq!(
                convert_scalar_value(raw, Some(&schema), &schema)
                    .json_text()
                    .unwrap(),
                expected,
                "schema={schema}"
            );
        }
    }

    #[test]
    fn ambiguous_text_prefers_admitted_json_values() {
        for (schema, raw, expected) in [
            (json!({"type": ["string", "integer"]}), "42", "42"),
            (json!({"type": ["string", "boolean"]}), "true", "true"),
            // Not JSON values, so the string branch keeps the exact text.
            (json!({"type": ["string", "integer"]}), "007", "\"007\""),
            (json!({"type": ["string", "boolean"]}), "True", "\"True\""),
            // The value must satisfy the literals, not only their types.
            (
                json!({"anyOf": [{"enum": [1, 2]}, {"type": "string"}]}),
                "3",
                "\"3\"",
            ),
            (
                json!({"anyOf": [{"type": "string", "enum": ["auto"]}, {"type": "integer"}]}),
                "42",
                "42",
            ),
            (json!({"const": "42"}), "42", "\"42\""),
            // JSON wins only when it provably fits.
            (
                json!({"oneOf": [{"type": ["string", "integer"]}, {"type": "integer"}]}),
                "42",
                "\"42\"",
            ),
            (
                json!({"type": ["string", "integer"], "not": {"const": 42}}),
                "42",
                "\"42\"",
            ),
            (
                json!({"anyOf": [{"const": 9007199254740992.0}, {"type": "string"}]}),
                "9007199254740993",
                "\"9007199254740993\"",
            ),
            (
                json!({"type": ["string", "integer"], "minimum": 100}),
                "42",
                "\"42\"",
            ),
        ] {
            assert_eq!(
                convert_scalar_value(raw, Some(&schema), &schema)
                    .json_text()
                    .unwrap(),
                expected,
                "schema={schema}, raw={raw:?}"
            );
        }
    }

    #[test]
    fn array_item_union_coerces_a_scalar_when_one_branch_allows_it() {
        let config = MiniMaxM3ParserConfig::default();
        let input = format!(
            "{}<item>9007199254740992.5{}</item>",
            config.namespace_token, config.namespace_token
        );
        for keyword in ["anyOf", "oneOf"] {
            for branches in [
                json!([{"type": "number"}, {"type": "object"}]),
                json!([{"type": "object"}, {"type": "number"}]),
            ] {
                let mut item_alternatives = serde_json::Map::new();
                item_alternatives.insert(keyword.to_string(), branches.clone());
                let item_schema = json!({
                    "type": "array",
                    "items": item_alternatives
                });
                let root_schema = json!({"properties": {"values": item_schema}});
                let value = parse_nested_minimax_xml(
                    &input,
                    root_schema
                        .get("properties")
                        .and_then(|props| props.get("values")),
                    &root_schema,
                    &config,
                );

                assert_eq!(
                    serde_json::to_string(&value).unwrap(),
                    "[9007199254740992.5]",
                    "keyword: {keyword}, branches: {branches}"
                );
            }
        }

        let string_or_number = json!({
            "type": "array",
            "items": {"anyOf": [{"type": "number"}, {"type": "string"}]}
        });
        let string_root = json!({"properties": {"values": string_or_number}});
        let string_value = parse_nested_minimax_xml(
            &input,
            string_root
                .get("properties")
                .and_then(|props| props.get("values")),
            &string_root,
            &config,
        );
        // An f64 drops the `.5`, so the string the schema admits keeps the
        // digits; with arbitrary precision the number is exact and fits.
        let expected = if cfg!(feature = "arbitrary-precision") {
            "[9007199254740992.5]"
        } else {
            "[\"9007199254740992.5\"]"
        };
        assert_eq!(serde_json::to_string(&string_value).unwrap(), expected);

        let contradictory_items = json!({
            "type": "array",
            "items": {"allOf": [{"type": "number"}, {"type": "object"}]}
        });
        let contradictory_root = json!({"properties": {"values": contradictory_items}});
        let contradictory_value = parse_nested_minimax_xml(
            &input,
            contradictory_root
                .get("properties")
                .and_then(|props| props.get("values")),
            &contradictory_root,
            &config,
        );
        assert_eq!(
            serde_json::to_string(&contradictory_value).unwrap(),
            "[\"9007199254740992.5\"]"
        );
    }

    #[test]
    fn array_schema_alternatives_preserve_null_and_boolean_items() {
        let config = MiniMaxM3ParserConfig::default();
        let token = &config.namespace_token;
        for keyword in ["anyOf", "oneOf"] {
            for branches in [
                json!([
                    {"type": "array", "items": {"type": ["number", "null"]}},
                    {"type": "array", "items": {"type": "number"}}
                ]),
                json!([
                    {"type": "array", "items": {"type": "number"}},
                    {"type": "array", "items": {"type": ["number", "null"]}}
                ]),
            ] {
                let mut schema = serde_json::Map::new();
                schema.insert(keyword.to_string(), branches.clone());
                let values = Value::Object(schema);
                let root = json!({"properties": {"values": values}});
                let values_schema = root["properties"]["values"].clone();
                let input = format!("{token}<item>null{token}</item>");
                assert_eq!(
                    parse_nested_minimax_xml(&input, Some(&values_schema), &root, &config),
                    json!([null]),
                    "{keyword}: {branches}"
                );
            }

            for branches in [
                json!([
                    {"type": "array", "items": {"type": "boolean"}},
                    {"type": "array", "items": {"type": "number"}}
                ]),
                json!([
                    {"type": "array", "items": {"type": "number"}},
                    {"type": "array", "items": {"type": "boolean"}}
                ]),
            ] {
                let mut schema = serde_json::Map::new();
                schema.insert(keyword.to_string(), branches.clone());
                let values = Value::Object(schema);
                let root = json!({"properties": {"values": values}});
                let values_schema = root["properties"]["values"].clone();
                let input = format!("{token}<item>true{token}</item>");
                assert_eq!(
                    parse_nested_minimax_xml(&input, Some(&values_schema), &root, &config),
                    json!([true]),
                    "{keyword}: {branches}"
                );
            }
        }
    }

    #[test]
    fn array_item_union_uses_items_when_array_type_is_implicit() {
        let config = MiniMaxM3ParserConfig::default();
        let input = format!(
            "{}<item>{}<item>9007199254740992.5{}</item>{}</item>",
            config.namespace_token,
            config.namespace_token,
            config.namespace_token,
            config.namespace_token
        );
        let schema = json!({
            "type": "array",
            "items": {"anyOf": [
                {"items": {"type": "number"}},
                {"type": "object"}
            ]}
        });
        let root_schema = json!({"properties": {"values": schema}});
        let value = parse_nested_minimax_xml(
            &input,
            root_schema
                .get("properties")
                .and_then(|props| props.get("values")),
            &root_schema,
            &config,
        );

        assert_eq!(
            serde_json::to_string(&value).unwrap(),
            "[[9007199254740992.5]]"
        );
    }

    #[test]
    fn null_coercion_intersects_schema_constraints() {
        for (schema, expected) in [
            (
                json!({"anyOf": [{"type": "string"}, {"const": null}]}),
                json!(null),
            ),
            (
                json!({"type": "string", "anyOf": [{"type": "string"}, {"type": "null"}]}),
                json!("null"),
            ),
            (
                json!({"type": "string", "oneOf": [{"type": "string"}, {"type": "null"}]}),
                json!("null"),
            ),
            (
                json!({"type": "string", "anyOf": [{}, {"type": "integer"}]}),
                json!("null"),
            ),
            (json!({"enum": ["null"]}), json!("null")),
            (json!({"const": "null"}), json!("null")),
            (
                json!({"allOf": [{"type": ["string", "null"]}, {"type": "string"}]}),
                json!("null"),
            ),
            (json!({"oneOf": [{}, {"type": "null"}]}), json!("null")),
            (json!({"not": {"type": "null"}}), json!("null")),
            (json!(false), json!("null")),
        ] {
            assert_eq!(
                convert_scalar_value("null", Some(&schema), &schema),
                expected,
                "{schema}"
            );
        }

        let root = json!({
            "$defs": {"value": {"anyOf": [{"type": "string"}, {"const": null}]}}
        });
        let reference = json!({"$ref": "#/$defs/value"});
        assert_eq!(
            convert_scalar_value("null", Some(&reference), &root),
            json!(null)
        );
    }

    #[test]
    fn unresolved_null_constraints_remain_unknown() {
        for unknown in [
            json!({"$ref": "#/$defs/missing"}),
            json!({"$ref": "https://example.com/schema"}),
            json!({"$ref": "#"}),
            json!({"not": {"$ref": "#"}}),
        ] {
            for (schema, expected) in [
                (unknown.clone(), json!("null")),
                (
                    json!({"anyOf": [{"type": "string"}, unknown]}),
                    json!("null"),
                ),
                (json!({"allOf": [true, unknown]}), json!("null")),
                (json!({"oneOf": [true, unknown]}), json!("null")),
                (json!({"not": unknown}), json!("null")),
                (json!({"type": "object", "not": unknown}), json!("null")),
            ] {
                assert_eq!(
                    convert_scalar_value("null", Some(&schema), &schema),
                    expected,
                    "{schema}"
                );
            }
        }
        let unknown = json!({"$ref": "#/$defs/missing"});
        for (schema, expected) in [
            (json!({"anyOf": [unknown, true]}), Some(true)),
            (json!({"allOf": [unknown, false]}), Some(false)),
            (json!({"oneOf": [true, unknown, true]}), Some(false)),
            (json!({"not": {"allOf": [unknown, false]}}), Some(true)),
        ] {
            assert_eq!(
                SchemaFacts::new(&schema).permits_null(&schema),
                expected,
                "{schema}"
            );
        }
    }

    #[test]
    fn exhausted_null_constraints_remain_unknown() {
        for keyword in ["allOf", "anyOf", "oneOf", "not"] {
            let mut schema = json!({"type": "null"});
            for _ in 0..=MAX_SCHEMA_DEPTH {
                schema = if keyword == "not" {
                    json!({"not": schema})
                } else {
                    json!({keyword: [schema]})
                };
            }
            let mut walker = SchemaFacts::new(&schema);
            assert_eq!(walker.permits_null(&schema), None, "{keyword}");
            assert!(walker.exhausted);
            assert_eq!(
                convert_scalar_value("null", Some(&schema), &schema),
                json!("null")
            );
        }
        let schema = json!({"not": {"anyOf": vec![json!(false); MAX_SCHEMA_WORK + 1]}});
        let mut walker = SchemaFacts::new(&schema);
        assert_eq!(walker.permits_null(&schema), None);
        assert!(walker.exhausted);
        assert_eq!(
            convert_scalar_value("null", Some(&schema), &schema),
            json!("null")
        );
    }

    // Namespace token emitted before every M3 tag; keeps the test inputs readable.
    const TOK: &str = "]<]minimax[>[";

    // Finding 1: pretty-printed nested arguments must not turn inter-tag
    // formatting whitespace into a spurious `$text` property or array element.
    #[test]
    fn pretty_printed_nested_object_has_no_spurious_whitespace_text() {
        let config = MiniMaxM3ParserConfig::default();
        // Leading whitespace before the first tag and newlines/indent between the
        // sibling tags, exactly as a model would emit when pretty-printing.
        let raw = format!("\n  {TOK}<a>1{TOK}</a>\n  {TOK}<b>2{TOK}</b>\n");
        let parsed = parse_nested_minimax_xml(&raw, None, &Value::Null, &config);
        assert_eq!(parsed, json!({ "a": "1", "b": "2" }));
        // No `$text` (or `$$text`) key should have been synthesized from whitespace.
        let obj = parsed.as_object().expect("object value");
        assert!(
            obj.keys().all(|k| !k.contains("$text")),
            "unexpected whitespace $text key in {parsed}"
        );
    }

    #[test]
    fn pretty_printed_nested_array_has_no_spurious_whitespace_item() {
        let config = MiniMaxM3ParserConfig::default();
        let schema = json!({ "type": "array", "items": { "type": "string" } });
        // Whitespace between `</item>` and the next `<item>` previously became an
        // extra array element via the end-tag trailing-text append.
        let raw = format!("\n  {TOK}<item>a{TOK}</item>\n  {TOK}<item>b{TOK}</item>\n");
        let parsed = parse_nested_minimax_xml(&raw, Some(&schema), &schema, &config);
        assert_eq!(parsed, json!(["a", "b"]));
    }

    #[test]
    fn pretty_printed_nested_string_leaves_keep_whitespace() {
        let config = MiniMaxM3ParserConfig::default();
        let schema = json!({"type": "object", "properties": {
            "name": {"type": "string"},
            "sep": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "string"}}
        }});
        // Whitespace-only leaves are values: the template emits `<sep>  </sep>` verbatim.
        let raw = format!(
            "\n{TOK}<name>  src  {TOK}</name>\n{TOK}<sep>  {TOK}</sep>\n{TOK}<tags>\n\
             {TOK}<item> a b {TOK}</item>\n{TOK}<item>\tc\n{TOK}</item>\n\
             {TOK}<item>\n{TOK}</item>\n{TOK}</tags>\n"
        );
        assert_eq!(
            parse_nested_minimax_xml(&raw, Some(&schema), &schema, &config),
            json!({"name": "  src  ", "sep": "  ", "tags": [" a b ", "\tc\n", "\n"]})
        );
        // A truncated value that ends after a start tag keeps that whitespace as the leaf.
        let raw = format!("{TOK}<sep>  ");
        assert_eq!(
            parse_nested_minimax_xml(&raw, Some(&schema), &schema, &config),
            json!({"sep": "  "})
        );
    }

    // Finding 2: honor the schema before coercing the literal string "null".
    #[test]
    fn string_typed_null_stays_a_string() {
        let schema = json!({ "type": "string" });
        assert_eq!(
            convert_scalar_value("null", Some(&schema), &schema),
            json!("null"),
            "a string-typed parameter must keep the literal value \"null\""
        );
    }

    #[test]
    fn nullable_typed_null_becomes_json_null() {
        // Explicit null type, a `["string", "null"]` union, and `nullable: true`
        // all permit null and should coerce.
        for schema in [
            json!({ "type": "null" }),
            json!({ "type": ["string", "null"] }),
            json!({ "type": "string", "nullable": true }),
        ] {
            assert_eq!(
                convert_scalar_value("null", Some(&schema), &schema),
                Value::Null,
                "nullable schema {schema} should coerce \"null\" to JSON null"
            );
        }
    }

    #[test]
    fn schemaless_null_stays_a_string() {
        // With no schema the intended type is unknown, so the literal is preserved.
        assert_eq!(
            convert_scalar_value("null", None, &Value::Null),
            json!("null")
        );
    }

    #[test]
    fn nested_union_child_values_preserve_scalar_and_object_shapes() {
        let tok = "]<]minimax[>[";
        let config = MiniMaxM3ParserConfig::default();
        for union in ["anyOf", "oneOf"] {
            let schema = serde_json::json!({union: [
                {"type": "object", "properties": {
                    "mode": {"anyOf": [{"type": "string"}, {"type": "object"}]},
                    "after": {"type": ["object", "null"]},
                    "config": {"type": "object", "properties": {"enabled": {"type": "boolean"}}}
                }},
                {"type": "null"}
            ]});
            let raw = format!(
                "{tok}<mode>one{tok}</mode>{tok}<after>null{tok}</after>\
                 {tok}<config>{tok}<enabled>true{tok}</enabled>{tok}</config>"
            );
            assert_eq!(
                parse_nested_minimax_xml(&raw, Some(&schema), &schema, &config),
                serde_json::json!({"mode": "one", "after": null, "config": {"enabled": true}}),
                "{union}"
            );
        }
    }

    #[test]
    fn nested_union_object_types_and_ambiguity() {
        let tok = "]<]minimax[>[";
        let config = MiniMaxM3ParserConfig::default();
        // MOD2-167: nullable pagination and the object branch of the stress schema.
        for union in ["anyOf", "oneOf"] {
            let schema = serde_json::json!({union: [
                {"type":"object","properties":{"page":{"type":"integer","minimum":1},"per_page":{"type":"integer","minimum":1,"maximum":100}}},
                {"type":"null"}
            ]});
            let raw = format!("{tok}<page>2{tok}</page>{tok}<per_page>25{tok}</per_page>");
            assert_eq!(
                parse_nested_minimax_xml(&raw, Some(&schema), &schema, &config),
                serde_json::json!({"page":2,"per_page":25})
            );
            let object = serde_json::json!({"type":"object","properties":{"enabled":{"type":"boolean"},"mode":{"type":"string","enum":["one","two","three","four"]}},"required":["enabled"]});
            let schema = serde_json::json!({union:[{"type":"string"},{"type":"array","items":{"type":"string"},"maxItems":20},object]});
            let raw = format!("{tok}<enabled>true{tok}</enabled>{tok}<mode>one{tok}</mode>");
            assert_eq!(
                parse_nested_minimax_xml(&raw, Some(&schema), &schema, &config),
                serde_json::json!({"enabled":true,"mode":"one"})
            );
            // Literal-only and composed non-object branches cannot make the object ambiguous.
            for alternative in [
                serde_json::json!({"enum": [null]}),
                serde_json::json!({"const": null}),
                serde_json::json!({"enum": [null, "text", 2, []]}),
                serde_json::json!({"type": ["object", "null"], "const": null}),
                serde_json::json!({"allOf": [{"enum": [null]}, {}]}),
                serde_json::json!({"anyOf": [{"const": null}, {"type": "string"}]}),
                serde_json::json!(false),
            ] {
                let schema = serde_json::json!({union: [
                    {"type":"object","properties":{"page":{"type":"integer"}}}, alternative
                ]});
                let raw = format!("{tok}<page>2{tok}</page>");
                assert_eq!(
                    parse_nested_minimax_xml(&raw, Some(&schema), &schema, &config),
                    serde_json::json!({"page":2}),
                    "{union}: {alternative}"
                );
            }
            for alternative in [
                serde_json::json!({"type":"object"}),
                serde_json::json!({"enum":[null, {"value":"2"}]}),
                serde_json::json!({"const":{"value":"2"}}),
                serde_json::json!(true),
                serde_json::json!({}),
                serde_json::json!({"type":"object","properties":{"value":{"type":"string"}}}),
            ] {
                let schema = serde_json::json!({union:[{"type":"object","properties":{"value":{"type":"integer"}}}, alternative]});
                let raw = format!("{tok}<value>2{tok}</value>");
                assert_eq!(
                    parse_nested_minimax_xml(&raw, Some(&schema), &schema, &config),
                    serde_json::json!({"value":"2"})
                );
            }
        }
    }

    #[test]
    fn local_ref_object_argument_accepts_json_text() {
        let parameters = serde_json::json!({
            "$defs": {"Payload": {"type": "object"}},
            "properties": {"data": {"$ref": "#/$defs/Payload"}}
        });
        let tools = vec![ToolDefinition {
            name: "capture".into(),
            parameters: Some(parameters),
        }];
        let raw = "]<]minimax[>[<data>{\"input\":\"Alex\"}]<]minimax[>[</data>";
        let actual = parse_parameters(
            "capture",
            raw,
            &MiniMaxM3ParserConfig::default(),
            Some(&tools),
        )
        .unwrap();
        assert_eq!(
            ParsedValue::Object(actual).to_value(),
            serde_json::json!({"data":{"input":"Alex"}})
        );
    }

    #[test]
    fn parameter_refs_handle_chains_escaped_names_and_unknown_targets() {
        let root = serde_json::json!({"$defs":{
            "alias":{"$ref":"#/$defs/a~1b~0c"},
            "a/b~c":{"type":"object"},
            "cycle":{"$ref":"#/$defs/cycle"},
            "cycle_a":{"$ref":"#/$defs/cycle_b"},
            "cycle_b":{"$ref":"#/$defs/cycle_a"},
            "broken":{"$ref":"#/$defs/missing"},
            "bad%":{"type":"integer"},
            "bad%0":{"type":"integer"},
            "bad%GG":{"type":"integer"}
        }});
        // Definition containers beside a reference hold targets, not constraints.
        for chain in [
            serde_json::json!({"$ref":"#/$defs/alias","description":"value"}),
            serde_json::json!({"$ref":"#/$defs/alias","$defs":{},"definitions":{}}),
        ] {
            assert_eq!(
                SchemaFacts::new(&root).resolve_ref(&chain).unwrap(),
                &serde_json::json!({"type":"object"})
            );
        }
        for schema in [
            serde_json::json!({"$ref":"#/$defs/missing"}),
            serde_json::json!({"$ref":"https://example.test/schema"}),
            serde_json::json!({"$ref":"#/$defs/cycle"}),
            serde_json::json!({"$ref":"#/$defs/cycle_a"}),
            serde_json::json!({"$ref":"#/$defs/broken"}),
            serde_json::json!({"$ref":"#/$defs/bad%"}),
            serde_json::json!({"$ref":"#/$defs/bad%0"}),
            serde_json::json!({"$ref":"#/$defs/bad%GG"}),
            serde_json::json!({"$ref":"#/$defs/%FF"}),
            serde_json::json!({"$ref":"#/$defs/alias","type":"string"}),
        ] {
            assert_eq!(
                SchemaFacts::new(&root).resolve_ref(&schema).unwrap(),
                &schema
            );
        }
    }
    #[test]
    fn nested_parameter_refs_preserve_types() {
        let parameters = serde_json::json!({
            "$defs": {
                "Count": {"type": "integer"},
                "Enabled": {"type": "boolean"},
                "Counts": {"type": "array", "items": {"$ref": "#/$defs/Count"}},
                "Options": {"type": "object", "properties": {
                    "count": {"$ref": "#/$defs/Count"},
                    "enabled": {"$ref": "#/$defs/Enabled"},
                    "counts": {"$ref": "#/$defs/Counts"}
                }}
            },
            "properties": {"options": {"$ref": "#/$defs/Options"}}
        });
        let tools = vec![ToolDefinition {
            name: "capture".into(),
            parameters: Some(parameters),
        }];
        let tok = "]<]minimax[>[";
        let raw = format!(
            "{tok}<options>{tok}<count>2{tok}</count>{tok}<enabled>true{tok}</enabled>\
             {tok}<counts>{tok}<item>3{tok}</item>{tok}</counts>{tok}</options>"
        );
        let actual = parse_parameters(
            "capture",
            &raw,
            &MiniMaxM3ParserConfig::default(),
            Some(&tools),
        )
        .unwrap();
        assert_eq!(
            ParsedValue::Object(actual).to_value(),
            serde_json::json!({
                "options": {"count": 2, "enabled": true, "counts": [3]}
            })
        );
    }

    #[test]
    fn nested_ref_siblings_keep_referenced_numeric_properties_exact() {
        let parameters = serde_json::json!({
            "$defs": {
                "Base": {
                    "type": "object",
                    "properties": {"amount": {"type": "number"}}
                }
            },
            "properties": {
                "data": {
                    "$ref": "#/$defs/Base",
                    "properties": {"label": {"type": "string"}}
                }
            }
        });
        let tools = vec![ToolDefinition {
            name: "capture".into(),
            parameters: Some(parameters),
        }];
        let tok = "]<]minimax[>[";
        let raw = format!(
            "{tok}<data>{tok}<amount>9007199254740992.5{tok}</amount>{tok}<label>x{tok}</label>{tok}</data>"
        );
        let actual = parse_parameters(
            "capture",
            &raw,
            &MiniMaxM3ParserConfig::default(),
            Some(&tools),
        )
        .unwrap();

        assert_eq!(
            ParsedValue::Object(actual).json_text().unwrap(),
            r#"{"data":{"amount":9007199254740992.5,"label":"x"}}"#
        );

        let conflicting_sibling = serde_json::json!({
            "$defs": {
                "Base": {
                    "type": "object",
                    "properties": {"amount": {"type": "number"}}
                }
            },
            "properties": {
                "data": {
                    "$ref": "#/$defs/Base",
                    "properties": {"amount": {"type": "string"}}
                }
            }
        });
        let tools = vec![ToolDefinition {
            name: "capture".into(),
            parameters: Some(conflicting_sibling),
        }];
        let raw = format!("{tok}<data>{tok}<amount>2.5{tok}</amount>{tok}</data>");
        let actual = parse_parameters(
            "capture",
            &raw,
            &MiniMaxM3ParserConfig::default(),
            Some(&tools),
        )
        .unwrap();
        assert_eq!(
            ParsedValue::Object(actual).json_text().unwrap(),
            r#"{"data":{"amount":"2.5"}}"#
        );
    }

    #[test]
    fn parameter_refs_decode_uri_fragments_once() {
        let root = serde_json::json!({"$defs": {
            "postal code": {"type": "integer"},
            "a/b~c": {"type": "boolean"},
            "café": {"type": "string"},
            "percent%20name": {"type": "array"}
        }});
        for (reference, expected) in [
            ("#/$defs/postal%20code", "integer"),
            ("#/$defs/a%7E1b%7e0c", "boolean"),
            ("#/$defs/caf%C3%A9", "string"),
            ("#/$defs/percent%2520name", "array"),
        ] {
            let schema = serde_json::json!({"$ref": reference});
            assert_eq!(
                SchemaFacts::new(&root).resolve_ref(&schema).unwrap(),
                &serde_json::json!({"type": expected}),
                "{reference}"
            );
        }
    }
    #[test]
    fn parameter_refs_follow_array_additional_property_and_union_schemas() {
        let definitions = serde_json::json!({
            "Count": {"type": "integer"},
            "Numbers": {"type": "array", "items": {"$ref": "#/$defs/Count"}},
            "Page": {"type": "object", "properties": {"count": {"$ref": "#/$defs/Count"}}},
            "Nothing": {"const": null}
        });
        let tok = "]<]minimax[>[";
        let count = format!("{tok}<count>2{tok}</count>");
        for (schema, body, expected) in [
            (
                serde_json::json!({"type": "object", "additionalProperties": {"$ref": "#/$defs/Count"}}),
                count.clone(),
                serde_json::json!({"count": 2}),
            ),
            (
                serde_json::json!({"type": "array", "items": {"$ref": "#/$defs/Page"}}),
                format!("{tok}<item>{count}{tok}</item>"),
                serde_json::json!([{"count": 2}]),
            ),
            (
                serde_json::json!({"anyOf": [{"$ref": "#/$defs/Page"}, {"$ref": "#/$defs/Nothing"}]}),
                count.clone(),
                serde_json::json!({"count": 2}),
            ),
            (
                serde_json::json!({"oneOf": [{"$ref": "#/$defs/Page"}, {"$ref": "#/$defs/Nothing"}]}),
                count.clone(),
                serde_json::json!({"count": 2}),
            ),
            (
                serde_json::json!({"anyOf": [{"$ref": "#/$defs/Page"}, {"type": "object"}]}),
                count,
                serde_json::json!({"count": "2"}),
            ),
            (
                serde_json::json!({"anyOf": [{"$ref": "#/$defs/Numbers"}, {"type": "null"}]}),
                format!("{tok}<item>2{tok}</item>"),
                serde_json::json!([2]),
            ),
            (
                serde_json::json!({"oneOf": [{"$ref": "#/$defs/Count"}, {"type": "null"}]}),
                "2".into(),
                serde_json::json!(2),
            ),
            (
                serde_json::json!({"$ref": "#/$defs/Count", "type": "string"}),
                "2".into(),
                serde_json::json!("2"),
            ),
        ] {
            let tools = vec![ToolDefinition {
                name: "capture".into(),
                parameters: Some(
                    serde_json::json!({"$defs": definitions, "properties": {"value": schema}}),
                ),
            }];
            let raw = format!("{tok}<value>{body}{tok}</value>");
            let actual = parse_parameters(
                "capture",
                &raw,
                &MiniMaxM3ParserConfig::default(),
                Some(&tools),
            )
            .unwrap();
            assert_eq!(
                ParsedValue::Object(actual).as_object().unwrap()["value"],
                expected,
                "{schema}"
            );
        }
    }

    #[test]
    fn parameter_refs_allow_finite_recursive_values_and_stop_composition_cycles() {
        let tok = "]<]minimax[>[";
        let parameters = serde_json::json!({
            "$defs": {
                "Node": {"type": "object", "properties": {
                    "count": {"type": "integer"},
                    "child": {"anyOf": [{"$ref": "#/$defs/Node"}, {"type": "null"}]}
                }},
                "Loop": {"anyOf": [{"$ref": "#/$defs/Loop"}]}
            },
            "properties": {"tree": {"$ref": "#/$defs/Node"}, "loop": {"$ref": "#/$defs/Loop"}}
        });
        let tools = vec![ToolDefinition {
            name: "capture".into(),
            parameters: Some(parameters),
        }];
        let raw = format!(
            "{tok}<tree>{tok}<count>1{tok}</count>{tok}<child>{tok}<count>2{tok}</count>\
             {tok}<child>{tok}<count>3{tok}</count>{tok}</child>{tok}</child>{tok}</tree>\
             {tok}<loop>{tok}<count>4{tok}</count>{tok}</loop>"
        );
        let actual = parse_parameters(
            "capture",
            &raw,
            &MiniMaxM3ParserConfig::default(),
            Some(&tools),
        )
        .unwrap();
        assert_eq!(
            ParsedValue::Object(actual).to_value(),
            serde_json::json!({
                "tree": {"count": 1, "child": {"count": 2, "child": {"count": 3}}},
                "loop": {"count": "4"}
            })
        );
        // A composed cycle may also occur while coercing a scalar, without any XML descent.
        for keyword in ["allOf", "anyOf", "oneOf", "not"] {
            let recursive = serde_json::json!({"$ref": "#/$defs/Loop"});
            let cycle = if keyword == "not" {
                recursive
            } else {
                serde_json::json!([recursive])
            };
            let root = serde_json::json!({"$defs": {"Loop": {keyword: cycle}}});
            let schema = serde_json::json!({"$ref": "#/$defs/Loop"});
            assert_eq!(
                convert_scalar_value("2", Some(&schema), &root),
                serde_json::json!("2")
            );
            let _ = convert_scalar_value("null", Some(&schema), &root);
        }
    }
    #[test]
    fn parameter_ref_expansion_is_bounded_and_preserves_uncertain_types() {
        let mut definitions = serde_json::Map::new();
        definitions.insert("n0".into(), serde_json::json!({"type": "integer"}));
        for index in 1..=20 {
            let reference = serde_json::json!({"$ref": format!("#/$defs/n{}", index - 1)});
            definitions.insert(
                format!("n{index}"),
                serde_json::json!({"anyOf": [reference, reference]}),
            );
        }
        let root = serde_json::json!({"$defs": definitions});
        let schema = serde_json::json!({"$ref": "#/$defs/n20"});
        let mut walker = SchemaFacts::new(&root);
        assert!(!walker.has_type(Some(&schema), "string"));
        assert!(walker.exhausted);
        assert_eq!(walker.remaining_work, 0);
        // An inconclusive string lookup must not permit a later integer coercion.
        assert!(!walker.has_type(Some(&schema), "integer"));
        assert!(walker.may_describe_object(&schema));
        assert!(walker.object_children(&schema, "count").is_empty());
        assert_eq!(
            convert_scalar_value("2", Some(&schema), &root),
            serde_json::json!("2")
        );
        assert_eq!(
            convert_scalar_value("null", Some(&schema), &root),
            serde_json::json!("null")
        );
    }

    #[test]
    fn parameter_ref_depth_and_chain_work_are_bounded() {
        for (composed, length) in [(true, MAX_SCHEMA_DEPTH + 1), (false, MAX_SCHEMA_WORK + 1)] {
            let mut definitions = serde_json::Map::new();
            definitions.insert("n0".into(), serde_json::json!({"type": "integer"}));
            for index in 1..=length {
                let reference = serde_json::json!({"$ref": format!("#/$defs/n{}", index - 1)});
                let next = if composed {
                    serde_json::json!({"anyOf": [reference]})
                } else {
                    reference
                };
                definitions.insert(format!("n{index}"), next);
            }
            let root = serde_json::json!({"$defs": definitions});
            let schema = serde_json::json!({"$ref": format!("#/$defs/n{length}")});
            let mut walker = SchemaFacts::new(&root);
            assert!(!walker.has_type(Some(&schema), "integer"));
            assert!(walker.exhausted, "composed: {composed}");
            assert!(walker.path.is_empty());
            assert_eq!(
                convert_scalar_value("2", Some(&schema), &root),
                serde_json::json!("2")
            );
        }
    }
    fn parse_with_parameters(parameters: Value, raw: &str) -> Value {
        let tools = vec![ToolDefinition {
            name: "f".into(),
            parameters: Some(parameters),
        }];
        let parsed =
            parse_parameters("f", raw, &MiniMaxM3ParserConfig::default(), Some(&tools)).unwrap();
        ParsedValue::Object(parsed).to_value()
    }

    #[test]
    fn same_name_nested_parameters_end_at_matching_close_tag() {
        let multi_match_schema = json!({"type": "object", "properties": {
            "query": {"type": "string"},
            "fields": {"type": "array", "items": {"type": "string"}}
        }});
        let parameters = json!({"type": "object", "properties": {
            "query": {"type": "object", "properties": {
                "multi_match": multi_match_schema,
                "nested": {"type": "object", "properties": {
                    "path": {"type": "string"},
                    "query": {"type": "object", "properties": {"multi_match": multi_match_schema}}
                }}
            }},
            "size": {"type": "integer"}
        }});
        let multi_match = format!(
            "{TOK}<multi_match>{TOK}<query>connection timeout{TOK}</query>{TOK}<fields>\
             {TOK}<item>message{TOK}</item>{TOK}<item>error.reason{TOK}</item>{TOK}</fields>\
             {TOK}</multi_match>"
        );
        let size = format!("{TOK}<size>20{TOK}</size>");
        let matched = json!({"multi_match": {
            "query": "connection timeout", "fields": ["message", "error.reason"]
        }});
        for (body, expected) in [
            (
                format!("{TOK}<query>{multi_match}{TOK}</query>{size}"),
                json!({"query": matched, "size": 20}),
            ),
            (
                format!(
                    "{TOK}<query>{TOK}<nested>{TOK}<path>logs{TOK}</path>\
                     {TOK}<query>{multi_match}{TOK}</query>{TOK}</nested>{TOK}</query>{size}"
                ),
                json!({"query": {"nested": {"path": "logs", "query": matched}}, "size": 20}),
            ),
            // A missing outer close falls back to the first close tag, so `fields` is promoted.
            (
                format!("{TOK}<query>{multi_match}{size}"),
                json!({
                    "query": {"multi_match": {"query": "connection timeout"}},
                    "fields": {"item": ["message", "error.reason"]},
                    "size": 20
                }),
            ),
        ] {
            let tools = vec![ToolDefinition {
                name: "search_logs".into(),
                parameters: Some(parameters.clone()),
            }];
            let wire = format!("{TOK}<invoke name=\"search_logs\">{body}{TOK}</invoke>");
            let (_, arguments) = M3Tools::new(tools.into())
                .parse_invoke(&wire, &MiniMaxM3ParserConfig::default())
                .unwrap()
                .unwrap();
            let args: Value = serde_json::from_str(&arguments).unwrap();
            assert_eq!(args, expected);
        }
    }

    fn keys_argument(keys_schema: Value, body: &str) -> Value {
        keys_argument_in(
            json!({"type": "object", "properties": {"keys": keys_schema}}),
            body,
        )
    }

    fn keys_argument_in(parameters: Value, body: &str) -> Value {
        let tools = vec![ToolDefinition {
            name: "f".into(),
            parameters: Some(parameters),
        }];
        let wire = format!("{TOK}<invoke name=\"f\">{TOK}<keys>{body}{TOK}</keys>{TOK}</invoke>");
        let (_, arguments) = M3Tools::new(tools.into())
            .parse_invoke(&wire, &MiniMaxM3ParserConfig::default())
            .unwrap()
            .unwrap();
        serde_json::from_str::<Value>(&arguments).unwrap()["keys"].take()
    }

    #[test]
    fn string_typed_nested_markup_keeps_type_without_namespace_markers() {
        // A string-typed parameter whose whole body is balanced nested tags keeps
        // its declared type, as the structure's JSON text. Bodies the JSON text
        // cannot represent without loss stay literal.
        let nested = |depth: usize| {
            format!(
                "{}v{}",
                format!("{TOK}<a>").repeat(depth),
                format!("{TOK}</a>").repeat(depth)
            )
        };
        let nested_json =
            |depth: usize| format!("{}\"v\"{}", r#"{"a":"#.repeat(depth), "}".repeat(depth));
        for (body, expected) in [
            (
                format!("{TOK}<item>a{TOK}</item>{TOK}<item>b{TOK}</item>"),
                json!(r#"["a","b"]"#),
            ),
            (format!("{TOK}<k>v{TOK}</k>"), json!(r#"{"k":"v"}"#)),
            // Mixed top-level siblings form an object, in either order.
            (
                format!("{TOK}<item>a{TOK}</item>{TOK}<k>b{TOK}</k>"),
                json!(r#"{"item":"a","k":"b"}"#),
            ),
            (
                format!("{TOK}<k>b{TOK}</k>{TOK}<item>a{TOK}</item>"),
                json!(r#"{"k":"b","item":"a"}"#),
            ),
            (
                format!("see {TOK}<item>a{TOK}</item>"),
                json!(format!("see {TOK}<item>a{TOK}</item>")),
            ),
            (format!("{TOK}<item>a"), json!(format!("{TOK}<item>a"))),
            (
                format!("{TOK}< >v{TOK}</ >"),
                json!(format!("{TOK}< >v{TOK}</ >")),
            ),
            // The renderer writes a key with a space as the tag name verbatim.
            (format!("{TOK}<a b>v{TOK}</a b>"), json!(r#"{"a b":"v"}"#)),
            // Children that are all `<item>` form a list at every depth.
            (
                format!("{TOK}<item>{TOK}<item>a{TOK}</item>{TOK}<item>b{TOK}</item>{TOK}</item>"),
                json!(r#"[["a","b"]]"#),
            ),
            (
                format!("{TOK}<k>{TOK}<item>a{TOK}</item>{TOK}</k>"),
                json!(r#"{"k":["a"]}"#),
            ),
            // Adjacent repeats keep each list whole.
            (
                format!(
                    "{TOK}<k>{TOK}<item>a{TOK}</item>{TOK}</k>{TOK}<k>{TOK}<item>b{TOK}</item>{TOK}</k>"
                ),
                json!(r#"{"k":[["a"],["b"]]}"#),
            ),
            // Indentation between tags is formatting; a whitespace-only leaf is data.
            (
                format!("\n  {TOK}<item>a{TOK}</item>\n  {TOK}<item> {TOK}</item>\n"),
                json!(r#"["a"," "]"#),
            ),
            // Text beside child elements would lose its position.
            (
                format!("{TOK}<a>x{TOK}<b>y{TOK}</b>z{TOK}</a>"),
                json!(format!("{TOK}<a>x{TOK}<b>y{TOK}</b>z{TOK}</a>")),
            ),
            // Adjacent repeats group into an array; interleaved repeats would lose order.
            (
                format!("{TOK}<a>x{TOK}</a>{TOK}<a>z{TOK}</a>{TOK}<b>y{TOK}</b>"),
                json!(r#"{"a":["x","z"],"b":"y"}"#),
            ),
            (
                format!("{TOK}<a>x{TOK}</a>{TOK}<b>y{TOK}</b>{TOK}<a>z{TOK}</a>"),
                json!(format!(
                    "{TOK}<a>x{TOK}</a>{TOK}<b>y{TOK}</b>{TOK}<a>z{TOK}</a>"
                )),
            ),
            (
                nested(MAX_SCHEMA_DEPTH),
                json!(nested_json(MAX_SCHEMA_DEPTH)),
            ),
            (
                nested(MAX_SCHEMA_DEPTH + 1),
                json!(nested(MAX_SCHEMA_DEPTH + 1)),
            ),
        ] {
            assert_eq!(
                keys_argument(json!({"type": "string"}), &body),
                expected,
                "body={body:?}"
            );
        }
    }

    #[test]
    fn string_typed_nested_markup_stays_literal_when_the_schema_constrains_content() {
        let body = format!("{TOK}<k>v{TOK}</k>");
        for schema in [
            json!({"type": "string", "const": body}),
            json!({"type": "string", "enum": [body, "other"]}),
            json!({"type": "string", "minLength": 20}),
            json!({"type": "string", "pattern": "^x"}),
            json!({"type": "string", "allOf": [{"maxLength": 100}]}),
        ] {
            assert_eq!(
                keys_argument(schema.clone(), &body),
                json!(body),
                "{schema}"
            );
        }
        // Constraints from branches the schema lookup skips still count.
        for parameters in [
            json!({"type": "object", "properties": {"keys": {"type": "string"}}, "anyOf": [
                {"properties": {"keys": {"minLength": 20}}},
                {"not": {"required": ["alternate"]}}
            ]}),
            json!({"type": "object", "properties": {"keys": {"type": "string"}},
                "enum": [{"keys": "x"}]}),
            // A dynamic reference cannot be resolved here, so it may pin the value.
            json!({"type": "object", "properties": {"keys": {"type": "string"}},
            "$defs": {"pinned": {"$dynamicAnchor": "pinned", "const": body}},
            "anyOf": [
                {"properties": {"keys": {"$dynamicRef": "#pinned"}}},
                {"required": ["alternate"]}
            ]}),
            // An `$id` below the root changes how its references resolve.
            json!({"type": "object", "$defs": {"limit": {}}, "properties": {"keys": {
                "$id": "https://example.test/keys", "type": "string",
                "$defs": {"limit": {"minLength": 20}}, "$ref": "#/$defs/limit"
            }}}),
            // `value` resolves against the field's base to the pinned schema, but a
            // lookup by the written `$id` finds the unconstrained one.
            json!({"type": "object",
            "$defs": {
                "other": {"$id": "value"},
                "pinned": {"$id": "https://example.test/b/value", "const": body}
            },
            "properties": {"keys": {
                "$id": "https://example.test/b/field", "type": "string", "$ref": "value"
            }}}),
            // A target outside the schema keywords is not walked.
            json!({"type": "object", "properties": {"keys": {"type": "string"}},
                "anyOf": [{"$ref": "#/x-defs/pin"}, {"required": ["alternate"]}],
                "x-defs": {"pin": {"properties": {"keys": {"const": body}}}}}),
            // Draft 3 applies `extends` like `allOf`.
            json!({"type": "object", "properties": {"keys": {
                "type": "string", "extends": {"minLength": 20}
            }}}),
            json!({"type": "object", "properties": {"keys": {"type": "string"}},
                "extends": {"properties": {"keys": {"minLength": 20}}}}),
            // Draft 4 scopes references with `id`.
            json!({"type": "object", "definitions": {"T": {}},
            "properties": {"keys": {
                "id": "https://example.test/keys", "type": "string",
                "definitions": {"T": {"minLength": 20}},
                "allOf": [{"$ref": "#/definitions/T"}]
            }}}),
            // Draft 7 reads a fragment-only `$id` as an anchor, so `#/definitions/T`
            // still names the root's definition.
            json!({"type": "object", "definitions": {"T": {"minLength": 20}},
            "properties": {"keys": {
                "$id": "#keys", "type": "string", "definitions": {"T": {}},
                "allOf": [{"$ref": "#/definitions/T"}]
            }}}),
        ] {
            assert_eq!(
                keys_argument_in(parameters.clone(), &body),
                json!(body),
                "{parameters}"
            );
        }
        let described = json!({"type": "string", "description": "Java array as a string"});
        assert_eq!(keys_argument(described, &body), json!(r#"{"k":"v"}"#));
        // Strict schemas and constraints on other parameters do not block conversion.
        let strict = json!({
            "type": "object",
            "properties": {"keys": {"type": "string"}, "op": {"type": "string", "enum": ["AND", "OR"]}},
            "required": ["keys", "op"],
            "additionalProperties": false
        });
        assert_eq!(keys_argument_in(strict, &body), json!(r#"{"k":"v"}"#));
        // A reference to the schema `true` allows any string.
        let any = json!({"type": "object", "$defs": {"Any": true}, "properties": {"keys": {
            "type": "string", "allOf": [{"$ref": "#/$defs/Any"}]
        }}});
        assert_eq!(keys_argument_in(any, &body), json!(r#"{"k":"v"}"#));
        // A property named `const` is a property, not a `const` keyword.
        let sibling = json!({"type": "object", "properties": {
            "keys": {"type": "string"}, "const": {"type": "string"}
        }});
        assert_eq!(keys_argument_in(sibling, &body), json!(r#"{"k":"v"}"#));
        // Repeated tags collect into an array, whose item schemas then apply.
        let tools = vec![ToolDefinition {
            name: "f".into(),
            parameters: Some(json!({"type": "object", "anyOf": [
                {"properties": {"keys": {"type": "string"}}},
                {"additionalProperties": {"items": {"minLength": 20}}}
            ]})),
        }];
        let long = "x".repeat(20);
        let wire = format!(
            "{TOK}<invoke name=\"f\">{TOK}<keys>{body}{TOK}</keys>\
             {TOK}<keys>{long}{TOK}</keys>{TOK}</invoke>"
        );
        let (_, arguments) = M3Tools::new(tools.into())
            .parse_invoke(&wire, &MiniMaxM3ParserConfig::default())
            .unwrap()
            .unwrap();
        let args: Value = serde_json::from_str(&arguments).unwrap();
        assert_eq!(args, json!({"keys": [body, long]}));
    }

    #[test]
    fn string_typed_child_nested_markup_keeps_type_without_namespace_markers() {
        // A string-typed field inside an object takes the nested path; the same
        // rule applies there.
        let tools = vec![ToolDefinition {
            name: "f".into(),
            parameters: Some(json!({"type": "object", "properties": {"q": {
                "type": "object", "properties": {"keys": {"type": "string"}}
            }}})),
        }];
        let wire = format!(
            "{TOK}<invoke name=\"f\">{TOK}<q>{TOK}<keys>{TOK}<item>a{TOK}</item>{TOK}<item>b{TOK}</item>{TOK}</keys>{TOK}</q>{TOK}</invoke>"
        );
        let (_, arguments) = M3Tools::new(tools.into())
            .parse_invoke(&wire, &MiniMaxM3ParserConfig::default())
            .unwrap()
            .unwrap();
        let args: Value = serde_json::from_str(&arguments).unwrap();
        assert_eq!(args, json!({"q": {"keys": r#"["a","b"]"#}}));

        // A `const` from the parent's `allOf` or `anyOf` constrains the field as
        // much as a direct one.
        let pinned = format!("{TOK}<k>v{TOK}</k>");
        for combinator in [
            json!({"allOf": [{"properties": {"keys": {"const": pinned}}}]}),
            json!({"anyOf": [
                {"properties": {"keys": {"const": pinned}}},
                {"not": {"required": ["alternate"]}}
            ]}),
        ] {
            let mut q = json!({"type": "object", "properties": {"keys": {"type": "string"}}});
            q.as_object_mut()
                .unwrap()
                .extend(combinator.as_object().unwrap().clone());
            let tools = vec![ToolDefinition {
                name: "f".into(),
                parameters: Some(json!({"type": "object", "properties": {"q": q}})),
            }];
            let wire = format!(
                "{TOK}<invoke name=\"f\">{TOK}<q>{TOK}<keys>{pinned}{TOK}</keys>{TOK}</q>{TOK}</invoke>"
            );
            let (_, arguments) = M3Tools::new(tools.into())
                .parse_invoke(&wire, &MiniMaxM3ParserConfig::default())
                .unwrap()
                .unwrap();
            let args: Value = serde_json::from_str(&arguments).unwrap();
            assert_eq!(args, json!({"q": {"keys": pinned}}), "{combinator}");
        }

        // Two items that differ only in indentation would become equal under
        // an enclosing `uniqueItems`.
        let tools = vec![ToolDefinition {
            name: "f".into(),
            parameters: Some(json!({"type": "object", "properties": {"rows": {
                "type": "array", "uniqueItems": true,
                "items": {"type": "object", "properties": {"keys": {"type": "string"}}}
            }}})),
        }];
        let wire = format!(
            "{TOK}<invoke name=\"f\">{TOK}<rows>{TOK}<item>{TOK}<keys>{pinned}{TOK}</keys>{TOK}</item>\
             {TOK}<item>{TOK}<keys> {pinned}{TOK}</keys>{TOK}</item>{TOK}</rows>{TOK}</invoke>"
        );
        let (_, arguments) = M3Tools::new(tools.into())
            .parse_invoke(&wire, &MiniMaxM3ParserConfig::default())
            .unwrap()
            .unwrap();
        let args: Value = serde_json::from_str(&arguments).unwrap();
        assert_eq!(
            args,
            json!({"rows": [{"keys": pinned}, {"keys": format!(" {pinned}")}]})
        );

        // A child appended to an array meets the item schemas, whatever its tag.
        let tools = vec![ToolDefinition {
            name: "f".into(),
            parameters: Some(json!({"type": "object", "properties": {"rows": {
                "type": "array", "items": {"minLength": 20},
                "properties": {"detail": {"type": "string"}}
            }}})),
        }];
        let first = "x".repeat(20);
        let wire = format!(
            "{TOK}<invoke name=\"f\">{TOK}<rows>{TOK}<item>{first}{TOK}</item>\
             {TOK}<detail>{pinned}{TOK}</detail>{TOK}</rows>{TOK}</invoke>"
        );
        let (_, arguments) = M3Tools::new(tools.into())
            .parse_invoke(&wire, &MiniMaxM3ParserConfig::default())
            .unwrap()
            .unwrap();
        let args: Value = serde_json::from_str(&arguments).unwrap();
        assert_eq!(args, json!({"rows": [first, pinned]}));
    }

    #[test]
    fn composed_nested_strings_own_their_close_tags() {
        // Tag ownership and value conversion read the same child schemas, so a
        // string reached through `allOf` keeps a parent close tag as its text.
        for (payload, body, expected) in [
            (
                json!({"type": "object", "allOf": [{"properties": {"note": {"type": "string"}}}]}),
                format!("{TOK}<note>see {TOK}</payload> docs{TOK}</note>"),
                json!({"note": format!("see {TOK}</payload> docs")}),
            ),
            (
                json!({"allOf": [{"type": "array", "items": {"type": "string"}}]}),
                format!("{TOK}<item>see {TOK}</payload> docs{TOK}</item>"),
                json!([format!("see {TOK}</payload> docs")]),
            ),
        ] {
            let tools = vec![ToolDefinition {
                name: "f".into(),
                parameters: Some(json!({"type": "object", "properties": {
                    "payload": payload, "size": {"type": "integer"}
                }})),
            }];
            let wire = format!(
                "{TOK}<invoke name=\"f\">{TOK}<payload>{body}{TOK}</payload>\
                 {TOK}<size>2{TOK}</size>{TOK}</invoke>"
            );
            let (_, arguments) = M3Tools::new(tools.into())
                .parse_invoke(&wire, &MiniMaxM3ParserConfig::default())
                .unwrap()
                .unwrap();
            let args: Value = serde_json::from_str(&arguments).unwrap();
            assert_eq!(args, json!({"payload": expected, "size": 2}));
        }
    }

    #[test]
    fn referenced_union_branches_describe_objects_only_through_their_target() {
        // A `$ref` with sibling keywords applies both, so a branch whose target
        // is a string cannot hold nested tags and leaves the union unambiguous.
        let root = json!({"$defs": {"Text": {"type": "string"}, "Obj": {"type": "object"}}});
        let union = |target: &str| {
            json!({"anyOf": [
                {"$ref": format!("#/$defs/{target}"), "properties": {"a": {"type": "string"}}},
                {"type": "object", "properties": {"b": {"type": "string"}}}
            ]})
        };
        assert!(!native_union_children_ambiguous(&root, &union("Text")));
        assert!(native_union_children_ambiguous(&root, &union("Obj")));
    }

    #[test]
    fn redundant_array_unions_keep_item_null() {
        for keyword in ["anyOf", "oneOf"] {
            let parameters = json!({"type": "object", "properties": {"values": {
                "type": "array", "items": {"type": ["integer", "null"]},
                keyword: [{"type": "array"}]
            }}});
            assert_eq!(
                parse_with_parameters(
                    parameters,
                    &format!("{TOK}<values>{TOK}<item>null{TOK}</item>{TOK}</values>")
                ),
                json!({"values": [null]}),
                "{keyword}"
            );
        }
    }

    #[test]
    fn scoped_schemas_keep_their_null_facts() {
        // `$id` below the root rebases only the references inside it; its own
        // `type` still decides whether the text `null` is JSON null.
        let id = "https://example.com/v";
        for schema in [
            json!({"$id": id, "type": ["integer", "null"]}),
            json!({"$id": id, "type": "null"}),
            json!({"$id": id, "type": ["boolean", "null"]}),
            json!({"$id": id, "type": ["array", "null"]}),
            json!({"$id": id, "type": ["string", "null"]}),
            json!({"$id": id, "type": "integer", "nullable": true}),
            json!({"$id": id, "enum": ["a", null]}),
        ] {
            let parameters = json!({"type": "object", "properties": {"v": schema}});
            assert_eq!(
                parse_with_parameters(parameters, &format!("{TOK}<v>null{TOK}</v>")),
                json!({"v": null}),
                "{schema}"
            );
        }

        // A reference inside the resource resolves against its own base, so null
        // stays unproven there; the grammar keeps such schemas on JSON.
        let parameters = json!({"type": "object", "$defs": {"N": {"type": ["integer", "null"]}},
            "properties": {
                "unknown": {"$id": id, "type": ["integer", "null"], "anyOf": [{"$ref": "#/$defs/N"}]},
                "proven": {"$id": id, "type": ["integer", "null"]},
                "text": {"$id": id, "type": ["string", "null"]},
                "plain": {"$id": id, "type": "string"},
        }});
        let property = |name: &str| &parameters["properties"][name];
        assert!(native_types_require_json(&parameters, property("unknown")));
        assert!(native_types_require_json(&parameters, property("text")));
        assert!(!native_types_require_json(&parameters, property("proven")));
        assert_eq!(
            parse_with_parameters(
                parameters.clone(),
                &format!("{TOK}<unknown>null{TOK}</unknown>")
            ),
            json!({"unknown": "null"})
        );

        // Both string shapes own literal tags until the matching parameter closer.
        let tools = M3Tools::new(
            vec![ToolDefinition {
                name: "f".into(),
                parameters: Some(parameters.clone()),
            }]
            .into(),
        );
        assert!(matches!(
            tools.path_kind("f", &["plain".into()]),
            M3ParameterKind::LiteralString
        ));
        assert!(matches!(
            tools.path_kind("f", &["text".into()]),
            M3ParameterKind::LiteralString
        ));
    }

    #[test]
    fn declared_type_wins_over_contradicting_literals() {
        // An `enum` written beside `type: array` instead of under `items` cannot
        // hold an array, so the declared type decides, as stock SGLang does.
        let metrics = json!({
            "type": "array", "items": {"type": "string"},
            "enum": ["temperature", "humidity", "co2"]
        });
        let parameters = json!({"type": "object", "properties": {
            "metrics": metrics, "count": {"type": "integer", "enum": ["auto"]}
        }});
        for (raw, expected) in [
            (
                format!(
                    "{TOK}<metrics>{TOK}<item>temperature{TOK}</item>\
                     {TOK}<item>humidity{TOK}</item>{TOK}</metrics>{TOK}<count>5{TOK}</count>"
                ),
                json!({"metrics": ["temperature", "humidity"], "count": 5}),
            ),
            (
                format!(
                    "{TOK}<metrics>[\"temperature\", \"humidity\"]{TOK}</metrics>\
                     {TOK}<count>auto{TOK}</count>"
                ),
                json!({"metrics": ["temperature", "humidity"], "count": "auto"}),
            ),
        ] {
            assert_eq!(parse_with_parameters(parameters.clone(), &raw), expected);
        }
    }

    #[test]
    fn literal_entities_remain_argument_data() {
        let tools = vec![ToolDefinition {
            name: "inspect".into(),
            parameters: Some(json!({
                "properties": {"text": {"type": "string"}, "payload": {"type": "object"}}
            })),
        }];
        let raw = format!(
            "{TOK}<text>a &amp; b &lt;div&gt; &amp;quot;{TOK}</text>\
             {TOK}<payload>{{\"text\":\"&quot; &amp;\"}}{TOK}</payload>\
             {TOK}<note>&lt;b&gt; &#39;x&#39;{TOK}</note>"
        );
        let actual = parse_parameters(
            "inspect",
            &raw,
            &MiniMaxM3ParserConfig::default(),
            Some(&tools),
        )
        .unwrap();
        assert_eq!(
            ParsedValue::Object(actual).to_value(),
            json!({
                "text": "a &amp; b &lt;div&gt; &amp;quot;",
                "payload": {"text": "&quot; &amp;"},
                "note": "&lt;b&gt; &#39;x&#39;"
            })
        );
    }

    #[test]
    fn top_level_composed_parameters_keep_declared_types() {
        let tok = "]<]minimax[>[";
        let raw = format!(
            "{tok}<number>42{tok}</number>{tok}<ratio>0.5{tok}</ratio>\
             {tok}<flag>true{tok}</flag>{tok}<ids>[1, 2]{tok}</ids>\
             {tok}<name>42{tok}</name>{tok}<extra>7{tok}</extra>"
        );
        for union in ["oneOf", "anyOf", "allOf"] {
            let parameters = serde_json::json!({"type": "object", union: [
                {"properties": {
                    "number": {"type": "integer"},
                    "ratio": {"type": "number"},
                    "flag": {"type": "boolean"},
                    "ids": {"type": "array", "items": {"type": "integer"}}
                }, "required": ["number"]},
                {"properties": {"name": {"type": "string"}}, "required": ["name"]}
            ]});
            assert_eq!(
                parse_with_parameters(parameters, &raw),
                serde_json::json!({
                    "number": 42, "ratio": 0.5, "flag": true, "ids": [1, 2],
                    "name": "42", "extra": "7"
                }),
                "{union}"
            );
        }
    }

    #[test]
    fn top_level_one_of_branches_type_scalars_and_item_arrays() {
        let tok = "]<]minimax[>[";
        let parameters = serde_json::json!({"type": "object", "oneOf": [
            {"properties": {"number": {"type": "number"}}, "additionalProperties": false},
            {"properties": {"stringList": {"type": "array", "items": {"type": "string"}}},
             "additionalProperties": false},
            {"properties": {"numberList": {"type": "array", "items": {"type": "number"}}},
             "additionalProperties": false}
        ]});
        for (raw, expected) in [
            (
                format!("{tok}<number>42{tok}</number>"),
                serde_json::json!({"number": 42}),
            ),
            (
                format!(
                    "{tok}<stringList>{tok}<item>12{tok}</item>{tok}<item>34{tok}</item>{tok}</stringList>"
                ),
                serde_json::json!({"stringList": ["12", "34"]}),
            ),
            (
                format!(
                    "{tok}<numberList>{tok}<item>12{tok}</item>{tok}<item>34{tok}</item>{tok}</numberList>"
                ),
                serde_json::json!({"numberList": [12, 34]}),
            ),
        ] {
            assert_eq!(
                parse_with_parameters(parameters.clone(), &raw),
                expected,
                "{raw}"
            );
        }
    }

    #[test]
    fn top_level_composed_parameters_follow_nesting_and_refs() {
        let tok = "]<]minimax[>[";
        let parameters = serde_json::json!({
            "$defs": {"Count": {"properties": {"count": {"type": "integer"}}}},
            "properties": {"label": {"type": "string"}},
            "allOf": [{"anyOf": [
                {"$ref": "#/$defs/Count"},
                {"properties": {"limits": {"type": "object", "properties": {
                    "max": {"type": "integer"}
                }}}}
            ]}]
        });
        let raw = format!(
            "{tok}<label>7{tok}</label>{tok}<count>3{tok}</count>\
             {tok}<limits>{tok}<max>10{tok}</max>{tok}</limits>"
        );
        assert_eq!(
            parse_with_parameters(parameters, &raw),
            serde_json::json!({"label": "7", "count": 3, "limits": {"max": 10}})
        );
    }

    #[test]
    fn top_level_parameters_declared_by_several_variants_use_their_union() {
        let tok = "]<]minimax[>[";
        for (declarations, raw, expected) in [
            (
                [
                    serde_json::json!({"type": "integer"}),
                    serde_json::json!({"type": "boolean"}),
                ],
                "2",
                serde_json::json!(2),
            ),
            (
                [
                    serde_json::json!({"type": "integer"}),
                    serde_json::json!({"type": "string"}),
                ],
                "2",
                serde_json::json!(2),
            ),
            (
                [
                    serde_json::json!({"type": "integer"}),
                    serde_json::json!({"type": "null"}),
                ],
                "null",
                serde_json::json!(null),
            ),
            (
                [
                    serde_json::json!({"type": "integer"}),
                    serde_json::json!({"type": "string"}),
                ],
                "null",
                serde_json::json!("null"),
            ),
        ] {
            let [first, second] = declarations;
            let parameters = serde_json::json!({"oneOf": [
                {"properties": {"value": first}},
                {"properties": {"value": second}}
            ]});
            let raw_value = format!("{tok}<value>{raw}{tok}</value>");
            assert_eq!(
                parse_with_parameters(parameters.clone(), &raw_value),
                serde_json::json!({"value": expected}),
                "{parameters}: {raw}"
            );
        }
    }

    #[test]
    fn root_and_all_of_parameters_take_precedence_over_variants() {
        let tok = "]<]minimax[>[";
        let variants = serde_json::json!([
            {"properties": {"value": {"type": "string"}}},
            {"properties": {"other": {"type": "string"}}}
        ]);
        let declaration = serde_json::json!({"properties": {"value": {"type": "integer"}}});
        let raw = format!("{tok}<value>2{tok}</value>");
        for parameters in [
            serde_json::json!({
                "properties": {"value": {"type": "integer"}},
                "oneOf": variants
            }),
            serde_json::json!({"allOf": [declaration], "anyOf": variants}),
        ] {
            assert_eq!(
                parse_with_parameters(parameters.clone(), &raw),
                serde_json::json!({"value": 2}),
                "{parameters}"
            );
        }
    }

    #[test]
    fn plain_parameter_maps_without_properties_stay_supported() {
        let tok = "]<]minimax[>[";
        let parameters = serde_json::json!({"count": {"type": "integer"}});
        let raw = format!("{tok}<count>3{tok}</count>{tok}<other>4{tok}</other>");
        assert_eq!(
            parse_with_parameters(parameters, &raw),
            serde_json::json!({"count": 3, "other": "4"})
        );
    }
}
