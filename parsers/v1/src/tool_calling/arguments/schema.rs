// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde_json::Value;
use std::collections::HashSet;
use std::rc::Rc;
pub(crate) mod scope;
pub(crate) mod types;

use scope::RefScope;

// Bound reference expansion as well as recursion; exhaustion leaves typing undecided.
pub(crate) const MAX_SCHEMA_WORK: usize = 1024;
pub(crate) const MAX_SCHEMA_DEPTH: usize = 64;

pub(crate) struct SchemaFacts<'a> {
    path: Vec<&'a Value>,
    remaining_work: usize,
    exhausted: bool,
    scope: Rc<RefScope<'a>>,
}

impl<'a> SchemaFacts<'a> {
    pub(crate) fn new(root: &'a Value) -> Self {
        Self::in_scope(Rc::new(RefScope::new(root)))
    }

    fn in_scope(scope: Rc<RefScope<'a>>) -> Self {
        Self {
            path: Vec::new(),
            remaining_work: MAX_SCHEMA_WORK,
            exhausted: false,
            scope,
        }
    }

    fn spend_work(&mut self) -> bool {
        if self.exhausted || self.remaining_work == 0 {
            self.exhausted = true;
            return false;
        }
        self.remaining_work -= 1;
        true
    }

    // Leave unknown references and cycles untouched; do not discard sibling constraints.
    fn resolve_ref(&mut self, schema: &'a Value) -> Option<&'a Value> {
        let mut current = schema;
        let mut visited = HashSet::new();
        while let Some(reference) = current.get("$ref").and_then(Value::as_str) {
            if !self.spend_work() {
                return None;
            }
            if current.as_object().is_some_and(|object| {
                object.keys().any(|key| {
                    !matches!(
                        key.as_str(),
                        "$ref"
                            | "$defs"
                            | "definitions"
                            | "title"
                            | "description"
                            | "default"
                            | "examples"
                            | "$comment"
                    )
                })
            }) {
                return Some(schema);
            }
            let Some(target) = self.scope.resolve(current, reference) else {
                return Some(schema);
            };
            if !visited.insert(std::ptr::from_ref(target)) {
                return Some(schema);
            }
            current = target;
        }
        Some(current)
    }

    fn with_schema<T>(
        &mut self,
        schema: &'a Value,
        fallback: T,
        query: impl FnOnce(&mut Self, &'a Value) -> T,
    ) -> T {
        if !self.spend_work() || self.path.len() >= MAX_SCHEMA_DEPTH {
            self.exhausted = true;
            return fallback;
        }
        let Some(schema) = self.resolve_ref(schema) else {
            return fallback;
        };
        if self.path.iter().any(|seen| std::ptr::eq(*seen, schema)) {
            return fallback;
        }
        self.path.push(schema);
        let result = query(self, schema);
        self.path.pop();
        if self.exhausted { fallback } else { result }
    }

    // Keep an admitted string unless the non-string JSON reading is proven to fit.
    pub(crate) fn native_text_type(&self, schema: &'a Value, raw: &str) -> Option<NativeText> {
        let trimmed = raw.trim();
        // Skip JSON tree construction for a string-only schema.
        let value = match trimmed.as_bytes().first() {
            Some(b'{') if !self.typed(schema, "object")? => None,
            Some(b'[') if !self.typed(schema, "array")? => None,
            Some(b'{' | b'[' | b't' | b'f' | b'-' | b'0'..=b'9') => {
                serde_json::from_str::<Value>(trimmed).ok()
            }
            _ => None,
        };
        let mut unproven = None;
        // Callers decide whether to decode an admitted JSON string.
        let mut json_typed = trimmed.starts_with('"')
            && serde_json::from_str::<serde::de::IgnoredAny>(trimmed).is_ok();
        if let Some(value) = &value
            && let Some(kind) = json_kind(value)
            && self.typed(schema, kind)?
        {
            json_typed = true;
            // A rounded number cannot prove a fit, even inside an array or object.
            let lossy = has_lossy_number(trimmed);
            match self.fit(schema, Candidate::Json(value)) {
                Fit::Fits if !lossy => return Some(NativeText::Json(kind)),
                Fit::Fits | Fit::Unproven => unproven = Some(NativeText::Json(kind)),
                Fit::Rejects => {}
            }
        }
        // Preserve string-only types even when a literal rejects the raw text.
        if self.typed(schema, "string")?
            && (!json_typed || self.fit(schema, Candidate::Text(raw)) != Fit::Rejects)
        {
            return Some(NativeText::String);
        }
        unproven
    }

    // Give independent walks separate budgets but reuse their reference index.
    fn typed(&self, schema: &'a Value, kind: &str) -> Option<bool> {
        let mut facts = SchemaFacts::in_scope(Rc::clone(&self.scope));
        let typed = facts.type_constraint(schema, kind) == Some(true);
        (!facts.exhausted).then_some(typed)
    }

    // An unfinished walk cannot make JSON win over an admitted string.
    fn fit(&self, schema: &'a Value, candidate: Candidate<'_>) -> Fit {
        let mut facts = SchemaFacts::in_scope(Rc::clone(&self.scope));
        let fit = facts.value_fit(schema, candidate);
        if facts.exhausted { Fit::Unproven } else { fit }
    }

    // This is not a validator; unevaluated applicable keywords leave the fit unproven.
    pub(crate) fn value_fit(&mut self, schema: &'a Value, candidate: Candidate<'_>) -> Fit {
        self.with_schema(schema, Fit::Unproven, |walker, schema| {
            let Some(node) = schema.as_object() else {
                return match schema.as_bool() {
                    Some(true) => Fit::Fits,
                    Some(false) => Fit::Rejects,
                    None => Fit::Unproven,
                };
            };
            let mut fit = Fit::Fits;
            if let Some(ty) = node.get("type") {
                // Unknown type names do not prove a fit.
                let admitted = match ty {
                    Value::String(name) => candidate.is(name),
                    Value::Array(names) => names
                        .iter()
                        .filter_map(Value::as_str)
                        .map(|name| candidate.is(name))
                        .try_fold(false, |admitted, name| {
                            name.map(|matched| admitted || matched)
                        }),
                    _ => Some(false),
                };
                match admitted {
                    Some(true) => {}
                    Some(false) => return Fit::Rejects,
                    None => fit = Fit::Unproven,
                }
            }
            let constant = node.get("const").map(|literal| candidate.equals(literal));
            let enumerated = node
                .get("enum")
                .and_then(Value::as_array)
                .map(|literals| candidate.equals_any(literals));
            for matched in [constant, enumerated].into_iter().flatten() {
                match matched {
                    Some(true) => {}
                    // Literals that contradict the declared type do not decide it.
                    Some(false) if !literals_contradict_type(schema) => return Fit::Rejects,
                    Some(false) | None => fit = Fit::Unproven,
                }
            }
            if let Candidate::Json(Value::Number(number)) = candidate {
                match number_bounds_fit(node, number) {
                    Fit::Rejects => return Fit::Rejects,
                    bounds => fit = fit.and(bounds),
                }
            }
            if UNEVALUATED_FOR_ANY_KIND
                .iter()
                .chain(candidate.unevaluated_keywords())
                .any(|keyword| node.contains_key(*keyword))
            {
                fit = Fit::Unproven;
            }
            if let Some(reference) = node.get("$ref") {
                fit = fit.and(
                    match reference
                        .as_str()
                        .and_then(|reference| walker.scope.resolve(schema, reference))
                    {
                        Some(target) => walker.value_fit(target, candidate),
                        None => Fit::Unproven,
                    },
                );
            }
            if let Some(branches) = node.get("allOf").and_then(Value::as_array) {
                for branch in branches {
                    fit = fit.and(walker.value_fit(branch, candidate));
                    if fit == Fit::Rejects {
                        return fit;
                    }
                }
            }
            if let Some(branches) = node.get("anyOf").and_then(Value::as_array) {
                let mut any = Fit::Rejects;
                for branch in branches {
                    any = any.max(walker.value_fit(branch, candidate));
                    if any == Fit::Fits {
                        break;
                    }
                }
                fit = fit.and(any);
            }
            if let Some(branches) = node.get("oneOf").and_then(Value::as_array) {
                let (mut fits, mut unproven) = (0, 0);
                for branch in branches {
                    match walker.value_fit(branch, candidate) {
                        Fit::Fits => fits += 1,
                        Fit::Unproven => unproven += 1,
                        Fit::Rejects => {}
                    }
                    if fits > 1 {
                        break;
                    }
                }
                fit = fit.and(match (fits, unproven) {
                    (1, 0) => Fit::Fits,
                    (0, 0) | (2.., _) => Fit::Rejects,
                    _ => Fit::Unproven,
                });
            }
            if let Some(negated) = node.get("not") {
                fit = fit.and(match walker.value_fit(negated, candidate) {
                    Fit::Fits => Fit::Rejects,
                    Fit::Rejects => Fit::Fits,
                    Fit::Unproven => Fit::Unproven,
                });
            }
            // An undecided condition only contributes a fit when both branches agree.
            if let Some(condition) = node.get("if") {
                let condition = walker.value_fit(condition, candidate);
                let mut branch = |key: &str| {
                    node.get(key)
                        .map_or(Fit::Fits, |branch| walker.value_fit(branch, candidate))
                };
                fit = fit.and(match condition {
                    Fit::Fits => branch("then"),
                    Fit::Rejects => branch("else"),
                    Fit::Unproven => {
                        let then = branch("then");
                        if then == branch("else") {
                            then
                        } else {
                            Fit::Unproven
                        }
                    }
                });
            }
            fit
        })
    }

    // None is an absent type constraint, not an empty intersection.
    pub(crate) fn type_constraint(&mut self, schema: &'a Value, expected: &str) -> Option<bool> {
        let result = types::type_hint(
            &self.scope,
            schema,
            expected,
            types::LiteralTypes::DeclaredFirst,
            &mut self.remaining_work,
        );
        self.exhausted |= self.remaining_work == 0;
        result
    }
}

const JSON_TYPES: [&str; 7] = [
    "string", "number", "integer", "boolean", "object", "array", "null",
];

fn literal_satisfies(name: &str, value: &Value) -> bool {
    match name {
        "string" => value.is_string(),
        "boolean" => value.is_boolean(),
        "null" => value.is_null(),
        "object" => value.is_object(),
        "array" => value.is_array(),
        "number" => value.is_number(),
        "integer" => {
            value.is_i64()
                || value.is_u64()
                || value.as_f64().is_some_and(|number| number.fract() == 0.0)
        }
        _ => false,
    }
}

// If no literal matches the declared JSON types, let those types drive coercion.
fn literals_contradict_type(schema: &Value) -> bool {
    let enumerated = schema.get("enum").and_then(Value::as_array);
    let constant = schema.get("const");
    if enumerated.is_none() && constant.is_none() {
        return false;
    }
    let declared = match schema.get("type") {
        Some(name @ Value::String(_)) => std::slice::from_ref(name),
        Some(Value::Array(names)) if !names.is_empty() => names.as_slice(),
        _ => return false,
    };
    // A custom type name may admit any literal, so it never contradicts one.
    if !declared
        .iter()
        .all(|name| name.as_str().is_some_and(|name| JSON_TYPES.contains(&name)))
    {
        return false;
    }
    !constant
        .into_iter()
        .chain(enumerated.into_iter().flatten())
        .any(|value| {
            declared
                .iter()
                .filter_map(Value::as_str)
                .any(|name| literal_satisfies(name, value))
        })
}

// How the shared policy types native text; see `SchemaFacts::native_text_type`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NativeText {
    // Valid JSON for an admitted non-string value of this JSON Schema type.
    Json(&'static str),
    // Text the schema admits as a string, kept verbatim.
    String,
}

// Intersections take the minimum fit; alternatives take the maximum.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Fit {
    Rejects,
    Unproven,
    Fits,
}

impl Fit {
    fn and(self, other: Self) -> Self {
        self.min(other)
    }
}

// A typing candidate: the verbatim text, or the JSON value it decodes to.
#[derive(Clone, Copy)]
pub(crate) enum Candidate<'v> {
    Text(&'v str),
    Json(&'v Value),
}

impl Candidate<'_> {
    // Use the same aliases as the type walk.
    fn is(self, name: &str) -> Option<bool> {
        let name = match types::categorize_type(name)? {
            types::SchemaType::String => "string",
            types::SchemaType::Integer => "integer",
            types::SchemaType::Number => "number",
            types::SchemaType::Boolean => "boolean",
            types::SchemaType::Object => "object",
            types::SchemaType::Array => "array",
            types::SchemaType::Null => "null",
        };
        Some(match self {
            Self::Text(_) => name == "string",
            Self::Json(value) => literal_satisfies(name, value),
        })
    }

    // None when an equality cannot be decided exactly.
    fn equals(self, literal: &Value) -> Option<bool> {
        match self {
            Self::Text(text) => Some(literal.as_str() == Some(text)),
            Self::Json(value) => json_equal(literal, value),
        }
    }

    // Proven equal to one literal, proven unequal to all, or unknown.
    fn equals_any(self, literals: &[Value]) -> Option<bool> {
        let mut decided = true;
        for literal in literals {
            match self.equals(literal) {
                Some(true) => return Some(true),
                Some(false) => {}
                None => decided = false,
            }
        }
        decided.then_some(false)
    }

    // Only keywords that apply to this kind can leave its fit unproven.
    fn unevaluated_keywords(self) -> &'static [&'static str] {
        match self {
            Self::Text(_) | Self::Json(Value::String(_)) => &[
                "minLength",
                "maxLength",
                "pattern",
                "format",
                "contentEncoding",
                "contentMediaType",
                "contentSchema",
            ],
            Self::Json(Value::Number(_) | Value::Bool(_) | Value::Null) => &[],
            Self::Json(Value::Object(_)) => &[
                "properties",
                "required",
                "additionalProperties",
                "patternProperties",
                "propertyNames",
                "minProperties",
                "maxProperties",
                "dependentRequired",
                "dependentSchemas",
                "dependencies",
                "unevaluatedProperties",
            ],
            Self::Json(Value::Array(_)) => &[
                "items",
                "prefixItems",
                "additionalItems",
                "contains",
                "minContains",
                "maxContains",
                "minItems",
                "maxItems",
                "uniqueItems",
                "unevaluatedItems",
            ],
        }
    }
}

// Draft 4 uses boolean exclusive bounds; later drafts store numeric bounds there.
fn number_bounds_fit(node: &serde_json::Map<String, Value>, number: &serde_json::Number) -> Fit {
    use std::cmp::Ordering::{Equal, Greater, Less};
    let exclusive = |keyword| node.get(keyword) == Some(&Value::Bool(true));
    let mut fit = Fit::Fits;
    for (keyword, admitted) in [
        (
            "minimum",
            if exclusive("exclusiveMinimum") {
                &[Greater][..]
            } else {
                &[Greater, Equal][..]
            },
        ),
        (
            "maximum",
            if exclusive("exclusiveMaximum") {
                &[Less][..]
            } else {
                &[Less, Equal][..]
            },
        ),
        ("exclusiveMinimum", &[Greater][..]),
        ("exclusiveMaximum", &[Less][..]),
    ] {
        let Some(bound) = node.get(keyword) else {
            continue;
        };
        if bound.is_boolean() && keyword.starts_with("exclusive") {
            continue;
        }
        match bound
            .as_number()
            .and_then(|bound| compare_numbers(number, bound))
        {
            Some(order) if admitted.contains(&order) => {}
            Some(_) => return Fit::Rejects,
            None => fit = Fit::Unproven,
        }
    }
    if let Some(divisor) = node.get("multipleOf") {
        match divisor
            .as_number()
            .and_then(|divisor| multiple_of(number, divisor))
        {
            Some(true) => {}
            Some(false) => return Fit::Rejects,
            None => fit = Fit::Unproven,
        }
    }
    fit
}

// Compare integers and floats without rounding an integer to f64.
fn compare_numbers(
    left: &serde_json::Number,
    right: &serde_json::Number,
) -> Option<std::cmp::Ordering> {
    match (left.is_f64(), right.is_f64()) {
        (true, true) => exact_float(left)?.partial_cmp(&exact_float(right)?),
        (false, false) => Some(exact_integer(left)?.cmp(&exact_integer(right)?)),
        (false, true) => compare_integer_float(exact_integer(left)?, exact_integer_float(right)?),
        (true, false) => compare_integer_float(exact_integer(right)?, exact_integer_float(left)?)
            .map(std::cmp::Ordering::reverse),
    }
}

// Trust a float comparison only when its stored spelling has the same value.
fn exact_float(number: &serde_json::Number) -> Option<f64> {
    let float = number.as_f64()?;
    same_decimal(
        &serde_json::Number::from_f64(float)?.to_string(),
        &number.to_string(),
    )
    .then_some(float)
}

// A float compared with an integer, when its spelling is its f64.
fn exact_integer_float(number: &serde_json::Number) -> Option<f64> {
    let float = exact_float(number)?;
    spells_its_f64(float, &number.to_string()).then_some(float)
}

// Large integral floats can have a shortest spelling that differs from their exact integer.
fn spells_its_f64(float: f64, text: &str) -> bool {
    float.abs() < 9_007_199_254_740_992.0
        || (i128::MIN as f64..i128::MAX as f64).contains(&float)
            && same_decimal(&(float as i128).to_string(), text)
}

// Whether any number token in the JSON text denotes a value its f64 does not.
fn has_lossy_number(json: &str) -> bool {
    let bytes = json.as_bytes();
    let mut at = 0;
    let mut in_string = false;
    while at < bytes.len() {
        let byte = bytes[at];
        if in_string {
            match byte {
                b'\\' => at += 1,
                b'"' => in_string = false,
                _ => {}
            }
            at += 1;
            continue;
        }
        if byte == b'"' {
            in_string = true;
            at += 1;
            continue;
        }
        if byte == b'-' || byte.is_ascii_digit() {
            let start = at;
            while at < bytes.len()
                && matches!(bytes[at], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
            {
                at += 1;
            }
            let token = &json[start..at];
            // serde_json keeps 64-bit integers exact; any other number is an f64.
            let exact = token.parse::<i64>().is_ok()
                || token.parse::<u64>().is_ok()
                || token
                    .parse::<f64>()
                    .ok()
                    .and_then(serde_json::Number::from_f64)
                    .is_some_and(|number| same_decimal(token, &number.to_string()));
            if !exact {
                return true;
            }
            continue;
        }
        at += 1;
    }
    false
}

// Compare decimal spellings independently of notation and trailing zeroes.
fn same_decimal(left: &str, right: &str) -> bool {
    // Sign, significant digits, and the power of ten of the last digit.
    fn normalize(text: &str) -> Option<(bool, String, i64)> {
        let (negative, text) = match text.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, text),
        };
        let (mantissa, exponent) = match text.find(['e', 'E']) {
            Some(at) => (&text[..at], text[at + 1..].parse::<i64>().ok()?),
            None => (text, 0),
        };
        let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
        if whole.is_empty() || !(whole.bytes().chain(fraction.bytes())).all(|b| b.is_ascii_digit())
        {
            return None;
        }
        let digits = format!("{whole}{fraction}");
        let digits = digits.trim_start_matches('0');
        let trimmed = digits.trim_end_matches('0');
        if trimmed.is_empty() {
            return Some((false, String::new(), 0));
        }
        let scale = exponent
            .checked_sub(i64::try_from(fraction.len()).ok()?)?
            .checked_add(i64::try_from(digits.len() - trimmed.len()).ok()?)?;
        Some((negative, trimmed.to_string(), scale))
    }
    matches!((normalize(left), normalize(right)), (Some(left), Some(right)) if left == right)
}

fn compare_integer_float(integer: i128, float: f64) -> Option<std::cmp::Ordering> {
    use std::cmp::Ordering::{Equal, Greater, Less};
    if !float.is_finite() {
        return None;
    }
    // Floats at or beyond +/-2^127 lie outside i128.
    if float >= i128::MAX as f64 {
        return Some(Less);
    }
    if float < i128::MIN as f64 {
        return Some(Greater);
    }
    let whole = float.trunc();
    Some(match integer.cmp(&(whole as i128)) {
        Equal if float > whole => Less,
        Equal if float < whole => Greater,
        order => order,
    })
}

// Decided only for integral values and divisors, where division is exact.
fn multiple_of(value: &serde_json::Number, divisor: &serde_json::Number) -> Option<bool> {
    let integral = |number: &serde_json::Number| {
        if number.is_f64() {
            let float = exact_integer_float(number)?;
            (float.fract() == 0.0 && float.abs() < i128::MAX as f64).then_some(float as i128)
        } else {
            exact_integer(number)
        }
    };
    let divisor = integral(divisor).filter(|divisor| *divisor > 0)?;
    Some(integral(value)? % divisor == 0)
}

// Keywords `value_fit` does not evaluate that can reject a value of any kind.
const UNEVALUATED_FOR_ANY_KIND: [&str; 2] = ["$dynamicRef", "$recursiveRef"];

// Integer kind requires an integer spelling that serde_json stores without f64.
fn json_kind(value: &Value) -> Option<&'static str> {
    match value {
        Value::Bool(_) => Some("boolean"),
        Value::Number(number) if number.is_i64() || number.is_u64() => Some("integer"),
        Value::Number(_) => Some("number"),
        Value::Array(_) => Some("array"),
        Value::Object(_) => Some("object"),
        Value::Null | Value::String(_) => None,
    }
}

// JSON Schema equality compares numbers by value, without rounding integers.
fn json_equal(left: &Value, right: &Value) -> Option<bool> {
    match (left, right) {
        (Value::Number(left), Value::Number(right)) => numbers_equal(left, right),
        (Value::Array(left), Value::Array(right)) => {
            if left.len() != right.len() {
                return Some(false);
            }
            all_equal(left.iter().zip(right))
        }
        (Value::Object(left), Value::Object(right)) => {
            if left.len() != right.len() || !left.keys().all(|key| right.contains_key(key)) {
                return Some(false);
            }
            all_equal(left.iter().map(|(key, left)| (left, &right[key])))
        }
        _ => Some(left == right),
    }
}

// A proven difference decides; otherwise any undecided pair leaves it unknown.
fn all_equal<'v>(pairs: impl Iterator<Item = (&'v Value, &'v Value)>) -> Option<bool> {
    let mut decided = true;
    for (left, right) in pairs {
        match json_equal(left, right) {
            Some(false) => return Some(false),
            Some(true) => {}
            None => decided = false,
        }
    }
    decided.then_some(true)
}

fn numbers_equal(left: &serde_json::Number, right: &serde_json::Number) -> Option<bool> {
    match (left.is_f64(), right.is_f64()) {
        (true, true) => Some(exact_float(left)? == exact_float(right)?),
        (false, false) => match (exact_integer(left), exact_integer(right)) {
            (Some(left), Some(right)) => Some(left == right),
            // An integer beyond i128 has a single JSON spelling.
            _ if integer_spelling(left) && integer_spelling(right) => Some(left == right),
            _ => None,
        },
        _ => {
            let (integer, float) = if left.is_f64() {
                (right, left)
            } else {
                (left, right)
            };
            let float = exact_integer_float(float)?;
            if float.fract() != 0.0 {
                return Some(false);
            }
            // An integral float outside [-2^127, 2^127) equals no i128.
            exact_integer(integer).map(|integer| {
                (i128::MIN as f64..i128::MAX as f64).contains(&float) && integer == float as i128
            })
        }
    }
}

// Parse integers beyond 64 bits only when their spelling fits in i128.
fn exact_integer(number: &serde_json::Number) -> Option<i128> {
    number
        .as_i64()
        .map(i128::from)
        .or_else(|| number.as_u64().map(i128::from))
        .or_else(|| number.to_string().parse().ok())
}

fn integer_spelling(number: &serde_json::Number) -> bool {
    let spelling = number.to_string();
    let digits = spelling.strip_prefix('-').unwrap_or(&spelling);
    !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit())
}

const MAX_NULL_SCHEMA_REF_DEPTH: usize = 16;
const MAX_NULL_SCHEMA_NODES: usize = 4096;

// Unknown references stay unknown through negation and oneOf.
pub(crate) fn schema_permits_null(schema: &Value, root: &Value) -> bool {
    let scope = RefScope::new(root);
    let mut walker = NullSchemaWalker {
        scope: &scope,
        active_refs: vec![schema],
        remaining: MAX_NULL_SCHEMA_NODES,
    };
    walker.matches(schema, 0) == Some(true)
}

fn intersect_null_matches(left: Option<bool>, right: Option<bool>) -> Option<bool> {
    match (left, right) {
        (Some(false), _) | (_, Some(false)) => Some(false),
        (Some(true), Some(true)) => Some(true),
        _ => None,
    }
}

// Ref targets and sibling constraints intersect.
struct NullSchemaWalker<'s, 'a> {
    scope: &'s RefScope<'a>,
    active_refs: Vec<&'a Value>,
    remaining: usize,
}

impl<'s, 'a> NullSchemaWalker<'s, 'a> {
    fn matches(&mut self, schema: &'a Value, ref_depth: usize) -> Option<bool> {
        self.remaining = self.remaining.checked_sub(1)?;
        if let Some(allowed) = schema.as_bool() {
            return Some(allowed);
        }
        if !schema.is_object()
            || schema.get("$dynamicRef").is_some()
            || schema.get("$recursiveRef").is_some()
        {
            return None;
        }
        let mut permits = Some(true);
        if let Some(reference) = schema.get("$ref") {
            let target = reference
                .as_str()
                .and_then(|reference| self.scope.resolve(schema, reference));
            permits = if let Some(target) = target
                && ref_depth < MAX_NULL_SCHEMA_REF_DEPTH
                && !self
                    .active_refs
                    .iter()
                    .any(|active| std::ptr::eq(*active, target))
            {
                self.active_refs.push(target);
                let result = self.matches(target, ref_depth + 1);
                self.active_refs.pop();
                result
            } else {
                None
            };
        }
        if let Some(ty) = schema.get("type") {
            let nullable = schema.get("nullable").and_then(Value::as_bool) == Some(true);
            if !nullable
                && ty.as_str() != Some("null")
                && !ty
                    .as_array()
                    .is_some_and(|types| types.iter().any(|ty| ty == "null"))
            {
                return Some(false);
            }
        }
        // Unlike type hints, a null proof must enforce conflicting literals.
        if schema.get("const").is_some_and(|value| !value.is_null())
            || schema
                .get("enum")
                .and_then(Value::as_array)
                .is_some_and(|values| !values.iter().any(Value::is_null))
        {
            return Some(false);
        }
        for keyword in ["allOf", "anyOf", "oneOf"] {
            if let Some(branches) = schema.get(keyword).and_then(Value::as_array) {
                let mut matches = 0;
                let mut unknown = 0;
                for branch in branches {
                    match self.matches(branch, ref_depth) {
                        Some(true) => matches += 1,
                        Some(false) => {}
                        None => unknown += 1,
                    }
                }
                let branch_match = match keyword {
                    "allOf" if matches + unknown < branches.len() => Some(false),
                    "anyOf" if matches > 0 => Some(true),
                    "oneOf" if matches > 1 => Some(false),
                    _ if unknown > 0 => None,
                    "allOf" => Some(true),
                    "anyOf" => Some(false),
                    _ => Some(matches == 1),
                };
                permits = intersect_null_matches(permits, branch_match);
                if permits == Some(false) {
                    return permits;
                }
            }
        }
        if let Some(not) = schema.get("not") {
            let not_match = self.matches(not, ref_depth);
            permits = intersect_null_matches(permits, not_match.map(|matches| !matches));
        }
        if let Some(condition) = schema.get("if") {
            let condition = self.matches(condition, ref_depth);
            let mut branch = |key| {
                schema
                    .get(key)
                    .map_or(Some(true), |branch| self.matches(branch, ref_depth))
            };
            let outcome = match condition {
                Some(true) => branch("then"),
                Some(false) => branch("else"),
                None => {
                    let left = branch("then");
                    let right = branch("else");
                    if left == right { left } else { None }
                }
            };
            permits = intersect_null_matches(permits, outcome);
        }
        permits
    }
}

pub(crate) fn schema_has_type(
    root: &Value,
    schema: &Value,
    expected: &str,
    raw: &str,
    integral: bool,
) -> bool {
    let mut remaining = MAX_SCHEMA_WORK;
    let scope = RefScope::new(root);
    let mut hint = types::type_hint(
        &scope,
        schema,
        expected,
        if expected == "string" {
            types::LiteralTypes::StringHint(raw)
        } else {
            types::LiteralTypes::ScalarHints
        },
        &mut remaining,
    );
    if integral && types::categorize_type(expected) == Some(types::SchemaType::Number) {
        hint = types::type_hint(
            &scope,
            schema,
            "integer",
            types::LiteralTypes::ScalarHints,
            &mut remaining,
        );
    }
    remaining > 0 && hint == Some(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn repeated_ref_spelling_can_reach_distinct_targets() {
        let root = json!({
            "$id": "https://example.org/root",
            "$defs": {
                "start": {"$ref": "nested/shared#/$defs/value"},
                "nested": {
                    "$id": "nested/shared",
                    "$defs": {
                        "value": {"$ref": "nested/shared#/$defs/value"},
                        "inner": {
                            "$id": "nested/shared",
                            "$defs": {"value": {"type": "integer"}}
                        }
                    }
                }
            }
        });
        let defs = &root["$defs"];
        let target = &defs["nested"]["$defs"]["inner"]["$defs"]["value"];
        let actual = SchemaFacts::new(&root).resolve_ref(&defs["start"]).unwrap();
        assert!(std::ptr::eq(actual, target));
    }

    #[test]
    fn ref_cycle_stops_when_a_target_repeats() {
        let root = json!({
            "$id": "https://example.org/root",
            "$defs": {
                "start": {"$ref": "#/$defs/a"},
                "a": {"$ref": "root#/$defs/b"},
                "b": {"$ref": "./root#/$defs/a"}
            }
        });
        let start = &root["$defs"]["start"];
        let mut facts = SchemaFacts::new(&root);
        assert!(std::ptr::eq(facts.resolve_ref(start).unwrap(), start));
        assert_eq!(facts.remaining_work, MAX_SCHEMA_WORK - 3);
    }
}
