// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde::de::{MapAccess, Visitor};
use serde::{Deserializer, Serialize};
use serde_json::Value;
use serde_json::value::RawValue;
use std::collections::HashMap;

use super::OrderedArguments;

pub(super) enum ParsedValue {
    Json(Value),
    RawNumber(Box<RawValue>),
    Array(Vec<ParsedValue>),
    Object(Vec<(String, ParsedValue)>),
}

impl From<Value> for ParsedValue {
    fn from(value: Value) -> Self {
        Self::Json(value)
    }
}

impl Serialize for ParsedValue {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        match self {
            Self::Json(value) => value.serialize(serializer),
            Self::RawNumber(raw) => raw.serialize(serializer),
            Self::Array(items) => items.serialize(serializer),
            Self::Object(fields) => OrderedArguments(fields).serialize(serializer),
        }
    }
}

struct RawFields;

impl<'de> Visitor<'de> for RawFields {
    type Value = Vec<(String, Box<RawValue>)>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        formatter.write_str("a JSON object")
    }

    fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
        let mut fields = Vec::new();
        while let Some(field) = map.next_entry()? {
            fields.push(field);
        }
        Ok(fields)
    }
}

pub(super) fn parsed_json_literal(value: &str) -> Option<ParsedValue> {
    let raw: &RawValue = serde_json::from_str(value).ok()?;
    // RawValue does not enforce serde_json's nesting limit.
    parse_json(raw.get(), 128)
}

fn parse_json(value: &str, budget: usize) -> Option<ParsedValue> {
    match value.as_bytes().first()? {
        b'{' => {
            let budget = budget.checked_sub(1).filter(|budget| *budget > 0)?;
            let fields = serde_json::Deserializer::from_str(value)
                .deserialize_map(RawFields)
                .ok()?;
            let mut keys = serde_json::Map::new();
            let mut values = HashMap::new();
            for (key, raw) in fields {
                let value = parse_json(raw.get(), budget)?;
                keys.insert(key.clone(), Value::Null);
                values.insert(key, value);
            }
            Some(ParsedValue::Object(
                keys.into_iter()
                    .map(|(key, _)| {
                        let value = values.remove(&key).unwrap();
                        (key, value)
                    })
                    .collect(),
            ))
        }
        b'[' => {
            let budget = budget.checked_sub(1).filter(|budget| *budget > 0)?;
            serde_json::from_str::<Vec<&RawValue>>(value)
                .ok()?
                .into_iter()
                .map(|raw| parse_json(raw.get(), budget))
                .collect::<Option<Vec<_>>>()
                .map(ParsedValue::Array)
        }
        b'-' | b'0'..=b'9' => raw_number_literal(value),
        _ => serde_json::from_str(value).ok().map(ParsedValue::Json),
    }
}

pub(super) fn is_integer_literal(value: &str) -> bool {
    let value = value.strip_prefix('-').unwrap_or(value);
    !value.is_empty() && value.bytes().all(|b| b.is_ascii_digit())
}

pub(super) fn raw_number_literal(value: &str) -> Option<ParsedValue> {
    RawValue::from_string(value.to_string())
        .ok()
        .map(ParsedValue::RawNumber)
}

pub(super) fn normalize_decimal_spelling(value: &str) -> Option<ParsedValue> {
    let sign = if value.starts_with('-') { "-" } else { "" };
    let unsigned = value.strip_prefix(['+', '-']).unwrap_or(value);
    let (mantissa, exponent) = match unsigned.split_once(['e', 'E']) {
        Some((mantissa, exponent)) => (mantissa, Some(exponent)),
        None => (unsigned, None),
    };
    let (whole, fraction) = match mantissa.split_once('.') {
        Some((whole, fraction)) => (whole, Some(fraction)),
        None => (mantissa, None),
    };
    if (whole.is_empty() && fraction.is_none_or(str::is_empty))
        || !whole.bytes().all(|byte| byte.is_ascii_digit())
        || fraction.is_some_and(|digits| !digits.bytes().all(|byte| byte.is_ascii_digit()))
        || exponent.is_some_and(|value| {
            let digits = value.strip_prefix(['+', '-']).unwrap_or(value);
            digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit())
        })
    {
        return None;
    }
    let whole = whole.trim_start_matches('0');
    let whole = if whole.is_empty() { "0" } else { whole };
    let mut normalized = format!("{sign}{whole}");
    if let Some(fraction) = fraction {
        normalized.push('.');
        normalized.push_str(if fraction.is_empty() { "0" } else { fraction });
    }
    if let Some(exponent) = exponent {
        normalized.push('e');
        normalized.push_str(exponent);
    }
    raw_number_literal(&normalized)
}

pub(super) fn coerce_integer_literal(value: &str) -> Option<ParsedValue> {
    if !is_integer_literal(value) {
        return None;
    }

    if let Ok(n) = value.parse::<i64>() {
        return Some(Value::Number(n.into()).into());
    }
    Some(raw_number_literal(value).unwrap_or_else(|| Value::String(value.to_string()).into()))
}
