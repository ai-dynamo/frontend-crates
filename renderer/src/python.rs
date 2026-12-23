// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python value spellings. Reference encoders and HF chat templates render through
//! Python, so the prompt text they produce uses Python's `json.dumps` and `str`.

use std::collections::HashMap;
use std::{fmt, io};

use serde::Deserialize;
use serde::de::{MapAccess, Visitor};
use serde_json::value::RawValue;

use serde_json::ser::Formatter;
use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};

/// Recover serde_json numbers after MiniJinja's serializer has represented
/// arbitrary-precision Number structs as maps. Keep this at the JSON boundary;
/// canonical request values never pass through MiniJinja's bounded floats.
pub(crate) fn template_json<T: serde::Serialize>(
    value: T,
) -> serde_json::Result<serde_json::Value> {
    serde_json::from_value(serde_json::to_value(value)?)
}

/// Serialize a MiniJinja `Value` to JSON bytes with Python formatting, using one
/// unified path regardless of whether `serde_json/arbitrary_precision` is active:
/// - Preserves MiniJinja's native `i128`/`u128` integers without hitting
///   `serde_json::Value`'s 64-bit `Number` limit.
/// - Deduplicates colliding stringified object keys (e.g. `{2: "int", "2": "str"}`)
///   preserving first key position and last value, matching `serde_json::Map` with
///   `preserve_order` identically across both feature modes.
/// - Preserves caller-owned maps verbatim; genuine JSON numbers are converted while
///   their type is known at context construction (`template_value`,
///   `try_template_value`, or `parse_template_json_str`).
pub(crate) fn serialize_template_json(
    value: &minijinja::Value,
    sort_keys: bool,
    formatter: PyJsonFormatter<'_>,
) -> serde_json::Result<Vec<u8>> {
    let mut buf = Vec::new();
    let mut serializer = serde_json::Serializer::with_formatter(&mut buf, formatter);
    serde::Serialize::serialize(&TemplateJsonValue { value, sort_keys }, &mut serializer)?;
    Ok(buf)
}

struct TemplateJsonValue<'a> {
    value: &'a minijinja::Value,
    sort_keys: bool,
}

impl serde::Serialize for TemplateJsonValue<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use minijinja::value::ObjectRepr;
        use serde::ser::{Error as _, SerializeSeq as _};

        let Some(object) = self.value.as_object() else {
            return self.value.serialize(serializer);
        };
        match object.repr() {
            ObjectRepr::Map => {
                let mut pairs: Vec<_> = object.try_iter_pairs().into_iter().flatten().collect();
                if self.sort_keys {
                    python_sort_keys(&mut pairs).map_err(S::Error::custom)?;
                }
                let mut entries: Vec<(std::borrow::Cow<'_, str>, &minijinja::Value)> =
                    Vec::with_capacity(pairs.len());
                let mut positions: HashMap<std::borrow::Cow<'_, str>, usize> =
                    HashMap::with_capacity(pairs.len());
                for (key, value) in &pairs {
                    let key_str = json_map_key(key).map_err(S::Error::custom)?;
                    if let Some(&index) = positions.get(key_str.as_ref()) {
                        // Validate shadowed values with the same serializer rules before
                        // overwriting a colliding key, matching `serde_json::to_value`.
                        let shadowed = std::mem::replace(&mut entries[index].1, value);
                        serde::Serialize::serialize(
                            &TemplateJsonValue {
                                value: shadowed,
                                sort_keys: self.sort_keys,
                            },
                            &mut serde_json::Serializer::new(io::sink()),
                        )
                        .map_err(S::Error::custom)?;
                    } else {
                        positions.insert(key_str.clone(), entries.len());
                        entries.push((key_str, value));
                    }
                }
                serializer.collect_map(entries.iter().map(|(key, value)| {
                    (
                        key.as_ref(),
                        TemplateJsonValue {
                            value,
                            sort_keys: self.sort_keys,
                        },
                    )
                }))
            }
            ObjectRepr::Seq | ObjectRepr::Iterable => {
                let mut seq = serializer.serialize_seq(object.enumerator_len())?;
                if let Some(iter) = object.try_iter() {
                    for item in iter {
                        seq.serialize_element(&TemplateJsonValue {
                            value: &item,
                            sort_keys: self.sort_keys,
                        })?;
                    }
                }
                seq.end()
            }
            _ => self.value.serialize(serializer),
        }
    }
}

/// Python's `sorted()` over dict keys: strings order among strings, and numbers, bools
/// included, among numbers. Python raises `TypeError` for any other mix, so it fails
/// the render.
fn python_sort_keys(
    pairs: &mut [(minijinja::Value, minijinja::Value)],
) -> Result<(), &'static str> {
    use minijinja::value::ValueKind;

    let number = |key: &minijinja::Value| match key.kind() {
        ValueKind::Bool => Some(minijinja::Value::from(i64::from(key.is_true()))),
        ValueKind::Number => Some(key.clone()),
        _ => None,
    };
    if pairs.iter().all(|(key, _)| key.kind() == ValueKind::String) {
        pairs.sort_by(|(a, _), (b, _)| a.as_str().cmp(&b.as_str()));
    } else if pairs.iter().all(|(key, _)| number(key).is_some()) {
        pairs.sort_by_cached_key(|(key, _)| number(key));
    } else if pairs.len() > 1 {
        return Err("tojson sort_keys cannot order keys of different types");
    }
    Ok(())
}

fn json_map_key(key: &minijinja::Value) -> Result<std::borrow::Cow<'_, str>, &'static str> {
    use minijinja::value::ValueKind;
    use std::borrow::Cow;

    match key.kind() {
        ValueKind::String => Ok(Cow::Borrowed(key.as_str().unwrap_or_default())),
        ValueKind::Bool => Ok(Cow::Borrowed(if key.is_true() { "true" } else { "false" })),
        ValueKind::Number => {
            if key.is_integer() {
                Ok(Cow::Owned(key.to_string()))
            } else {
                let float = f64::try_from(key.clone()).map_err(|_| "key must be a string")?;
                let number =
                    serde_json::Number::from_f64(float).ok_or("float key must be finite")?;
                Ok(Cow::Owned(number.to_string()))
            }
        }
        ValueKind::Plain => Ok(Cow::Owned(key.to_string())),
        _ => Err("key must be a string"),
    }
}

/// MiniJinja doesn't understand serde_json's arbitrary-precision Number struct.
/// Construct its native numeric values explicitly, preserving exact integers in
/// MiniJinja's `i128..=u128` range and rejecting out-of-range integers or
/// non-finite floats instead of silently rounding to `f64` or `null`.
pub(crate) fn try_template_value(value: &serde_json::Value) -> Result<minijinja::Value, String> {
    convert_template_value(value, &try_template_number)
}

/// Infallible variant for existing OAI callers (such as `may_be_fix_tool_schema`)
/// that do not return a conversion error.
pub(crate) fn template_value(value: &serde_json::Value) -> minijinja::Value {
    let Ok(value) = convert_template_value(value, &|number| {
        Ok::<_, std::convert::Infallible>(try_template_number(number).unwrap_or_else(|_| {
            minijinja::Value::from(
                number
                    .to_string()
                    .parse::<f64>()
                    .expect("valid JSON number"),
            )
        }))
    });
    value
}

fn convert_template_value<E, F>(
    value: &serde_json::Value,
    convert_number: &F,
) -> Result<minijinja::Value, E>
where
    F: Fn(&serde_json::Number) -> Result<minijinja::Value, E>,
{
    use serde_json::Value;
    match value {
        Value::Null => Ok(minijinja::Value::from(())),
        Value::Bool(value) => Ok(minijinja::Value::from(*value)),
        Value::String(value) => Ok(minijinja::Value::from(value.clone())),
        Value::Number(value) => convert_number(value),
        Value::Array(values) => values
            .iter()
            .map(|item| convert_template_value(item, convert_number))
            .collect(),
        Value::Object(values) => values
            .iter()
            .map(|(key, item)| Ok((key.clone(), convert_template_value(item, convert_number)?)))
            .collect(),
    }
}

fn try_template_number(value: &serde_json::Number) -> Result<minijinja::Value, String> {
    if let Some(value) = value.as_i64() {
        Ok(minijinja::Value::from(value))
    } else if let Some(value) = value.as_u64() {
        Ok(minijinja::Value::from(value))
    } else if let Some(value) = value.as_i128() {
        Ok(minijinja::Value::from(value))
    } else if let Some(value) = value.as_u128() {
        Ok(minijinja::Value::from(value))
    } else if value.is_f64() {
        Ok(minijinja::Value::from(
            value.as_f64().expect("checked finite f64"),
        ))
    } else {
        parse_json_number_repr(&value.to_string())
    }
}

/// Parse a JSON string into a `minijinja::Value` in a single O(N) traversal so
/// integers across MiniJinja's `i128..=u128` range survive even when
/// `serde_json/arbitrary_precision` is disabled. Duplicate object keys keep
/// their first position and last value before number range checks are applied,
/// matching `serde_json::Map` (with `preserve_order`) and Python's `json.loads`.
pub(crate) fn parse_template_json_str(text: &str) -> Result<minijinja::Value, minijinja::Error> {
    let mut parser = JsonTemplateParser {
        input: text,
        pos: 0,
    };
    parser.skip_ws();
    let parsed = parser.parse_value(128)?;
    parser.skip_ws();
    if parser.pos != parser.input.len() {
        return Err(parser.syntax_error());
    }
    parsed.into_value()
}

fn json_parse_error(err: serde_json::Error) -> minijinja::Error {
    minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, "cannot parse JSON")
        .with_source(err)
}

enum ParsedJson<'a> {
    Scalar(minijinja::Value),
    Number(&'a str),
    Array(Vec<ParsedJson<'a>>),
    Object(Vec<(std::borrow::Cow<'a, str>, ParsedJson<'a>)>),
}

impl ParsedJson<'_> {
    fn into_value(self) -> Result<minijinja::Value, minijinja::Error> {
        match self {
            Self::Scalar(value) => Ok(value),
            Self::Number(repr) => parse_json_number_repr(repr)
                .map_err(|err| minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, err)),
            Self::Array(items) => items.into_iter().map(Self::into_value).collect(),
            Self::Object(entries) => entries
                .into_iter()
                .map(|(key, item)| {
                    let key = match key {
                        std::borrow::Cow::Borrowed(s) => minijinja::Value::from(s),
                        std::borrow::Cow::Owned(s) => minijinja::Value::from(s),
                    };
                    Ok((key, item.into_value()?))
                })
                .collect(),
        }
    }
}

struct JsonTemplateParser<'a> {
    input: &'a str,
    pos: usize,
}

impl<'a> JsonTemplateParser<'a> {
    /// Produce document-accurate `serde_json::Error` diagnostics on the cold syntax-error path.
    fn syntax_error(&self) -> minijinja::Error {
        match serde_json::from_str::<serde_json::Value>(self.input) {
            Err(err) => json_parse_error(err),
            Ok(_) => {
                minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, "cannot parse JSON")
            }
        }
    }

    fn check_depth(remaining_depth: usize) -> Result<(), minijinja::Error> {
        // Retain serde_json::Value's default depth bound (127 nested containers ok, 128 rejected).
        if remaining_depth <= 1 {
            return Err(minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                "cannot parse JSON: recursion limit exceeded",
            ));
        }
        Ok(())
    }

    fn skip_ws(&mut self) {
        let bytes = self.input.as_bytes();
        while self.pos < bytes.len() && matches!(bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n') {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.input.as_bytes().get(self.pos).copied()
    }

    fn parse_value(&mut self, remaining_depth: usize) -> Result<ParsedJson<'a>, minijinja::Error> {
        match self.peek() {
            Some(b'{') => self.parse_object(remaining_depth),
            Some(b'[') => self.parse_array(remaining_depth),
            Some(b'"') => self.parse_string().map(|s| {
                ParsedJson::Scalar(match s {
                    std::borrow::Cow::Borrowed(s) => minijinja::Value::from(s),
                    std::borrow::Cow::Owned(s) => minijinja::Value::from(s),
                })
            }),
            Some(b't') => self.parse_literal("true", minijinja::Value::from(true)),
            Some(b'f') => self.parse_literal("false", minijinja::Value::from(false)),
            Some(b'n') => self.parse_literal("null", minijinja::Value::from(())),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            _ => Err(self.syntax_error()),
        }
    }

    fn parse_literal(
        &mut self,
        expected: &str,
        value: minijinja::Value,
    ) -> Result<ParsedJson<'a>, minijinja::Error> {
        if self.input[self.pos..].starts_with(expected) {
            self.pos += expected.len();
            Ok(ParsedJson::Scalar(value))
        } else {
            Err(self.syntax_error())
        }
    }

    fn parse_string(&mut self) -> Result<std::borrow::Cow<'a, str>, minijinja::Error> {
        let start = self.pos;
        if self.peek() != Some(b'"') {
            return Err(self.syntax_error());
        }
        self.pos += 1;
        let bytes = self.input.as_bytes();
        let mut has_escape = false;
        while self.pos < bytes.len() {
            match bytes[self.pos] {
                b'"' => {
                    let end = self.pos;
                    self.pos += 1;
                    if !has_escape {
                        return Ok(std::borrow::Cow::Borrowed(&self.input[start + 1..end]));
                    }
                    return serde_json::from_str::<String>(&self.input[start..=end])
                        .map(std::borrow::Cow::Owned)
                        .map_err(|_| self.syntax_error());
                }
                b'\\' => {
                    has_escape = true;
                    self.pos += 2;
                }
                0x00..=0x1f => return Err(self.syntax_error()),
                _ => self.pos += 1,
            }
        }
        Err(self.syntax_error())
    }

    fn parse_number(&mut self) -> Result<ParsedJson<'a>, minijinja::Error> {
        let start = self.pos;
        let bytes = self.input.as_bytes();
        if self.pos < bytes.len() && bytes[self.pos] == b'-' {
            self.pos += 1;
        }
        match bytes.get(self.pos).copied() {
            Some(b'0') => {
                self.pos += 1;
                if bytes.get(self.pos).is_some_and(u8::is_ascii_digit) {
                    return Err(self.syntax_error());
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while bytes.get(self.pos).is_some_and(u8::is_ascii_digit) {
                    self.pos += 1;
                }
            }
            _ => return Err(self.syntax_error()),
        }
        if bytes.get(self.pos) == Some(&b'.') {
            self.pos += 1;
            let frac_start = self.pos;
            while bytes.get(self.pos).is_some_and(u8::is_ascii_digit) {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err(self.syntax_error());
            }
        }
        if matches!(bytes.get(self.pos), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while bytes.get(self.pos).is_some_and(u8::is_ascii_digit) {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(self.syntax_error());
            }
        }
        Ok(ParsedJson::Number(&self.input[start..self.pos]))
    }

    fn parse_array(&mut self, remaining_depth: usize) -> Result<ParsedJson<'a>, minijinja::Error> {
        Self::check_depth(remaining_depth)?;
        self.pos += 1; // skip '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(ParsedJson::Array(items));
        }
        loop {
            items.push(self.parse_value(remaining_depth - 1)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(ParsedJson::Array(items));
                }
                _ => return Err(self.syntax_error()),
            }
        }
    }

    fn parse_object(&mut self, remaining_depth: usize) -> Result<ParsedJson<'a>, minijinja::Error> {
        Self::check_depth(remaining_depth)?;
        self.pos += 1; // skip '{'
        self.skip_ws();
        let mut entries: Vec<(std::borrow::Cow<'a, str>, ParsedJson<'a>)> = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(ParsedJson::Object(entries));
        }
        let mut positions: HashMap<std::borrow::Cow<'a, str>, usize> = HashMap::new();
        loop {
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(self.syntax_error());
            }
            self.pos += 1;
            self.skip_ws();
            let value = self.parse_value(remaining_depth - 1)?;
            if let Some(&index) = positions.get(&key) {
                entries[index].1 = value;
            } else {
                positions.insert(key.clone(), entries.len());
                entries.push((key, value));
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(ParsedJson::Object(entries));
                }
                _ => return Err(self.syntax_error()),
            }
        }
    }
}

fn parse_json_number_repr(repr: &str) -> Result<minijinja::Value, String> {
    if !repr.contains(['.', 'e', 'E']) {
        if let Ok(value) = repr.parse::<i64>() {
            return Ok(minijinja::Value::from(value));
        }
        if let Ok(value) = repr.parse::<u64>() {
            return Ok(minijinja::Value::from(value));
        }
        if let Ok(value) = repr.parse::<i128>() {
            return Ok(minijinja::Value::from(value));
        }
        if let Ok(value) = repr.parse::<u128>() {
            return Ok(minijinja::Value::from(value));
        }
        return Err(format!(
            "JSON integer {repr} is outside MiniJinja's supported integer range (i128..=u128)"
        ));
    }
    let float = repr
        .parse::<f64>()
        .map_err(|err| format!("invalid JSON number {repr}: {err}"))?;
    if !float.is_finite() {
        return Err(format!(
            "JSON float {repr} is outside MiniJinja's finite f64 range"
        ));
    }
    Ok(minijinja::Value::from(float))
}

/// Python's `repr(float)`, which `json.dumps` and `str` use: the shortest round-trip
/// digits, fixed notation for exponents in [-4, 16) (always with a fraction, `100.0`),
/// otherwise scientific with a signed, two-digit exponent (`1e-06`, `1e+16`).
/// Non-finite values are `nan`, `inf`, and `-inf`.
pub(crate) fn python_float_repr(value: f64) -> String {
    // serde_json's ryu picks the same shortest digits as Python, halfway ties
    // included (`{:e}` breaks some differently); only the notation is respelled.
    let Some(shortest) = serde_json::Number::from_f64(value) else {
        let non_finite = if value.is_nan() {
            "nan"
        } else if value < 0.0 {
            "-inf"
        } else {
            "inf"
        };
        return non_finite.to_string();
    };
    python_number_repr(&shortest.to_string())
}

/// Preserve arbitrary-precision digits while applying Python's float notation.
fn python_number_repr(shortest: &str) -> String {
    if !shortest.contains(['.', 'e', 'E']) {
        return shortest.to_owned();
    }
    let (sign, unsigned) = match shortest.strip_prefix('-') {
        Some(unsigned) => ("-", unsigned),
        None => ("", shortest),
    };
    let (mantissa, exponent) = match unsigned.split_once(['e', 'E']) {
        Some((mantissa, exponent)) => match exponent.parse::<i64>() {
            Ok(exponent) => (mantissa, exponent),
            Err(_) => return shortest.to_owned(),
        },
        None => (unsigned, 0),
    };
    let (integer, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let all_digits = format!("{integer}{fraction}");
    let significant = all_digits.trim_start_matches('0');
    let digits = significant.trim_end_matches('0');
    if digits.is_empty() {
        return format!("{sign}0.0");
    }
    let leading_zeros = (all_digits.len() - significant.len()) as i64;
    let Some(exponent) = exponent.checked_add(integer.len() as i64 - 1 - leading_zeros) else {
        return shortest.to_owned();
    };
    if (-4..16).contains(&exponent) {
        let point = exponent + 1;
        let fixed = if point <= 0 {
            format!("0.{}{digits}", "0".repeat(point.unsigned_abs() as usize))
        } else if point as usize >= digits.len() {
            format!("{digits}{}.0", "0".repeat(point as usize - digits.len()))
        } else {
            format!(
                "{}.{}",
                &digits[..point as usize],
                &digits[point as usize..]
            )
        };
        format!("{sign}{fixed}")
    } else {
        let (head, tail) = digits.split_at(1);
        let mantissa = if tail.is_empty() {
            head.to_string()
        } else {
            format!("{head}.{tail}")
        };
        let exponent_sign = if exponent < 0 { '-' } else { '+' };
        format!(
            "{sign}{mantissa}e{exponent_sign}{:02}",
            exponent.unsigned_abs()
        )
    }
}

/// Writes a float as Python `json.dumps` does, instead of serde_json's `1e-6`/`0.00001`.
/// serde_json writes non-finite floats as `null` before reaching a formatter, so the
/// guard here is only defensive; Python would write `NaN`/`Infinity`, which request
/// JSON can't carry.
fn write_python_float<W: ?Sized + io::Write>(writer: &mut W, value: f64) -> io::Result<()> {
    if !value.is_finite() {
        return writer.write_all(b"null");
    }
    writer.write_all(python_float_repr(value).as_bytes())
}

/// Formatter matching Python `json.dumps` output for the given `separators`, `indent`
/// and `ensure_ascii`, with Python float spelling. Python's default separators are
/// `", "` and `": "`; serde_json's `CompactFormatter` writes `","`/`":"` instead, and
/// chat templates embed these strings directly into the prompt, so the separator
/// choice is model-visible.
pub(crate) struct PyJsonFormatter<'a> {
    item_sep: &'a str,
    key_sep: &'a str,
    /// Python `indent`: each item starts on a new line, indented by one copy of this
    /// per nesting level.
    indent: Option<&'a str>,
    level: usize,
    has_value: bool,
    ensure_ascii: bool,
}

impl<'a> PyJsonFormatter<'a> {
    pub(crate) fn new(
        item_sep: &'a str,
        key_sep: &'a str,
        indent: Option<&'a str>,
        ensure_ascii: bool,
    ) -> Self {
        Self {
            item_sep,
            key_sep,
            indent,
            level: 0,
            has_value: false,
            ensure_ascii,
        }
    }

    fn newline_indent<W: ?Sized + io::Write>(&self, writer: &mut W) -> io::Result<()> {
        if let Some(indent) = self.indent {
            writer.write_all(b"\n")?;
            for _ in 0..self.level {
                writer.write_all(indent.as_bytes())?;
            }
        }
        Ok(())
    }

    fn open<W: ?Sized + io::Write>(&mut self, writer: &mut W, bracket: &[u8]) -> io::Result<()> {
        self.level += 1;
        self.has_value = false;
        writer.write_all(bracket)
    }

    fn close<W: ?Sized + io::Write>(&mut self, writer: &mut W, bracket: &[u8]) -> io::Result<()> {
        self.level -= 1;
        if self.has_value {
            self.newline_indent(writer)?;
        }
        writer.write_all(bracket)
    }

    fn begin_item<W: ?Sized + io::Write>(&mut self, writer: &mut W, first: bool) -> io::Result<()> {
        if !first {
            writer.write_all(self.item_sep.as_bytes())?;
        }
        self.newline_indent(writer)
    }
}

/// Python's `json.dumps(x, ensure_ascii=False)`.
impl Default for PyJsonFormatter<'static> {
    fn default() -> Self {
        Self::new(", ", ": ", None, false)
    }
}

impl Formatter for PyJsonFormatter<'_> {
    fn write_f64<W: ?Sized + io::Write>(&mut self, writer: &mut W, value: f64) -> io::Result<()> {
        write_python_float(writer, value)
    }

    fn write_number_str<W: ?Sized + io::Write>(
        &mut self,
        writer: &mut W,
        value: &str,
    ) -> io::Result<()> {
        writer.write_all(python_number_repr(value).as_bytes())
    }

    fn begin_array<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
        self.open(writer, b"[")
    }

    fn end_array<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
        self.close(writer, b"]")
    }

    fn begin_array_value<W: ?Sized + io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        self.begin_item(writer, first)
    }

    fn end_array_value<W: ?Sized + io::Write>(&mut self, _writer: &mut W) -> io::Result<()> {
        self.has_value = true;
        Ok(())
    }

    fn begin_object<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
        self.open(writer, b"{")
    }

    fn end_object<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
        self.close(writer, b"}")
    }

    fn begin_object_key<W: ?Sized + io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        self.begin_item(writer, first)
    }

    fn begin_object_value<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
        writer.write_all(self.key_sep.as_bytes())
    }

    fn end_object_value<W: ?Sized + io::Write>(&mut self, _writer: &mut W) -> io::Result<()> {
        self.has_value = true;
        Ok(())
    }

    // serde_json already escaped control characters, `"` and `\`. Python's
    // `ensure_ascii` additionally escapes everything outside `' '..='~'` as
    // `\uXXXX`, using UTF-16 surrogate pairs above the BMP.
    fn write_string_fragment<W: ?Sized + io::Write>(
        &mut self,
        writer: &mut W,
        fragment: &str,
    ) -> io::Result<()> {
        if !self.ensure_ascii {
            return writer.write_all(fragment.as_bytes());
        }
        let mut start = 0;
        for (i, c) in fragment.char_indices() {
            if !(' '..='~').contains(&c) {
                writer.write_all(&fragment.as_bytes()[start..i])?;
                for unit in c.encode_utf16(&mut [0; 2]) {
                    write!(writer, "\\u{unit:04x}")?;
                }
                start = i + c.len_utf8();
            }
        }
        writer.write_all(&fragment.as_bytes()[start..])
    }
}

/// Python's `json.dumps(value, ensure_ascii=False)`.
pub(crate) fn json_dumps(value: &serde_json::Value) -> String {
    use serde::Serialize;

    // Serializing a JSON value into a `Vec<u8>` cannot fail, and the output is UTF-8.
    let mut buffer = Vec::with_capacity(64);
    let mut serializer =
        serde_json::Serializer::with_formatter(&mut buffer, PyJsonFormatter::default());
    value
        .serialize(&mut serializer)
        .expect("serializing a JSON value into a Vec is infallible");
    String::from_utf8(buffer).expect("serde_json output is valid UTF-8")
}

/// Borrow JSON values before numeric conversion: Python preserves unbounded
/// integers, while decimal/exponent forms still use its ordinary float formatting.
pub(crate) fn normalized_json(
    arguments: &str,
    item_sep: &str,
    key_sep: &str,
) -> serde_json::Result<String> {
    let value: &RawValue = serde_json::from_str(arguments)?;
    let mut out = String::with_capacity(arguments.len());
    write_argument_json(value, &mut out, item_sep, key_sep, 128)?;
    Ok(out)
}

fn write_argument_json(
    value: &RawValue,
    out: &mut String,
    item_sep: &str,
    key_sep: &str,
    remaining_depth: usize,
) -> serde_json::Result<()> {
    let raw = value.get();
    // RawValue can borrow arbitrarily nested input; retain serde_json::Value's
    // default depth bound before recursively formatting it.
    if remaining_depth <= 1 && raw.starts_with(['{', '[']) {
        return Err(<serde_json::Error as serde::de::Error>::custom(
            "recursion limit exceeded",
        ));
    }
    match raw.as_bytes()[0] {
        b'{' => {
            let object: ArgumentObject<'_> = serde_json::from_str(raw)?;
            out.push('{');
            for (index, (key, value)) in object.0.into_iter().enumerate() {
                if index > 0 {
                    out.push_str(item_sep);
                }
                out.push_str(&serde_json::to_string(&key)?);
                out.push_str(key_sep);
                write_argument_json(value, out, item_sep, key_sep, remaining_depth - 1)?;
            }
            out.push('}');
        }
        b'[' => {
            let values: Vec<&RawValue> = serde_json::from_str(raw)?;
            out.push('[');
            for (index, value) in values.into_iter().enumerate() {
                if index > 0 {
                    out.push_str(item_sep);
                }
                write_argument_json(value, out, item_sep, key_sep, remaining_depth - 1)?;
            }
            out.push(']');
        }
        b'-' | b'0'..=b'9' if !raw.contains(['.', 'e', 'E']) => {
            out.push_str(if raw == "-0" { "0" } else { raw });
        }
        b'-' | b'0'..=b'9' => {
            // RawValue checked JSON syntax; round decimals like Python without
            // relying on serde_json's optional float_roundtrip feature.
            let number: f64 = raw
                .parse()
                .map_err(<serde_json::Error as serde::de::Error>::custom)?;
            if !number.is_finite() {
                // Keep serde_json's existing overflow category and location.
                serde_json::from_str::<f64>(raw)?;
                return Err(<serde_json::Error as serde::de::Error>::custom(
                    "number out of range",
                ));
            }
            out.push_str(&python_float_repr(number));
        }
        _ => {
            let value: serde_json::Value = serde_json::from_str(raw)?;
            out.push_str(&serde_json::to_string(&value)?);
        }
    }
    Ok(())
}

/// A Python dict keeps a duplicate key's first position and last value.
struct ArgumentObject<'a>(Vec<(String, &'a RawValue)>);

impl<'de> Deserialize<'de> for ArgumentObject<'de> {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct ObjectVisitor;

        impl<'de> Visitor<'de> for ObjectVisitor {
            type Value = ArgumentObject<'de>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON object")
            }

            fn visit_map<M>(self, mut map: M) -> std::result::Result<Self::Value, M::Error>
            where
                M: MapAccess<'de>,
            {
                let mut fields: Vec<(String, &'de RawValue)> = Vec::new();
                let mut positions: HashMap<String, usize> = HashMap::new();
                while let Some((key, value)) = map.next_entry::<String, &'de RawValue>()? {
                    if let Some(&index) = positions.get(&key) {
                        fields[index].1 = value;
                    } else {
                        positions.insert(key.clone(), fields.len());
                        fields.push((key, value));
                    }
                }
                Ok(ArgumentObject(fields))
            }
        }

        deserializer.deserialize_map(ObjectVisitor)
    }
}

/// Python's `str.isspace` for one character: Rust's `char::is_whitespace` plus
/// U+001C..U+001F, which Python also counts as whitespace.
pub(crate) fn is_python_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Python's `str.split()` with no separator: whitespace runs separate the words,
/// and after `maxsplit` splits the rest is one word, its trailing whitespace kept.
pub(crate) fn python_split_whitespace(s: &str, maxsplit: Option<usize>) -> Vec<&str> {
    let mut words = Vec::new();
    let mut rest = s;
    loop {
        rest = rest.trim_start_matches(is_python_space);
        if rest.is_empty() {
            return words;
        }
        if maxsplit == Some(words.len()) {
            words.push(rest);
            return words;
        }
        let end = rest.find(is_python_space).unwrap_or(rest.len());
        words.push(&rest[..end]);
        rest = &rest[end..];
    }
}

/// Python's `str.splitlines`: `\r\n` and each of `\n \r \v \f \x1c \x1d \x1e \x85
/// U+2028 U+2029` end a line, kept with `keepends`.
pub(crate) fn python_splitlines(s: &str, keepends: bool) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0;
    let mut chars = s.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        if !matches!(
            c,
            '\n' | '\r'
                | '\u{b}'
                | '\u{c}'
                | '\u{1c}'
                | '\u{1d}'
                | '\u{1e}'
                | '\u{85}'
                | '\u{2028}'
                | '\u{2029}'
        ) {
            continue;
        }
        let mut end = i + c.len_utf8();
        if c == '\r' && chars.next_if(|&(_, next)| next == '\n').is_some() {
            end += 1;
        }
        lines.push(&s[start..if keepends { end } else { i }]);
        start = end;
    }
    if start < s.len() {
        lines.push(&s[start..]);
    }
    lines
}

/// Python's `repr` of a string: single quotes unless only `'` occurs, `\\`, the quote
/// and `\t \n \r` escaped, and other unprintable characters as `\xNN`, `\uNNNN` or
/// `\UNNNNNNNN`. Unprintable is CPython's `Py_UNICODE_ISPRINTABLE`: every `Other`
/// (Cc, Cf, Cs, Co, Cn) and `Separator` (Zs, Zl, Zp) general category except space.
pub(crate) fn python_str_repr(s: &str, out: &mut String) {
    let quote = ['\'', '"'][usize::from(s.contains('\'') && !s.contains('"'))];
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c if c == quote => out.extend(['\\', c]),
            c if !is_python_printable(c) => {
                let code = u32::from(c);
                out.push_str(&match code {
                    ..0x100 => format!("\\x{code:02x}"),
                    0x100..0x10000 => format!("\\u{code:04x}"),
                    _ => format!("\\U{code:08x}"),
                });
            }
            c => out.push(c),
        }
    }
    out.push(quote);
}

/// CPython's `Py_UNICODE_ISPRINTABLE`: false for the `Other` and `Separator` general
/// categories (control, format, surrogate, private-use, unassigned, and space, line
/// and paragraph separators), except U+0020.
fn is_python_printable(c: char) -> bool {
    c == ' '
        || !matches!(
            c.general_category_group(),
            GeneralCategoryGroup::Other | GeneralCategoryGroup::Separator
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Expected spellings are CPython's `repr`: unassigned (U+0378), format (U+08E2,
    /// U+00AD), private-use and separator characters escape; printable non-ASCII stays.
    #[test]
    fn str_repr_escapes_python_nonprintable() {
        for (input, expected) in [
            ("\u{378}", r"'\u0378'"),
            ("\u{8e2}", r"'\u08e2'"),
            ("\u{ad}\u{a0}\u{85}\u{7f}", r"'\xad\xa0\x85\x7f'"),
            ("\u{2028}\u{3000}\u{e000}", r"'\u2028\u3000\ue000'"),
            ("\u{e0001}\u{10ffff}", r"'\U000e0001\U0010ffff'"),
            ("a b\u{e9}\u{4e2d}\u{1f600}", "'a b\u{e9}\u{4e2d}\u{1f600}'"),
        ] {
            let mut out = String::new();
            python_str_repr(input, &mut out);
            assert_eq!(out, expected, "{input:?}");
        }
    }

    #[test]
    fn template_boundaries_keep_numbers_numeric() {
        let json = serde_json::json!({"values": [1, 1e-7, 1e15, -0.0]});
        let template = template_value(&json);
        let values = template.get_attr("values").unwrap();
        for value in values.try_iter().unwrap() {
            assert!(value.is_number());
        }
        assert_eq!(template_json(template).unwrap(), json);
        let externally_serialized = minijinja::Value::from_serialize(&json);
        assert_eq!(template_json(externally_serialized).unwrap(), json);
    }

    #[test]
    fn normalized_json_rounds_raw_decimals_like_python() {
        // CPython 3.12 json.loads/json.dumps: decimal forms become binary64,
        // while the sibling integer retains all of its original digits.
        for (raw, expected) in [
            ("9007199254740993.0", "9007199254740992.0"),
            ("-9007199254740993.0", "-9007199254740992.0"),
            ("9007199254740993e0", "9007199254740992.0"),
            ("-9007199254740993e0", "-9007199254740992.0"),
            ("-0.0", "-0.0"),
            ("-0e0", "-0.0"),
            ("1e-400", "0.0"),
            ("-1e-400", "-0.0"),
            ("2.4703282292062327e-324", "0.0"),
            ("2.4703282292062328e-324", "5e-324"),
            ("1.7976931348623157e308", "1.7976931348623157e+308"),
        ] {
            let input = format!(r#"{{"number":{raw},"integer":18446744073709551617}}"#);
            for (item_sep, key_sep) in [(",", ":"), (", ", ": ")] {
                let expected = format!(
                    r#"{{"number"{key_sep}{expected}{item_sep}"integer"{key_sep}18446744073709551617}}"#
                );
                assert_eq!(
                    normalized_json(&input, item_sep, key_sep).unwrap(),
                    expected,
                    "{raw} with separators {item_sep:?}, {key_sep:?}"
                );
            }
        }
    }

    #[test]
    fn normalized_json_retains_overflow_errors_and_json_validation() {
        for raw in ["1e400", "-1e400", "1.7976931348623159e308"] {
            let expected = serde_json::from_str::<f64>(raw).unwrap_err();
            for (item_sep, key_sep) in [(",", ":"), (", ", ": ")] {
                let actual = normalized_json(raw, item_sep, key_sep).unwrap_err();
                assert_eq!(actual.classify(), expected.classify(), "{raw}");
                assert_eq!(actual.to_string(), expected.to_string(), "{raw}");
            }
        }
        for raw in ["NaN", "Infinity", "01", "+1", "1e", "1.0 trailing", "-.5"] {
            assert!(normalized_json(raw, ",", ":").is_err(), "{raw}");
        }
    }

    #[test]
    fn number_spelling_preserves_exact_digits() {
        for (input, expected) in [
            ("1e-7", "1e-07"),
            ("1e15", "1000000000000000.0"),
            ("1E-6", "1e-06"),
            ("-0.0", "-0.0"),
            ("9007199254740993", "9007199254740993"),
            ("9007199254740993.25", "9007199254740993.25"),
            ("1e-400", "1e-400"),
            ("1e99999999999999999999", "1e99999999999999999999"),
        ] {
            let mut compact = Vec::new();
            PyJsonFormatter::default()
                .write_number_str(&mut compact, input)
                .unwrap();
            let mut indented = Vec::new();
            PyJsonFormatter::new(",", ": ", Some("  "), false)
                .write_number_str(&mut indented, input)
                .unwrap();
            assert_eq!(String::from_utf8(compact).unwrap(), expected);
            assert_eq!(String::from_utf8(indented).unwrap(), expected);
        }
    }

    #[test]
    fn floats_match_python_repr() {
        for (value, python) in [
            (0.000001, "1e-06"),
            (0.0001, "0.0001"),
            (0.00001234, "1.234e-05"),
            (1e16, "1e+16"),
            (1e15, "1000000000000000.0"),
            (1.5e-7, "1.5e-07"),
            (2.5, "2.5"),
            (100.0, "100.0"),
            (0.1, "0.1"),
            (-0.0, "-0.0"),
            (0.0, "0.0"),
            (-123.456, "-123.456"),
            (1.7976931348623157e308, "1.7976931348623157e+308"),
            (5e-324, "5e-324"),
            // Exactly halfway between two shortest candidates.
            (1e15 + 0.25, "1000000000000000.2"),
            (1e14 + 0.125, "100000000000000.12"),
            (f64::NAN, "nan"),
            (f64::INFINITY, "inf"),
            (f64::NEG_INFINITY, "-inf"),
        ] {
            assert_eq!(python_float_repr(value), python, "{value:?}");
        }
    }

    /// Expected values from CPython 3.12's `str.split()`, `str.splitlines()` and `str.isspace()`.
    #[test]
    fn whitespace_matches_python() {
        let all_breaks = "a\rb\r\nc\u{b}d\u{c}e\u{1c}f\u{1d}g\u{1e}h\u{85}i\u{2028}j\u{2029}k\nl\n";
        let split: &[(&str, Option<usize>, &[&str])] = &[
            ("\u{1c} answer \u{1f}", None, &["answer"]),
            ("  a  b \u{1c} c\u{1d}", None, &["a", "b", "c"]),
            ("  a  b \u{1c} c\u{1d}", Some(1), &["a", "b \u{1c} c\u{1d}"]),
            ("  lead and trail  ", Some(1), &["lead", "and trail  "]),
            ("  lead and trail  ", Some(0), &["lead and trail  "]),
            ("\u{85}\u{2028}x\u{2029}\u{3000}", None, &["x"]),
            ("\u{1c}\u{1d}\u{1e}\u{1f}", None, &[]),
            ("", None, &[]),
        ];
        for &(s, maxsplit, words) in split {
            assert_eq!(
                python_split_whitespace(s, maxsplit),
                words,
                "{s:?} {maxsplit:?}"
            );
        }
        let splitlines: &[(&str, &[&str], &[&str])] = &[
            (
                all_breaks,
                &["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l"],
                &[
                    "a\r",
                    "b\r\n",
                    "c\u{b}",
                    "d\u{c}",
                    "e\u{1c}",
                    "f\u{1d}",
                    "g\u{1e}",
                    "h\u{85}",
                    "i\u{2028}",
                    "j\u{2029}",
                    "k\n",
                    "l\n",
                ],
            ),
            (
                "\u{1c} answer \u{1f}",
                &["", " answer \u{1f}"],
                &["\u{1c}", " answer \u{1f}"],
            ),
            ("plain text", &["plain text"], &["plain text"]),
            ("", &[], &[]),
        ];
        for &(s, lines, kept) in splitlines {
            assert_eq!(python_splitlines(s, false), lines, "{s:?}");
            assert_eq!(python_splitlines(s, true), kept, "{s:?}");
        }
        assert!("\u{1c}\u{1d}\u{1e}\u{1f}".chars().all(is_python_space));
        assert!(!"\u{200b}".chars().all(is_python_space));
    }

    #[test]
    fn try_template_value_preserves_integers_and_rejects_out_of_range() {
        let boundaries = serde_json::json!([i64::MIN, i64::MAX, u64::MAX, -0.0, 1.5, 1e-7]);
        let converted = try_template_value(&boundaries).unwrap();
        let items: Vec<_> = converted.try_iter().unwrap().collect();
        assert!(items[0].is_integer());
        assert_eq!(items[0].to_string(), i64::MIN.to_string());
        assert!(items[1].is_integer());
        assert_eq!(items[1].to_string(), i64::MAX.to_string());
        assert!(items[2].is_integer());
        assert_eq!(items[2].to_string(), u64::MAX.to_string());
        assert!(!items[3].is_integer());
        assert_eq!(template_json(converted).unwrap(), boundaries);

        for repr in [
            "340282366920938463463374607431768211456",
            "-170141183460469231731687303715884105729",
        ] {
            let err = parse_json_number_repr(repr).unwrap_err();
            assert!(err.contains(repr), "unexpected error: {err}");
        }
        for repr in ["1e400", "-1e400"] {
            let err = parse_json_number_repr(repr).unwrap_err();
            assert!(
                err.contains("finite f64") && err.contains(repr),
                "unexpected error: {err}"
            );
        }
        for (repr, expected) in [("1.5", 1.5_f64), ("-0.0", -0.0_f64), ("1e20", 1e20_f64)] {
            let val = parse_json_number_repr(repr).unwrap();
            assert!(!val.is_integer());
            assert_eq!(
                f64::try_from(val).unwrap().to_bits(),
                expected.to_bits(),
                "{repr}"
            );
        }

        // Exercised when serde_json/arbitrary_precision is active (e.g. via
        // `dynamo-parsers-v2/arbitrary-precision` feature unification).
        if serde_json::Number::from_i128(i128::MAX).is_some() {
            let exact_cases = [
                "18446744073709551617",
                "-170141183460469231731687303715884105728",
                "170141183460469231731687303715884105727",
                "340282366920938463463374607431768211455",
            ];
            for repr in exact_cases {
                let parsed: serde_json::Value = serde_json::from_str(repr).unwrap();
                let converted = try_template_value(&parsed).unwrap();
                assert!(converted.is_integer(), "{repr}");
                assert_eq!(converted.to_string(), repr);
                assert_eq!(template_json(converted).unwrap().to_string(), repr);
            }

            for repr in [
                "340282366920938463463374607431768211456",
                "-170141183460469231731687303715884105729",
            ] {
                let parsed: serde_json::Value =
                    serde_json::from_str(&format!(r#"{{"nested": [{repr}]}}"#)).unwrap();
                let err = try_template_value(&parsed).unwrap_err();
                assert!(err.contains(repr), "unexpected error: {err}");
            }

            for repr in ["1e400", "-1e400"] {
                let parsed: serde_json::Value =
                    serde_json::from_str(&format!(r#"{{"nested": [{repr}]}}"#)).unwrap();
                let err = try_template_value(&parsed).unwrap_err();
                assert!(err.contains("finite f64"), "unexpected error: {err}");
            }
        }
    }

    #[test]
    fn parse_template_json_str_preserves_128_bit_integers_without_arbitrary_precision() {
        let parsed = parse_template_json_str(
            r#"  {"z": 18446744073709551617, "max": 340282366920938463463374607431768211455, "min": -170141183460469231731687303715884105728, "neg_zero": -0, "float_neg_zero": -0.0, "flags": [true, false, null, {}, []], "text": "a\"b\n\u00e9\ud83d\ude00", "z": 18446744073709551618}  "#,
        )
        .unwrap();
        let keys: Vec<_> = parsed
            .try_iter()
            .unwrap()
            .map(|key| key.to_string())
            .collect();
        assert_eq!(
            keys,
            [
                "z",
                "max",
                "min",
                "neg_zero",
                "float_neg_zero",
                "flags",
                "text"
            ]
        );
        let z = parsed.get_attr("z").unwrap();
        assert!(z.is_integer());
        assert_eq!(z.to_string(), "18446744073709551618");
        let max = parsed.get_attr("max").unwrap();
        assert!(max.is_integer());
        assert_eq!(max.to_string(), "340282366920938463463374607431768211455");
        let min = parsed.get_attr("min").unwrap();
        assert!(min.is_integer());
        assert_eq!(min.to_string(), "-170141183460469231731687303715884105728");
        let neg_zero = parsed.get_attr("neg_zero").unwrap();
        assert!(neg_zero.is_integer());
        assert_eq!(neg_zero.to_string(), "0");
        let float_neg_zero = parsed.get_attr("float_neg_zero").unwrap();
        assert!(!float_neg_zero.is_integer());
        assert_eq!(
            f64::try_from(float_neg_zero).unwrap().to_bits(),
            (-0.0_f64).to_bits()
        );
        let flags: Vec<_> = parsed
            .get_attr("flags")
            .unwrap()
            .try_iter()
            .unwrap()
            .collect();
        assert_eq!(flags.len(), 5);
        assert_eq!(flags[0], minijinja::Value::from(true));
        assert_eq!(flags[1], minijinja::Value::from(false));
        assert!(flags[2].is_none());
        assert_eq!(flags[3].len(), Some(0));
        assert_eq!(flags[4].len(), Some(0));
        assert_eq!(
            parsed.get_attr("text").unwrap().as_str(),
            Some("a\"b\n\u{e9}\u{1f600}")
        );

        for (ok_depth, err_depth) in [
            (
                format!("{}1{}", "[".repeat(127), "]".repeat(127)),
                format!("{}1{}", "[".repeat(128), "]".repeat(128)),
            ),
            (
                format!(r#"{}1{}"#, r#"{"a":"#.repeat(127), "}".repeat(127)),
                format!(r#"{}1{}"#, r#"{"a":"#.repeat(128), "}".repeat(128)),
            ),
            (
                format!(
                    r#"{}1{}"#,
                    r#"[{"a":"#.repeat(63) + "[",
                    "]".to_owned() + &"}]".repeat(63)
                ),
                format!(r#"{}1{}"#, r#"[{"a":"#.repeat(64), "}]".repeat(64)),
            ),
        ] {
            assert!(parse_template_json_str(&ok_depth).is_ok());
            assert!(serde_json::from_str::<serde_json::Value>(&ok_depth).is_ok());
            let depth_err = parse_template_json_str(&err_depth).unwrap_err();
            assert_eq!(depth_err.kind(), minijinja::ErrorKind::InvalidOperation);
            assert!(
                depth_err
                    .detail()
                    .is_some_and(|detail| detail.contains("recursion limit exceeded")),
                "unexpected error: {depth_err:?}"
            );
            assert!(serde_json::from_str::<serde_json::Value>(&err_depth).is_err());
        }

        // Duplicate keys resolve first-position / last-value before range checks,
        // including escaped duplicate keys and shadowed non-finite floats, while
        // malformed JSON syntax in shadowed values is still rejected.
        for (input, expected_keys, expected_id) in [
            (
                r#"{"id": 340282366920938463463374607431768211456, "keep": 1, "id": 7}"#,
                vec!["id", "keep"],
                "7",
            ),
            (
                r#"{"id": 1e400, "keep": 1, "id": 7}"#,
                vec!["id", "keep"],
                "7",
            ),
            (
                r#"{"id": {"nested": [340282366920938463463374607431768211456]}, "id": 7}"#,
                vec!["id"],
                "7",
            ),
            (
                r#"{"\u0069d": 340282366920938463463374607431768211456, "id": 7}"#,
                vec!["id"],
                "7",
            ),
        ] {
            let parsed = parse_template_json_str(input).unwrap();
            let keys: Vec<_> = parsed
                .try_iter()
                .unwrap()
                .map(|key| key.to_string())
                .collect();
            assert_eq!(keys, expected_keys, "{input}");
            assert_eq!(parsed.get_attr("id").unwrap().to_string(), expected_id);
        }

        // Differential parity against serde_json across escaped strings, scientific
        // floats, and escaped duplicate keys.
        for valid in [
            r#""\\""#,
            r#""a\"b\\c\/d\b\f\n\r\t""#,
            r#"{"a\"b": 1, "a\u0022b": 2}"#,
            r#"[0e0, -0e0, 1E+0, 1e00, 1e-400, -1e-400]"#,
            &format!(
                r#"{}"{}"{}"#,
                r#"{"nested":"#.repeat(64),
                "x".repeat(4096),
                "}".repeat(64)
            ),
        ] {
            let ours = parse_template_json_str(valid).unwrap();
            let oracle: serde_json::Value = serde_json::from_str(valid).unwrap();
            let ours_bytes =
                serialize_template_json(&ours, false, PyJsonFormatter::default()).unwrap();
            let oracle_val = try_template_value(&oracle).unwrap();
            let oracle_bytes =
                serialize_template_json(&oracle_val, false, PyJsonFormatter::default()).unwrap();
            assert_eq!(ours_bytes, oracle_bytes, "{valid}");
        }

        // Deterministic premature-EOF sweep against serde_json across every UTF-8 boundary.
        let sample = concat!(
            r#"{"k": [true, false, null, "a\"b\n\u00e9\ud83d\ude00", "#,
            r#"18446744073709551617, -0.0, 1e-7], "nested": {"x": "😀"}}"#
        );
        for (idx, _) in sample.char_indices() {
            let prefix = &sample[..idx];
            assert!(
                serde_json::from_str::<serde_json::Value>(prefix).is_err(),
                "expected serde_json to reject prefix {prefix:?}"
            );
            let err = parse_template_json_str(prefix).unwrap_err();
            assert_eq!(err.kind(), minijinja::ErrorKind::InvalidOperation);
            assert_eq!(err.detail(), Some("cannot parse JSON"));
            assert!(std::error::Error::source(&err).is_some());
        }

        // Shadowed depth-128 container must still reject on syntax/depth pass.
        let shadowed_deep = format!(
            r#"{{"a": {}1{}, "a": 1}}"#,
            "[".repeat(127),
            "]".repeat(127)
        );
        let shadowed_deep_err = parse_template_json_str(&shadowed_deep).unwrap_err();
        assert!(
            shadowed_deep_err
                .detail()
                .is_some_and(|detail| detail.contains("recursion limit exceeded")),
            "unexpected error: {shadowed_deep_err:?}"
        );

        for invalid in [
            "",
            "   ",
            "{not json",
            "-",
            "+1",
            "01",
            "-01",
            ".5",
            "1.",
            "1e",
            "1e+",
            "NaN",
            "Infinity",
            "[1,]",
            r#"{"a": 1,}"#,
            "1 trailing",
            "true1",
            "\"raw\nnewline\"",
            "\"raw\ttab\"",
            "\"raw\x00nul\"",
            "\"raw\x1fus\"",
            "\"unterminated\\",
            "\"\\é\"",
            "\"\\😀\"",
            "\"\\é",
            "\"\\\n\"",
            r#""\a""#,
            r#""\x00""#,
            r#""\u123""#,
            r#""\u123G""#,
            r#""\uDC00""#,
            r#"{"a": "\uD800", "a": "ok"}"#,
            r#"{"a": 01, "a": 1}"#,
        ] {
            let oracle_err = serde_json::from_str::<serde_json::Value>(invalid)
                .expect_err(&format!("expected serde_json to reject {invalid:?}"));
            let err = parse_template_json_str(invalid).unwrap_err();
            assert_eq!(
                err.kind(),
                minijinja::ErrorKind::InvalidOperation,
                "{invalid:?}"
            );
            assert_eq!(err.detail(), Some("cannot parse JSON"), "{invalid:?}");
            assert_eq!(
                std::error::Error::source(&err).map(ToString::to_string),
                Some(oracle_err.to_string()),
                "diagnostic mismatch for {invalid:?}"
            );
        }
    }

    #[test]
    fn serialize_template_json_formats_values_and_preserves_sentinel_maps() {
        let json = serde_json::json!({"b": [1e-7, 1e16], "a": 1e16, "s": "café"});
        let value = try_template_value(&json).unwrap();
        let bytes = serialize_template_json(&value, true, PyJsonFormatter::default()).unwrap();
        assert_eq!(
            String::from_utf8(bytes).unwrap(),
            r#"{"a": 1e+16, "b": [1e-07, 1e+16], "s": "café"}"#
        );
        let indented = serialize_template_json(
            &value,
            true,
            PyJsonFormatter::new(",", ": ", Some("  "), true),
        )
        .unwrap();
        assert_eq!(
            String::from_utf8(indented).unwrap(),
            "{\n  \"a\": 1e+16,\n  \"b\": [\n    1e-07,\n    1e+16\n  ],\n  \"s\": \"caf\\u00e9\"\n}"
        );

        // Non-finite float keys must be rejected cleanly.
        for bad_float in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let map: minijinja::Value =
                [(minijinja::Value::from(bad_float), minijinja::Value::from(1))]
                    .into_iter()
                    .collect();
            let err = serialize_template_json(&map, false, PyJsonFormatter::default()).unwrap_err();
            assert!(
                err.to_string().contains("float key must be finite"),
                "unexpected error for {bad_float}: {err}"
            );
        }

        // Plain custom objects as map keys serialize via Object::render, matching minijinja::Value.
        #[derive(Debug)]
        struct PlainKey;
        impl minijinja::value::Object for PlainKey {
            fn repr(self: &std::sync::Arc<Self>) -> minijinja::value::ObjectRepr {
                minijinja::value::ObjectRepr::Plain
            }

            fn render(
                self: &std::sync::Arc<Self>,
                f: &mut std::fmt::Formatter<'_>,
            ) -> std::fmt::Result {
                f.write_str("plain_k")
            }
        }
        let plain_map: minijinja::Value = [(
            minijinja::Value::from_object(PlainKey),
            minijinja::Value::from(1),
        )]
        .into_iter()
        .collect();
        let plain_out =
            serialize_template_json(&plain_map, false, PyJsonFormatter::default()).unwrap();
        assert_eq!(String::from_utf8(plain_out).unwrap(), r#"{"plain_k": 1}"#);

        const PRIVATE_NUMBER_KEY: &str = "$serde_json::private::Number";

        // Bytes keys still fail as non-string keys, and bytes values serialize as JSON arrays.
        let bytes_key: minijinja::Value = [(
            minijinja::Value::from_bytes(PRIVATE_NUMBER_KEY.as_bytes().to_vec()),
            minijinja::Value::from("1"),
        )]
        .into_iter()
        .collect();
        assert!(serialize_template_json(&bytes_key, false, PyJsonFormatter::default()).is_err());

        let bytes_val: minijinja::Value = [(
            minijinja::Value::from(PRIVATE_NUMBER_KEY),
            minijinja::Value::from_bytes(b"1".to_vec()),
        )]
        .into_iter()
        .collect();
        let bytes_val_out =
            serialize_template_json(&bytes_val, false, PyJsonFormatter::default()).unwrap();
        assert_eq!(
            String::from_utf8(bytes_val_out).unwrap(),
            r#"{"$serde_json::private::Number": [49]}"#
        );

        // Surviving caller-owned maps whose key matches serde_json's private Number token must
        // serialize verbatim as objects in both default and arbitrary_precision builds.
        for (raw, expected) in [
            ("42", r#"{"$serde_json::private::Number": "42"}"#),
            ("bad", r#"{"$serde_json::private::Number": "bad"}"#),
            (" 42 ", r#"{"$serde_json::private::Number": " 42 "}"#),
            (
                r#"{"$serde_json::private::Number": "42"}"#,
                r#"{"$serde_json::private::Number": "{\"$serde_json::private::Number\": \"42\"}"}"#,
            ),
        ] {
            let map: minijinja::Value = [(
                minijinja::Value::from(PRIVATE_NUMBER_KEY),
                minijinja::Value::from(raw),
            )]
            .into_iter()
            .collect();
            let out = serialize_template_json(&map, false, PyJsonFormatter::default()).unwrap();
            assert_eq!(String::from_utf8(out).unwrap(), expected);
        }
    }
}
