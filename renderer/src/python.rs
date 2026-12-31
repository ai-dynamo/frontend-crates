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

/// MiniJinja doesn't understand serde_json's arbitrary-precision Number struct.
/// Construct its native numeric values explicitly, preserving exact integers in
/// MiniJinja's `i128..=u128` range and rejecting out-of-range integers or
/// non-finite floats instead of silently rounding to `f64` or `null`.
pub(crate) fn try_template_value(value: &serde_json::Value) -> Result<minijinja::Value, String> {
    convert_template_value(value, &try_template_number)
}

/// Infallible variant for existing OAI callers (such as `may_be_fix_tool_schema`
/// and `fromjson`), retaining the Python float behavior of the template engine
/// rather than exposing private Number fields.
pub(crate) fn template_value(value: &serde_json::Value) -> minijinja::Value {
    let Ok(value) = convert_template_value(value, &|number| {
        Ok::<_, std::convert::Infallible>(if let Some(value) = number.as_i64() {
            minijinja::Value::from(value)
        } else if let Some(value) = number.as_u64() {
            minijinja::Value::from(value)
        } else {
            minijinja::Value::from(
                number
                    .to_string()
                    .parse::<f64>()
                    .expect("valid JSON number"),
            )
        })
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
        Value::String(value) => Ok(minijinja::Value::from(value.as_str())),
        Value::Number(value) => convert_number(value),
        Value::Array(values) => values
            .iter()
            .map(|item| convert_template_value(item, convert_number))
            .collect(),
        Value::Object(values) => values
            .iter()
            .map(|(key, item)| Ok((key.as_str(), convert_template_value(item, convert_number)?)))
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
        parse_finite_float_or_reject_number(&value.to_string())
    }
}

fn parse_finite_float_or_reject_number(repr: &str) -> Result<minijinja::Value, String> {
    if !repr.contains(['.', 'e', 'E']) {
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
    fn parse_finite_float_or_reject_number_bounds() {
        for (repr, needle) in [
            ("340282366920938463463374607431768211456", "i128..=u128"),
            ("-170141183460469231731687303715884105729", "i128..=u128"),
            ("1e400", "finite f64"),
            ("-1e400", "finite f64"),
        ] {
            let err = parse_finite_float_or_reject_number(repr).unwrap_err();
            assert!(
                err.contains(needle) && err.contains(repr),
                "unexpected error for {repr}: {err}"
            );
        }
        let neg_zero = parse_finite_float_or_reject_number("-0.0").unwrap();
        assert!(!neg_zero.is_integer());
        assert_eq!(
            f64::try_from(neg_zero).unwrap().to_bits(),
            (-0.0_f64).to_bits()
        );
    }
}
