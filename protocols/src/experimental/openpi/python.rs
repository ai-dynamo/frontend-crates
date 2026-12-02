// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The CPython 3.12 builtins the reference applies to request fields:
//! `int()`, `float()`, `str()` of a float, and `repr()` of `bytes`.

/// CPython's default `sys.int_max_str_digits`.
const MAX_INT_DIGITS: usize = 4300;

/// First code point of every run of ten decimal digits (general category Nd)
/// in Unicode 15.0, the version CPython 3.12 ships. `int()` and `float()`
/// accept any of them.
const DECIMAL_ZEROS: [u32; 68] = [
    0x30, 0x660, 0x6F0, 0x7C0, 0x966, 0x9E6, 0xA66, 0xAE6, 0xB66, 0xBE6, 0xC66, 0xCE6, 0xD66,
    0xDE6, 0xE50, 0xED0, 0xF20, 0x1040, 0x1090, 0x17E0, 0x1810, 0x1946, 0x19D0, 0x1A80, 0x1A90,
    0x1B50, 0x1BB0, 0x1C40, 0x1C50, 0xA620, 0xA8D0, 0xA900, 0xA9D0, 0xA9F0, 0xAA50, 0xABF0, 0xFF10,
    0x104A0, 0x10D30, 0x11066, 0x110F0, 0x11136, 0x111D0, 0x112F0, 0x11450, 0x114D0, 0x11650,
    0x116C0, 0x11730, 0x118E0, 0x11950, 0x11C50, 0x11D50, 0x11DA0, 0x11F50, 0x16A60, 0x16AC0,
    0x16B50, 0x1D7CE, 0x1D7D8, 0x1D7E2, 0x1D7EC, 0x1D7F6, 0x1E140, 0x1E2F0, 0x1E4F0, 0x1E950,
    0x1FBF0,
];

fn decimal_digit(c: char) -> Option<u8> {
    let code = c as u32;
    let index = DECIMAL_ZEROS
        .partition_point(|zero| *zero <= code)
        .checked_sub(1)?;
    let offset = code - DECIMAL_ZEROS[index];
    (offset < 10).then(|| b'0' + offset as u8)
}

fn is_ascii_space(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

/// What CPython does to a `str` before parsing a number out of it: decimal
/// digits of any script become ASCII digits and Unicode whitespace becomes a
/// space. Any other non-ASCII character makes the parse fail.
fn ascii_number_text(text: &str) -> Option<Vec<u8>> {
    text.chars()
        .map(|c| {
            if c.is_ascii() {
                Some(c as u8)
            } else if let Some(digit) = decimal_digit(c) {
                Some(digit)
            } else if c.is_whitespace() {
                Some(b' ')
            } else {
                None
            }
        })
        .collect()
}

fn trim_ascii_space(mut text: &[u8]) -> &[u8] {
    while let [first, rest @ ..] = text {
        if !is_ascii_space(*first) {
            break;
        }
        text = rest;
    }
    while let [rest @ .., last] = text {
        if !is_ascii_space(*last) {
            break;
        }
        text = rest;
    }
    text
}

/// An arbitrary-precision integer as Python prints it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct BigInt {
    pub(super) negative: bool,
    /// Decimal digits without leading zeros; `"0"` for zero.
    pub(super) digits: String,
}

impl BigInt {
    fn from_digits(negative: bool, digits: &[u8]) -> Self {
        let first = digits.iter().position(|d| *d != b'0');
        let digits = match first {
            Some(first) => String::from_utf8_lossy(&digits[first..]).into_owned(),
            None => "0".to_owned(),
        };
        Self {
            negative: negative && digits != "0",
            digits,
        }
    }

    pub(super) fn from_i64(value: i64) -> Self {
        Self {
            negative: value < 0,
            digits: value.unsigned_abs().to_string(),
        }
    }

    pub(super) fn from_u64(value: u64) -> Self {
        Self {
            negative: false,
            digits: value.to_string(),
        }
    }

    pub(super) fn to_i64(&self) -> Option<i64> {
        let magnitude: u64 = self.digits.parse().ok()?;
        if self.negative {
            0i64.checked_sub_unsigned(magnitude)
        } else {
            i64::try_from(magnitude).ok()
        }
    }
}

/// `int(text)` for the ASCII form of a number: optional sign, then digits
/// with single underscores between them, and at most 4300 digits.
fn int_from_ascii(text: &[u8]) -> Option<BigInt> {
    let text = trim_ascii_space(text);
    let (negative, body) = match text {
        [b'-', rest @ ..] => (true, rest),
        [b'+', rest @ ..] => (false, rest),
        _ => (false, text),
    };
    let mut digits = Vec::with_capacity(body.len());
    let mut previous_was_digit = false;
    for byte in body {
        match byte {
            b'0'..=b'9' => {
                digits.push(*byte);
                previous_was_digit = true;
            }
            b'_' if previous_was_digit => previous_was_digit = false,
            _ => return None,
        }
    }
    if !previous_was_digit || digits.len() > MAX_INT_DIGITS {
        return None;
    }
    Some(BigInt::from_digits(negative, &digits))
}

/// `int(str)`.
pub(super) fn int_from_str(text: &str) -> Option<BigInt> {
    int_from_ascii(&ascii_number_text(text)?)
}

/// `int(bytes)`: ASCII only.
pub(super) fn int_from_bytes(text: &[u8]) -> Option<BigInt> {
    if !text.is_ascii() {
        return None;
    }
    int_from_ascii(text)
}

/// `int(float)`: truncation toward zero, exact at any magnitude.
pub(super) fn int_from_float(value: f64) -> Option<BigInt> {
    if !value.is_finite() {
        return None;
    }
    let truncated = value.trunc();
    if truncated.abs() < 9.0e15 {
        return Some(BigInt::from_i64(truncated as i64));
    }
    // mantissa * 2^exponent, with the exponent positive at this magnitude.
    let bits = truncated.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32 - 1075;
    let mantissa = (bits & ((1u64 << 52) - 1)) | (1u64 << 52);
    // Little-endian base-1e9 limbs.
    let mut limbs = vec![
        (mantissa % 1_000_000_000) as u32,
        (mantissa / 1_000_000_000) as u32,
    ];
    for _ in 0..exponent {
        let mut carry = 0u32;
        for limb in &mut limbs {
            let doubled = *limb * 2 + carry;
            *limb = doubled % 1_000_000_000;
            carry = doubled / 1_000_000_000;
        }
        if carry > 0 {
            limbs.push(carry);
        }
    }
    while limbs.len() > 1 && limbs.last() == Some(&0) {
        limbs.pop();
    }
    let mut digits = limbs.last().map(u32::to_string).unwrap_or_default();
    for limb in limbs.iter().rev().skip(1) {
        digits.push_str(&format!("{limb:09}"));
    }
    Some(BigInt {
        negative: value < 0.0,
        digits,
    })
}

/// `float(text)` on the ASCII form: underscores only between digits, then a
/// decimal literal, `inf`, `infinity` or `nan`.
fn float_from_ascii(text: &[u8]) -> Option<f64> {
    let text = trim_ascii_space(text);
    let mut cleaned = String::with_capacity(text.len());
    for (index, byte) in text.iter().enumerate() {
        match byte {
            b'_' => {
                let digit_before = index > 0 && text[index - 1].is_ascii_digit();
                let digit_after = text.get(index + 1).is_some_and(u8::is_ascii_digit);
                if !digit_before || !digit_after {
                    return None;
                }
            }
            b'0'..=b'9' | b'+' | b'-' | b'.' => cleaned.push(*byte as char),
            byte if byte.is_ascii_alphabetic() => cleaned.push(*byte as char),
            _ => return None,
        }
    }
    cleaned.parse().ok()
}

/// `float(str)`.
pub(super) fn float_from_str(text: &str) -> Option<f64> {
    float_from_ascii(&ascii_number_text(text)?)
}

/// `float(bytes)`.
pub(super) fn float_from_bytes(text: &[u8]) -> Option<f64> {
    if !text.is_ascii() {
        return None;
    }
    float_from_ascii(text)
}

/// The C `strtold` grammar NumPy uses for `longdouble` from text: no
/// surrounding whitespace, no underscores, hexadecimal floats allowed.
pub(super) fn longdouble_from_ascii(text: &[u8]) -> Option<f64> {
    let text = std::str::from_utf8(text).ok()?;
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_graphic()) || text.contains('_') {
        return None;
    }
    if let Ok(value) = text.parse::<f64>() {
        return Some(value);
    }
    hex_float(text)
}

fn hex_float(text: &str) -> Option<f64> {
    let (negative, body) = match text.as_bytes().first()? {
        b'-' => (true, &text[1..]),
        b'+' => (false, &text[1..]),
        _ => (false, text),
    };
    let body = body
        .strip_prefix("0x")
        .or_else(|| body.strip_prefix("0X"))?;
    let (mantissa, exponent) = match body.find(['p', 'P']) {
        Some(index) => (&body[..index], body[index + 1..].parse::<i32>().ok()?),
        None => (body, 0),
    };
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    if whole.is_empty() && fraction.is_empty() {
        return None;
    }
    let mut value = 0.0f64;
    for digit in whole.chars() {
        value = value * 16.0 + digit.to_digit(16)? as f64;
    }
    let mut scale = 1.0 / 16.0;
    for digit in fraction.chars() {
        value += digit.to_digit(16)? as f64 * scale;
        scale /= 16.0;
    }
    let value = value * 2f64.powi(exponent);
    Some(if negative { -value } else { value })
}

/// Formats shortest round-trip digits the way `repr(float)` and NumPy's
/// scalar `str()` do: positional for exponents in `-4..16`, otherwise
/// scientific with a two-digit exponent.
fn format_shortest(scientific: &str) -> String {
    // `scientific` is Rust's `{:e}` output: `[-]d[.ddd]e[-]x`.
    let (negative, body) = match scientific.strip_prefix('-') {
        Some(body) => (true, body),
        None => (false, scientific),
    };
    let (mantissa, exponent) = body.split_once('e').unwrap_or((body, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let mut out = String::new();
    if negative {
        out.push('-');
    }
    if (-4..16).contains(&exponent) {
        if exponent < 0 {
            out.push_str("0.");
            out.push_str(&"0".repeat((-exponent - 1) as usize));
            out.push_str(&digits);
        } else {
            let whole = exponent as usize + 1;
            if digits.len() <= whole {
                out.push_str(&digits);
                out.push_str(&"0".repeat(whole - digits.len()));
                out.push_str(".0");
            } else {
                out.push_str(&digits[..whole]);
                out.push('.');
                out.push_str(&digits[whole..]);
            }
        }
    } else {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        out.push(if exponent < 0 { '-' } else { '+' });
        out.push_str(&format!("{:02}", exponent.abs()));
    }
    out
}

fn non_finite(value: f64) -> Option<&'static str> {
    if value.is_nan() {
        Some("nan")
    } else if value == f64::INFINITY {
        Some("inf")
    } else if value == f64::NEG_INFINITY {
        Some("-inf")
    } else {
        None
    }
}

/// `str(float)`, also `str(numpy.float64)`.
pub(super) fn float_str(value: f64) -> String {
    match non_finite(value) {
        Some(text) => text.to_owned(),
        None => format_shortest(&format!("{value:e}")),
    }
}

/// `str(numpy.float32)`: the shortest digits that round-trip at 32 bits.
pub(super) fn float32_str(value: f32) -> String {
    match non_finite(value as f64) {
        Some(text) => text.to_owned(),
        None => format_shortest(&format!("{value:e}")),
    }
}

/// Rounds to the nearest IEEE half-precision value, ties to even.
fn to_half(value: f64) -> f64 {
    if !value.is_finite() || value == 0.0 {
        return value;
    }
    // Spacing of half-precision values at this magnitude.
    let exponent = (value.abs().log2().floor() as i32).clamp(-14, 15);
    let ulp = 2f64.powi(exponent - 10);
    let rounded = (value / ulp).round_ties_even() * ulp;
    if rounded.abs() >= 65520.0 {
        return f64::INFINITY.copysign(value);
    }
    rounded
}

/// `str(numpy.float16)`: the shortest digits that round-trip at 16 bits.
/// `value` must already be a half-precision value.
pub(super) fn float16_str(value: f64) -> String {
    if let Some(text) = non_finite(value) {
        return text.to_owned();
    }
    for precision in 0..5 {
        let candidate = format!("{value:.precision$e}");
        if candidate
            .parse::<f64>()
            .is_ok_and(|parsed| to_half(parsed) == value)
        {
            return format_shortest(&candidate);
        }
    }
    format_shortest(&format!("{value:e}"))
}

/// `repr(bytes)`, which is also `str(bytes)`.
pub(super) fn bytes_repr(data: &[u8]) -> String {
    let quote = if data.contains(&b'\'') && !data.contains(&b'"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(data.len() + 3);
    out.push('b');
    out.push(quote);
    for byte in data {
        match byte {
            b'\\' => out.push_str("\\\\"),
            b'\t' => out.push_str("\\t"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            byte if *byte as char == quote => {
                out.push('\\');
                out.push(quote);
            }
            0x20..=0x7e => out.push(*byte as char),
            _ => out.push_str(&format!("\\x{byte:02x}")),
        }
    }
    out.push(quote);
    out
}
