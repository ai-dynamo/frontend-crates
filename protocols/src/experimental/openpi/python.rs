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

/// What CPython does to each character of a `str` before parsing a number
/// out of it: decimal digits of any script become ASCII digits and Unicode
/// whitespace becomes a space. Any other non-ASCII character, and anything
/// that is not a character at all, makes the parse fail (`None`).
fn number_byte(unit: Option<char>) -> Option<u8> {
    let c = unit?;
    if c.is_ascii() {
        Some(c as u8)
    } else if let Some(digit) = decimal_digit(c) {
        Some(digit)
    } else if c.is_whitespace() {
        Some(b' ')
    } else {
        None
    }
}

/// An integer of any size, as `int()` returns it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Int {
    Small(i128),
    /// More than 38 digits: decimal digits without leading zeros.
    Big {
        negative: bool,
        digits: String,
    },
}

impl Int {
    pub(super) fn to_i128(&self) -> Option<i128> {
        match self {
            Int::Small(value) => Some(*value),
            Int::Big { .. } => None,
        }
    }
}

/// Outcome of one pass over integer text.
struct IntScan {
    negative: bool,
    /// Digits after leading zeros.
    significant: usize,
    /// The value, exact while `significant` is at most 38.
    value: u128,
}

/// Parses `[space] [sign] digits [space]`, with single underscores allowed
/// between digits and at most 4300 digits, writing the significant digits to
/// `sink` when one is given. Works on a stream, so a long run of whitespace
/// or zeros costs no memory.
fn scan_int(
    units: impl Iterator<Item = Option<u8>>,
    mut sink: Option<&mut String>,
) -> Option<IntScan> {
    enum State {
        Leading,
        Sign,
        Digit,
        Underscore,
        Trailing,
    }
    let mut state = State::Leading;
    let mut scan = IntScan {
        negative: false,
        significant: 0,
        value: 0,
    };
    let mut digits = 0usize;
    for unit in units {
        let byte = unit?;
        state = match (state, byte) {
            (State::Leading, byte) if is_ascii_space(byte) => State::Leading,
            (State::Leading, b'-') => {
                scan.negative = true;
                State::Sign
            }
            (State::Leading, b'+') => State::Sign,
            (State::Leading | State::Sign | State::Digit | State::Underscore, b'0'..=b'9') => {
                digits += 1;
                if digits > MAX_INT_DIGITS {
                    return None;
                }
                if scan.significant > 0 || byte != b'0' {
                    scan.significant += 1;
                    if scan.significant <= 38 {
                        scan.value = scan.value * 10 + (byte - b'0') as u128;
                    }
                    if let Some(sink) = sink.as_deref_mut() {
                        sink.push(byte as char);
                    }
                }
                State::Digit
            }
            (State::Digit, b'_') => State::Underscore,
            (State::Digit | State::Trailing, byte) if is_ascii_space(byte) => State::Trailing,
            _ => return None,
        };
    }
    matches!(state, State::Digit | State::Trailing).then_some(scan)
}

fn int_from_units(units: impl Iterator<Item = Option<u8>> + Clone) -> Option<Int> {
    let scan = scan_int(units.clone(), None)?;
    if scan.significant <= 38 {
        let magnitude = scan.value as i128;
        return Some(Int::Small(if scan.negative {
            -magnitude
        } else {
            magnitude
        }));
    }
    // Rare: an integer too long for 128 bits. The second pass copies exactly
    // its significant digits, of which there are at most 4300.
    // One spare byte, so a caller can put a sign in front without regrowing.
    let mut digits = String::with_capacity(scan.significant + 1);
    scan_int(units, Some(&mut digits))?;
    Some(Int::Big {
        negative: scan.negative,
        digits,
    })
}

/// `int(text)` for text given one character at a time; `None` items are code
/// units that are not characters.
pub(super) fn int_from_chars(chars: impl Iterator<Item = Option<char>> + Clone) -> Option<Int> {
    int_from_units(chars.map(number_byte))
}

/// `int(str)`.
pub(super) fn int_from_str(text: &str) -> Option<Int> {
    int_from_chars(text.chars().map(Some))
}

/// `int(bytes)`: ASCII only.
pub(super) fn int_from_bytes(text: &[u8]) -> Option<Int> {
    int_from_units(text.iter().map(|byte| byte.is_ascii().then_some(*byte)))
}

/// `int(float)`: truncation toward zero, exact at any magnitude.
pub(super) fn int_from_float(value: f64) -> Option<Int> {
    if !value.is_finite() {
        return None;
    }
    let truncated = value.trunc();
    if truncated.abs() < 1e38 {
        return Some(Int::Small(truncated as i128));
    }
    // mantissa * 2^exponent, with the exponent positive at this magnitude.
    let bits = truncated.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32 - 1075;
    let mantissa = (bits & ((1u64 << 52) - 1)) | (1u64 << 52);
    // Little-endian base-1e9 limbs; a double has at most 309 digits.
    let mut limbs = [0u32; 36];
    limbs[0] = (mantissa % 1_000_000_000) as u32;
    limbs[1] = (mantissa / 1_000_000_000) as u32;
    let mut used = 2;
    for _ in 0..exponent {
        let mut carry = 0u32;
        for limb in &mut limbs[..used] {
            let doubled = *limb * 2 + carry;
            *limb = doubled % 1_000_000_000;
            carry = doubled / 1_000_000_000;
        }
        if carry > 0 {
            limbs[used] = carry;
            used += 1;
        }
    }
    while used > 1 && limbs[used - 1] == 0 {
        used -= 1;
    }
    let mut digits = String::with_capacity(9 * used);
    digits.push_str(&limbs[used - 1].to_string());
    for limb in limbs[..used - 1].iter().rev() {
        digits.push_str(&format!("{limb:09}"));
    }
    Some(Int::Big {
        negative: value < 0.0,
        digits,
    })
}

/// Most significant digits a decimal literal needs for correct rounding to a
/// double, with room to spare; digits beyond them only matter as "non-zero".
const FLOAT_DIGITS: usize = 800;

/// `float(text)` for normalised text: optional sign, then `inf`, `infinity`,
/// `nan`, or a decimal literal with single underscores allowed between
/// digits. Works on a stream and keeps at most [`FLOAT_DIGITS`] digits, so
/// the length of the text costs no memory.
fn float_from_units(units: impl Iterator<Item = Option<u8>>) -> Option<f64> {
    #[derive(PartialEq)]
    enum Prev {
        Start,
        Digit,
        Underscore,
        Dot,
        Exponent,
        ExponentSign,
    }
    let mut prev = Prev::Start;
    let mut trailing = false;
    let mut negative = false;
    let mut signed = false;
    // Special words.
    let mut word = [0u8; 8];
    let mut word_len = 0usize;
    // Decimal literal: digits, and the power of ten that scales them.
    let mut digits = [0u8; FLOAT_DIGITS];
    let mut kept = 0usize;
    let mut scale: i64 = 0;
    let mut sticky = false;
    let mut mantissa_digit = false;
    let mut fraction = false;
    let mut exponent = false;
    let mut exponent_digit = false;
    let mut exponent_negative = false;
    let mut exponent_value: i64 = 0;
    for unit in units {
        let byte = unit?;
        if is_ascii_space(byte) {
            // Space before anything is skipped; after that, only space may follow.
            trailing = prev != Prev::Start || signed || word_len > 0;
            continue;
        }
        if trailing {
            return None;
        }
        if word_len > 0 || (prev == Prev::Start && byte.is_ascii_alphabetic()) {
            if !byte.is_ascii_alphabetic() || word_len == word.len() {
                return None;
            }
            word[word_len] = byte.to_ascii_lowercase();
            word_len += 1;
            continue;
        }
        match byte {
            b'+' | b'-' if prev == Prev::Start && !signed => {
                signed = true;
                negative = byte == b'-';
            }
            b'+' | b'-' if prev == Prev::Exponent => {
                exponent_negative = byte == b'-';
                prev = Prev::ExponentSign;
            }
            b'0'..=b'9' => {
                let digit = byte - b'0';
                if exponent {
                    exponent_digit = true;
                    exponent_value = (exponent_value * 10 + digit as i64).min(1_000_000_000);
                } else {
                    mantissa_digit = true;
                    if kept == 0 && digit == 0 {
                        scale -= fraction as i64;
                    } else if kept < FLOAT_DIGITS {
                        digits[kept] = byte;
                        kept += 1;
                        scale -= fraction as i64;
                    } else {
                        sticky |= digit != 0;
                        scale += !fraction as i64;
                    }
                }
                prev = Prev::Digit;
            }
            b'_' if prev == Prev::Digit => prev = Prev::Underscore,
            b'.' if !fraction && !exponent && prev != Prev::Underscore => {
                fraction = true;
                prev = Prev::Dot;
            }
            b'e' | b'E' if mantissa_digit && !exponent && prev != Prev::Underscore => {
                exponent = true;
                prev = Prev::Exponent;
            }
            _ => return None,
        }
    }
    let sign = if negative { -1.0 } else { 1.0 };
    if word_len > 0 {
        return match &word[..word_len] {
            b"inf" | b"infinity" => Some(sign * f64::INFINITY),
            b"nan" => Some(f64::NAN),
            _ => None,
        };
    }
    if !mantissa_digit || prev == Prev::Underscore || (exponent && !exponent_digit) {
        return None;
    }
    if kept == 0 {
        return Some(sign * 0.0);
    }
    // Rebuild a short literal with the same value: the kept digits, a final
    // 1 standing in for any non-zero digits dropped, and one exponent.
    let mut literal = [0u8; FLOAT_DIGITS + 32];
    literal[..kept].copy_from_slice(&digits[..kept]);
    let mut len = kept;
    if sticky {
        literal[len] = b'1';
        len += 1;
        scale -= 1;
    }
    scale += if exponent_negative {
        -exponent_value
    } else {
        exponent_value
    };
    literal[len] = b'e';
    len += 1;
    if scale < 0 {
        literal[len] = b'-';
        len += 1;
    }
    let mut magnitude = scale.unsigned_abs();
    let mut reversed = [0u8; 20];
    let mut count = 0;
    loop {
        reversed[count] = b'0' + (magnitude % 10) as u8;
        count += 1;
        magnitude /= 10;
        if magnitude == 0 {
            break;
        }
    }
    for index in (0..count).rev() {
        literal[len] = reversed[index];
        len += 1;
    }
    let value: f64 = std::str::from_utf8(&literal[..len]).ok()?.parse().ok()?;
    Some(sign * value)
}

/// `float(str)`.
pub(super) fn float_from_str(text: &str) -> Option<f64> {
    float_from_units(text.chars().map(|c| number_byte(Some(c))))
}

/// `float(bytes)`: ASCII only.
pub(super) fn float_from_bytes(text: &[u8]) -> Option<f64> {
    float_from_units(text.iter().map(|byte| byte.is_ascii().then_some(*byte)))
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
    // Room for the worst case, every byte as `\xNN`, so the text never regrows.
    let mut out = String::with_capacity(4 * data.len() + 3);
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
