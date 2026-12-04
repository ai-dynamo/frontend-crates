// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The parts of NumPy 2.3 the reference decoder leans on: `numpy.dtype(str)`,
//! `numpy.frombuffer`, `ndarray.reshape`, and the scalar-type constructors.

use std::borrow::Cow;
use std::fmt;

use super::msgpack::{Reader, Token};
use super::python;
use super::{Error, Value};

/// Element kind of a [`DType`]: NumPy's `dtype.kind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DTypeKind {
    /// `b`: boolean.
    Bool,
    /// `i`: signed integer.
    Int,
    /// `u`: unsigned integer.
    UInt,
    /// `f`: floating point, including 16-bit and extended precision.
    Float,
    /// `S`: fixed-width byte string.
    Bytes,
    /// `U`: fixed-width UTF-32 string.
    Str,
    /// `M`: `datetime64`.
    Datetime,
    /// `m`: `timedelta64`.
    Timedelta,
}

impl DTypeKind {
    /// The NumPy kind character.
    pub fn as_char(self) -> char {
        match self {
            DTypeKind::Bool => 'b',
            DTypeKind::Int => 'i',
            DTypeKind::UInt => 'u',
            DTypeKind::Float => 'f',
            DTypeKind::Bytes => 'S',
            DTypeKind::Str => 'U',
            DTypeKind::Datetime => 'M',
            DTypeKind::Timedelta => 'm',
        }
    }
}

/// Byte order of multi-byte elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ByteOrder {
    /// `<`.
    Little,
    /// `>`.
    Big,
}

impl ByteOrder {
    const NATIVE: ByteOrder = if cfg!(target_endian = "big") {
        ByteOrder::Big
    } else {
        ByteOrder::Little
    };
}

/// Unit of a `datetime64` or `timedelta64` dtype, after any divisor has been
/// folded into a finer unit as NumPy does (`D/3` is a multiple of hours).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(missing_docs)]
pub enum TimeUnit {
    Year,
    Month,
    Week,
    Day,
    Hour,
    Minute,
    Second,
    Millisecond,
    Microsecond,
    Nanosecond,
    Picosecond,
    Femtosecond,
    Attosecond,
    /// No unit given.
    Generic,
}

impl TimeUnit {
    const ORDERED: [TimeUnit; 13] = [
        TimeUnit::Year,
        TimeUnit::Month,
        TimeUnit::Week,
        TimeUnit::Day,
        TimeUnit::Hour,
        TimeUnit::Minute,
        TimeUnit::Second,
        TimeUnit::Millisecond,
        TimeUnit::Microsecond,
        TimeUnit::Nanosecond,
        TimeUnit::Picosecond,
        TimeUnit::Femtosecond,
        TimeUnit::Attosecond,
    ];

    /// The unit as NumPy spells it inside the brackets of a dtype string;
    /// empty for the generic unit, which has no brackets.
    pub fn symbol(self) -> &'static str {
        match self {
            TimeUnit::Year => "Y",
            TimeUnit::Month => "M",
            TimeUnit::Week => "W",
            TimeUnit::Day => "D",
            TimeUnit::Hour => "h",
            TimeUnit::Minute => "m",
            TimeUnit::Second => "s",
            TimeUnit::Millisecond => "ms",
            TimeUnit::Microsecond => "us",
            TimeUnit::Nanosecond => "ns",
            TimeUnit::Picosecond => "ps",
            TimeUnit::Femtosecond => "fs",
            TimeUnit::Attosecond => "as",
            TimeUnit::Generic => "",
        }
    }

    /// Whether a `timedelta64` of this unit converts to a Python `int`.
    /// Weeks through microseconds become `datetime.timedelta` instead, which
    /// `int()` and NumPy's integer check both refuse.
    fn timedelta_is_integer(self) -> bool {
        !matches!(
            self,
            TimeUnit::Week
                | TimeUnit::Day
                | TimeUnit::Hour
                | TimeUnit::Minute
                | TimeUnit::Second
                | TimeUnit::Millisecond
                | TimeUnit::Microsecond
        )
    }
}

/// A NumPy dtype the reference accepts on the wire.
///
/// Complex, object, void and structured dtypes are rejected by the reference
/// and have no representation here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DType {
    /// Element kind.
    pub kind: DTypeKind,
    /// Element size in bytes. Zero only for the unsized string dtypes (`S`,
    /// `U`, `str`, `bytes`), which the reference accepts on scalar markers
    /// and rejects on arrays.
    pub item_size: usize,
    /// Byte order of each element (of each code unit for [`DTypeKind::Str`]).
    pub byte_order: ByteOrder,
    /// Unit of a datetime or timedelta dtype; `None` for every other kind.
    pub time_unit: Option<TimeUnit>,
    /// How many of `time_unit` one step of a datetime or timedelta dtype is:
    /// 2 for `m8[2D]`, 8 for `M8[D/3]` (hours). 1 for every other dtype.
    pub time_multiple: i32,
}

/// Largest element size NumPy allows: `INT_MAX` bytes.
const MAX_ITEM_SIZE: i64 = i32::MAX as i64;

/// NumPy scalar-type names that resolve to an accepted dtype, with the sizes
/// of an LP64 platform (Linux x86-64, where the reference runs).
const TYPE_NAMES: &[(&str, DTypeKind, usize)] = &[
    ("bool", DTypeKind::Bool, 1),
    ("bool_", DTypeKind::Bool, 1),
    ("byte", DTypeKind::Int, 1),
    ("short", DTypeKind::Int, 2),
    ("intc", DTypeKind::Int, 4),
    ("int", DTypeKind::Int, 8),
    ("int_", DTypeKind::Int, 8),
    ("intp", DTypeKind::Int, 8),
    ("long", DTypeKind::Int, 8),
    ("longlong", DTypeKind::Int, 8),
    ("int8", DTypeKind::Int, 1),
    ("int16", DTypeKind::Int, 2),
    ("int32", DTypeKind::Int, 4),
    ("int64", DTypeKind::Int, 8),
    ("ubyte", DTypeKind::UInt, 1),
    ("ushort", DTypeKind::UInt, 2),
    ("uintc", DTypeKind::UInt, 4),
    ("uint", DTypeKind::UInt, 8),
    ("uintp", DTypeKind::UInt, 8),
    ("ulong", DTypeKind::UInt, 8),
    ("ulonglong", DTypeKind::UInt, 8),
    ("uint8", DTypeKind::UInt, 1),
    ("uint16", DTypeKind::UInt, 2),
    ("uint32", DTypeKind::UInt, 4),
    ("uint64", DTypeKind::UInt, 8),
    ("half", DTypeKind::Float, 2),
    ("single", DTypeKind::Float, 4),
    ("double", DTypeKind::Float, 8),
    ("float", DTypeKind::Float, 8),
    ("longdouble", DTypeKind::Float, 16),
    ("float16", DTypeKind::Float, 2),
    ("float32", DTypeKind::Float, 4),
    ("float64", DTypeKind::Float, 8),
    ("float128", DTypeKind::Float, 16),
    ("bytes", DTypeKind::Bytes, 0),
    ("bytes_", DTypeKind::Bytes, 0),
    ("str", DTypeKind::Str, 0),
    ("str_", DTypeKind::Str, 0),
    ("unicode", DTypeKind::Str, 0),
];

/// C `strtol(text, &end, 10)`: optional whitespace and sign, then digits.
/// Returns the value (saturated) and the unparsed rest, or `None` when there
/// are no digits.
fn strtol(text: &str) -> Option<(i64, &str)> {
    let trimmed = text.trim_start_matches([' ', '\t', '\n', '\r', '\x0b', '\x0c']);
    let (negative, body) = match trimmed.as_bytes().first() {
        Some(b'-') => (true, &trimmed[1..]),
        Some(b'+') => (false, &trimmed[1..]),
        _ => (false, trimmed),
    };
    let digits = body.bytes().take_while(u8::is_ascii_digit).count();
    if digits == 0 {
        return None;
    }
    let magnitude = body[..digits].parse::<i64>().unwrap_or(i64::MAX);
    Some((
        if negative { -magnitude } else { magnitude },
        &body[digits..],
    ))
}

/// The datetime unit table, coarse to fine, as NumPy orders it.
const DATETIME_UNITS: [&str; 13] = [
    "Y", "M", "W", "D", "h", "m", "s", "ms", "us", "ns", "ps", "fs", "as",
];

/// Parses the `[...]` metadata of a datetime dtype string into its unit and
/// multiple, folding a divisor into a multiple of a finer unit as NumPy does.
fn datetime_metadata(meta: &str) -> Option<(TimeUnit, i32)> {
    let inner = meta.strip_prefix('[')?;
    let (multiple, rest) = match strtol(inner) {
        // `(int)` conversion of the parsed long, then a range check.
        Some((value, rest)) if (0..=i32::MAX as i64).contains(&value) => (value as i32, rest),
        Some(_) => return None,
        None => (1, inner),
    };
    let end = rest.find(['/', ']']).unwrap_or(rest.len());
    let unit = &rest[..end];
    let unit_index = match unit {
        "generic" => None,
        "\u{3bc}s" => Some(8),
        _ => match DATETIME_UNITS.iter().position(|name| *name == unit) {
            Some(index) => Some(index),
            None => return None,
        },
    };
    let rest = &rest[end..];
    if rest == "]" {
        let unit = unit_index.map_or(TimeUnit::Generic, |index| TimeUnit::ORDERED[index]);
        return Some((unit, multiple));
    }
    let Some((divisor, "]")) = strtol(rest.strip_prefix('/')?) else {
        return None;
    };
    // NumPy narrows the divisor to a C int.
    let divisor = divisor as i32;
    let unit_index = unit_index?;
    // A unit cannot be split into zero parts, so this is not a valid dtype.
    if divisor == 0 {
        return None;
    }
    let multiples: &[i64] = match unit_index {
        0 => &[12, 52, 365],
        1 => &[4, 30, 720],
        2 => &[7, 168, 10080],
        3 => &[24, 1440, 86400],
        4 => &[60, 3600],
        5 => &[60, 60000],
        11 => &[1000],
        12 => &[],
        _ => &[1000, 1_000_000],
    };
    // The divided unit becomes a multiple of the first finer unit it divides
    // evenly: the next one or two for sub-day units, a table for the rest.
    let finer: [usize; 3] = match unit_index {
        0 => [1, 2, 3],
        1 => [2, 3, 4],
        2 => [3, 4, 5],
        3 => [4, 5, 6],
        4 => [5, 6, 6],
        5 => [6, 7, 7],
        index => [index + 1, index + 2, index + 2],
    };
    let found = multiples
        .iter()
        .position(|per_unit| per_unit % divisor as i64 == 0)?;
    // NumPy keeps the multiple in a C int, so the product wraps as it does there.
    let per_part = (multiples[found] / divisor as i64) as i32;
    Some((
        TimeUnit::ORDERED[finer[found]],
        multiple.wrapping_mul(per_part),
    ))
}

fn datetime_dtype(text: &str) -> Option<Option<(DTypeKind, TimeUnit, i32)>> {
    let (kind, meta) = if let Some(meta) = text.strip_prefix("M8") {
        (DTypeKind::Datetime, meta)
    } else if let Some(meta) = text.strip_prefix("m8") {
        (DTypeKind::Timedelta, meta)
    } else if let Some(meta) = text.strip_prefix("datetime64") {
        (DTypeKind::Datetime, meta)
    } else if let Some(meta) = text.strip_prefix("timedelta64") {
        (DTypeKind::Timedelta, meta)
    } else {
        return None;
    };
    Some(if meta.is_empty() {
        Some((kind, TimeUnit::Generic, 1))
    } else {
        datetime_metadata(meta).map(|(unit, multiple)| (kind, unit, multiple))
    })
}

fn split_order(text: &str) -> (Option<ByteOrder>, &str) {
    match text.as_bytes().first() {
        Some(b'<') => (Some(ByteOrder::Little), &text[1..]),
        Some(b'>') => (Some(ByteOrder::Big), &text[1..]),
        Some(b'|' | b'=') => (Some(ByteOrder::NATIVE), &text[1..]),
        _ => (None, text),
    }
}

/// Kind, item size, and for datetimes the unit and multiple, of a dtype
/// string without its byte-order prefix.
fn base_dtype(text: &str) -> Option<(DTypeKind, usize, Option<TimeUnit>, i32)> {
    if let Some(result) = datetime_dtype(text) {
        return result.map(|(kind, unit, multiple)| (kind, 8, Some(unit), multiple));
    }
    plain_dtype(text).map(|(kind, size)| {
        let unit =
            matches!(kind, DTypeKind::Datetime | DTypeKind::Timedelta).then_some(TimeUnit::Generic);
        (kind, size, unit, 1)
    })
}

fn plain_dtype(text: &str) -> Option<(DTypeKind, usize)> {
    let mut chars = text.chars();
    let code = chars.next()?;
    let rest = chars.as_str();
    if rest.is_empty() {
        // One-character type codes.
        return Some(match code {
            '?' => (DTypeKind::Bool, 1),
            'b' => (DTypeKind::Int, 1),
            'h' => (DTypeKind::Int, 2),
            'i' => (DTypeKind::Int, 4),
            'l' | 'q' | 'p' | 'n' => (DTypeKind::Int, 8),
            'B' => (DTypeKind::UInt, 1),
            'H' => (DTypeKind::UInt, 2),
            'I' => (DTypeKind::UInt, 4),
            'L' | 'Q' | 'P' | 'N' => (DTypeKind::UInt, 8),
            'e' => (DTypeKind::Float, 2),
            'f' => (DTypeKind::Float, 4),
            'd' => (DTypeKind::Float, 8),
            'g' => (DTypeKind::Float, 16),
            'c' => (DTypeKind::Bytes, 1),
            'S' | 'a' => (DTypeKind::Bytes, 0),
            'U' => (DTypeKind::Str, 0),
            'M' => (DTypeKind::Datetime, 8),
            'm' => (DTypeKind::Timedelta, 8),
            _ => return None,
        });
    }
    // A kind character followed by a size that `strtol` reads to the end.
    if let Some((size, "")) = strtol(rest) {
        return match (code, size) {
            ('b', 1) => Some((DTypeKind::Bool, 1)),
            ('i', 1 | 2 | 4 | 8) => Some((DTypeKind::Int, size as usize)),
            ('u', 1 | 2 | 4 | 8) => Some((DTypeKind::UInt, size as usize)),
            ('f', 2 | 4 | 8 | 16) => Some((DTypeKind::Float, size as usize)),
            ('S' | 'a', 0..=MAX_ITEM_SIZE) => Some((DTypeKind::Bytes, size as usize)),
            ('U', 0..) if size <= MAX_ITEM_SIZE / 4 => Some((DTypeKind::Str, size as usize * 4)),
            _ => None,
        };
    }
    TYPE_NAMES
        .iter()
        .find(|(name, _, _)| *name == text)
        .map(|(_, kind, size)| (*kind, *size))
}

/// The characters NumPy's repeat-count grammar allows in the dtype part.
fn repeat_grammar_dtype(text: &str) -> bool {
    let (name, meta) = match text.find('[') {
        Some(index) => (&text[..index], &text[index..]),
        None => (text, ""),
    };
    let name_ok = name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'?');
    let meta_ok = meta.is_empty()
        || (meta.len() > 2
            && meta.ends_with(']')
            && meta[1..meta.len() - 1]
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b',' || b == b'.'));
    name_ok && meta_ok
}

impl DType {
    /// Little-endian `float32`, the action dtype.
    pub const F32_LE: DType = DType {
        kind: DTypeKind::Float,
        item_size: 4,
        byte_order: ByteOrder::Little,
        time_unit: None,
        time_multiple: 1,
    };

    /// Parses a dtype string as `numpy.dtype(text)` does, for the dtypes the
    /// reference accepts.
    ///
    /// Accepted spellings: array-protocol strings (`<f4`, `|u1`, `S16`,
    /// `<U8`), one-character type codes (`f`, `d`, `?`, `B`), scalar type
    /// names (`float32`, `uint8`, `longdouble`), datetime strings with
    /// validated metadata (`M8[ns]`, `timedelta64[2D]`, `M8[D/3]`), and an
    /// empty repeat prefix (`()f4`). A missing, `|` or `=` byte order means
    /// the order of the decoding host.
    ///
    /// Complex, object, void, structured and sub-array dtypes are errors, as
    /// they are in the reference.
    pub fn parse(text: &str) -> Result<Self, Error> {
        // Only the start of the text is kept: it is client input of any length.
        let unsupported = || {
            let end = (0..=text.len().min(32))
                .rev()
                .find(|end| text.is_char_boundary(*end))
                .unwrap_or(0);
            Error::UnsupportedDtype(text[..end].to_owned())
        };
        let (order, rest) = split_order(text);
        let (order, rest) = match rest.strip_prefix("()") {
            // NumPy's repeat-count grammar with an empty shape: the dtype itself.
            Some(tail) => {
                let (inner_order, inner) = split_order(tail.trim_start_matches(' '));
                if !repeat_grammar_dtype(inner) || (order.is_some() && inner_order.is_some()) {
                    return Err(unsupported());
                }
                (order.or(inner_order), inner)
            }
            None => (order, rest),
        };
        let (kind, item_size, time_unit, time_multiple) =
            base_dtype(rest).ok_or_else(unsupported)?;
        Ok(DType {
            kind,
            item_size,
            time_unit,
            time_multiple,
            byte_order: match item_size {
                0 | 1 => ByteOrder::NATIVE,
                _ => order.unwrap_or(ByteOrder::NATIVE),
            },
        })
    }

    /// The code unit width over which [`DType::byte_order`] applies.
    fn unit_size(&self) -> usize {
        match self.kind {
            DTypeKind::Str => 4,
            DTypeKind::Bytes => 1,
            _ => self.item_size,
        }
    }
}

impl fmt::Display for DType {
    /// NumPy's `dtype.str` form: `<f4`, `|u1`, `|S16`, `<U8`, `<M8[ns]`,
    /// `<m8[2D]`. A datetime prints the unit it was normalised to, so
    /// `M8[D/3]` prints as `<M8[8h]`, and the generic unit prints no brackets.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let order = match (self.unit_size(), self.byte_order) {
            (1, _) => '|',
            (_, ByteOrder::Little) => '<',
            (_, ByteOrder::Big) => '>',
        };
        let (code, size) = match self.kind {
            DTypeKind::Str => ('U', self.item_size / 4),
            DTypeKind::Bytes => ('S', self.item_size),
            DTypeKind::Datetime => ('M', 8),
            DTypeKind::Timedelta => ('m', 8),
            kind => (kind.as_char(), self.item_size),
        };
        write!(f, "{order}{code}{size}")?;
        match self.time_unit {
            None | Some(TimeUnit::Generic) => Ok(()),
            Some(unit) if self.time_multiple == 1 => write!(f, "[{}]", unit.symbol()),
            Some(unit) => write!(f, "[{}{}]", self.time_multiple, unit.symbol()),
        }
    }
}

/// A NumPy array whose element bytes borrow from the frame.
///
/// `data.len()` equals the product of `shape` times `dtype.item_size`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NdArray<'a> {
    /// Element type.
    pub dtype: DType,
    /// Dimensions, outermost first, with any inferred dimension resolved.
    pub shape: Vec<usize>,
    /// C-contiguous element bytes in `dtype.byte_order`.
    pub data: &'a [u8],
}

impl<'a> NdArray<'a> {
    /// Builds an array, checking that `data` holds exactly the elements
    /// `shape` describes.
    pub fn new(dtype: DType, shape: Vec<usize>, data: &'a [u8]) -> Result<Self, Error> {
        let expected = shape
            .iter()
            .try_fold(dtype.item_size, |acc, dim| acc.checked_mul(*dim));
        if expected != Some(data.len()) {
            return Err(Error::InvalidNdArray(
                "data length does not match shape and dtype",
            ));
        }
        Ok(Self { dtype, shape, data })
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.data.len() / self.dtype.item_size.max(1)
    }

    /// Whether the array has no elements.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Copies the elements out as `f32`, if the dtype is a 4-byte float.
    pub fn to_f32_vec(&self) -> Option<Vec<f32>> {
        if self.dtype.kind != DTypeKind::Float || self.dtype.item_size != 4 {
            return None;
        }
        let convert = match self.dtype.byte_order {
            ByteOrder::Little => f32::from_le_bytes,
            ByteOrder::Big => f32::from_be_bytes,
        };
        Some(
            self.data
                .chunks_exact(4)
                .map(|chunk| convert([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect(),
        )
    }

    /// The first element as a scalar: `array.flat[0]`.
    pub(super) fn first(&self) -> Result<ScalarValue<'a>, Error> {
        scalar_from_bytes(self.dtype, self.data)
    }
}

/// Value of a NumPy [`Scalar`].
#[derive(Debug, Clone, PartialEq)]
pub enum ScalarValue<'a> {
    /// `numpy.bool`.
    Bool(bool),
    /// A signed integer, or an unsigned one that fits `i64`.
    Int(i64),
    /// An unsigned integer above `i64::MAX`.
    UInt(u64),
    /// Any float width, widened or narrowed to `f64`.
    Float(f64),
    /// `numpy.bytes_`, without trailing NUL padding.
    Bytes(Cow<'a, [u8]>),
    /// `numpy.str_`, without trailing NUL padding.
    Str(Cow<'a, str>),
    /// `numpy.timedelta64` in a unit that converts to an integer (years,
    /// months, nanoseconds and finer, or no unit), as its count; `i64::MIN`
    /// is `NaT`.
    Timedelta(i64),
    /// A `numpy.str_` longer than 256 characters, left in the frame as
    /// UTF-32 so that its length costs no memory.
    WideStr(WideStr<'a>),
    /// A scalar the reference accepts whose value is not materialized here
    /// (datetimes, timedeltas in weeks through microseconds, strings holding
    /// lone surrogates, byte and string scalars built from containers). Only
    /// its truthiness is known.
    Opaque {
        /// Python truthiness of the value.
        truthy: bool,
    },
}

/// Longest text this module copies or renders, in bytes of input: a string
/// scalar of more characters stays [`ScalarValue::WideStr`], and `bytes` of
/// more are not turned into their `repr`.
pub(super) const TEXT_LIMIT: usize = 256;

/// The UTF-32 text of a fixed-width NumPy string element, borrowed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WideStr<'a> {
    /// Code units, four bytes each, without the trailing NUL padding.
    units: &'a [u8],
    big_endian: bool,
}

impl<'a> WideStr<'a> {
    /// Drops trailing NUL padding. NumPy refuses an element that is a
    /// single code unit above U+10FFFF and, oddly, accepts such units in a
    /// longer one, where they make a string that is not Unicode text.
    fn new(element: &'a [u8], big_endian: bool) -> Result<Self, Error> {
        let code = |unit: &[u8]| {
            let unit = [unit[0], unit[1], unit[2], unit[3]];
            if big_endian {
                u32::from_be_bytes(unit)
            } else {
                u32::from_le_bytes(unit)
            }
        };
        let used = element
            .chunks_exact(4)
            .rposition(|unit| code(unit) != 0)
            .map_or(0, |last| last + 1);
        if used == 1 && code(&element[..4]) > 0x10_ffff {
            return Err(Error::InvalidNdArray(
                "string element is one code point above U+10FFFF",
            ));
        }
        Ok(Self {
            units: &element[..4 * used],
            big_endian,
        })
    }

    /// Number of characters.
    pub fn len(&self) -> usize {
        self.units.len() / 4
    }

    /// Whether the string is empty.
    pub fn is_empty(&self) -> bool {
        self.units.is_empty()
    }

    /// The characters in order; `None` for a lone surrogate or a code unit
    /// above U+10FFFF, which the reference's string can hold and Unicode text
    /// cannot.
    pub fn chars(&self) -> impl Iterator<Item = Option<char>> + Clone + 'a {
        let big_endian = self.big_endian;
        self.units.chunks_exact(4).map(move |unit| {
            let unit = [unit[0], unit[1], unit[2], unit[3]];
            char::from_u32(if big_endian {
                u32::from_be_bytes(unit)
            } else {
                u32::from_le_bytes(unit)
            })
        })
    }
}

/// A NumPy scalar, from either marker dialect.
#[derive(Debug, Clone, PartialEq)]
pub struct Scalar<'a> {
    /// Element type the sender declared.
    pub dtype: DType,
    /// The value.
    pub value: ScalarValue<'a>,
}

/// An array NumPy builds when a scalar marker's `data` is a list:
/// `numpy.int64([7])` is an array, not a scalar.
#[derive(Debug, Clone, PartialEq)]
pub struct ArrayLike<'a> {
    /// Element type the sender declared.
    pub dtype: DType,
    /// Shape of the nested list.
    pub shape: Vec<usize>,
    /// The only element, when there is exactly one.
    pub single: Option<ScalarValue<'a>>,
}

fn half_to_f64(bits: u16) -> f64 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = ((bits >> 10) & 0x1f) as i32;
    let fraction = (bits & 0x3ff) as f64;
    let magnitude = match exponent {
        0 => fraction * 2f64.powi(-24),
        0x1f if fraction == 0.0 => f64::INFINITY,
        0x1f => f64::NAN,
        _ => (1.0 + fraction / 1024.0) * 2f64.powi(exponent - 15),
    };
    sign * magnitude
}

/// x87 extended precision (80 significant bits in 16 bytes), narrowed to `f64`.
fn extended_to_f64(raw: &[u8; 10]) -> f64 {
    let mut mantissa = [0u8; 8];
    mantissa.copy_from_slice(&raw[..8]);
    let mantissa = u64::from_le_bytes(mantissa);
    let tail = u16::from_le_bytes([raw[8], raw[9]]);
    let sign = if tail & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = (tail & 0x7fff) as i32;
    if exponent == 0x7fff {
        return if mantissa << 1 == 0 {
            sign * f64::INFINITY
        } else {
            f64::NAN
        };
    }
    if mantissa == 0 {
        return sign * 0.0;
    }
    sign * (mantissa as f64) * 2f64.powi(exponent.max(1) - 16383 - 63)
}

/// The first element of `data`, as the scalar NumPy would hand back.
pub(super) fn scalar_from_bytes<'a>(
    dtype: DType,
    data: &'a [u8],
) -> Result<ScalarValue<'a>, Error> {
    let Some(element) = data.get(..dtype.item_size) else {
        return Err(Error::InvalidNdArray("array has no first element"));
    };
    let big = dtype.byte_order == ByteOrder::Big;
    // The element as little-endian in the low bytes, for sizes up to 8.
    let low = |size: usize| {
        let mut raw = [0u8; 8];
        raw[..size].copy_from_slice(&element[..size]);
        if big {
            raw[..size].reverse();
        }
        u64::from_le_bytes(raw)
    };
    Ok(match dtype.kind {
        DTypeKind::Bool => ScalarValue::Bool(element[0] != 0),
        DTypeKind::UInt => {
            let value = low(dtype.item_size);
            i64::try_from(value).map_or(ScalarValue::UInt(value), ScalarValue::Int)
        }
        DTypeKind::Int => {
            let shift = 64 - 8 * dtype.item_size as u32;
            ScalarValue::Int(((low(dtype.item_size) << shift) as i64) >> shift)
        }
        DTypeKind::Float => ScalarValue::Float(match dtype.item_size {
            2 => half_to_f64(low(2) as u16),
            4 => f32::from_bits(low(4) as u32) as f64,
            8 => f64::from_bits(low(8)),
            _ => {
                let mut raw = [0u8; 10];
                raw.copy_from_slice(&element[..10]);
                if big {
                    raw.copy_from_slice(&element[6..16]);
                    raw.reverse();
                }
                extended_to_f64(&raw)
            }
        }),
        DTypeKind::Timedelta if dtype.time_unit.is_none_or(TimeUnit::timedelta_is_integer) => {
            ScalarValue::Timedelta(low(8) as i64)
        }
        // A `datetime.timedelta` once it leaves NumPy: not an integer.
        DTypeKind::Timedelta => ScalarValue::Opaque {
            truthy: low(8) != 0,
        },
        DTypeKind::Datetime => ScalarValue::Opaque {
            truthy: low(8) != 0,
        },
        DTypeKind::Bytes => {
            let end = element.iter().rposition(|b| *b != 0).map_or(0, |i| i + 1);
            ScalarValue::Bytes(Cow::Borrowed(&element[..end]))
        }
        DTypeKind::Str => {
            let wide = WideStr::new(element, big)?;
            if wide.len() > TEXT_LIMIT {
                return Ok(ScalarValue::WideStr(wide));
            }
            let mut text = String::with_capacity(4 * wide.len());
            for unit in wide.chars() {
                match unit {
                    Some(c) => text.push(c),
                    // A lone surrogate: a Python string, not Unicode text.
                    None => return Ok(ScalarValue::Opaque { truthy: true }),
                }
            }
            ScalarValue::Str(Cow::Owned(text))
        }
    })
}

// ---------------------------------------------------------------------------
// reshape
// ---------------------------------------------------------------------------

/// One level of a value, enough to interpret a marker field without decoding
/// what is nested inside it.
pub(super) enum Shallow<'a> {
    Scalar(Token<'a>),
    /// A container, with a reader positioned on its first child.
    Array(u32, Reader<'a>),
    Map(u32, Reader<'a>),
}

pub(super) fn shallow<'a>(buf: &'a [u8], offset: usize) -> Result<Shallow<'a>, Error> {
    let mut reader = Reader::at(buf, offset);
    Ok(match reader.token()? {
        Token::Array(len) => Shallow::Array(len, reader),
        Token::Map(len) => Shallow::Map(len, reader),
        token => Shallow::Scalar(token),
    })
}

fn dim_from_token(token: Token<'_>) -> Result<i64, Error> {
    match token {
        Token::Int(value) => Ok(value),
        _ => Err(Error::InvalidNdArray("shape entry is not an integer")),
    }
}

/// NumPy's limit on the number of dimensions.
const MAX_DIMS: usize = 64;

/// The dimensions of a shape, held on the stack.
struct Dims {
    values: [i64; MAX_DIMS],
    len: usize,
}

impl Dims {
    fn new() -> Self {
        Self {
            values: [0; MAX_DIMS],
            len: 0,
        }
    }

    fn push(&mut self, dim: i64) -> Result<(), Error> {
        if self.len == MAX_DIMS {
            return Err(Error::InvalidNdArray("more than 64 dimensions"));
        }
        self.values[self.len] = dim;
        self.len += 1;
        Ok(())
    }

    fn as_slice(&self) -> &[i64] {
        &self.values[..self.len]
    }
}

/// `tuple(shape)`: the items of a list, the bytes of a `bytes`, the
/// characters of a `str`, or the keys of a dict.
fn shape_dims(field: Shallow<'_>) -> Result<Dims, Error> {
    let not_iterable = Error::InvalidNdArray("shape is not a sequence of integers");
    let mut dims = Dims::new();
    match field {
        Shallow::Scalar(Token::Bin(bytes)) => {
            for byte in bytes {
                dims.push(*byte as i64)?;
            }
        }
        Shallow::Scalar(Token::Str([])) => {}
        Shallow::Scalar(_) => return Err(not_iterable),
        Shallow::Array(len, mut reader) => {
            for _ in 0..len {
                dims.push(dim_from_token(reader.token()?)?)?;
            }
        }
        Shallow::Map(len, mut reader) => {
            // Dict keys. A key equal to an earlier one (`1`, `1.0` and `True`
            // are equal) folds into it; any key that is not an integer is not
            // a dimension.
            for _ in 0..len {
                let key = reader.token()?;
                reader.skip(0, false)?;
                let folded = |seen: i64| match key {
                    Token::Int(value) => value == seen,
                    Token::Bool(value) => value as i64 == seen,
                    Token::Float(value) => value == seen as f64 && value as i64 == seen,
                    _ => false,
                };
                if dims.as_slice().iter().any(|seen| folded(*seen)) {
                    continue;
                }
                dims.push(dim_from_token(key)?)?;
            }
        }
    }
    Ok(dims)
}

/// Resolves `shape` against `data` as `numpy.frombuffer(data,
/// dtype).reshape(shape)` does, without building the array.
fn resolve_shape(dtype: DType, data: &[u8], shape: Shallow<'_>) -> Result<Dims, Error> {
    let mismatch = Error::InvalidNdArray("cannot reshape the data into the given shape");
    if dtype.item_size == 0 {
        return Err(Error::InvalidNdArray("itemsize cannot be zero"));
    }
    if !data.len().is_multiple_of(dtype.item_size) {
        return Err(Error::InvalidNdArray(
            "buffer size is not a multiple of the element size",
        ));
    }
    let size = (data.len() / dtype.item_size) as i64;
    let mut dims = shape_dims(shape)?;
    // One negative entry is inferred from the rest.
    let mut known: i64 = 1;
    let mut unknown = None;
    for (index, dim) in dims.as_slice().iter().enumerate() {
        if *dim < 0 {
            if unknown.replace(index).is_some() {
                return Err(Error::InvalidNdArray("more than one unknown dimension"));
            }
        } else {
            known = known.checked_mul(*dim).ok_or_else(|| mismatch.clone())?;
        }
    }
    match unknown {
        Some(index) => {
            if known == 0 || size % known != 0 {
                return Err(mismatch);
            }
            dims.values[index] = size / known;
        }
        None if known != size => return Err(mismatch),
        None => {}
    }
    // NumPy bounds the byte size over the non-zero dimensions.
    dims.as_slice()
        .iter()
        .filter(|dim| **dim != 0)
        .try_fold(dtype.item_size as i64, |acc, dim| acc.checked_mul(*dim))
        .ok_or(Error::InvalidNdArray("array is too big"))?;
    Ok(dims)
}

/// `numpy.frombuffer(data, dtype).reshape(shape)`.
pub(super) fn reshape<'a>(
    dtype: DType,
    data: &'a [u8],
    shape: Shallow<'_>,
) -> Result<NdArray<'a>, Error> {
    let dims = resolve_shape(dtype, data, shape)?;
    Ok(NdArray {
        dtype,
        shape: dims.as_slice().iter().map(|dim| *dim as usize).collect(),
        data,
    })
}

/// Whether [`reshape`] would succeed, without allocating.
pub(super) fn reshape_check(dtype: DType, data: &[u8], shape: Shallow<'_>) -> Result<(), Error> {
    resolve_shape(dtype, data, shape).map(|_| ())
}

/// Whether [`scalar_from_bytes`] would succeed, without allocating.
pub(super) fn scalar_check(dtype: DType, data: &[u8]) -> Result<(), Error> {
    let Some(element) = data.get(..dtype.item_size) else {
        return Err(Error::InvalidNdArray("array has no first element"));
    };
    if dtype.kind == DTypeKind::Str {
        WideStr::new(element, dtype.byte_order == ByteOrder::Big)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Scalar constructors: `dtype.type(data)`
// ---------------------------------------------------------------------------

fn int_range(dtype: DType) -> (i128, i128) {
    let bits = 8 * dtype.item_size as u32;
    match dtype.kind {
        DTypeKind::UInt => (0, (1i128 << bits) - 1),
        _ => (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1),
    }
}

fn int_scalar<'a>(dtype: DType, value: i128) -> Option<ScalarValue<'a>> {
    let (low, high) = int_range(dtype);
    if !(low..=high).contains(&value) {
        return None;
    }
    Some(match i64::try_from(value) {
        Ok(value) => ScalarValue::Int(value),
        Err(_) => ScalarValue::UInt(value as u64),
    })
}

/// One leaf through the constructor of `dtype`'s scalar type. `None` means
/// the constructor raises.
fn construct_leaf<'a>(dtype: DType, token: Token<'a>) -> Option<ScalarValue<'a>> {
    let text = |bytes: &'a [u8]| std::str::from_utf8(bytes).ok();
    match dtype.kind {
        DTypeKind::Bool => Some(ScalarValue::Bool(match token {
            Token::Nil => false,
            Token::Bool(value) => value,
            Token::Int(value) => value != 0,
            Token::UInt(_) => true,
            Token::Float(value) => value != 0.0,
            Token::Str(bytes) | Token::Bin(bytes) => !bytes.is_empty(),
            _ => true,
        })),
        DTypeKind::Int | DTypeKind::UInt => {
            let value = match token {
                Token::Bool(value) => value as i128,
                Token::Int(value) => value as i128,
                Token::UInt(value) => value as i128,
                Token::Float(value) => python::int_from_float(value)?.to_i128()?,
                Token::Str(bytes) => python::int_from_str(text(bytes)?)?.to_i128()?,
                Token::Bin(bytes) => python::int_from_bytes(bytes)?.to_i128()?,
                _ => return None,
            };
            int_scalar(dtype, value)
        }
        DTypeKind::Float => {
            let extended = dtype.item_size == 16;
            let value = match token {
                Token::Nil => f64::NAN,
                Token::Bool(value) => value as u8 as f64,
                Token::Int(value) => value as f64,
                Token::UInt(value) => value as f64,
                Token::Float(value) => value,
                Token::Str(bytes) if extended => python::longdouble_from_ascii(bytes)?,
                Token::Bin(bytes) if extended => python::longdouble_from_ascii(bytes)?,
                Token::Str(bytes) => python::float_from_str(text(bytes)?)?,
                Token::Bin(bytes) => python::float_from_bytes(bytes)?,
                _ => return None,
            };
            Some(ScalarValue::Float(match dtype.item_size {
                4 => value as f32 as f64,
                _ => value,
            }))
        }
        DTypeKind::Bytes => Some(match token {
            Token::Str(bytes) if bytes.is_ascii() => ScalarValue::Bytes(Cow::Borrowed(bytes)),
            Token::Str(_) => return None,
            Token::Bin(bytes) => ScalarValue::Bytes(Cow::Borrowed(bytes)),
            Token::Nil => ScalarValue::Bytes(Cow::Borrowed(b"None")),
            // `bytes(n)` is `n` NUL bytes; other values go through `str()`.
            Token::Bool(value) => ScalarValue::Opaque { truthy: value },
            Token::Int(value) => ScalarValue::Opaque { truthy: value != 0 },
            _ => ScalarValue::Opaque { truthy: true },
        }),
        DTypeKind::Str => Some(match token {
            Token::Str(bytes) => ScalarValue::Str(Cow::Borrowed(text(bytes)?)),
            Token::Nil => ScalarValue::Str(Cow::Borrowed("None")),
            Token::Bool(true) => ScalarValue::Str(Cow::Borrowed("True")),
            Token::Bool(false) => ScalarValue::Str(Cow::Borrowed("False")),
            Token::Int(value) => ScalarValue::Str(Cow::Owned(value.to_string())),
            Token::UInt(value) => ScalarValue::Str(Cow::Owned(value.to_string())),
            Token::Float(value) => ScalarValue::Str(Cow::Owned(python::float_str(value))),
            Token::Bin(bytes) if bytes.len() <= TEXT_LIMIT => {
                ScalarValue::Str(Cow::Owned(python::bytes_repr(bytes)))
            }
            _ => ScalarValue::Opaque { truthy: true },
        }),
        DTypeKind::Timedelta => Some(ScalarValue::Timedelta(match token {
            Token::Nil => i64::MIN,
            Token::Bool(value) => value as i64,
            Token::Int(value) => value,
            Token::Str(bytes) | Token::Bin(bytes) => match bytes {
                b"" => i64::MIN,
                _ if bytes.eq_ignore_ascii_case(b"nat") => i64::MIN,
                _ => {
                    let (sign, digits) = match bytes {
                        [b'-', rest @ ..] => (-1, rest),
                        [b'+', rest @ ..] => (1, rest),
                        _ => (1, bytes),
                    };
                    if digits.is_empty() || !digits.iter().all(u8::is_ascii_digit) {
                        return None;
                    }
                    sign * text(digits)?.parse::<i64>().ok()?
                }
            },
            _ => return None,
        })),
        DTypeKind::Datetime => match token {
            Token::Nil | Token::Ext(-1, _) => Some(ScalarValue::Opaque { truthy: true }),
            Token::Str(bytes) | Token::Bin(bytes) if iso_datetime_ok(bytes) => {
                Some(ScalarValue::Opaque { truthy: true })
            }
            _ => None,
        },
    }
}

/// Whether NumPy parses `text` as a datetime: empty or `NaT`, `now`,
/// `today`, or an ISO 8601 date with an optional time and UTC offset.
fn iso_datetime_ok(text: &[u8]) -> bool {
    if text.is_empty()
        || text.eq_ignore_ascii_case(b"nat")
        || text.eq_ignore_ascii_case(b"now")
        || text.eq_ignore_ascii_case(b"today")
    {
        return true;
    }
    let Ok(text) = std::str::from_utf8(text) else {
        return false;
    };
    let body = text.strip_prefix(['+', '-']).unwrap_or(text);
    let (date, time) = match body.find(['T', ' ']) {
        Some(index) => (&body[..index], Some(&body[index + 1..])),
        None => (body, None),
    };
    let number = |part: &str, len: Option<usize>, low: u32, high: u32| {
        (len.is_none_or(|len| part.len() == len)
            && !part.is_empty()
            && part.bytes().all(|b| b.is_ascii_digit()))
        .then(|| part.parse::<u32>().ok())
        .flatten()
        .filter(|value| (low..=high).contains(value))
    };
    let mut parts = date.split('-');
    let Some(year) = parts
        .next()
        .and_then(|part| number(part, None, 0, u32::MAX))
    else {
        return false;
    };
    let month = match parts.next() {
        Some(part) => match number(part, Some(2), 1, 12) {
            Some(month) => Some(month),
            None => return false,
        },
        None => None,
    };
    let day = parts.next();
    if parts.next().is_some() || (time.is_some() && day.is_none()) {
        return false;
    }
    if let (Some(month), Some(day)) = (month, day) {
        let leap =
            year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400));
        let days = match month {
            2 if leap => 29,
            2 => 28,
            4 | 6 | 9 | 11 => 30,
            _ => 31,
        };
        if number(day, Some(2), 1, days).is_none() {
            return false;
        }
    }
    let Some(time) = time else {
        return true;
    };
    // hh[:mm[:ss[.fraction]]] then `Z` or a +hh[:mm] offset.
    let zone = time.find(['Z', '+', '-']).unwrap_or(time.len());
    let (clock, offset) = time.split_at(zone);
    let offset_ok = match offset {
        "" | "Z" => true,
        _ => {
            let digits = offset[1..].bytes().filter(|b| *b != b':');
            matches!(digits.clone().count(), 2 | 4) && digits.clone().all(|b| b.is_ascii_digit())
        }
    };
    let (clock, fraction) = clock.split_once('.').unwrap_or((clock, "0"));
    let mut fields = clock.split(':');
    let hour = fields.next().and_then(|part| number(part, Some(2), 0, 23));
    let minute = fields.next().map(|part| number(part, Some(2), 0, 59));
    let second = fields.next().map(|part| number(part, Some(2), 0, 59));
    offset_ok
        && hour.is_some()
        && minute.is_none_or(|minute| minute.is_some())
        && second.is_none_or(|second| second.is_some())
        && fields.next().is_none()
        && !fraction.is_empty()
        && fraction.bytes().all(|b| b.is_ascii_digit())
}

/// What NumPy makes of a nested list given to a scalar constructor.
struct ListScan<'a> {
    dtype: DType,
    shape: [usize; MAX_DIMS],
    dims: usize,
    leaves: usize,
    /// The first leaf, kept only when asked for.
    first: Option<ScalarValue<'a>>,
    keep: bool,
}

impl<'a> ListScan<'a> {
    fn new(dtype: DType, keep: bool) -> Self {
        Self {
            dtype,
            shape: [0; MAX_DIMS],
            dims: 0,
            leaves: 0,
            first: None,
            keep,
        }
    }

    /// Discovers the shape of the list of `len` items at `reader` and runs
    /// every leaf through the scalar constructor. `false` means the nesting
    /// is ragged or deeper than NumPy's 64 dimensions, or a leaf is refused.
    fn scan(&mut self, len: u32, reader: &mut Reader<'a>, depth: usize) -> Result<bool, Error> {
        if depth >= MAX_DIMS {
            return Ok(false);
        }
        if depth < self.dims {
            if self.shape[depth] != len as usize {
                return Ok(false);
            }
        } else if depth == self.dims {
            self.shape[depth] = len as usize;
            self.dims += 1;
        } else {
            return Ok(false);
        }
        for _ in 0..len {
            let mut probe = reader.clone();
            match probe.token()? {
                Token::Array(inner) => {
                    // A list where a sibling level held leaves is ragged.
                    if self.leaves > 0 && self.dims == depth + 1 {
                        return Ok(false);
                    }
                    *reader = probe;
                    if !self.scan(inner, reader, depth + 1)? {
                        return Ok(false);
                    }
                }
                token => {
                    if self.dims != depth + 1 {
                        return Ok(false);
                    }
                    let leaf = match token {
                        Token::Map(_) => {
                            reader.skip(0, false)?;
                            construct_leaf(self.dtype, Token::Ext(0, &[]))
                        }
                        token => {
                            *reader = probe;
                            construct_leaf(self.dtype, token)
                        }
                    };
                    let Some(leaf) = leaf else {
                        return Ok(false);
                    };
                    if self.keep && self.leaves == 0 {
                        self.first = Some(leaf);
                    }
                    self.leaves += 1;
                }
            }
        }
        Ok(true)
    }

    fn shape(&self) -> &[usize] {
        &self.shape[..self.dims]
    }
}

const REJECTED: Error = Error::InvalidNdArray("scalar data does not fit its dtype");

/// `dtype.type(data)` for an openpi-client scalar marker.
pub(super) fn construct<'a>(dtype: DType, data: Shallow<'a>) -> Result<Value<'a>, Error> {
    let scalar = |value| Value::Scalar(Box::new(Scalar { dtype, value }));
    match data {
        Shallow::Scalar(token) => construct_leaf(dtype, token).map(scalar).ok_or(REJECTED),
        // `str_` takes `str()` of anything; the others index a dict or fail.
        Shallow::Map(len, _) => match dtype.kind {
            DTypeKind::Bool => Ok(scalar(ScalarValue::Bool(len > 0))),
            DTypeKind::Bytes => Ok(scalar(ScalarValue::Opaque { truthy: len > 0 })),
            DTypeKind::Str => Ok(scalar(ScalarValue::Opaque { truthy: true })),
            _ => Err(REJECTED),
        },
        Shallow::Array(len, mut reader) => match dtype.kind {
            DTypeKind::Str => Ok(scalar(ScalarValue::Opaque { truthy: true })),
            DTypeKind::Datetime | DTypeKind::Timedelta => Err(REJECTED),
            _ => {
                let mut list = ListScan::new(dtype, true);
                if !list.scan(len, &mut reader, 0)? {
                    return Err(REJECTED);
                }
                let single = match list.shape().iter().product::<usize>() {
                    1 => list.first.take(),
                    _ => None,
                };
                Ok(Value::ArrayLike(Box::new(ArrayLike {
                    dtype,
                    shape: list.shape().to_vec(),
                    single,
                })))
            }
        },
    }
}

/// Whether [`construct`] would succeed, without allocating.
pub(super) fn construct_check(dtype: DType, data: Shallow<'_>) -> Result<(), Error> {
    let accepted = match data {
        // `str_` takes `str()` of any scalar.
        Shallow::Scalar(token) => {
            dtype.kind == DTypeKind::Str || construct_leaf(dtype, token).is_some()
        }
        Shallow::Map(..) => matches!(
            dtype.kind,
            DTypeKind::Bool | DTypeKind::Bytes | DTypeKind::Str
        ),
        Shallow::Array(len, mut reader) => match dtype.kind {
            DTypeKind::Str => true,
            DTypeKind::Datetime | DTypeKind::Timedelta => false,
            _ => ListScan::new(dtype, false).scan(len, &mut reader, 0)?,
        },
    };
    if accepted { Ok(()) } else { Err(REJECTED) }
}
