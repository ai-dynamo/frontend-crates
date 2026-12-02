// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! **Experimental.** OpenPI robot-policy WebSocket protocol, as served by
//! vLLM-Omni at `WS /v1/realtime/robot/openpi`.
//!
//! This module is exempt from the crate's stability guarantees: anything here
//! may change or be removed in any release. It is compiled only with the
//! `experimental-openpi` feature.
//!
//! # Wire format
//!
//! Every protocol frame is a binary WebSocket message holding one MessagePack
//! value. NumPy arrays and scalars travel as marker maps in one of two
//! dialects, and marker keys may be MessagePack `str` or `bin`:
//!
//! | Dialect | ndarray | scalar |
//! |---|---|---|
//! | openpi-client | `{__ndarray__: true, data, dtype, shape}` | `{__npgeneric__: true, data, dtype}` |
//! | legacy vLLM | `{nd: true, type, kind, shape, data}` | `{nd: false, type, kind, data}` |
//!
//! The server emits only the openpi-client dialect and accepts both.
//!
//! # Conversation
//!
//! 1. On connect the server sends its [`PolicyServerConfig`].
//! 2. The client sends a request map. [`RequestEnvelope::peek`] reads its
//!    routing keys without touching the observation arrays; [`Observation`]
//!    decodes all of it.
//! 3. The server answers each request with one [`ServerMessage`].
//!
//! A server with no robot policy instead accepts the socket, sends one JSON
//! *text* frame ([`TextError`]), and closes. The reference server ignores
//! client text frames and empty binary frames, and rejects frames larger than
//! [`MAX_PAYLOAD_BYTES`].
//!
//! # Differences from the reference decoder
//!
//! The reference is Python (`msgspec` plus NumPy). This module is stricter in
//! a few places, always by returning an [`Error`] where Python would accept:
//!
//! - dtypes are limited to bool, signed and unsigned integers, and floats of
//!   1, 2, 4 or 8 bytes, spelled as an array-protocol string (`<f4`, `|u1`) or
//!   a NumPy name (`float32`); a shape entry of `-1` is not inferred;
//! - MessagePack extension values are not decoded (they can still be skipped);
//! - top-level request and handshake keys must be `str`;
//! - `session_id`, `seed` and `sampling_params` accept the types documented on
//!   [`RequestEnvelope`], not everything Python's `str()` and `int()` take.

use std::borrow::Cow;
use std::fmt;

use rmp::Marker;
use rmp::encode as enc;
use serde::{Deserialize, Serialize};

/// WebSocket path of the OpenPI robot-policy endpoint.
pub const PATH: &str = "/v1/realtime/robot/openpi";

/// Largest request frame the reference server decodes (64 MiB).
pub const MAX_PAYLOAD_BYTES: usize = 64 * 1024 * 1024;

/// Session id used when neither the request nor the connection supplies one.
pub const DEFAULT_SESSION_ID: &str = "default";

/// Deepest container nesting [`Value`] decoding follows.
pub const MAX_DEPTH: usize = 32;

/// Decode or encode failure.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The frame is larger than [`MAX_PAYLOAD_BYTES`].
    #[error("OpenPI payload of {len} bytes exceeds the {MAX_PAYLOAD_BYTES} byte limit")]
    PayloadTooLarge {
        /// Frame length in bytes.
        len: usize,
    },
    /// The frame ended inside a value.
    #[error("MessagePack value truncated at byte {offset}")]
    Truncated {
        /// Offset at which more bytes were needed.
        offset: usize,
    },
    /// The reserved MessagePack marker `0xc1`.
    #[error("invalid MessagePack marker at byte {offset}")]
    InvalidMarker {
        /// Offset of the marker.
        offset: usize,
    },
    /// A `str` value that is not UTF-8.
    #[error("MessagePack string at byte {offset} is not valid UTF-8")]
    InvalidUtf8 {
        /// Offset of the string's first byte.
        offset: usize,
    },
    /// A MessagePack extension value where a decoded value is required.
    #[error("unsupported MessagePack extension value at byte {offset}")]
    UnsupportedExt {
        /// Offset of the extension marker.
        offset: usize,
    },
    /// Containers nested deeper than [`MAX_DEPTH`].
    #[error("MessagePack nesting exceeds {MAX_DEPTH} levels")]
    DepthLimitExceeded,
    /// Bytes follow the top-level value.
    #[error("trailing bytes after the MessagePack value at byte {offset}")]
    TrailingBytes {
        /// Offset of the first trailing byte.
        offset: usize,
    },
    /// The top-level value of a request or handshake is not a map.
    #[error("top-level MessagePack value is not a map")]
    NotAMap,
    /// A top-level key of a request or handshake is not a `str`.
    #[error("top-level map key is not a string")]
    NonStringKey,
    /// A NumPy marker map is malformed.
    #[error("invalid NumPy marker: {0}")]
    InvalidNdArray(&'static str),
    /// A NumPy dtype this module does not decode.
    #[error("unsupported dtype: {0}")]
    UnsupportedDtype(String),
    /// A request field holds a value this module does not accept.
    #[error("invalid `{field}`: {reason}")]
    InvalidField {
        /// Field name, dotted for nested fields.
        field: &'static str,
        /// What was wrong.
        reason: &'static str,
    },
    /// A server frame that is none of the known replies.
    #[error("unexpected server message: {0}")]
    UnexpectedMessage(&'static str),
}

// ---------------------------------------------------------------------------
// MessagePack reader
// ---------------------------------------------------------------------------

/// One MessagePack item: a complete scalar, or the header of a container.
enum Token<'a> {
    Nil,
    Bool(bool),
    Int(i64),
    UInt(u64),
    Float(f64),
    Str(&'a [u8]),
    Bin(&'a [u8]),
    Array(u32),
    Map(u32),
    Ext,
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8], Error> {
        if len > self.buf.len() - self.pos {
            return Err(Error::Truncated {
                offset: self.buf.len(),
            });
        }
        let bytes = &self.buf[self.pos..self.pos + len];
        self.pos += len;
        Ok(bytes)
    }

    fn fixed<const N: usize>(&mut self) -> Result<[u8; N], Error> {
        let mut out = [0u8; N];
        out.copy_from_slice(self.take(N)?);
        Ok(out)
    }

    fn len8(&mut self) -> Result<usize, Error> {
        Ok(self.fixed::<1>()?[0] as usize)
    }

    fn len16(&mut self) -> Result<u32, Error> {
        Ok(u16::from_be_bytes(self.fixed()?) as u32)
    }

    fn len32(&mut self) -> Result<u32, Error> {
        Ok(u32::from_be_bytes(self.fixed()?))
    }

    fn ext(&mut self, len: usize) -> Result<Token<'a>, Error> {
        // One type byte, then the payload.
        self.take(1)?;
        self.take(len)?;
        Ok(Token::Ext)
    }

    /// Reads the next item. Scalars are consumed whole (strings and binaries
    /// borrowed); for containers only the header is consumed.
    fn token(&mut self) -> Result<Token<'a>, Error> {
        let offset = self.pos;
        let marker = Marker::from_u8(self.fixed::<1>()?[0]);
        Ok(match marker {
            Marker::Null => Token::Nil,
            Marker::True => Token::Bool(true),
            Marker::False => Token::Bool(false),
            Marker::FixPos(v) => Token::Int(v as i64),
            Marker::FixNeg(v) => Token::Int(v as i64),
            Marker::U8 => Token::Int(self.fixed::<1>()?[0] as i64),
            Marker::U16 => Token::Int(u16::from_be_bytes(self.fixed()?) as i64),
            Marker::U32 => Token::Int(u32::from_be_bytes(self.fixed()?) as i64),
            Marker::U64 => {
                let v = u64::from_be_bytes(self.fixed()?);
                i64::try_from(v).map_or(Token::UInt(v), Token::Int)
            }
            Marker::I8 => Token::Int(i8::from_be_bytes(self.fixed()?) as i64),
            Marker::I16 => Token::Int(i16::from_be_bytes(self.fixed()?) as i64),
            Marker::I32 => Token::Int(i32::from_be_bytes(self.fixed()?) as i64),
            Marker::I64 => Token::Int(i64::from_be_bytes(self.fixed()?)),
            Marker::F32 => Token::Float(f32::from_be_bytes(self.fixed()?) as f64),
            Marker::F64 => Token::Float(f64::from_be_bytes(self.fixed()?)),
            Marker::FixStr(len) => Token::Str(self.take(len as usize)?),
            Marker::Str8 => {
                let len = self.len8()?;
                Token::Str(self.take(len)?)
            }
            Marker::Str16 => {
                let len = self.len16()?;
                Token::Str(self.take(len as usize)?)
            }
            Marker::Str32 => {
                let len = self.len32()?;
                Token::Str(self.take(len as usize)?)
            }
            Marker::Bin8 => {
                let len = self.len8()?;
                Token::Bin(self.take(len)?)
            }
            Marker::Bin16 => {
                let len = self.len16()?;
                Token::Bin(self.take(len as usize)?)
            }
            Marker::Bin32 => {
                let len = self.len32()?;
                Token::Bin(self.take(len as usize)?)
            }
            Marker::FixArray(len) => Token::Array(len as u32),
            Marker::Array16 => Token::Array(self.len16()?),
            Marker::Array32 => Token::Array(self.len32()?),
            Marker::FixMap(len) => Token::Map(len as u32),
            Marker::Map16 => Token::Map(self.len16()?),
            Marker::Map32 => Token::Map(self.len32()?),
            Marker::FixExt1 => self.ext(1)?,
            Marker::FixExt2 => self.ext(2)?,
            Marker::FixExt4 => self.ext(4)?,
            Marker::FixExt8 => self.ext(8)?,
            Marker::FixExt16 => self.ext(16)?,
            Marker::Ext8 => {
                let len = self.len8()?;
                self.ext(len)?
            }
            Marker::Ext16 => {
                let len = self.len16()?;
                self.ext(len as usize)?
            }
            Marker::Ext32 => {
                let len = self.len32()?;
                self.ext(len as usize)?
            }
            Marker::Reserved => return Err(Error::InvalidMarker { offset }),
        })
    }

    /// Skips one whole value without recursion, allocation, or copying.
    fn skip_value(&mut self) -> Result<(), Error> {
        let mut pending: u64 = 1;
        while pending > 0 {
            pending -= 1;
            let children = match self.token()? {
                Token::Array(len) => len as u64,
                Token::Map(len) => 2 * len as u64,
                _ => 0,
            };
            pending = pending.checked_add(children).ok_or(Error::Truncated {
                offset: self.buf.len(),
            })?;
        }
        Ok(())
    }

    /// Bounds a claimed element count by what the remaining bytes could hold.
    fn capacity(&self, claimed: u32, min_item_bytes: usize) -> usize {
        (claimed as usize).min((self.buf.len() - self.pos) / min_item_bytes)
    }

    fn value(&mut self, depth: usize) -> Result<Value<'a>, Error> {
        let offset = self.pos;
        Ok(match self.token()? {
            Token::Nil => Value::Nil,
            Token::Bool(v) => Value::Bool(v),
            Token::Int(v) => Value::Int(v),
            Token::UInt(v) => Value::UInt(v),
            Token::Float(v) => Value::Float(v),
            Token::Str(bytes) => Value::Str(utf8(bytes, offset)?),
            Token::Bin(bytes) => Value::Bin(bytes),
            Token::Ext => return Err(Error::UnsupportedExt { offset }),
            Token::Array(len) => {
                if depth >= MAX_DEPTH {
                    return Err(Error::DepthLimitExceeded);
                }
                let mut items = Vec::with_capacity(self.capacity(len, 1));
                for _ in 0..len {
                    items.push(self.value(depth + 1)?);
                }
                Value::Array(items)
            }
            Token::Map(len) => {
                if depth >= MAX_DEPTH {
                    return Err(Error::DepthLimitExceeded);
                }
                let mut entries = Vec::with_capacity(self.capacity(len, 2));
                for _ in 0..len {
                    let key = self.value(depth + 1)?;
                    entries.push((key, self.value(depth + 1)?));
                }
                decode_marker(entries)?
            }
        })
    }

    fn finish(&self) -> Result<(), Error> {
        if self.pos == self.buf.len() {
            Ok(())
        } else {
            Err(Error::TrailingBytes { offset: self.pos })
        }
    }
}

fn utf8(bytes: &[u8], offset: usize) -> Result<&str, Error> {
    std::str::from_utf8(bytes).map_err(|_| Error::InvalidUtf8 { offset })
}

fn check_len(frame: &[u8]) -> Result<(), Error> {
    if frame.len() > MAX_PAYLOAD_BYTES {
        return Err(Error::PayloadTooLarge { len: frame.len() });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Values and NumPy markers
// ---------------------------------------------------------------------------

/// A decoded MessagePack value, with NumPy marker maps already recognized.
///
/// Strings, binaries and array data borrow from the frame.
#[derive(Debug, Clone, PartialEq)]
pub enum Value<'a> {
    /// `nil`.
    Nil,
    /// A boolean.
    Bool(bool),
    /// An integer that fits `i64`.
    Int(i64),
    /// An integer above `i64::MAX`.
    UInt(u64),
    /// A float; 32-bit values are widened.
    Float(f64),
    /// A UTF-8 string.
    Str(&'a str),
    /// A binary blob.
    Bin(&'a [u8]),
    /// An array.
    Array(Vec<Value<'a>>),
    /// A map that is not a NumPy marker, in wire order.
    Map(Vec<(Value<'a>, Value<'a>)>),
    /// A NumPy array marker, either dialect.
    NdArray(NdArray<'a>),
    /// A NumPy scalar marker, either dialect.
    Scalar(Scalar),
}

impl<'a> Value<'a> {
    /// The string, if this is a `str`.
    pub fn as_str(&self) -> Option<&'a str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    /// The array, if this is a NumPy array marker.
    pub fn as_ndarray(&self) -> Option<&NdArray<'a>> {
        match self {
            Value::NdArray(array) => Some(array),
            _ => None,
        }
    }

    /// The integer, if this is one that fits `i64`.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Int(v) => Some(*v),
            _ => None,
        }
    }

    /// Decodes one frame holding exactly one value.
    pub fn decode(frame: &'a [u8]) -> Result<Self, Error> {
        check_len(frame)?;
        let mut reader = Reader::new(frame);
        let value = reader.value(0)?;
        reader.finish()?;
        Ok(value)
    }

    /// Python truthiness, which the reference uses for `nd` and for
    /// `session_id` / `sampling_params` fallbacks.
    fn truthy(&self) -> bool {
        match self {
            Value::Nil => false,
            Value::Bool(v) => *v,
            Value::Int(v) => *v != 0,
            Value::UInt(_) => true,
            Value::Float(v) => *v != 0.0,
            Value::Str(s) => !s.is_empty(),
            Value::Bin(b) => !b.is_empty(),
            Value::Array(items) => !items.is_empty(),
            Value::Map(entries) => !entries.is_empty(),
            Value::NdArray(_) => true,
            Value::Scalar(scalar) => match scalar.value {
                ScalarValue::Bool(v) => v,
                ScalarValue::Int(v) => v != 0,
                ScalarValue::UInt(v) => v != 0,
                ScalarValue::Float(v) => v != 0.0,
            },
        }
    }
}

/// Element kind of a [`DType`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DTypeKind {
    /// NumPy kind `b`.
    Bool,
    /// NumPy kind `i`.
    Int,
    /// NumPy kind `u`.
    UInt,
    /// NumPy kind `f`.
    Float,
}

impl DTypeKind {
    /// The NumPy kind character.
    pub fn as_char(self) -> char {
        match self {
            DTypeKind::Bool => 'b',
            DTypeKind::Int => 'i',
            DTypeKind::UInt => 'u',
            DTypeKind::Float => 'f',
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

/// A NumPy dtype restricted to fixed-size numeric and boolean elements.
///
/// [`fmt::Display`] prints NumPy's `dtype.str` form, such as `<f4` or `|u1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DType {
    /// Element kind.
    pub kind: DTypeKind,
    /// Element size in bytes: 1, 2, 4 or 8.
    pub item_size: usize,
    /// Byte order; always the native order for single-byte elements.
    pub byte_order: ByteOrder,
}

impl DType {
    /// Little-endian `float32`, the action dtype.
    pub const F32_LE: DType = DType {
        kind: DTypeKind::Float,
        item_size: 4,
        byte_order: ByteOrder::Little,
    };

    /// Parses an array-protocol string (`<f4`, `|u1`, `i8`) or a NumPy scalar
    /// type name (`float32`, `uint8`, `bool`).
    ///
    /// A missing or `=` byte order means the order of the decoding host, as
    /// in NumPy.
    pub fn parse(text: &str) -> Result<Self, Error> {
        let unsupported = || Error::UnsupportedDtype(text.to_owned());
        let named = |kind, item_size| DType {
            kind,
            item_size,
            byte_order: ByteOrder::NATIVE,
        };
        match text {
            "bool" | "?" => return Ok(named(DTypeKind::Bool, 1)),
            "int8" => return Ok(named(DTypeKind::Int, 1)),
            "int16" => return Ok(named(DTypeKind::Int, 2)),
            "int32" => return Ok(named(DTypeKind::Int, 4)),
            "int64" => return Ok(named(DTypeKind::Int, 8)),
            "uint8" => return Ok(named(DTypeKind::UInt, 1)),
            "uint16" => return Ok(named(DTypeKind::UInt, 2)),
            "uint32" => return Ok(named(DTypeKind::UInt, 4)),
            "uint64" => return Ok(named(DTypeKind::UInt, 8)),
            "float16" => return Ok(named(DTypeKind::Float, 2)),
            "float32" => return Ok(named(DTypeKind::Float, 4)),
            "float64" => return Ok(named(DTypeKind::Float, 8)),
            _ => {}
        }
        let (byte_order, rest) = match text.as_bytes().first() {
            Some(b'<') => (ByteOrder::Little, &text[1..]),
            Some(b'>') => (ByteOrder::Big, &text[1..]),
            Some(b'|' | b'=') => (ByteOrder::NATIVE, &text[1..]),
            _ => (ByteOrder::NATIVE, text),
        };
        let kind = match rest.as_bytes().first() {
            Some(b'b') => DTypeKind::Bool,
            Some(b'i') => DTypeKind::Int,
            Some(b'u') => DTypeKind::UInt,
            Some(b'f') => DTypeKind::Float,
            _ => return Err(unsupported()),
        };
        let item_size = match (kind, &rest[1..]) {
            (_, "1") if kind != DTypeKind::Float => 1,
            (_, "2") if kind != DTypeKind::Bool => 2,
            (_, "4") if kind != DTypeKind::Bool => 4,
            (_, "8") if kind != DTypeKind::Bool => 8,
            _ => return Err(unsupported()),
        };
        Ok(DType {
            kind,
            item_size,
            byte_order: if item_size == 1 {
                ByteOrder::NATIVE
            } else {
                byte_order
            },
        })
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let order = match (self.item_size, self.byte_order) {
            (1, _) => '|',
            (_, ByteOrder::Little) => '<',
            (_, ByteOrder::Big) => '>',
        };
        write!(f, "{order}{}{}", self.kind.as_char(), self.item_size)
    }
}

/// A NumPy array whose element bytes borrow from the frame.
///
/// `data.len()` always equals the product of `shape` times
/// `dtype.item_size` for decoded arrays.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NdArray<'a> {
    /// Element type.
    pub dtype: DType,
    /// Dimensions, outermost first.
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
        self.data.len() / self.dtype.item_size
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

    /// Appends the openpi-client marker map for this array to `out`.
    ///
    /// The key order and encodings follow the reference server's encoder; a
    /// test checks the result byte for byte against a captured action reply.
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), Error> {
        if self.data.len() > MAX_PAYLOAD_BYTES {
            return Err(Error::PayloadTooLarge {
                len: self.data.len(),
            });
        }
        let dtype = self.dtype.to_string();
        out.reserve(self.data.len() + 64);
        write(enc::write_map_len(out, 4));
        write(enc::write_bin(out, b"__ndarray__"));
        write(enc::write_bool(out, true));
        write(enc::write_bin(out, b"data"));
        write(enc::write_bin(out, self.data));
        write(enc::write_bin(out, b"dtype"));
        write(enc::write_str(out, &dtype));
        write(enc::write_bin(out, b"shape"));
        write(enc::write_array_len(out, self.shape.len() as u32));
        for dim in &self.shape {
            write(enc::write_uint(out, *dim as u64));
        }
        Ok(())
    }
}

/// Writes to a `Vec<u8>` cannot fail; this drops the unreachable error.
fn write<T, E>(result: Result<T, E>) {
    debug_assert!(result.is_ok());
}

/// Value of a NumPy [`Scalar`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScalarValue {
    /// A boolean.
    Bool(bool),
    /// A signed integer.
    Int(i64),
    /// An unsigned integer.
    UInt(u64),
    /// A float.
    Float(f64),
}

/// A NumPy scalar, from either marker dialect.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scalar {
    /// Element type the sender declared.
    pub dtype: DType,
    /// The value, in the variant matching `dtype.kind`.
    pub value: ScalarValue,
}

impl Scalar {
    /// The value as `i64` if it is an integer in range.
    pub fn as_i64(&self) -> Option<i64> {
        match self.value {
            ScalarValue::Int(v) => Some(v),
            ScalarValue::UInt(v) => i64::try_from(v).ok(),
            _ => None,
        }
    }

    /// First element of a legacy scalar marker's raw bytes.
    fn from_bytes(dtype: DType, data: &[u8]) -> Result<Self, Error> {
        if !data.len().is_multiple_of(dtype.item_size) || data.is_empty() {
            return Err(Error::InvalidNdArray(
                "scalar data does not hold an element",
            ));
        }
        let mut raw = [0u8; 8];
        let size = dtype.item_size;
        // Lay the element out as little-endian in the low bytes.
        raw[..size].copy_from_slice(&data[..size]);
        if dtype.byte_order == ByteOrder::Big {
            raw[..size].reverse();
        }
        let bits = u64::from_le_bytes(raw);
        let shift = 64 - 8 * size as u32;
        let value = match dtype.kind {
            DTypeKind::Bool => ScalarValue::Bool(bits != 0),
            DTypeKind::UInt => ScalarValue::UInt(bits),
            DTypeKind::Int => ScalarValue::Int(((bits << shift) as i64) >> shift),
            DTypeKind::Float => ScalarValue::Float(match size {
                4 => f32::from_bits(bits as u32) as f64,
                8 => f64::from_bits(bits),
                _ => return Err(Error::UnsupportedDtype(dtype.to_string())),
            }),
        };
        Ok(Self { dtype, value })
    }

    /// An openpi-client scalar marker's plain MessagePack value.
    fn from_value(dtype: DType, data: &Value<'_>) -> Result<Self, Error> {
        let invalid = Error::InvalidNdArray("scalar data does not fit its dtype");
        let bits = 8 * dtype.item_size as u32;
        let value = match dtype.kind {
            DTypeKind::Bool => match data {
                Value::Bool(_) | Value::Int(_) | Value::UInt(_) | Value::Float(_) => {
                    ScalarValue::Bool(data.truthy())
                }
                _ => return Err(invalid),
            },
            DTypeKind::Float => ScalarValue::Float(match data {
                Value::Bool(v) => *v as u8 as f64,
                Value::Int(v) => *v as f64,
                Value::UInt(v) => *v as f64,
                Value::Float(v) => *v,
                _ => return Err(invalid),
            }),
            DTypeKind::Int => {
                let v = match data {
                    Value::Bool(v) => *v as i64,
                    Value::Int(v) => *v,
                    _ => return Err(invalid),
                };
                if bits < 64 && (v < -(1i64 << (bits - 1)) || v >= 1i64 << (bits - 1)) {
                    return Err(invalid);
                }
                ScalarValue::Int(v)
            }
            DTypeKind::UInt => {
                let v = match data {
                    Value::Bool(v) => *v as u64,
                    Value::Int(v) => u64::try_from(*v).map_err(|_| invalid.clone())?,
                    Value::UInt(v) => *v,
                    _ => return Err(invalid),
                };
                if bits < 64 && v >= 1u64 << bits {
                    return Err(invalid);
                }
                ScalarValue::UInt(v)
            }
        };
        Ok(Self { dtype, value })
    }
}

/// Looks a marker field up the way the reference does: the `str` key wins
/// over the `bin` key, and the last duplicate wins.
fn marker_field<'v, 'a>(entries: &'v [(Value<'a>, Value<'a>)], key: &str) -> Option<&'v Value<'a>> {
    let find = |matches: &dyn Fn(&Value<'a>) -> bool| {
        entries
            .iter()
            .rev()
            .find(|(candidate, _)| matches(candidate))
            .map(|(_, value)| value)
    };
    find(&|candidate| matches!(candidate, Value::Str(s) if *s == key))
        .or_else(|| find(&|candidate| matches!(candidate, Value::Bin(b) if *b == key.as_bytes())))
}

fn marker_text<'a>(value: &Value<'a>) -> Result<&'a str, Error> {
    match value {
        Value::Str(s) => Ok(s),
        Value::Bin(b) => {
            std::str::from_utf8(b).map_err(|_| Error::InvalidNdArray("marker text is not UTF-8"))
        }
        _ => Err(Error::InvalidNdArray("marker text is not a string")),
    }
}

fn marker_shape(value: &Value<'_>) -> Result<Vec<usize>, Error> {
    let Value::Array(dims) = value else {
        return Err(Error::InvalidNdArray("shape is not an array"));
    };
    dims.iter()
        .map(|dim| match dim {
            Value::Int(v) => usize::try_from(*v).ok(),
            _ => None,
        })
        .collect::<Option<Vec<usize>>>()
        .ok_or(Error::InvalidNdArray(
            "shape entry is not a non-negative integer",
        ))
}

fn marker_data<'a>(value: &Value<'a>) -> Result<&'a [u8], Error> {
    match value {
        Value::Bin(bytes) => Ok(bytes),
        _ => Err(Error::InvalidNdArray("data is not binary")),
    }
}

/// Turns a decoded map into an array or scalar if it is a NumPy marker.
///
/// Mirrors the reference order: the legacy dialect is tried first, and a map
/// is a legacy marker only when `nd`, `type`, `kind` and `data` are all
/// present.
fn decode_marker<'a>(entries: Vec<(Value<'a>, Value<'a>)>) -> Result<Value<'a>, Error> {
    let field = |key| marker_field(&entries, key);

    if let (Some(nd), Some(dtype), Some(kind), Some(data)) =
        (field("nd"), field("type"), field("kind"), field("data"))
    {
        let kind = marker_text(kind)?;
        if kind == "V" {
            return Err(Error::UnsupportedDtype("structured arrays".to_owned()));
        }
        let dtype = DType::parse(marker_text(dtype)?)?;
        let mut expected = [0u8; 4];
        if !kind.is_empty() && kind != dtype.kind.as_char().encode_utf8(&mut expected) {
            return Err(Error::InvalidNdArray("kind does not match dtype"));
        }
        let data = marker_data(data)?;
        if !nd.truthy() {
            return Ok(Value::Scalar(Scalar::from_bytes(dtype, data)?));
        }
        let shape = field("shape").ok_or(Error::InvalidNdArray("ndarray marker has no shape"))?;
        return Ok(Value::NdArray(NdArray::new(
            dtype,
            marker_shape(shape)?,
            data,
        )?));
    }

    // The reference accepts `True` and anything equal to 1.
    let flagged = |key| {
        matches!(
            field(key),
            Some(Value::Bool(true) | Value::Int(1)) | Some(Value::Float(1.0))
        )
    };
    if flagged("__ndarray__") {
        let (Some(data), Some(dtype), Some(shape)) =
            (field("data"), field("dtype"), field("shape"))
        else {
            return Err(Error::InvalidNdArray(
                "ndarray marker is missing required fields",
            ));
        };
        return Ok(Value::NdArray(NdArray::new(
            DType::parse(marker_text(dtype)?)?,
            marker_shape(shape)?,
            marker_data(data)?,
        )?));
    }
    if flagged("__npgeneric__") {
        let (Some(data), Some(dtype)) = (field("data"), field("dtype")) else {
            return Err(Error::InvalidNdArray(
                "scalar marker is missing required fields",
            ));
        };
        let dtype = DType::parse(marker_text(dtype)?)?;
        return Ok(Value::Scalar(Scalar::from_value(dtype, data)?));
    }
    Ok(Value::Map(entries))
}

// ---------------------------------------------------------------------------
// Requests
// ---------------------------------------------------------------------------

/// What a request asks the server to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Endpoint {
    /// Run the policy on the observation. Also what a missing `endpoint` key
    /// or any value other than the string `reset` means.
    #[default]
    Infer,
    /// Forget every session seen on this connection.
    Reset,
}

impl Endpoint {
    /// The wire spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Endpoint::Infer => "infer",
            Endpoint::Reset => "reset",
        }
    }
}

/// The optional `sampling_params` map of an inference request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SamplingParams {
    /// How many samples the policy returns. The reference rejects anything
    /// but a positive integer, and rejects values above 1 for single-stage
    /// policies.
    pub n: Option<u32>,
    /// Diffusion step override.
    pub num_inference_steps: Option<i64>,
}

/// The small routing keys of a request, read without decoding observations.
///
/// Reference semantics that callers need to reproduce:
///
/// - `session_id` falls back to the connection's current session and then to
///   [`DEFAULT_SESSION_ID`]; see [`RequestEnvelope::resolve_session_id`]. An
///   empty or otherwise falsy value counts as absent. Strings borrow from the
///   frame; integers are rendered in decimal as Python's `str()` does. Other
///   truthy types are an [`Error::InvalidField`].
/// - `seed` accepts integers, booleans, finite floats (truncated) and NumPy
///   integer scalars, and must fit `i64`.
/// - For [`Endpoint::Reset`] the reference ignores every other key, so the
///   remaining fields are `None` and are not validated.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RequestEnvelope<'a> {
    /// Requested operation.
    pub endpoint: Endpoint,
    /// Session id carried by the request, if any.
    pub session_id: Option<Cow<'a, str>>,
    /// Sampling seed.
    pub seed: Option<i64>,
    /// Sampling overrides; `None` when the key is absent or empty.
    pub sampling_params: Option<SamplingParams>,
}

impl<'a> RequestEnvelope<'a> {
    /// Reads the routing keys of a request frame.
    ///
    /// Only the values of `endpoint`, `session_id`, `seed` and
    /// `sampling_params` are decoded. Every other value, including the
    /// observation arrays, is stepped over using its length prefix: nothing is
    /// copied and no memory proportional to the payload is allocated. For a
    /// request whose `session_id` is a string and which has no
    /// `sampling_params`, this performs no heap allocation at all.
    ///
    /// The frame is never modified or re-encoded; forward the original bytes.
    ///
    /// Because skipped values are not decoded, a frame accepted here can still
    /// be rejected by a full decoder (for example for an unsupported dtype
    /// inside an observation array).
    pub fn peek(frame: &'a [u8]) -> Result<Self, Error> {
        check_len(frame)?;
        let mut reader = Reader::new(frame);
        let Token::Map(len) = reader.token()? else {
            return Err(Error::NotAMap);
        };
        let mut fields = RawFields::default();
        for _ in 0..len {
            let key_start = reader.pos;
            let slot = match reader.token()? {
                Token::Str(key) => fields.slot(key),
                Token::Array(_) | Token::Map(_) => {
                    // A container used as a key: rewind and step over it whole.
                    reader.pos = key_start;
                    reader.skip_value()?;
                    None
                }
                _ => None,
            };
            match slot {
                Some(slot) => *slot = Some(reader.value(0)?),
                None => reader.skip_value()?,
            }
        }
        reader.finish()?;
        fields.into_envelope()
    }

    /// The session this request belongs to, given the session the connection
    /// used last (`None` on a fresh connection or after a reset).
    pub fn resolve_session_id<'s>(&'s self, current: Option<&'s str>) -> &'s str {
        self.session_id
            .as_deref()
            .or(current)
            .unwrap_or(DEFAULT_SESSION_ID)
    }
}

/// Undecoded-to-typed staging for the routing keys; duplicates overwrite, as
/// in a Python dict.
#[derive(Default)]
struct RawFields<'a> {
    endpoint: Option<Value<'a>>,
    session_id: Option<Value<'a>>,
    seed: Option<Value<'a>>,
    sampling_params: Option<Value<'a>>,
}

impl<'a> RawFields<'a> {
    fn slot(&mut self, key: &[u8]) -> Option<&mut Option<Value<'a>>> {
        match key {
            b"endpoint" => Some(&mut self.endpoint),
            b"session_id" => Some(&mut self.session_id),
            b"seed" => Some(&mut self.seed),
            b"sampling_params" => Some(&mut self.sampling_params),
            _ => None,
        }
    }

    fn into_envelope(self) -> Result<RequestEnvelope<'a>, Error> {
        if matches!(self.endpoint, Some(Value::Str("reset"))) {
            return Ok(RequestEnvelope {
                endpoint: Endpoint::Reset,
                ..RequestEnvelope::default()
            });
        }
        Ok(RequestEnvelope {
            endpoint: Endpoint::Infer,
            session_id: session_id(self.session_id)?,
            seed: seed(self.seed)?,
            sampling_params: sampling_params(self.sampling_params)?,
        })
    }
}

fn session_id<'a>(value: Option<Value<'a>>) -> Result<Option<Cow<'a, str>>, Error> {
    let Some(value) = value.filter(Value::truthy) else {
        return Ok(None);
    };
    match value {
        Value::Str(s) => Ok(Some(Cow::Borrowed(s))),
        Value::Int(v) => Ok(Some(Cow::Owned(v.to_string()))),
        Value::UInt(v) => Ok(Some(Cow::Owned(v.to_string()))),
        _ => Err(Error::InvalidField {
            field: "session_id",
            reason: "expected a string or an integer",
        }),
    }
}

fn seed(value: Option<Value<'_>>) -> Result<Option<i64>, Error> {
    let invalid = |reason| Error::InvalidField {
        field: "seed",
        reason,
    };
    let truncate = |v: f64| {
        // Bounds are exact in f64; the upper one is exclusive.
        if v.is_finite() && (-9_223_372_036_854_775_808.0..9_223_372_036_854_775_808.0).contains(&v)
        {
            Ok(v.trunc() as i64)
        } else {
            Err(invalid("float does not fit a 64-bit integer"))
        }
    };
    Ok(Some(match value {
        None | Some(Value::Nil) => return Ok(None),
        Some(Value::Int(v)) => v,
        Some(Value::Bool(v)) => v as i64,
        Some(Value::Float(v)) => truncate(v)?,
        Some(Value::Scalar(scalar)) => match scalar.value {
            ScalarValue::Bool(v) => v as i64,
            ScalarValue::Int(v) => v,
            ScalarValue::UInt(v) => {
                i64::try_from(v).map_err(|_| invalid("does not fit a 64-bit integer"))?
            }
            ScalarValue::Float(v) => truncate(v)?,
        },
        Some(Value::UInt(_)) => return Err(invalid("does not fit a 64-bit integer")),
        Some(_) => return Err(invalid("expected an integer")),
    }))
}

fn sampling_params(value: Option<Value<'_>>) -> Result<Option<SamplingParams>, Error> {
    let Some(value) = value.filter(Value::truthy) else {
        return Ok(None);
    };
    let Value::Map(entries) = value else {
        return Err(Error::InvalidField {
            field: "sampling_params",
            reason: "expected a map",
        });
    };
    let get = |key: &str| {
        entries
            .iter()
            .rev()
            .find(|(candidate, _)| candidate.as_str() == Some(key))
            .map(|(_, value)| value)
    };
    let integer = |value: &Value<'_>| match value {
        Value::Int(v) => Some(*v),
        Value::Scalar(scalar) => scalar.as_i64(),
        _ => None,
    };
    let n = match get("n") {
        None => None,
        Some(value) => Some(
            integer(value)
                .filter(|n| *n >= 1)
                .and_then(|n| u32::try_from(n).ok())
                .ok_or(Error::InvalidField {
                    field: "sampling_params.n",
                    reason: "expected a positive integer",
                })?,
        ),
    };
    let num_inference_steps = match get("num_inference_steps") {
        None | Some(Value::Nil) => None,
        Some(value) => Some(integer(value).ok_or(Error::InvalidField {
            field: "sampling_params.num_inference_steps",
            reason: "expected an integer",
        })?),
    };
    Ok(Some(SamplingParams {
        n,
        num_inference_steps,
    }))
}

/// Decodes a frame whose top-level value is a map with string keys.
fn decode_str_map(frame: &[u8]) -> Result<Vec<(&str, Value<'_>)>, Error> {
    check_len(frame)?;
    let mut reader = Reader::new(frame);
    let Token::Map(len) = reader.token()? else {
        return Err(Error::NotAMap);
    };
    let mut entries = Vec::with_capacity(reader.capacity(len, 2));
    for _ in 0..len {
        let offset = reader.pos;
        let Token::Str(key) = reader.token()? else {
            return Err(Error::NonStringKey);
        };
        entries.push((utf8(key, offset)?, reader.value(1)?));
    }
    reader.finish()?;
    Ok(entries)
}

fn lookup<'v, 'a>(entries: &'v [(&'a str, Value<'a>)], key: &str) -> Option<&'v Value<'a>> {
    entries
        .iter()
        .rev()
        .find(|(candidate, _)| *candidate == key)
        .map(|(_, value)| value)
}

/// A fully decoded request: every top-level key, in wire order.
///
/// Observation keys are policy-specific (for the Cosmos3 DROID policy:
/// `prompt`, `observation/wrist_image_left`, `observation/joint_position`,
/// and so on), so they are exposed as a map, not as fields. Array data
/// borrows from the frame.
#[derive(Debug, Clone, PartialEq)]
pub struct Observation<'a> {
    /// Top-level entries, including the routing keys.
    pub entries: Vec<(&'a str, Value<'a>)>,
}

impl<'a> Observation<'a> {
    /// Decodes a request frame, validating every value in it.
    pub fn decode(frame: &'a [u8]) -> Result<Self, Error> {
        Ok(Self {
            entries: decode_str_map(frame)?,
        })
    }

    /// The value at `key`; the last duplicate wins.
    pub fn get(&self, key: &str) -> Option<&Value<'a>> {
        lookup(&self.entries, key)
    }

    /// The array at `key`, if there is one.
    pub fn array(&self, key: &str) -> Option<&NdArray<'a>> {
        self.get(key).and_then(Value::as_ndarray)
    }

    /// The `prompt` string.
    pub fn prompt(&self) -> Option<&'a str> {
        self.get("prompt").and_then(Value::as_str)
    }

    /// The routing keys, with the same rules as [`RequestEnvelope::peek`].
    pub fn envelope(&self) -> Result<RequestEnvelope<'a>, Error> {
        RawFields {
            endpoint: self.get("endpoint").cloned(),
            session_id: self.get("session_id").cloned(),
            seed: self.get("seed").cloned(),
            sampling_params: self.get("sampling_params").cloned(),
        }
        .into_envelope()
    }
}

// ---------------------------------------------------------------------------
// Server frames
// ---------------------------------------------------------------------------

/// The handshake frame: the policy's model-specific server config.
///
/// The key set is defined by the loaded policy, so only `image_resolution`
/// has a typed accessor.
#[derive(Debug, Clone, PartialEq)]
pub struct PolicyServerConfig<'a> {
    /// Config entries in wire order.
    pub entries: Vec<(&'a str, Value<'a>)>,
}

impl<'a> PolicyServerConfig<'a> {
    /// Decodes the first frame the server sends.
    pub fn decode(frame: &'a [u8]) -> Result<Self, Error> {
        Ok(Self {
            entries: decode_str_map(frame)?,
        })
    }

    /// The value at `key`.
    pub fn get(&self, key: &str) -> Option<&Value<'a>> {
        lookup(&self.entries, key)
    }

    /// `image_resolution` as `(height, width)`, if present and well formed.
    pub fn image_resolution(&self) -> Option<(u32, u32)> {
        match self.get("image_resolution")? {
            Value::Array(dims) => match dims.as_slice() {
                [Value::Int(height), Value::Int(width)] => {
                    Some((u32::try_from(*height).ok()?, u32::try_from(*width).ok()?))
                }
                _ => None,
            },
            _ => None,
        }
    }
}

/// The actions of a successful inference reply.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Actions<'a> {
    /// One `float32` array; shape `(32, 8)` for the Cosmos3 Nano DROID policy.
    Array(NdArray<'a>),
    /// Named `float32` arrays, for policies that return a mapping.
    Named(Vec<(&'a str, NdArray<'a>)>),
}

/// A MessagePack error reply: `{"type": "error", "message": ...}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ErrorReply<'a> {
    /// Human-readable reason.
    pub message: &'a str,
}

impl ErrorReply<'static> {
    /// The frame could not be decoded into a request map.
    pub const INVALID_REQUEST_PAYLOAD: Self = Self {
        message: "Invalid request payload",
    };
    /// The request was decoded but handling it failed.
    pub const INTERNAL_INFERENCE_ERROR: Self = Self {
        message: "Internal inference error",
    };
}

/// The reply to a reset request: `{"status": ...}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResetReply<'a> {
    /// Status text.
    pub status: &'a str,
}

impl ResetReply<'static> {
    /// The only status the reference sends.
    pub const SUCCESSFUL: Self = Self {
        status: "reset successful",
    };
}

/// A binary frame the server sends after the handshake.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServerMessage<'a> {
    /// Result of an inference request.
    Actions(Actions<'a>),
    /// Result of a reset request.
    Reset(ResetReply<'a>),
    /// A failed request; the connection stays open.
    Error(ErrorReply<'a>),
}

impl<'a> ServerMessage<'a> {
    /// Decodes a reply frame.
    ///
    /// The handshake has no distinguishing shape; decode the first frame of a
    /// connection with [`PolicyServerConfig::decode`] instead.
    pub fn decode(frame: &'a [u8]) -> Result<Self, Error> {
        let entries = match Value::decode(frame)? {
            Value::NdArray(array) => return Ok(Self::Actions(Actions::Array(array))),
            Value::Map(entries) => entries,
            _ => return Err(Error::UnexpectedMessage("not an array or a map")),
        };
        let get = |key: &str| {
            entries
                .iter()
                .rev()
                .find(|(candidate, _)| candidate.as_str() == Some(key))
                .map(|(_, value)| value)
        };
        if let (Some(Value::Str("error")), Some(Value::Str(message))) =
            (get("type"), get("message"))
        {
            return Ok(Self::Error(ErrorReply { message }));
        }
        if let ([_], Some(Value::Str(status))) = (entries.as_slice(), get("status")) {
            return Ok(Self::Reset(ResetReply { status }));
        }
        if entries.is_empty() {
            return Err(Error::UnexpectedMessage("empty map"));
        }
        entries
            .into_iter()
            .map(|entry| match entry {
                (Value::Str(name), Value::NdArray(array)) => Ok((name, array)),
                _ => Err(Error::UnexpectedMessage(
                    "map is not an error, a reset status, or named arrays",
                )),
            })
            .collect::<Result<Vec<_>, _>>()
            .map(|named| Self::Actions(Actions::Named(named)))
    }

    /// Encodes the frame.
    ///
    /// Tests check the output byte for byte against frames captured from the
    /// reference server for [`ServerMessage::Error`], [`ServerMessage::Reset`]
    /// and [`Actions::Array`]. [`Actions::Named`] follows the same rules but
    /// has no captured reference frame.
    pub fn encode(&self) -> Result<Vec<u8>, Error> {
        let mut out = Vec::new();
        match self {
            Self::Actions(Actions::Array(array)) => array.encode_into(&mut out)?,
            Self::Actions(Actions::Named(named)) => {
                write(enc::write_map_len(&mut out, named.len() as u32));
                for (name, array) in named {
                    write(enc::write_str(&mut out, name));
                    array.encode_into(&mut out)?;
                }
            }
            Self::Reset(reply) => {
                write(enc::write_map_len(&mut out, 1));
                write(enc::write_str(&mut out, "status"));
                write(enc::write_str(&mut out, reply.status));
            }
            Self::Error(reply) => {
                write(enc::write_map_len(&mut out, 2));
                write(enc::write_str(&mut out, "type"));
                write(enc::write_str(&mut out, "error"));
                write(enc::write_str(&mut out, "message"));
                write(enc::write_str(&mut out, reply.message));
            }
        }
        Ok(out)
    }
}

/// The JSON *text* frame a server without a robot policy sends before closing
/// the socket: `{"type":"error","error":"Robot policy not available","code":"unsupported"}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextError {
    /// Always `error` from the reference server.
    #[serde(rename = "type")]
    pub kind: String,
    /// Human-readable reason.
    pub error: String,
    /// Machine-readable code.
    pub code: String,
}

impl TextError {
    /// The frame the reference server sends when policy serving is disabled.
    pub fn policy_unavailable() -> Self {
        Self {
            kind: "error".to_owned(),
            error: "Robot policy not available".to_owned(),
            code: "unsupported".to_owned(),
        }
    }
}
