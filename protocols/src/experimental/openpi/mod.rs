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
//!    routing keys without decoding the observation arrays;
//!    [`RequestEnvelope::decode`] and [`Observation::decode`] decode all of it.
//! 3. The server answers each request with one [`ServerMessage`].
//!
//! A server with no robot policy instead accepts the socket, sends one JSON
//! *text* frame ([`TextError`]), and closes. The reference server ignores
//! client text frames.
//!
//! # Agreement with vLLM-Omni
//!
//! Decoding follows vLLM-Omni 0.34.0 (`entrypoints/openpi/connection.py` and
//! the policy-independent parts of `serving.py`) running on CPython 3.12,
//! msgspec 0.23 and NumPy 2.3 on x86-64 Linux. For a request frame the two
//! agree on the outcome and, when the frame is accepted, on the endpoint,
//! session id, seed and sampling parameters:
//!
//! | Reference outcome | Here |
//! |---|---|
//! | frame ignored (empty) | [`Error::Empty`], [`Rejection::Ignored`] |
//! | `Invalid request payload` | an [`Error`] with [`Rejection::InvalidPayload`] |
//! | `Internal inference error` raised before the engine is called | an [`Error`] with [`Rejection::InternalError`] |
//! | reset or inference request | `Ok` |
//!
//! `conformance/fixtures-openpi` holds the frames this is checked against and
//! the short list of known differences. What the deployed policy does with an
//! accepted request (reject `n > 1`, require a prompt, and so on) is outside
//! this module.
//!
//! Two limits of the reference come from its interpreter, not its code, and
//! are fixed here at the values measured on a running server:
//! [`MAX_NESTING`] and [`UNPACK_FRAME_BUDGET`].
//!
//! # Memory
//!
//! No decoder here reserves memory from a length prefix, copies a string, a
//! binary or array data, or keeps client text of unbounded length.
//!
//! - [`RequestEnvelope::peek`] requests at most 8 KiB from the allocator for
//!   any frame, well formed or not, and nothing for an ordinary request. It
//!   walks a list or a map given as a routing field without storing it. What
//!   it allocates is its result: a seed longer than 64 bits, or a session id
//!   that has to be rendered.
//! - The full decoders ([`RequestEnvelope::decode`], [`Observation::decode`],
//!   [`PolicyServerConfig::decode`], [`ServerMessage::decode`],
//!   [`Value::decode`]) build one [`Value`] per element, so their memory
//!   follows the bytes a frame actually supplies, however it is nested and
//!   wherever it is cut off: at most 192 bytes requested per byte of frame,
//!   plus 4 KiB. The worst cases measured are nested two-entry maps (160
//!   bytes per byte), a map of one-byte keys (117) and an array of one-byte
//!   integers (64, half of that held at once); an ordinary observation
//!   decodes in a few kilobytes. For comparison, the reference holds about
//!   17 bytes per byte for that array, since CPython shares small integers,
//!   and 130 to 160 for deeply nested containers.
//!
//! Text that has to be copied or rendered is bounded at 256 bytes or
//! characters of input. Beyond that a NumPy string scalar stays borrowed as
//! [`ScalarValue::WideStr`], and a session id that would be the `repr` of
//! longer `bytes` is [`SessionId::Unrepresentable`].

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt;

use serde::{Deserialize, Serialize};

mod msgpack;
mod numpy;
mod python;
mod routing;

pub use numpy::{
    ArrayLike, ByteOrder, DType, DTypeKind, NdArray, Scalar, ScalarValue, TimeUnit, WideStr,
};

use msgpack::{Reader, Token};
use numpy::{Shallow, TEXT_LIMIT};
use routing::{Routed, Walker, scan_marker_fields};

/// WebSocket path of the OpenPI robot-policy endpoint.
pub const PATH: &str = "/v1/realtime/robot/openpi";

/// Largest request frame the reference server decodes (64 MiB).
pub const MAX_PAYLOAD_BYTES: usize = 64 * 1024 * 1024;

/// Session id used when neither the request nor the connection supplies one.
pub const DEFAULT_SESSION_ID: &str = "default";

/// Deepest container nesting `msgspec` decodes in the reference server:
/// CPython's C recursion limit, less the frames in use when the decoder
/// starts. The top-level map counts as the first level.
pub const MAX_NESTING: usize = 9994;

/// Python stack frames available to the reference's recursive NumPy-marker
/// pass when a request arrives.
///
/// This is the interpreter recursion limit (1000) less the depth of the
/// server's call stack, so it varies with the deployment: 970 on a vLLM-Omni
/// 0.34.0 server behind uvicorn, 986 when the same code is driven directly.
/// A plain value nested `d` containers deep needs `d + 1` frames and a map
/// needs two more than its depth.
pub const UNPACK_FRAME_BUDGET: usize = 970;

/// How the reference server treats a frame it does not act on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Rejection {
    /// No reply; the server waits for the next frame.
    Ignored,
    /// Replies [`ErrorReply::INVALID_REQUEST_PAYLOAD`]: the frame did not
    /// decode into a request map.
    InvalidPayload,
    /// Replies [`ErrorReply::INTERNAL_INFERENCE_ERROR`]: the request decoded
    /// but handling it raised.
    InternalError,
}

/// Decode or encode failure.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The frame is empty.
    #[error("empty frame")]
    Empty,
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
        /// Offset of the string.
        offset: usize,
    },
    /// A timestamp extension with a bad length or out of `datetime` range.
    #[error("invalid MessagePack timestamp at byte {offset}")]
    InvalidTimestamp {
        /// Offset of the extension.
        offset: usize,
    },
    /// A map key that Python cannot hash: a map, or a non-timestamp extension.
    #[error("unhashable map key at byte {offset}")]
    UnhashableKey {
        /// Offset of the key.
        offset: usize,
    },
    /// Containers nested deeper than [`MAX_NESTING`].
    #[error("MessagePack nesting exceeds {MAX_NESTING} levels")]
    NestingTooDeep,
    /// Values nested deeper than [`UNPACK_FRAME_BUDGET`] allows.
    #[error("value nesting exceeds the reference interpreter's recursion budget")]
    RecursionBudgetExceeded,
    /// Bytes follow the top-level value.
    #[error("trailing bytes after the MessagePack value at byte {offset}")]
    TrailingBytes {
        /// Offset of the first trailing byte.
        offset: usize,
    },
    /// The top-level value of a request is not a map.
    #[error("top-level value is not a map")]
    NotAMap,
    /// A NumPy marker map is malformed.
    #[error("invalid NumPy marker: {0}")]
    InvalidNdArray(&'static str),
    /// A NumPy dtype the reference does not accept.
    #[error("unsupported dtype: {0}")]
    UnsupportedDtype(String),
    /// A routing field holds a value the reference's request handling raises on.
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

impl Error {
    /// What the reference server does with a request frame that fails this way.
    pub fn rejection(&self) -> Rejection {
        match self {
            Error::Empty => Rejection::Ignored,
            Error::InvalidField { .. } => Rejection::InternalError,
            _ => Rejection::InvalidPayload,
        }
    }

    /// The reply the reference server sends, if it sends one.
    pub fn reply(&self) -> Option<ErrorReply<'static>> {
        match self.rejection() {
            Rejection::Ignored => None,
            Rejection::InvalidPayload => Some(ErrorReply::INVALID_REQUEST_PAYLOAD),
            Rejection::InternalError => Some(ErrorReply::INTERNAL_INFERENCE_ERROR),
        }
    }
}

fn check_len(frame: &[u8]) -> Result<(), Error> {
    if frame.is_empty() {
        return Err(Error::Empty);
    }
    if frame.len() > MAX_PAYLOAD_BYTES {
        return Err(Error::PayloadTooLarge { len: frame.len() });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Values
// ---------------------------------------------------------------------------

/// A decoded MessagePack value, with NumPy marker maps already converted.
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
    /// A map that is not a NumPy marker. Keys that Python treats as equal are
    /// folded as building a dict folds them, keeping the last entry: `1`,
    /// `1.0` and `true` are one key, as are two encodings of the same tuple
    /// or of the same instant.
    Map(Vec<(Value<'a>, Value<'a>)>),
    /// An array used as a map key, which the reference decodes to a tuple.
    /// Its encoded bytes are validated and kept undecoded.
    Tuple(&'a [u8]),
    /// An extension value; type `-1` is a validated timestamp.
    Ext {
        /// Extension type.
        code: i8,
        /// Payload.
        data: &'a [u8],
    },
    /// A NumPy array marker, either dialect. The NumPy variants are boxed
    /// so that every other value, of which a frame can hold many, stays
    /// small.
    NdArray(Box<NdArray<'a>>),
    /// A NumPy scalar marker, either dialect.
    Scalar(Box<Scalar<'a>>),
    /// An openpi-client scalar marker whose data is a list.
    ArrayLike(Box<ArrayLike<'a>>),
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
        let mut unpacker = Unpacker::new(frame);
        let value = unpacker.unpack(1, 0).map_err(Stop::into_error)?;
        unpacker.reader.finish()?;
        Ok(value)
    }
}

/// Why unpacking stopped.
enum Stop {
    /// The frame is not MessagePack that `msgspec` accepts. Nothing can
    /// rescue it.
    Fatal(Error),
    /// The NumPy-marker pass would raise here. The reader has been moved to
    /// the end of the value, because an enclosing marker map or a later
    /// duplicate key can still make the reference never look at it.
    Deferred(Error),
}

impl Stop {
    fn into_error(self) -> Error {
        match self {
            Stop::Fatal(error) | Stop::Deferred(error) => error,
        }
    }
}

const FIELD_ND: usize = 0;
const FIELD_TYPE: usize = 1;
const FIELD_KIND: usize = 2;
const FIELD_DATA: usize = 3;
const FIELD_SHAPE: usize = 4;
const FIELD_NDARRAY: usize = 5;
const FIELD_NPGENERIC: usize = 6;
const FIELD_DTYPE: usize = 7;

/// Where a map keeps the fields that can make it a NumPy marker. Offsets are
/// stored plus one, zero meaning absent; frames are at most 64 MiB.
#[derive(Default)]
struct MarkerFields {
    /// `[field][0]` for a `str` key, `[field][1]` for a `bin` key.
    offsets: [[u32; 2]; 8],
}

impl MarkerFields {
    fn record(&mut self, key: &[u8], binary: bool, value_offset: usize) {
        let field = match key {
            b"nd" => FIELD_ND,
            b"type" => FIELD_TYPE,
            b"kind" => FIELD_KIND,
            b"data" => FIELD_DATA,
            b"shape" => FIELD_SHAPE,
            b"__ndarray__" => FIELD_NDARRAY,
            b"__npgeneric__" => FIELD_NPGENERIC,
            b"dtype" => FIELD_DTYPE,
            _ => return,
        };
        self.offsets[field][binary as usize] = value_offset as u32 + 1;
    }

    /// The reference's lookup: the `str` key if present, else the `bin` key.
    fn get(&self, field: usize) -> Option<usize> {
        let [text, binary] = self.offsets[field];
        match (text, binary) {
            (0, 0) => None,
            (0, offset) | (offset, _) => Some(offset as usize - 1),
        }
    }
}

fn token_truthy(token: Token<'_>) -> bool {
    match token {
        Token::Nil => false,
        Token::Bool(value) => value,
        Token::Int(value) => value != 0,
        Token::UInt(_) | Token::Ext(..) => true,
        Token::Float(value) => value != 0.0,
        Token::Str(bytes) | Token::Bin(bytes) => !bytes.is_empty(),
        Token::Array(len) | Token::Map(len) => len > 0,
    }
}

fn shallow_truthy(value: &Shallow<'_>) -> bool {
    match value {
        Shallow::Scalar(token) => token_truthy(*token),
        Shallow::Array(len, _) | Shallow::Map(len, _) => *len > 0,
    }
}

/// A marker field that must be text: `str`, or `bin` holding UTF-8.
fn marker_text(buf: &[u8], offset: usize) -> Result<&str, Error> {
    match numpy::shallow(buf, offset)? {
        Shallow::Scalar(Token::Str(bytes) | Token::Bin(bytes)) => std::str::from_utf8(bytes)
            .map_err(|_| Error::InvalidNdArray("marker text is not UTF-8")),
        _ => Err(Error::InvalidNdArray("marker text is not a string")),
    }
}

fn marker_data(buf: &[u8], offset: usize) -> Result<&[u8], Error> {
    match numpy::shallow(buf, offset)? {
        Shallow::Scalar(Token::Bin(bytes)) => Ok(bytes),
        _ => Err(Error::InvalidNdArray("data is not binary")),
    }
}

/// Decides whether a map is a NumPy marker and, if so, converts it.
///
/// Follows the reference order: the legacy dialect is tried first and applies
/// only when `nd`, `type`, `kind` and `data` are all present; then the
/// openpi-client flags, which count when they are `true` or equal to 1.
fn marker<'a>(buf: &'a [u8], fields: &MarkerFields) -> Option<Result<Value<'a>, Error>> {
    convert_marker(buf, fields, true)
}

/// Whether a map is a NumPy marker and, if so, whether the reference accepts
/// it. Decides exactly as [`marker`] does and allocates nothing.
fn check_marker(buf: &[u8], fields: &MarkerFields) -> Option<Result<(), Error>> {
    convert_marker(buf, fields, false).map(|result| result.map(|_| ()))
}

/// [`marker`], or with `build` off the same decision without the value: the
/// result is then `nil` wherever a marker is valid.
fn convert_marker<'a>(
    buf: &'a [u8],
    fields: &MarkerFields,
    build: bool,
) -> Option<Result<Value<'a>, Error>> {
    if let (Some(nd), Some(dtype), Some(kind), Some(data)) = (
        fields.get(FIELD_ND),
        fields.get(FIELD_TYPE),
        fields.get(FIELD_KIND),
        fields.get(FIELD_DATA),
    ) {
        return Some((|| {
            let kind = marker_text(buf, kind)?;
            if kind == "V" {
                return Err(Error::UnsupportedDtype("structured arrays".to_owned()));
            }
            let dtype = DType::parse(marker_text(buf, dtype)?)?;
            let mut expected = [0u8; 4];
            if !kind.is_empty() && kind != dtype.kind.as_char().encode_utf8(&mut expected) {
                return Err(Error::InvalidNdArray("kind does not match dtype"));
            }
            let data = marker_data(buf, data)?;
            if dtype.item_size == 0 {
                return Err(Error::InvalidNdArray("itemsize cannot be zero"));
            }
            if !data.len().is_multiple_of(dtype.item_size) {
                return Err(Error::InvalidNdArray(
                    "buffer size is not a multiple of the element size",
                ));
            }
            if !shallow_truthy(&numpy::shallow(buf, nd)?) {
                if !build {
                    return numpy::scalar_check(dtype, data).map(|()| Value::Nil);
                }
                let value = numpy::scalar_from_bytes(dtype, data)?;
                return Ok(Value::Scalar(Box::new(Scalar { dtype, value })));
            }
            let shape = fields
                .get(FIELD_SHAPE)
                .ok_or(Error::InvalidNdArray("ndarray marker has no shape"))?;
            let shape = numpy::shallow(buf, shape)?;
            if !build {
                return numpy::reshape_check(dtype, data, shape).map(|()| Value::Nil);
            }
            numpy::reshape(dtype, data, shape).map(|array| Value::NdArray(Box::new(array)))
        })());
    }

    let flagged = |field| {
        fields.get(field).is_some_and(|offset| {
            matches!(
                numpy::shallow(buf, offset),
                Ok(Shallow::Scalar(Token::Bool(true) | Token::Int(1)))
            ) || matches!(numpy::shallow(buf, offset), Ok(Shallow::Scalar(Token::Float(v))) if v == 1.0)
        })
    };
    if flagged(FIELD_NDARRAY) {
        return Some((|| {
            let (Some(data), Some(dtype), Some(shape)) = (
                fields.get(FIELD_DATA),
                fields.get(FIELD_DTYPE),
                fields.get(FIELD_SHAPE),
            ) else {
                return Err(Error::InvalidNdArray(
                    "ndarray marker is missing required fields",
                ));
            };
            let dtype = DType::parse(marker_text(buf, dtype)?)?;
            let data = marker_data(buf, data)?;
            let shape = numpy::shallow(buf, shape)?;
            if !build {
                return numpy::reshape_check(dtype, data, shape).map(|()| Value::Nil);
            }
            numpy::reshape(dtype, data, shape).map(|array| Value::NdArray(Box::new(array)))
        })());
    }
    if flagged(FIELD_NPGENERIC) {
        return Some((|| {
            let (Some(data), Some(dtype)) = (fields.get(FIELD_DATA), fields.get(FIELD_DTYPE))
            else {
                return Err(Error::InvalidNdArray(
                    "scalar marker is missing required fields",
                ));
            };
            let dtype = DType::parse(marker_text(buf, dtype)?)?;
            let data = numpy::shallow(buf, data)?;
            if !build {
                return numpy::construct_check(dtype, data).map(|()| Value::Nil);
            }
            numpy::construct(dtype, data)
        })());
    }
    None
}

/// Identity of a dict key under Python equality and hashing.
#[derive(PartialEq, Eq, Hash)]
enum KeyId<'a> {
    Nil,
    /// Booleans, integers and integral floats compare equal across types.
    Integer(i128),
    /// A non-integral or infinite float, by bits.
    Float(u64),
    /// NaN keys are never equal to anything; the index keeps them apart.
    Unique(usize),
    Str(&'a str),
    Bin(&'a [u8]),
    /// A `datetime`, in microseconds since the epoch.
    Timestamp(i128),
    /// A tuple, as the canonical form of its elements.
    Tuple(Vec<u8>),
}

/// The integer a number is equal to, if it is integral.
fn integral(value: f64) -> Option<i128> {
    (value.fract() == 0.0 && value.abs() < 1e38).then_some(value as i128)
}

/// Writes the elements of an array key in a form that is the same for any
/// two encodings Python compares equal: integers by value whatever their
/// width or type, strings and binaries by content, timestamps by instant,
/// nested tuples element by element. Returns `false` for a tuple holding a
/// NaN, which is equal to no other tuple.
///
/// The key has already been validated, so it holds only hashable values.
fn canonical_tuple(raw: &[u8], out: &mut Vec<u8>) -> bool {
    let mut reader = Reader::new(raw);
    let integer = |out: &mut Vec<u8>, value: i128| {
        // Shortest two's-complement form, so small numbers stay small.
        let bytes = value.to_be_bytes();
        let fill = if value < 0 { 0xff } else { 0x00 };
        let skip = bytes
            .iter()
            .zip(bytes.iter().skip(1))
            .take_while(|(byte, next)| **byte == fill && (**next & 0x80 != 0) == (value < 0))
            .count();
        out.push(b'I');
        out.push((bytes.len() - skip) as u8);
        out.extend_from_slice(&bytes[skip..]);
    };
    while reader.pos < raw.len() {
        let Ok(token) = reader.token() else {
            return false;
        };
        match token {
            Token::Nil => out.push(b'N'),
            Token::Bool(value) => integer(out, value as i128),
            Token::Int(value) => integer(out, value as i128),
            Token::UInt(value) => integer(out, value as i128),
            Token::Float(value) if value.is_nan() => return false,
            Token::Float(value) => match integral(value) {
                Some(value) => integer(out, value),
                None => {
                    out.push(b'F');
                    out.extend_from_slice(&value.to_bits().to_be_bytes());
                }
            },
            Token::Str(bytes) | Token::Bin(bytes) => {
                out.push(if matches!(token, Token::Str(_)) {
                    b'S'
                } else {
                    b'B'
                });
                out.extend_from_slice(&(bytes.len() as u32).to_be_bytes());
                out.extend_from_slice(bytes);
            }
            Token::Array(len) => {
                out.push(b'A');
                out.extend_from_slice(&len.to_be_bytes());
            }
            Token::Ext(_, data) => {
                out.push(b'T');
                let micros = msgpack::timestamp_micros(data).unwrap_or_default();
                out.extend_from_slice(&micros.to_be_bytes());
            }
            // A map cannot be part of a key.
            Token::Map(_) => return false,
        }
    }
    true
}

fn key_id<'a>(key: &Value<'a>, index: usize) -> KeyId<'a> {
    match key {
        Value::Nil => KeyId::Nil,
        Value::Bool(value) => KeyId::Integer(*value as i128),
        Value::Int(value) => KeyId::Integer(*value as i128),
        Value::UInt(value) => KeyId::Integer(*value as i128),
        Value::Float(value) if value.is_nan() => KeyId::Unique(index),
        Value::Float(value) => match integral(*value) {
            Some(value) => KeyId::Integer(value),
            None => KeyId::Float(value.to_bits()),
        },
        Value::Str(text) => KeyId::Str(text),
        Value::Bin(bytes) => KeyId::Bin(bytes),
        Value::Tuple(raw) => {
            let mut canonical = Vec::with_capacity(raw.len());
            if canonical_tuple(raw, &mut canonical) {
                KeyId::Tuple(canonical)
            } else {
                KeyId::Unique(index)
            }
        }
        // The only extension that can be a key is a timestamp.
        Value::Ext { data, .. } => match msgpack::timestamp_micros(data) {
            Some(micros) => KeyId::Timestamp(micros),
            None => KeyId::Unique(index),
        },
        // Not produced in key position.
        _ => KeyId::Unique(index),
    }
}

/// Appends to a vector that grows only as elements arrive.
///
/// A length prefix says how many elements a container claims to hold, not how
/// many the frame goes on to supply, so nothing is reserved from it. Capacity
/// starts at one element and doubles, which keeps the memory held by a
/// container within twice what its decoded elements need.
fn push_bounded<T>(items: &mut Vec<T>, item: T) {
    if items.len() == items.capacity() {
        items.reserve_exact(items.len().max(1));
    }
    items.push(item);
}

/// A map whose entries are still being decoded.
struct OpenMap<'a> {
    remaining: u32,
    fields: MarkerFields,
    entries: Vec<(Value<'a>, Value<'a>)>,
    /// Entries whose value the NumPy pass would raise on, by index. Their
    /// slot in `entries` holds `nil`.
    failed: Vec<(usize, Error)>,
    /// The key whose value is being decoded.
    key: Value<'a>,
}

impl<'a> OpenMap<'a> {
    fn push(&mut self, value: Result<Value<'a>, Error>) {
        let key = std::mem::replace(&mut self.key, Value::Nil);
        let value = match value {
            Ok(value) => value,
            Err(error) => {
                push_bounded(&mut self.failed, (self.entries.len(), error));
                Value::Nil
            }
        };
        push_bounded(&mut self.entries, (key, value));
    }

    /// Closes the map: a NumPy marker converts, anything else becomes a plain
    /// map with the keys Python treats as equal folded, as building a dict
    /// does.
    fn finish(self, buf: &'a [u8]) -> Result<Value<'a>, Error> {
        // The reference does not look inside a marker map, so nothing its
        // other entries hold can fail the request.
        if let Some(result) = marker(buf, &self.fields) {
            return result;
        }
        let Self {
            mut entries,
            failed,
            ..
        } = self;
        if entries.len() < 2 {
            return match failed.into_iter().next() {
                Some((_, error)) => Err(error),
                None => Ok(Value::Map(entries)),
            };
        }
        // Group entries by key, building each key's identity once, and note
        // the last entry of each group: the one a dict keeps.
        let mut groups: HashMap<KeyId<'a>, u32> = HashMap::with_capacity(entries.len());
        let mut group_of: Vec<u32> = Vec::with_capacity(entries.len());
        let mut last_of: Vec<u32> = Vec::with_capacity(entries.len());
        for (index, (key, _)) in entries.iter().enumerate() {
            let next = last_of.len() as u32;
            let group = *groups.entry(key_id(key, index)).or_insert(next);
            if group == next {
                last_of.push(index as u32);
            } else {
                last_of[group as usize] = index as u32;
            }
            group_of.push(group);
        }
        let survives = |index: usize| last_of[group_of[index] as usize] as usize == index;
        for (index, error) in failed {
            if survives(index) {
                return Err(error);
            }
        }
        if last_of.len() < entries.len() {
            let mut index = 0;
            entries.retain(|_| {
                let keep = survives(index);
                index += 1;
                keep
            });
        }
        Ok(Value::Map(entries))
    }
}

struct Unpacker<'a> {
    reader: Reader<'a>,
    /// Bytes of maps that may still be pre-read to learn whether they are
    /// NumPy markers before anything in them is decoded. Bounded so that the
    /// pre-reads stay linear in the frame however maps are nested; once it
    /// runs out, maps are decoded first and classified after.
    prescan: usize,
}

/// A container whose children are still being decoded. The decoder keeps
/// these on the heap instead of recursing, so nesting depth does not consume
/// the caller's stack.
enum Open<'a> {
    Array {
        remaining: u32,
        items: Vec<Value<'a>>,
    },
    /// Boxed so that a level of nesting costs little until it is a map.
    Map(Box<OpenMap<'a>>),
}

/// What reading the start of a value produced.
enum Begun<'a> {
    /// A complete value, or the error the NumPy pass would raise on it.
    Done(Result<Value<'a>, Error>),
    /// A container was opened; its first child is next.
    Opened,
}

impl<'a> Unpacker<'a> {
    fn new(frame: &'a [u8]) -> Self {
        Self {
            reader: Reader::new(frame),
            prescan: 4 * frame.len(),
        }
    }

    /// Decodes one value. `depth` is the Python frame the reference would be
    /// in (1 for the top-level value); `nesting` counts open containers.
    ///
    /// On [`Stop::Deferred`] the reader is at the end of the value.
    fn unpack(&mut self, depth: usize, nesting: usize) -> Result<Value<'a>, Stop> {
        let mut stack: Vec<Open<'a>> = Vec::new();
        loop {
            let level = stack.len();
            let mut result = match self.begin(depth + level, nesting + level, &mut stack)? {
                Begun::Opened => continue,
                Begun::Done(result) => result,
            };
            // Hand the finished value to its parent, closing every container
            // that this completes.
            loop {
                let level = stack.len();
                match stack.last_mut() {
                    None => return result.map_err(Stop::Deferred),
                    Some(Open::Array { remaining, items }) => {
                        *remaining -= 1;
                        match result {
                            Ok(item) if *remaining > 0 => {
                                push_bounded(items, item);
                                break;
                            }
                            Ok(item) => {
                                push_bounded(items, item);
                                let Some(Open::Array { items, .. }) = stack.pop() else {
                                    unreachable!("the open container is an array");
                                };
                                result = Ok(Value::Array(items));
                            }
                            Err(error) => {
                                // The array is lost; step over what is left of it.
                                for _ in 0..*remaining {
                                    self.reader
                                        .skip(nesting + level, false)
                                        .map_err(Stop::Fatal)?;
                                }
                                stack.pop();
                                result = Err(error);
                            }
                        }
                    }
                    Some(Open::Map(map)) => {
                        map.remaining -= 1;
                        map.push(result);
                        if map.remaining > 0 {
                            map.key = self.key(nesting + level, &mut map.fields)?;
                            break;
                        }
                        let Some(Open::Map(map)) = stack.pop() else {
                            unreachable!("the open container is a map");
                        };
                        result = map.finish(self.reader.buf);
                    }
                }
            }
        }
    }

    /// Reads the start of a value: all of a scalar, or the header of a
    /// container (and, for a map, its first key).
    fn begin(
        &mut self,
        depth: usize,
        nesting: usize,
        stack: &mut Vec<Open<'a>>,
    ) -> Result<Begun<'a>, Stop> {
        let start = self.reader.pos;
        let over_budget = |unpacker: &mut Self| {
            unpacker.reader.pos = start;
            unpacker.reader.skip(nesting, false).map_err(Stop::Fatal)?;
            Ok(Begun::Done(Err(Error::RecursionBudgetExceeded)))
        };
        if depth > UNPACK_FRAME_BUDGET {
            return over_budget(self);
        }
        let value = match self.reader.token().map_err(Stop::Fatal)? {
            Token::Nil => Value::Nil,
            Token::Bool(value) => Value::Bool(value),
            Token::Int(value) => Value::Int(value),
            Token::UInt(value) => Value::UInt(value),
            Token::Float(value) => Value::Float(value),
            Token::Str(bytes) => {
                Value::Str(msgpack::check_utf8(bytes, start).map_err(Stop::Fatal)?)
            }
            Token::Bin(bytes) => Value::Bin(bytes),
            Token::Ext(code, data) => {
                msgpack::check_ext(code, data, false, start).map_err(Stop::Fatal)?;
                Value::Ext { code, data }
            }
            Token::Array(len) => {
                msgpack::check_nesting(nesting + 1).map_err(Stop::Fatal)?;
                if len == 0 {
                    Value::Array(Vec::new())
                } else {
                    stack.push(Open::Array {
                        remaining: len,
                        items: Vec::new(),
                    });
                    return Ok(Begun::Opened);
                }
            }
            Token::Map(len) => {
                msgpack::check_nesting(nesting + 1).map_err(Stop::Fatal)?;
                // Inspecting a dict for markers costs the reference two more frames.
                if depth + 2 > UNPACK_FRAME_BUDGET {
                    return over_budget(self);
                }
                if len == 0 {
                    Value::Map(Vec::new())
                } else {
                    // A NumPy marker is recognised from its keys alone, and
                    // the reference never looks at the rest of it, so none of
                    // it is decoded.
                    if self.prescan > 0 {
                        let header_end = self.reader.pos;
                        self.reader.pos = start;
                        let fields =
                            scan_marker_fields(&mut self.reader, nesting).map_err(Stop::Fatal)?;
                        self.prescan = self.prescan.saturating_sub(self.reader.pos - start);
                        if let Some(result) = marker(self.reader.buf, &fields) {
                            return Ok(Begun::Done(result));
                        }
                        self.reader.pos = header_end;
                    }
                    let mut fields = MarkerFields::default();
                    let key = self.key(nesting + 1, &mut fields)?;
                    stack.push(Open::Map(Box::new(OpenMap {
                        remaining: len,
                        fields,
                        entries: Vec::new(),
                        failed: Vec::new(),
                        key,
                    })));
                    return Ok(Begun::Opened);
                }
            }
        };
        Ok(Begun::Done(Ok(value)))
    }

    /// Decodes a map key, which must be hashable in Python, and notes where
    /// its value starts if it names a marker field.
    fn key(&mut self, nesting: usize, fields: &mut MarkerFields) -> Result<Value<'a>, Stop> {
        let start = self.reader.pos;
        Ok(match self.reader.token().map_err(Stop::Fatal)? {
            Token::Nil => Value::Nil,
            Token::Bool(value) => Value::Bool(value),
            Token::Int(value) => Value::Int(value),
            Token::UInt(value) => Value::UInt(value),
            Token::Float(value) => Value::Float(value),
            Token::Str(bytes) => {
                let text = msgpack::check_utf8(bytes, start).map_err(Stop::Fatal)?;
                fields.record(bytes, false, self.reader.pos);
                Value::Str(text)
            }
            Token::Bin(bytes) => {
                fields.record(bytes, true, self.reader.pos);
                Value::Bin(bytes)
            }
            Token::Ext(code, data) => {
                msgpack::check_ext(code, data, true, start).map_err(Stop::Fatal)?;
                Value::Ext { code, data }
            }
            Token::Array(_) => {
                self.reader.pos = start;
                self.reader.skip(nesting, true).map_err(Stop::Fatal)?;
                Value::Tuple(&self.reader.buf[start..self.reader.pos])
            }
            Token::Map(_) => return Err(Stop::Fatal(Error::UnhashableKey { offset: start })),
        })
    }
}

// ---------------------------------------------------------------------------
// Python semantics of the routing fields
// ---------------------------------------------------------------------------

fn invalid(field: &'static str, reason: &'static str) -> Error {
    Error::InvalidField { field, reason }
}

/// The NumPy scalar a value acts as: a scalar marker, or the only element of
/// a one-element array. `None` for plain values; an error for arrays with
/// any other element count, which NumPy refuses to treat as a scalar.
fn numpy_scalar<'a>(
    field: &'static str,
    value: &Value<'a>,
) -> Option<Result<(DType, ScalarValue<'a>), Error>> {
    let ambiguous = || invalid(field, "array does not hold exactly one element");
    Some(match value {
        Value::Scalar(scalar) => Ok((scalar.dtype, scalar.value.clone())),
        Value::NdArray(array) if array.len() == 1 => array
            .first()
            .map(|value| (array.dtype, value))
            .map_err(|_| invalid(field, "array element is not a valid string")),
        Value::ArrayLike(array) => match &array.single {
            Some(value) => Ok((array.dtype, value.clone())),
            None => Err(ambiguous()),
        },
        Value::NdArray(_) => Err(ambiguous()),
        _ => return None,
    })
}

fn scalar_truthy(value: &ScalarValue<'_>) -> bool {
    match value {
        ScalarValue::Bool(value) => *value,
        ScalarValue::Int(value) => *value != 0,
        ScalarValue::UInt(value) => *value != 0,
        ScalarValue::Float(value) => *value != 0.0,
        ScalarValue::Bytes(bytes) => !bytes.is_empty(),
        ScalarValue::Str(text) => !text.is_empty(),
        ScalarValue::WideStr(text) => !text.is_empty(),
        ScalarValue::Timedelta(value) => *value != 0,
        ScalarValue::Opaque { truthy } => *truthy,
    }
}

/// `bool(value)`.
fn truthy(field: &'static str, value: &Value<'_>) -> Result<bool, Error> {
    if let Some(scalar) = numpy_scalar(field, value) {
        return Ok(scalar_truthy(&scalar?.1));
    }
    Ok(match value {
        Value::Nil => false,
        Value::Bool(value) => *value,
        Value::Int(value) => *value != 0,
        Value::Float(value) => *value != 0.0,
        Value::Str(text) => !text.is_empty(),
        Value::Bin(bytes) => !bytes.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Map(entries) => !entries.is_empty(),
        _ => true,
    })
}

/// `value == "reset"`, as a condition.
fn is_reset(value: &Value<'_>) -> Result<bool, Error> {
    if let Some(scalar) = numpy_scalar("endpoint", value) {
        return Ok(matches!(scalar?.1, ScalarValue::Str(text) if text == "reset"));
    }
    Ok(matches!(value, Value::Str("reset")))
}

fn scalar_str<'a>(dtype: DType, value: ScalarValue<'a>) -> SessionId<'a> {
    let text = match value {
        ScalarValue::Bool(true) => Cow::Borrowed("True"),
        ScalarValue::Bool(false) => Cow::Borrowed("False"),
        ScalarValue::Int(value) => Cow::Owned(value.to_string()),
        ScalarValue::UInt(value) => Cow::Owned(value.to_string()),
        ScalarValue::Float(value) => match dtype.item_size {
            8 => Cow::Owned(python::float_str(value)),
            4 => Cow::Owned(python::float32_str(value as f32)),
            2 => Cow::Owned(python::float16_str(value)),
            // Extended precision prints from 64 significant bits.
            _ => return SessionId::Unrepresentable,
        },
        ScalarValue::Bytes(bytes) if bytes.len() <= TEXT_LIMIT => {
            Cow::Owned(python::bytes_repr(&bytes))
        }
        ScalarValue::Str(text) => text,
        ScalarValue::Bytes(_)
        | ScalarValue::WideStr(_)
        | ScalarValue::Timedelta(_)
        | ScalarValue::Opaque { .. } => {
            return SessionId::Unrepresentable;
        }
    };
    SessionId::Text(text)
}

/// `str(value)` for a truthy session id.
fn session_text<'a>(value: Value<'a>) -> Result<SessionId<'a>, Error> {
    Ok(match value {
        Value::Str(text) => SessionId::Text(Cow::Borrowed(text)),
        Value::Bool(_) => SessionId::Text(Cow::Borrowed("True")),
        Value::Int(value) => SessionId::Text(Cow::Owned(value.to_string())),
        Value::UInt(value) => SessionId::Text(Cow::Owned(value.to_string())),
        Value::Float(value) => SessionId::Text(Cow::Owned(python::float_str(value))),
        Value::Bin(bytes) if bytes.len() <= TEXT_LIMIT => {
            SessionId::Text(Cow::Owned(python::bytes_repr(bytes)))
        }
        Value::Scalar(scalar) => scalar_str(scalar.dtype, scalar.value),
        // `str()` of a zero-dimensional array prints its element; other
        // arrays go through NumPy's array formatter.
        Value::NdArray(array) if array.shape.is_empty() => match array.first() {
            Ok(ScalarValue::Bytes(_)) => SessionId::Unrepresentable,
            Ok(value) => scalar_str(array.dtype, value),
            Err(_) => return Err(invalid("session_id", "array element is not a valid string")),
        },
        _ => SessionId::Unrepresentable,
    })
}

fn seed_from_int(value: python::Int) -> Seed {
    match value {
        python::Int::Small(value) => match i64::try_from(value) {
            Ok(value) => Seed::Int(value),
            Err(_) => Seed::Big(value.to_string()),
        },
        python::Int::Big {
            negative,
            mut digits,
        } => {
            if negative {
                digits.insert(0, '-');
            }
            Seed::Big(digits)
        }
    }
}

/// `int(value)`.
fn seed_from(value: &Value<'_>) -> Result<Seed, Error> {
    let not_int = || invalid("seed", "int() does not accept this value");
    if let Some(scalar) = numpy_scalar("seed", value) {
        return match scalar?.1 {
            ScalarValue::Bool(value) => Some(Seed::Int(value as i64)),
            ScalarValue::Int(value) => Some(Seed::Int(value)),
            ScalarValue::UInt(value) => Some(seed_from_int(python::Int::Small(value as i128))),
            ScalarValue::Float(value) => python::int_from_float(value).map(seed_from_int),
            ScalarValue::Bytes(bytes) => python::int_from_bytes(&bytes).map(seed_from_int),
            ScalarValue::Str(text) => python::int_from_str(&text).map(seed_from_int),
            ScalarValue::WideStr(text) => python::int_from_chars(text.chars()).map(seed_from_int),
            ScalarValue::Timedelta(i64::MIN) | ScalarValue::Opaque { .. } => None,
            ScalarValue::Timedelta(value) => Some(Seed::Int(value)),
        }
        .ok_or_else(not_int);
    }
    match value {
        Value::Bool(value) => Some(Seed::Int(*value as i64)),
        Value::Int(value) => Some(Seed::Int(*value)),
        Value::UInt(value) => Some(seed_from_int(python::Int::Small(*value as i128))),
        Value::Float(value) => python::int_from_float(*value).map(seed_from_int),
        Value::Str(text) => python::int_from_str(text).map(seed_from_int),
        Value::Bin(bytes) => python::int_from_bytes(bytes).map(seed_from_int),
        _ => None,
    }
    .ok_or_else(not_int)
}

fn sample_count(value: &Value<'_>) -> Result<u64, Error> {
    let bad = || invalid("sampling_params.n", "expected a positive integer");
    let count = match value {
        Value::Int(value) => u64::try_from(*value).ok(),
        Value::UInt(value) => Some(*value),
        // NumPy integer scalars count, and `timedelta64` is one of them.
        Value::Scalar(scalar) => match scalar.value {
            ScalarValue::Int(value) | ScalarValue::Timedelta(value) if value != i64::MIN => {
                u64::try_from(value).ok()
            }
            ScalarValue::UInt(value) => Some(value),
            _ => None,
        },
        _ => None,
    };
    count.filter(|count| *count >= 1).ok_or_else(bad)
}

// ---------------------------------------------------------------------------
// Requests
// ---------------------------------------------------------------------------

/// What a request asks the server to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Endpoint {
    /// Run the policy on the observation. Also what a missing `endpoint` key
    /// or any value that does not equal the string `reset` means.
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

/// The session id a request carries: `str(value)` of a truthy `session_id`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionId<'a> {
    /// The id the reference uses. Strings borrow from the frame; integers,
    /// booleans, floats, `bytes` and NumPy scalars are rendered as Python
    /// prints them.
    Text(Cow<'a, str>),
    /// The reference accepts the request, but its id is `str()` of a value
    /// whose text is not reproduced here: a list, map, extension, timestamp,
    /// array, extended-precision float, datetime or timedelta, or `bytes` or
    /// a NumPy string scalar longer than 256 bytes or characters.
    Unrepresentable,
}

/// A sampling seed: `int(value)`, which Python does not bound.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Seed {
    /// A seed that fits `i64`.
    Int(i64),
    /// Any other seed, in decimal with a leading `-` when negative.
    Big(String),
}

impl fmt::Display for Seed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Seed::Int(value) => write!(f, "{value}"),
            Seed::Big(digits) => f.write_str(digits),
        }
    }
}

/// The `sampling_params` map of an inference request.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SamplingParams<'a> {
    /// How many samples the policy returns; `None` means the default of 1.
    /// Whether values above 1 are served is up to the deployed policy.
    pub n: Option<u64>,
    /// The `num_inference_steps` value when the key is present, as its
    /// MessagePack encoding in the frame. The reference passes the value on
    /// unchecked, so it can be anything, including `nil`; [`Value::decode`]
    /// reads it.
    pub num_inference_steps: Option<&'a [u8]>,
}

/// The routing fields of a request.
///
/// For [`Endpoint::Reset`] the reference ignores every other key, so the
/// remaining fields are `None` and are not validated.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RequestEnvelope<'a> {
    /// Requested operation.
    pub endpoint: Endpoint,
    /// Session id carried by the request; `None` when the key is absent or
    /// falsy in Python (`nil`, `false`, `0`, `""`, an empty list or map).
    pub session_id: Option<SessionId<'a>>,
    /// Sampling seed; `None` when absent or `nil`.
    pub seed: Option<Seed>,
    /// Sampling overrides; `None` when the key is absent or falsy.
    pub sampling_params: Option<SamplingParams<'a>>,
}

/// What the routing keys hold, as found in the frame; a later duplicate key
/// replaces an earlier one, as in a Python dict.
#[derive(Default)]
struct RoutingFields<'a> {
    endpoint: Option<Result<Routed<'a>, Error>>,
    session_id: Option<Result<Routed<'a>, Error>>,
    seed: Option<Result<Routed<'a>, Error>>,
    sampling_params: Option<Result<Routed<'a>, Error>>,
}

impl<'a> RoutingFields<'a> {
    fn slot(&mut self, key: &[u8]) -> Option<&mut Option<Result<Routed<'a>, Error>>> {
        match key {
            b"endpoint" => Some(&mut self.endpoint),
            b"session_id" => Some(&mut self.session_id),
            b"seed" => Some(&mut self.seed),
            b"sampling_params" => Some(&mut self.sampling_params),
            _ => None,
        }
    }

    /// Applies the reference's request handling, in its order.
    fn into_envelope(self, walker: &Walker<'a>) -> Result<RequestEnvelope<'a>, Error> {
        // A value the NumPy pass rejects fails the whole payload first.
        let endpoint = self.endpoint.transpose()?;
        let session_id = self.session_id.transpose()?;
        let seed = self.seed.transpose()?;
        let sampling = self.sampling_params.transpose()?;

        // A list or a dict is never equal to "reset".
        if let Some(Routed::Value(endpoint)) = &endpoint
            && is_reset(endpoint)?
        {
            return Ok(RequestEnvelope {
                endpoint: Endpoint::Reset,
                ..RequestEnvelope::default()
            });
        }
        let session_id = match session_id {
            None => None,
            Some(Routed::Value(value)) => match truthy("session_id", &value)? {
                true => Some(session_text(value)?),
                false => None,
            },
            // `str()` of a non-empty list or dict is its repr.
            Some(Routed::List(len) | Routed::Dict { len, .. }) => {
                (len > 0).then_some(SessionId::Unrepresentable)
            }
        };
        let not_a_map = invalid("sampling_params", "expected a map");
        let sampling_params = match sampling {
            None | Some(Routed::List(0) | Routed::Dict { len: 0, .. }) => None,
            Some(Routed::Value(value)) => match truthy("sampling_params", &value)? {
                true => return Err(not_a_map),
                false => None,
            },
            Some(Routed::List(_)) => return Err(not_a_map),
            Some(Routed::Dict { n, steps, .. }) => Some(SamplingParams {
                n: match n {
                    Some(offset) => Some(sample_count(
                        &walker.scalar_at(offset, 2).unwrap_or(Value::Nil),
                    )?),
                    None => None,
                },
                num_inference_steps: steps.map(|(start, end)| &walker.reader.buf[start..end]),
            }),
        };
        let seed = match seed {
            None | Some(Routed::Value(Value::Nil)) => None,
            Some(Routed::Value(value)) => Some(seed_from(&value)?),
            Some(_) => return Err(invalid("seed", "int() does not accept this value")),
        };
        Ok(RequestEnvelope {
            endpoint: Endpoint::Infer,
            session_id,
            seed,
            sampling_params,
        })
    }
}

impl<'a> RequestEnvelope<'a> {
    /// Reads the routing fields of a request frame without decoding it.
    ///
    /// The frame is never modified or re-encoded; forward the original bytes.
    ///
    /// # Cost
    ///
    /// Time is linear in the frame, and for an ordinary observation it is the
    /// time to step over a few dozen length prefixes. Memory does not depend
    /// on the frame at all: for any input, well formed or not, this requests
    /// at most 8 KiB from the allocator, and for a request whose `session_id`
    /// is a string and whose seed is an integer it requests nothing.
    ///
    /// Only the four routing fields are looked at, and of those only what the
    /// reference's request handling uses. A scalar or a NumPy marker is
    /// converted. A list or a dict is walked and counted, never stored. What
    /// is allocated is the result: a seed too long for 64 bits (at most 4300
    /// digits, Python's limit), or a session id that has to be rendered (the
    /// `repr` of at most 256 bytes, or a UTF-32 string scalar of at most 256
    /// characters).
    ///
    /// # What this reproduces
    ///
    /// Everything the reference decides from the frame's MessagePack
    /// structure (size, truncation, string encoding, timestamps, hashable
    /// keys, nesting, trailing bytes, a map at the top level) and from the
    /// four routing fields. It does **not** look for NumPy markers in the
    /// values it steps over, so these frames pass here that the reference
    /// answers with `Invalid request payload`:
    ///
    /// - a malformed or unsupported NumPy marker under another key (for
    ///   example a complex dtype in an observation array), or one nested more
    ///   than 32 containers deep inside a routing field;
    /// - a value under another key nested deeper than
    ///   [`UNPACK_FRAME_BUDGET`] allows.
    ///
    /// One shape is rejected here that the reference accepts: a routing field
    /// holding a map in which more than eight malformed markers are each
    /// hidden behind a later duplicate of their key.
    ///
    /// [`RequestEnvelope::decode`] gives the reference's verdict for all of
    /// these.
    pub fn peek(frame: &'a [u8]) -> Result<Self, Error> {
        check_len(frame)?;
        Self::read(Walker::new(frame))
    }

    fn read(mut walker: Walker<'a>) -> Result<Self, Error> {
        let frame = walker.reader.buf;
        let Token::Map(len) = walker.reader.token()? else {
            return Err(Error::NotAMap);
        };
        let mut routing = RoutingFields::default();
        let mut fields = MarkerFields::default();
        for _ in 0..len {
            let key_start = walker.reader.pos;
            let mut slot = None;
            match walker.reader.token()? {
                Token::Str(key) => {
                    msgpack::validate_utf8(key, key_start)?;
                    fields.record(key, false, walker.reader.pos);
                    slot = routing.slot(key);
                }
                Token::Bin(key) => fields.record(key, true, walker.reader.pos),
                Token::Ext(code, data) => msgpack::check_ext(code, data, true, key_start)?,
                Token::Array(_) => {
                    walker.reader.pos = key_start;
                    walker.reader.skip(1, true)?;
                }
                Token::Map(_) => return Err(Error::UnhashableKey { offset: key_start }),
                _ => {}
            }
            match slot {
                Some(slot) => *slot = Some(walker.routed(2, 1)?),
                None => walker.reader.skip(1, false)?,
            }
        }
        walker.reader.finish()?;
        // A top-level map that is itself a NumPy marker is not a request.
        if marker(frame, &fields).is_some() {
            return Err(Error::NotAMap);
        }
        routing.into_envelope(&walker)
    }

    /// Decodes the whole frame and returns its routing fields: the
    /// reference's full verdict on a request.
    ///
    /// Unlike [`RequestEnvelope::peek`] this converts every NumPy marker in
    /// the frame and follows values as deep as the reference does. Array data
    /// is still borrowed, and a marker is recognised from its keys without
    /// decoding its fields, so an ordinary 3 MB observation decodes with a
    /// few kilobytes of allocation. See the module documentation for the
    /// bound on any frame.
    pub fn decode(frame: &'a [u8]) -> Result<Self, Error> {
        Observation::decode(frame)?;
        Self::read(Walker::accepted(frame))
    }

    /// The session this request belongs to, given the session the connection
    /// used last (`None` on a fresh connection or after a reset). The request's
    /// own id wins, then the connection's, then [`DEFAULT_SESSION_ID`].
    ///
    /// For routing affinity, use the explicit [`Self::session_id`] instead.
    /// A fresh connection with no id resolves to the shared string `"default"`,
    /// so hashing that fallback would send every such client to the same worker.
    /// Treat absent and unrepresentable ids as having no explicit affinity key.
    /// A session id can change on the next request on the same connection.
    /// A relay that selects its worker when the WebSocket opens keeps that worker
    /// for the connection. Request-level affinity requires a separate routing policy.
    ///
    /// Returns `None` when the request carries an id that is
    /// [`SessionId::Unrepresentable`].
    pub fn resolve_session_id<'s>(&'s self, current: Option<&'s str>) -> Option<&'s str> {
        match &self.session_id {
            Some(SessionId::Text(text)) => Some(text),
            Some(SessionId::Unrepresentable) => None,
            None => Some(current.unwrap_or(DEFAULT_SESSION_ID)),
        }
    }
}

fn lookup<'v, 'a>(entries: &'v [(Value<'a>, Value<'a>)], key: &str) -> Option<&'v Value<'a>> {
    entries
        .iter()
        .find(|(candidate, _)| candidate.as_str() == Some(key))
        .map(|(_, value)| value)
}

/// Decodes a frame whose top-level value must be a plain map.
fn decode_map(frame: &[u8]) -> Result<Vec<(Value<'_>, Value<'_>)>, Error> {
    check_len(frame)?;
    let mut unpacker = Unpacker::new(frame);
    if !matches!(unpacker.reader.token()?, Token::Map(_)) {
        return Err(Error::NotAMap);
    }
    unpacker.reader.pos = 0;
    let value = unpacker.unpack(1, 0).map_err(Stop::into_error)?;
    unpacker.reader.finish()?;
    match value {
        Value::Map(entries) => Ok(entries),
        _ => Err(Error::NotAMap),
    }
}

/// A fully decoded request: every top-level entry, in wire order.
///
/// Observation keys are policy-specific (for the Cosmos3 DROID policy:
/// `prompt`, `observation/wrist_image_left`, `observation/joint_position`,
/// and so on), so they are exposed as a map, not as fields. Array data
/// borrows from the frame.
#[derive(Debug, Clone, PartialEq)]
pub struct Observation<'a> {
    /// Top-level entries, including the routing keys. Keys can be any
    /// hashable MessagePack value.
    pub entries: Vec<(Value<'a>, Value<'a>)>,
}

impl<'a> Observation<'a> {
    /// Decodes a request frame, converting every NumPy marker in it.
    pub fn decode(frame: &'a [u8]) -> Result<Self, Error> {
        Ok(Self {
            entries: decode_map(frame)?,
        })
    }

    /// The value at the string key `key`.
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
    pub entries: Vec<(Value<'a>, Value<'a>)>,
}

impl<'a> PolicyServerConfig<'a> {
    /// Decodes the first frame the server sends.
    pub fn decode(frame: &'a [u8]) -> Result<Self, Error> {
        Ok(Self {
            entries: decode_map(frame)?,
        })
    }

    /// The value at the string key `key`.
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

fn encode_array(array: &NdArray<'_>, out: &mut Vec<u8>) -> Result<(), Error> {
    if array.data.len() > MAX_PAYLOAD_BYTES {
        return Err(Error::PayloadTooLarge {
            len: array.data.len(),
        });
    }
    out.reserve(array.data.len() + 64);
    msgpack::write_map_len(out, 4);
    msgpack::write_bin(out, b"__ndarray__");
    out.push(0xc3);
    msgpack::write_bin(out, b"data");
    msgpack::write_bin(out, array.data);
    msgpack::write_bin(out, b"dtype");
    msgpack::write_str(out, &array.dtype.to_string());
    msgpack::write_bin(out, b"shape");
    msgpack::write_array_len(out, array.shape.len());
    for dim in &array.shape {
        msgpack::write_uint(out, *dim as u64);
    }
    Ok(())
}

impl<'a> ServerMessage<'a> {
    /// Decodes a reply frame.
    ///
    /// The handshake has no distinguishing shape; decode the first frame of a
    /// connection with [`PolicyServerConfig::decode`] instead.
    pub fn decode(frame: &'a [u8]) -> Result<Self, Error> {
        let entries = match Value::decode(frame)? {
            Value::NdArray(array) => return Ok(Self::Actions(Actions::Array(*array))),
            Value::Map(entries) => entries,
            _ => return Err(Error::UnexpectedMessage("not an array or a map")),
        };
        if let (Some(Value::Str("error")), Some(Value::Str(message))) =
            (lookup(&entries, "type"), lookup(&entries, "message"))
        {
            return Ok(Self::Error(ErrorReply { message }));
        }
        if let ([_], Some(Value::Str(status))) = (entries.as_slice(), lookup(&entries, "status")) {
            return Ok(Self::Reset(ResetReply { status }));
        }
        if entries.is_empty() {
            return Err(Error::UnexpectedMessage("empty map"));
        }
        entries
            .into_iter()
            .map(|entry| match entry {
                (Value::Str(name), Value::NdArray(array)) => Ok((name, *array)),
                _ => Err(Error::UnexpectedMessage(
                    "map is not an error, a reset status, or named arrays",
                )),
            })
            .collect::<Result<Vec<_>, _>>()
            .map(|named| Self::Actions(Actions::Named(named)))
    }

    /// Encodes the frame the way the reference server does.
    ///
    /// The output is checked byte for byte against frames captured from a
    /// vLLM-Omni server for [`ServerMessage::Error`], [`ServerMessage::Reset`]
    /// and [`Actions::Array`]. [`Actions::Named`] follows the same rules but
    /// has no captured reference frame.
    pub fn encode(&self) -> Result<Vec<u8>, Error> {
        let mut out = Vec::new();
        match self {
            Self::Actions(Actions::Array(array)) => encode_array(array, &mut out)?,
            Self::Actions(Actions::Named(named)) => {
                msgpack::write_map_len(&mut out, named.len());
                for (name, array) in named {
                    msgpack::write_str(&mut out, name);
                    encode_array(array, &mut out)?;
                }
            }
            Self::Reset(reply) => {
                msgpack::write_map_len(&mut out, 1);
                msgpack::write_str(&mut out, "status");
                msgpack::write_str(&mut out, reply.status);
            }
            Self::Error(reply) => {
                msgpack::write_map_len(&mut out, 2);
                msgpack::write_str(&mut out, "type");
                msgpack::write_str(&mut out, "error");
                msgpack::write_str(&mut out, "message");
                msgpack::write_str(&mut out, reply.message);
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
