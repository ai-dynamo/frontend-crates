// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Evaluation of one routing field (`endpoint`, `session_id`, `seed`,
//! `sampling_params`) without building its value.
//!
//! The reference's request handling asks little of these fields: whether the
//! value is truthy, what `str()` or `int()` of it is, whether it is a dict
//! and what two of its entries hold. A list or a plain dict answers all of
//! that from its length, so its contents are walked, to learn whether the
//! reference would reject them, and never stored. Only a scalar or a NumPy
//! marker is turned into a [`Value`], and those are bounded.
//!
//! Nothing here allocates in proportion to the frame. The walk keeps its
//! position in a fixed array on the stack.

use super::msgpack::{self, Reader, Token};
use super::{Error, MarkerFields, UNPACK_FRAME_BUDGET, Value, check_marker, integral, marker};

/// What a routing field holds, as far as the request handling can tell.
pub(super) enum Routed<'a> {
    /// A scalar, or a NumPy marker converted.
    Value(Value<'a>),
    /// A list of this many items.
    List(u32),
    /// A dict that is not a NumPy marker.
    Dict {
        /// Entries in the encoding; zero only for an empty dict.
        len: u32,
        /// Where the value of its last `n` entry starts.
        n: Option<usize>,
        /// The encoded value of its last `num_inference_steps` entry.
        steps: Option<(usize, usize)>,
    },
}

/// Containers the walk follows inside a routing field. Anything nested deeper
/// is stepped over like the value of any other key: checked as MessagePack,
/// not searched for NumPy markers.
const WALK_DEPTH: usize = 32;

/// Times the walk may scan ahead in a map for a later key equal to one whose
/// value the reference would reject. Each scan is linear in the map, so the
/// cap keeps the whole walk linear in the frame.
const KEY_SCANS: usize = 8;

#[derive(Clone, Copy, Default)]
struct Level {
    remaining: u32,
    map: bool,
    /// The key whose value is being walked, and where that value starts.
    key_start: u32,
    value_start: u32,
}

/// Which entry of a routing field's own dict is being walked.
#[derive(Clone, Copy, PartialEq)]
enum RootKey {
    Other,
    SampleCount,
    Steps,
}

pub(super) struct Walker<'a> {
    pub(super) reader: Reader<'a>,
    /// Bytes of nested maps the walk may still pre-read to learn whether they
    /// are NumPy markers. Keeps the walk linear however maps are nested.
    work: usize,
    key_scans: usize,
    /// The frame has already been fully decoded and accepted, so a value the
    /// reference would reject can only be one a later duplicate key hides.
    accepted: bool,
}

/// Reads the keys of the map at `reader`, stepping over its values, and
/// returns where its marker fields are. The reader ends after the map.
pub(super) fn scan_marker_fields(
    reader: &mut Reader<'_>,
    nesting: usize,
) -> Result<MarkerFields, Error> {
    let mut fields = MarkerFields::default();
    let Token::Map(len) = reader.token()? else {
        return Ok(fields);
    };
    msgpack::check_nesting(nesting + 1)?;
    for _ in 0..len {
        let start = reader.pos;
        match reader.token()? {
            Token::Str(key) => {
                msgpack::validate_utf8(key, start)?;
                fields.record(key, false, reader.pos);
            }
            Token::Bin(key) => fields.record(key, true, reader.pos),
            Token::Ext(code, data) => msgpack::check_ext(code, data, true, start)?,
            Token::Array(_) => {
                reader.pos = start;
                reader.skip(nesting + 1, true)?;
            }
            Token::Map(_) => return Err(Error::UnhashableKey { offset: start }),
            _ => {}
        }
        reader.skip(nesting + 1, false)?;
    }
    Ok(fields)
}

/// A number as a dict key sees it: `1`, `1.0` and `True` are one key.
#[derive(PartialEq)]
enum Number {
    Integer(i128),
    Float(u64),
}

fn number(token: Token<'_>) -> Option<Number> {
    Some(match token {
        Token::Bool(value) => Number::Integer(value as i128),
        Token::Int(value) => Number::Integer(value as i128),
        Token::UInt(value) => Number::Integer(value as i128),
        Token::Float(value) if value.is_nan() => return None,
        Token::Float(value) => match integral(value) {
            Some(value) => Number::Integer(value),
            None => Number::Float(value.to_bits()),
        },
        _ => return None,
    })
}

/// Whether the keys encoded at `a` and `b` are equal in Python, compared
/// element by element without decoding either.
fn keys_equal(buf: &[u8], a: usize, b: usize) -> bool {
    let (mut left, mut right) = (Reader::at(buf, a), Reader::at(buf, b));
    let mut pending = 1u64;
    while pending > 0 {
        pending -= 1;
        let (Ok(x), Ok(y)) = (left.token(), right.token()) else {
            return false;
        };
        let equal = match (x, y) {
            (Token::Nil, Token::Nil) => true,
            (Token::Str(x), Token::Str(y)) | (Token::Bin(x), Token::Bin(y)) => x == y,
            (Token::Array(x), Token::Array(y)) => {
                pending += x as u64;
                x == y
            }
            (Token::Ext(_, x), Token::Ext(_, y)) => {
                let (x, y) = (msgpack::timestamp_micros(x), msgpack::timestamp_micros(y));
                x.is_some() && x == y
            }
            (x, y) => number(x).is_some_and(|x| number(y) == Some(x)),
        };
        if !equal {
            return false;
        }
    }
    true
}

impl<'a> Walker<'a> {
    pub(super) fn new(frame: &'a [u8]) -> Self {
        Self {
            reader: Reader::new(frame),
            work: 4 * frame.len(),
            key_scans: KEY_SCANS,
            accepted: false,
        }
    }

    /// A walker for a frame the full decoder has already accepted.
    pub(super) fn accepted(frame: &'a [u8]) -> Self {
        Self {
            accepted: true,
            ..Self::new(frame)
        }
    }

    /// Reads a map key, which must be hashable, into `level`.
    fn key(&mut self, level: &mut Level, nesting: usize) -> Result<RootKey, Error> {
        let start = self.reader.pos;
        let mut root_key = RootKey::Other;
        match self.reader.token()? {
            Token::Str(key) => {
                msgpack::validate_utf8(key, start)?;
                root_key = match key {
                    b"n" => RootKey::SampleCount,
                    b"num_inference_steps" => RootKey::Steps,
                    _ => RootKey::Other,
                };
            }
            Token::Ext(code, data) => msgpack::check_ext(code, data, true, start)?,
            Token::Array(_) => {
                self.reader.pos = start;
                self.reader.skip(nesting, true)?;
            }
            Token::Map(_) => return Err(Error::UnhashableKey { offset: start }),
            _ => {}
        }
        level.key_start = start as u32;
        level.value_start = self.reader.pos as u32;
        Ok(root_key)
    }

    /// Whether a later entry of the map being walked has a key equal to the
    /// current one. A dict keeps only the later entry, so the reference never
    /// sees the current value. The reader is left where it was.
    fn overridden(&mut self, level: &Level, nesting: usize) -> Result<bool, Error> {
        if self.accepted {
            return Ok(true);
        }
        if self.key_scans == 0 {
            return Ok(false);
        }
        self.key_scans -= 1;
        let resume = self.reader.pos;
        let mut found = false;
        for _ in 0..level.remaining {
            let key = self.reader.pos;
            self.reader.skip(nesting, true)?;
            self.reader.skip(nesting, false)?;
            if keys_equal(self.reader.buf, level.key_start as usize, key) {
                found = true;
                break;
            }
        }
        self.reader.pos = resume;
        Ok(found)
    }

    /// Walks the value at the reader and reports what the request handling
    /// can learn from it.
    ///
    /// The outer error is a frame `msgspec` rejects. The inner one is what
    /// the reference's NumPy pass raises inside the value. `depth` and
    /// `nesting` are as for the full decoder.
    pub(super) fn routed(
        &mut self,
        depth: usize,
        nesting: usize,
    ) -> Result<Result<Routed<'a>, Error>, Error> {
        let buf = self.reader.buf;
        let mut levels = [Level::default(); WALK_DEPTH];
        let mut open = 0usize;
        let mut root = Routed::Value(Value::Nil);
        let mut root_key = RootKey::Other;
        loop {
            let start = self.reader.pos;
            let nested = nesting + open;
            let mut outcome = Ok(());
            let scalar = if depth + open > UNPACK_FRAME_BUDGET {
                self.reader.skip(nested, false)?;
                outcome = Err(Error::RecursionBudgetExceeded);
                Value::Nil
            } else {
                match self.reader.token()? {
                    Token::Nil => Value::Nil,
                    Token::Bool(value) => Value::Bool(value),
                    Token::Int(value) => Value::Int(value),
                    Token::UInt(value) => Value::UInt(value),
                    Token::Float(value) => Value::Float(value),
                    Token::Str(bytes) => Value::Str(msgpack::check_utf8(bytes, start)?),
                    Token::Bin(bytes) => Value::Bin(bytes),
                    Token::Ext(code, data) => {
                        msgpack::check_ext(code, data, false, start)?;
                        Value::Ext { code, data }
                    }
                    Token::Array(len) => {
                        msgpack::check_nesting(nested + 1)?;
                        if open == 0 {
                            root = Routed::List(len);
                        }
                        if len > 0 && open < WALK_DEPTH {
                            levels[open] = Level {
                                remaining: len,
                                ..Level::default()
                            };
                            open += 1;
                            continue;
                        }
                        // Empty, or too deep to follow: step over it.
                        self.reader.pos = start;
                        self.reader.skip(nested, false)?;
                        Value::Nil
                    }
                    Token::Map(len) => {
                        msgpack::check_nesting(nested + 1)?;
                        let header_end = self.reader.pos;
                        self.reader.pos = start;
                        if depth + open + 2 > UNPACK_FRAME_BUDGET {
                            // Inspecting a dict costs the reference two more frames.
                            self.reader.skip(nested, false)?;
                            outcome = Err(Error::RecursionBudgetExceeded);
                        } else if open > 0 && (self.work == 0 || open == WALK_DEPTH) {
                            self.reader.skip(nested, false)?;
                        } else {
                            let fields = scan_marker_fields(&mut self.reader, nested)?;
                            if open > 0 {
                                self.work = self.work.saturating_sub(self.reader.pos - start);
                            }
                            // The reference does not look inside a marker. Only the
                            // routing field itself is converted; a marker nested in
                            // it is checked, which costs no memory.
                            let converted = match open {
                                0 => marker(buf, &fields)
                                    .map(|result| result.map(|value| root = Routed::Value(value))),
                                _ => check_marker(buf, &fields),
                            };
                            match converted {
                                Some(Ok(())) => {}
                                Some(Err(error)) => outcome = Err(error),
                                None => {
                                    if open == 0 {
                                        root = Routed::Dict {
                                            len,
                                            n: None,
                                            steps: None,
                                        };
                                    }
                                    if len > 0 {
                                        self.reader.pos = header_end;
                                        let mut level = Level {
                                            remaining: len,
                                            map: true,
                                            ..Level::default()
                                        };
                                        let key = self.key(&mut level, nested + 1)?;
                                        if open == 0 {
                                            root_key = key;
                                        }
                                        levels[open] = level;
                                        open += 1;
                                        continue;
                                    }
                                }
                            }
                        }
                        Value::Nil
                    }
                }
            };
            if open == 0 {
                if matches!(root, Routed::Value(Value::Nil)) {
                    root = Routed::Value(scalar);
                }
                return Ok(outcome.map(|()| root));
            }
            // Hand the finished value to its container, closing each one
            // that this completes.
            loop {
                let nested = nesting + open;
                let level = &mut levels[open - 1];
                level.remaining -= 1;
                if level.map {
                    if outcome.is_err() && self.overridden(&levels[open - 1], nested)? {
                        outcome = Ok(());
                    }
                    let level = &mut levels[open - 1];
                    if outcome.is_ok() {
                        if open == 1 {
                            let value = level.value_start as usize;
                            match (&mut root, root_key) {
                                (Routed::Dict { n, .. }, RootKey::SampleCount) => *n = Some(value),
                                (Routed::Dict { steps, .. }, RootKey::Steps) => {
                                    *steps = Some((value, self.reader.pos));
                                }
                                _ => {}
                            }
                        }
                        if level.remaining > 0 {
                            let key = self.key(level, nested)?;
                            if open == 1 {
                                root_key = key;
                            }
                            break;
                        }
                    } else {
                        // The dict is lost; step over what is left of it.
                        for _ in 0..level.remaining {
                            self.reader.skip(nested, true)?;
                            self.reader.skip(nested, false)?;
                        }
                    }
                } else if outcome.is_ok() {
                    if level.remaining > 0 {
                        break;
                    }
                } else {
                    for _ in 0..level.remaining {
                        self.reader.skip(nested, false)?;
                    }
                }
                open -= 1;
                if open == 0 {
                    return Ok(outcome.map(|()| root));
                }
            }
        }
    }

    /// The value starting at `offset`, if it is a scalar or a NumPy marker:
    /// what `sampling_params.n` has to be. The bytes there have already been
    /// walked, so they are well formed.
    pub(super) fn scalar_at(&self, offset: usize, nesting: usize) -> Option<Value<'a>> {
        let buf = self.reader.buf;
        let mut reader = Reader::at(buf, offset);
        Some(match reader.token().ok()? {
            Token::Nil => Value::Nil,
            Token::Bool(value) => Value::Bool(value),
            Token::Int(value) => Value::Int(value),
            Token::UInt(value) => Value::UInt(value),
            Token::Float(value) => Value::Float(value),
            Token::Str(bytes) => Value::Str(std::str::from_utf8(bytes).ok()?),
            Token::Bin(bytes) => Value::Bin(bytes),
            Token::Ext(code, data) => Value::Ext { code, data },
            Token::Array(_) => return None,
            Token::Map(_) => {
                reader.pos = offset;
                let fields = scan_marker_fields(&mut reader, nesting).ok()?;
                marker(buf, &fields)?.ok()?
            }
        })
    }
}
