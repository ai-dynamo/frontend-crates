// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! MessagePack reading and writing with the acceptance rules of `msgspec`,
//! the decoder the reference server uses.

use super::{Error, MAX_NESTING};

/// One MessagePack item: a complete scalar, or the header of a container.
#[derive(Clone, Copy)]
pub(super) enum Token<'a> {
    Nil,
    Bool(bool),
    Int(i64),
    UInt(u64),
    Float(f64),
    Str(&'a [u8]),
    Bin(&'a [u8]),
    Array(u32),
    Map(u32),
    Ext(i8, &'a [u8]),
}

#[derive(Clone)]
pub(super) struct Reader<'a> {
    pub(super) buf: &'a [u8],
    pub(super) pos: usize,
}

impl<'a> Reader<'a> {
    pub(super) fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    pub(super) fn at(buf: &'a [u8], pos: usize) -> Self {
        Self { buf, pos }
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

    fn len16(&mut self) -> Result<usize, Error> {
        Ok(u16::from_be_bytes(self.fixed()?) as usize)
    }

    fn len32(&mut self) -> Result<usize, Error> {
        Ok(u32::from_be_bytes(self.fixed()?) as usize)
    }

    fn ext(&mut self, len: usize) -> Result<Token<'a>, Error> {
        let code = self.fixed::<1>()?[0] as i8;
        Ok(Token::Ext(code, self.take(len)?))
    }

    /// Reads the next item. Scalars are consumed whole, with strings and
    /// binaries borrowed; for containers only the header is consumed.
    pub(super) fn token(&mut self) -> Result<Token<'a>, Error> {
        let offset = self.pos;
        let marker = self.fixed::<1>()?[0];
        Ok(match marker {
            0x00..=0x7f => Token::Int(marker as i64),
            0x80..=0x8f => Token::Map((marker & 0x0f) as u32),
            0x90..=0x9f => Token::Array((marker & 0x0f) as u32),
            0xa0..=0xbf => Token::Str(self.take((marker & 0x1f) as usize)?),
            0xc0 => Token::Nil,
            0xc1 => return Err(Error::InvalidMarker { offset }),
            0xc2 => Token::Bool(false),
            0xc3 => Token::Bool(true),
            0xc4 => {
                let len = self.len8()?;
                Token::Bin(self.take(len)?)
            }
            0xc5 => {
                let len = self.len16()?;
                Token::Bin(self.take(len)?)
            }
            0xc6 => {
                let len = self.len32()?;
                Token::Bin(self.take(len)?)
            }
            0xc7 => {
                let len = self.len8()?;
                self.ext(len)?
            }
            0xc8 => {
                let len = self.len16()?;
                self.ext(len)?
            }
            0xc9 => {
                let len = self.len32()?;
                self.ext(len)?
            }
            0xca => Token::Float(f32::from_be_bytes(self.fixed()?) as f64),
            0xcb => Token::Float(f64::from_be_bytes(self.fixed()?)),
            0xcc => Token::Int(self.fixed::<1>()?[0] as i64),
            0xcd => Token::Int(u16::from_be_bytes(self.fixed()?) as i64),
            0xce => Token::Int(u32::from_be_bytes(self.fixed()?) as i64),
            0xcf => {
                let value = u64::from_be_bytes(self.fixed()?);
                i64::try_from(value).map_or(Token::UInt(value), Token::Int)
            }
            0xd0 => Token::Int(i8::from_be_bytes(self.fixed()?) as i64),
            0xd1 => Token::Int(i16::from_be_bytes(self.fixed()?) as i64),
            0xd2 => Token::Int(i32::from_be_bytes(self.fixed()?) as i64),
            0xd3 => Token::Int(i64::from_be_bytes(self.fixed()?)),
            0xd4 => self.ext(1)?,
            0xd5 => self.ext(2)?,
            0xd6 => self.ext(4)?,
            0xd7 => self.ext(8)?,
            0xd8 => self.ext(16)?,
            0xd9 => {
                let len = self.len8()?;
                Token::Str(self.take(len)?)
            }
            0xda => {
                let len = self.len16()?;
                Token::Str(self.take(len)?)
            }
            0xdb => {
                let len = self.len32()?;
                Token::Str(self.take(len)?)
            }
            0xdc => Token::Array(self.len16()? as u32),
            0xdd => Token::Array(self.len32()? as u32),
            0xde => Token::Map(self.len16()? as u32),
            0xdf => Token::Map(self.len32()? as u32),
            0xe0..=0xff => Token::Int(marker as i8 as i64),
        })
    }

    /// Steps over one whole value, applying every check `msgspec` applies
    /// while decoding it: strings are UTF-8, timestamp extensions are well
    /// formed, map keys are hashable, and nesting stays within
    /// [`MAX_NESTING`].
    ///
    /// `nesting` is the number of containers already open around the value;
    /// `hashable` says the value sits in a map-key position. Nothing is
    /// copied and nothing is allocated: the open containers are tracked in a
    /// small array on the stack, or in a larger one for a value nested more
    /// than [`INLINE_FRAMES`] deep.
    pub(super) fn skip(&mut self, nesting: usize, hashable: bool) -> Result<(), Error> {
        // Most values are scalars; settle those before setting up a stack.
        let start = self.pos;
        match self.token()? {
            Token::Str(bytes) => return validate_utf8(bytes, start),
            Token::Ext(code, data) => return check_ext(code, data, hashable, start),
            Token::Map(len) if !hashable && nesting + 2 <= MAX_NESTING => {
                if self.skip_flat_map(len)? {
                    return Ok(());
                }
                self.pos = start;
            }
            Token::Array(_) | Token::Map(_) => self.pos = start,
            _ => return Ok(()),
        }
        let mut frames = [Frame::default(); INLINE_FRAMES];
        if self.skip_nested(&mut frames, nesting, hashable)? {
            return Ok(());
        }
        self.pos = start;
        self.skip_deep(nesting, hashable)
    }

    /// [`Reader::skip`] for a value nested deeper than the inline frames
    /// hold. Kept out of line so that its array is only set up when needed.
    #[inline(never)]
    fn skip_deep(&mut self, nesting: usize, hashable: bool) -> Result<(), Error> {
        let mut frames = [Frame::default(); MAX_NESTING];
        // Nesting past `MAX_NESTING` is an error before the frames run out.
        self.skip_nested(&mut frames, nesting, hashable).map(|_| ())
    }

    /// Walks one value with `frames` as the stack of open containers.
    /// Returns `false` if the value nests deeper than `frames` can hold.
    fn skip_nested(
        &mut self,
        frames: &mut [Frame],
        nesting: usize,
        hashable: bool,
    ) -> Result<bool, Error> {
        let mut open = 0usize;
        let mut hashable = hashable;
        loop {
            let offset = self.pos;
            let opened = match self.token()? {
                Token::Str(bytes) => {
                    validate_utf8(bytes, offset)?;
                    None
                }
                Token::Ext(code, data) => {
                    check_ext(code, data, hashable, offset)?;
                    None
                }
                Token::Map(_) if hashable => return Err(Error::UnhashableKey { offset }),
                Token::Map(len) => Some(Frame {
                    remaining: len,
                    map: true,
                    value_next: false,
                    hashable: false,
                }),
                Token::Array(len) => Some(Frame {
                    remaining: len,
                    map: false,
                    value_next: false,
                    hashable,
                }),
                _ => None,
            };
            if let Some(frame) = opened {
                check_nesting(nesting + open + 1)?;
                if frame.remaining > 0 {
                    if open == frames.len() {
                        return Ok(false);
                    }
                    frames[open] = frame;
                    open += 1;
                }
            }
            // Move to the next pending item, closing finished containers.
            loop {
                if open == 0 {
                    return Ok(true);
                }
                let frame = &mut frames[open - 1];
                if frame.map && frame.value_next {
                    frame.value_next = false;
                    hashable = false;
                    break;
                }
                if frame.remaining == 0 {
                    open -= 1;
                    continue;
                }
                frame.remaining -= 1;
                frame.value_next = frame.map;
                // A map key, and everything inside an array key, must be hashable.
                hashable = frame.map || frame.hashable;
                break;
            }
        }
    }

    /// Steps over the entries of a map whose keys are scalars and whose
    /// values are scalars or arrays of scalars, which is the shape of every
    /// NumPy marker. Returns `false`, having consumed an arbitrary amount,
    /// when the map is not that flat and needs the general walk.
    fn skip_flat_map(&mut self, len: u32) -> Result<bool, Error> {
        for _ in 0..len {
            let offset = self.pos;
            match self.token()? {
                Token::Str(bytes) => validate_utf8(bytes, offset)?,
                Token::Array(_) | Token::Map(_) | Token::Ext(..) => return Ok(false),
                _ => {}
            }
            let offset = self.pos;
            match self.token()? {
                Token::Str(bytes) => validate_utf8(bytes, offset)?,
                Token::Ext(code, data) => check_ext(code, data, false, offset)?,
                Token::Map(_) => return Ok(false),
                Token::Array(items) => {
                    for _ in 0..items {
                        let offset = self.pos;
                        match self.token()? {
                            Token::Str(bytes) => validate_utf8(bytes, offset)?,
                            Token::Ext(code, data) => check_ext(code, data, false, offset)?,
                            Token::Array(_) | Token::Map(_) => return Ok(false),
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(true)
    }

    pub(super) fn finish(&self) -> Result<(), Error> {
        if self.pos == self.buf.len() {
            Ok(())
        } else {
            Err(Error::TrailingBytes { offset: self.pos })
        }
    }
}

pub(super) fn check_nesting(level: usize) -> Result<(), Error> {
    if level > MAX_NESTING {
        return Err(Error::NestingTooDeep);
    }
    Ok(())
}

pub(super) fn check_utf8(bytes: &[u8], offset: usize) -> Result<&str, Error> {
    std::str::from_utf8(bytes).map_err(|_| Error::InvalidUtf8 { offset })
}

/// [`check_utf8`] for a string that is only being stepped over. Keys and
/// dtype names are short and ASCII, which is cheaper to establish.
#[inline]
pub(super) fn validate_utf8(bytes: &[u8], offset: usize) -> Result<(), Error> {
    if bytes.is_ascii() {
        return Ok(());
    }
    check_utf8(bytes, offset).map(|_| ())
}

/// Extension type -1 is a timestamp, which `msgspec` turns into a `datetime`
/// (hashable, range-checked). Every other extension becomes an `Ext` object,
/// which cannot be a dict key.
pub(super) fn check_ext(code: i8, data: &[u8], hashable: bool, offset: usize) -> Result<(), Error> {
    if code != -1 {
        return if hashable {
            Err(Error::UnhashableKey { offset })
        } else {
            Ok(())
        };
    }
    let Some((seconds, nanos)) = timestamp_parts(data) else {
        return Err(Error::InvalidTimestamp { offset });
    };
    // Years 1 through 9999, the range of Python's `datetime`, whose
    // microsecond resolution rounds the last half microsecond up a second.
    const LAST_SECOND: i64 = 253_402_300_799;
    if nanos > 999_999_999
        || !(-62_135_596_800..=LAST_SECOND).contains(&seconds)
        || (seconds == LAST_SECOND && nanos >= 999_999_500)
    {
        return Err(Error::InvalidTimestamp { offset });
    }
    Ok(())
}

/// Seconds and nanoseconds of a timestamp extension payload, by its length.
pub(super) fn timestamp_parts(data: &[u8]) -> Option<(i64, u32)> {
    Some(match data.len() {
        4 => (
            u32::from_be_bytes([data[0], data[1], data[2], data[3]]) as i64,
            0,
        ),
        8 => {
            let mut raw = [0u8; 8];
            raw.copy_from_slice(data);
            let raw = u64::from_be_bytes(raw);
            ((raw & 0x3_ffff_ffff) as i64, (raw >> 34) as u32)
        }
        12 => {
            let mut seconds = [0u8; 8];
            seconds.copy_from_slice(&data[4..]);
            (
                i64::from_be_bytes(seconds),
                u32::from_be_bytes([data[0], data[1], data[2], data[3]]),
            )
        }
        _ => return None,
    })
}

/// A timestamp as the `datetime` the reference holds: microseconds since the
/// epoch, with nanoseconds rounded half up.
pub(super) fn timestamp_micros(data: &[u8]) -> Option<i128> {
    let (seconds, nanos) = timestamp_parts(data)?;
    Some(seconds as i128 * 1_000_000 + (nanos as i128 + 500) / 1000)
}

/// Container frames [`Reader::skip`] keeps ready before it needs its larger array.
pub(super) const INLINE_FRAMES: usize = 16;

/// An open container: items left for an array, entries left for a map.
#[derive(Clone, Copy, Default)]
struct Frame {
    remaining: u32,
    map: bool,
    /// In a map, the value of the current entry is still to come.
    value_next: bool,
    /// For an array: it sits in a key, so its items must be hashable.
    hashable: bool,
}

// ---------------------------------------------------------------------------
// Writers. Each picks the shortest encoding, as `msgspec` does.
// ---------------------------------------------------------------------------

fn write_len(out: &mut Vec<u8>, len: usize, short: Option<(usize, u8)>, wide: [u8; 3]) {
    match short {
        Some((limit, base)) if len < limit => out.push(base | len as u8),
        _ if len < 0x100 && wide[0] != 0 => out.extend_from_slice(&[wide[0], len as u8]),
        _ if len < 0x1_0000 => {
            out.push(wide[1]);
            out.extend_from_slice(&(len as u16).to_be_bytes());
        }
        _ => {
            out.push(wide[2]);
            out.extend_from_slice(&(len as u32).to_be_bytes());
        }
    }
}

pub(super) fn write_map_len(out: &mut Vec<u8>, len: usize) {
    write_len(out, len, Some((16, 0x80)), [0, 0xde, 0xdf]);
}

pub(super) fn write_array_len(out: &mut Vec<u8>, len: usize) {
    write_len(out, len, Some((16, 0x90)), [0, 0xdc, 0xdd]);
}

pub(super) fn write_str(out: &mut Vec<u8>, text: &str) {
    write_len(out, text.len(), Some((32, 0xa0)), [0xd9, 0xda, 0xdb]);
    out.extend_from_slice(text.as_bytes());
}

pub(super) fn write_bin(out: &mut Vec<u8>, data: &[u8]) {
    write_len(out, data.len(), None, [0xc4, 0xc5, 0xc6]);
    out.extend_from_slice(data);
}

pub(super) fn write_uint(out: &mut Vec<u8>, value: u64) {
    if value < 0x80 {
        out.push(value as u8);
    } else if value < 0x100 {
        out.extend_from_slice(&[0xcc, value as u8]);
    } else if value < 0x1_0000 {
        out.push(0xcd);
        out.extend_from_slice(&(value as u16).to_be_bytes());
    } else if value < 0x1_0000_0000 {
        out.push(0xce);
        out.extend_from_slice(&(value as u32).to_be_bytes());
    } else {
        out.push(0xcf);
        out.extend_from_slice(&value.to_be_bytes());
    }
}
