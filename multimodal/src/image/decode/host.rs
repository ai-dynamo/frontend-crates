// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bitmap formats that use the serving container's FFmpeg.

use crate::{MmError, Result, host_codec};

const MAX_PIXELS: usize = 64 * 1024 * 1024;
const MAX_BYTES: usize = 32 * 1024 * 1024;

#[derive(Clone, Copy, Debug)]
pub(super) enum Format {
    Jpeg2000,
    Pcx,
}

impl Format {
    /// Recognize JP2 boxes and raw JPEG 2000 codestreams by signature; PCX
    /// has a one-byte magic, so check the version, encoding, storage layout
    /// and bounds.
    pub(super) fn sniff_extra(data: &[u8]) -> Option<Self> {
        if data.starts_with(b"\x00\x00\x00\x0cjP  \x0d\x0a\x87\x0a")
            || data.starts_with(b"\xff\x4f\xff\x51")
        {
            Some(Self::Jpeg2000)
        } else if let Some(h) = data.first_chunk::<128>()
            && h[0] == 0x0a
            && matches!(h[1], 0 | 2 | 3 | 5)
            && h[2] <= 1
            && matches!(h[3], 1 | 2 | 4 | 8)
            && matches!(h[65], 1..=4)
        {
            let xmin = le16(h, 4);
            let ymin = le16(h, 6);
            let xmax = le16(h, 8);
            let ymax = le16(h, 10);
            let stride = u32::from(le16(h, 66));
            (xmax >= xmin
                && ymax >= ymin
                && stride * 8 >= (u32::from(xmax - xmin) + 1) * u32::from(h[3]))
            .then_some(Self::Pcx)
        } else {
            None
        }
    }

    fn demuxer(self) -> &'static str {
        match self {
            Self::Jpeg2000 => "j2k_pipe",
            Self::Pcx => "pcx_pipe",
        }
    }

    /// The size in the header, as Pillow reads it, so that no decoder runs
    /// before the caller's limits apply.
    pub(super) fn dimensions(self, data: &[u8]) -> Result<(usize, usize)> {
        if data.len() > MAX_BYTES {
            return Err(MmError::limit_exceeded(format!(
                "{self:?}: encoded byte limit exceeded"
            )));
        }
        let size = match self {
            Self::Jpeg2000 => jp2_size(data)?,
            // `sniff_extra` checked the header and that max >= min.
            Self::Pcx => Some((
                usize::from(le16(data, 10) - le16(data, 6)) + 1,
                usize::from(le16(data, 8) - le16(data, 4)) + 1,
            )),
        };
        let (h, w) = size
            .filter(|(h, w)| *h > 0 && *w > 0)
            .ok_or_else(|| MmError::invalid_input(format!("{self:?}: invalid image dimensions")))?;
        if h.saturating_mul(w) > MAX_PIXELS {
            return Err(MmError::limit_exceeded(format!(
                "{self:?}: pixel limit exceeded"
            )));
        }
        Ok((h, w))
    }

    /// Callers obtained and limited `h` and `w` above before requesting pixels.
    pub(super) fn decode_rgb(self, data: &[u8], h: usize, w: usize) -> Result<Vec<u8>> {
        let len = h * w * 3;
        let rgb = host_codec::run(
            false,
            self.demuxer(),
            data,
            len,
            &[
                "-map",
                "0:v:0",
                "-frames:v",
                "1",
                "-threads",
                "1",
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                "pipe:1",
            ],
        )?;
        if rgb.len() != len {
            return Err(MmError::invalid_input(format!(
                "{self:?}: pixels disagree with image dimensions"
            )));
        }
        Ok(rgb)
    }
}

/// `(height, width)` from the image header box of a JP2 file, or from the
/// SIZ marker of a raw codestream. A JP2 file that declares CMYK is refused:
/// FFmpeg would read its four channels as RGBA.
fn jp2_size(data: &[u8]) -> Result<Option<(usize, usize)>> {
    if data.starts_with(b"\xff\x4f\xff\x51") {
        return Ok(siz_size(data));
    }
    let Some(header) = jp2_box(data, b"jp2h") else {
        return Ok(None);
    };
    // A colour specification by enumerated colour space 12, CMYK.
    if jp2_box(header, b"colr")
        .is_some_and(|colr| colr.first() == Some(&1) && be32(colr, 3) == Some(12))
    {
        return Err(MmError::unsupported(
            "Jpeg2000: CMYK images are not supported",
        ));
    }
    let size = jp2_box(header, b"ihdr")
        .and_then(|ihdr| Some((be32(ihdr, 0)? as usize, be32(ihdr, 4)? as usize)));
    // FFmpeg decodes the size of the codestream, so the two must agree.
    match (size, jp2_box(data, b"jp2c").and_then(siz_size)) {
        (None, _) => Ok(None),
        (size, coded) if size == coded => Ok(size),
        _ => Err(MmError::invalid_input(
            "Jpeg2000: the header and codestream sizes differ",
        )),
    }
}

/// `(height, width)` from the SIZ marker at the start of a codestream:
/// SOC, SIZ, Lsiz, Rsiz, then Xsiz, Ysiz, XOsiz and YOsiz.
fn siz_size(codestream: &[u8]) -> Option<(usize, usize)> {
    let siz = codestream.strip_prefix(b"\xff\x4f\xff\x51")?;
    let width = be32(siz, 4)?.checked_sub(be32(siz, 12)?)?;
    let height = be32(siz, 8)?.checked_sub(be32(siz, 16)?)?;
    Some((height as usize, width as usize))
}

/// The contents of the first box of type `kind` in `data`.
fn jp2_box<'a>(mut data: &'a [u8], kind: &[u8; 4]) -> Option<&'a [u8]> {
    while let Some(head) = data.first_chunk::<8>() {
        let (start, len) = match be32(head, 0)? {
            0 => (8, data.len() as u64),
            1 => (16, u64::from_be_bytes(*data.get(8..16)?.first_chunk()?)),
            len => (8, u64::from(len)),
        };
        let len = usize::try_from(len)
            .ok()
            .filter(|len| (start..=data.len()).contains(len))?;
        let (this, rest) = data.split_at(len);
        if &this[4..8] == kind {
            return Some(&this[start..]);
        }
        data = rest;
    }
    None
}

fn be32(bytes: &[u8], offset: usize) -> Option<u32> {
    Some(u32::from_be_bytes(*bytes.get(offset..)?.first_chunk()?))
}

fn le16(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}
