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
    /// and bounds before probing.
    pub(super) fn sniff_extra(data: &[u8]) -> Option<Self> {
        if data.starts_with(b"\x00\x00\x00\x0cjP  \x0d\x0a\x87\x0a")
            || data.starts_with(b"\xff\x4f\xff\x51")
        {
            Some(Self::Jpeg2000)
        } else if let Some(h) = data.first_chunk::<128>()
            && h[0] == 0x0a
            && matches!(h[1], 0 | 2..=5)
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

    pub(super) fn dimensions(self, data: &[u8]) -> Result<(usize, usize)> {
        if data.len() > MAX_BYTES {
            return Err(MmError::limit_exceeded(format!(
                "{self:?}: encoded byte limit exceeded"
            )));
        }
        let max_pixels = MAX_PIXELS.to_string();
        let output = host_codec::run(
            true,
            self.demuxer(),
            data,
            128,
            &[
                "-max_pixels",
                &max_pixels,
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height",
                "-of",
                "csv=p=0",
            ],
        )?;
        let size = std::str::from_utf8(&output)
            .ok()
            .and_then(|s| s.trim().split_once(','))
            .and_then(|(w, h)| Some((h.parse::<usize>().ok()?, w.parse::<usize>().ok()?)));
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

fn le16(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}
