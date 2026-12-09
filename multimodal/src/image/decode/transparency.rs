// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! transformers 5.27.0 `convert_to_rgb` on the image that `load_image` returns.

use super::{DecodeLimits, GifImage, decode_rgb_exif_transposed, format, invalid};
use crate::{MmError, Result};
use image::ImageFormat;
use std::io::Cursor;

/// `convert_to_rgb(load_image(f))`: the pixels of
/// `ImageOps.exif_transpose(Image.open(f)).convert("RGB")`, with each pixel of
/// the color that Pillow keeps in `info["transparency"]` painted white.
pub fn decode_rgb_transparency_on_white(
    data: &[u8],
    limits: &DecodeLimits,
) -> Result<(Vec<u8>, usize, usize)> {
    let (mut rgb, height, width) = decode_rgb_exif_transposed(data, limits)?;
    if let Some(color) = transparency_color(data)? {
        for pixel in rgb.chunks_exact_mut(3).filter(|pixel| **pixel == color) {
            pixel.fill(u8::MAX);
        }
    }
    Ok((rgb, height, width))
}

/// The color that `convert("RGBA")` makes transparent after `convert("RGB")`.
/// Pillow converts the entry of a mode `P` or `L` source to RGB, keeps the
/// integer of a mode `1` or `I;16` source as red, and compares low bytes.
fn transparency_color(data: &[u8]) -> Result<Option<[u8; 3]>> {
    match format(data)? {
        ImageFormat::Png => png_transparency_color(data),
        ImageFormat::Gif => gif_transparency_color(data),
        _ => Ok(None),
    }
}

fn png_transparency_color(data: &[u8]) -> Result<Option<[u8; 3]>> {
    use png::{BitDepth, ColorType};
    let mut decoder = png::Decoder::new(Cursor::new(data));
    decoder.set_ignore_iccp_chunk(true);
    let reader = decoder.read_info().map_err(invalid("png probe failed"))?;
    let info = reader.info();
    // The png crate keeps only the low byte of an 8-bit sample.
    let Some(trns) = info.trns.as_ref().and_then(|_| png_trns_chunk(data)) else {
        return Ok(None);
    };
    let sample = |at: usize| {
        trns.get(2 * at..)
            .and_then(<[u8]>::first_chunk::<2>)
            .copied()
            .ok_or_else(|| MmError::invalid_input("png: tRNS chunk shorter than its samples"))
    };
    Ok(match (info.color_type, info.bit_depth) {
        // Pillow keeps palette alpha as one entry only for `FF* 00 FF*`, which
        // its pattern's `$` also matches before a final newline byte.
        (ColorType::Indexed, _) => {
            let alpha = trns.strip_suffix(b"\n").unwrap_or(trns);
            let simple = alpha.iter().filter(|&&a| a == 0).count() == 1
                && alpha.iter().all(|&a| a == 0 || a == u8::MAX);
            match alpha.iter().position(|&a| a == 0).filter(|_| simple) {
                Some(index) => {
                    let palette = info.palette.as_deref().unwrap_or_default();
                    Some(palette_color(palette, index).ok_or_else(|| {
                        MmError::unsupported(
                            "png: a transparent index past the palette is not mirrored",
                        )
                    })?)
                }
                None => None,
            }
        }
        // Mode `L` clips the sample to 255.
        (ColorType::Grayscale, BitDepth::Two | BitDepth::Four | BitDepth::Eight) => {
            let gray = u8::try_from(u16::from_be_bytes(sample(0)?)).unwrap_or(u8::MAX);
            Some([gray; 3])
        }
        // Mode `1` keeps 255 for any sample but 0, and mode `I;16` the sample.
        (ColorType::Grayscale, BitDepth::One) => {
            Some([if sample(0)? == [0, 0] { 0 } else { u8::MAX }, 0, 0])
        }
        (ColorType::Grayscale, _) => Some([sample(0)?[1], 0, 0]),
        (ColorType::Rgb, _) => Some([sample(0)?[1], sample(1)?[1], sample(2)?[1]]),
        _ => None,
    })
}

/// The data of the first tRNS chunk before IDAT.
fn png_trns_chunk(data: &[u8]) -> Option<&[u8]> {
    let mut rest = data.get(8..)?;
    while let Some((head, body)) = rest.split_at_checked(8) {
        let size = u32::from_be_bytes(*head.first_chunk()?) as usize;
        let chunk = body.get(..size)?;
        match &head[4..] {
            b"IDAT" => return None,
            b"tRNS" => return Some(chunk),
            _ => rest = body.get(size.saturating_add(4)..)?,
        }
    }
    None
}

fn gif_transparency_color(data: &[u8]) -> Result<Option<[u8; 3]>> {
    let Some(index) = gif_transparent_index(data) else {
        return Ok(None);
    };
    let gif = GifImage::new(data)?;
    let frame = &gif.frame;
    let covers = (frame.left, frame.top) == (0, 0)
        && gif.dimensions() == (usize::from(frame.height), usize::from(frame.width));
    // The decoder fills the rest of the canvas with the frame's own index or zero,
    // and Pillow with this one.
    if frame.transparent.unwrap_or(0) != index && !covers {
        return Err(MmError::unsupported(
            "gif: a canvas fill other than Pillow's transparent index is not mirrored",
        ));
    }
    let palette = gif
        .decoder
        .palette()
        .map_err(invalid("gif palette missing"))?;
    palette_color(palette, usize::from(index))
        .map(Some)
        .ok_or_else(|| MmError::invalid_input("gif palette index out of bounds"))
}

/// The index of the last Graphic Control Extension before the image that
/// sets one: Pillow keeps it when a later extension sets none.
fn gif_transparent_index(data: &[u8]) -> Option<u8> {
    let table = |flags: &u8| usize::from(flags >> 7) * (3 << ((flags & 7) + 1));
    let mut at = 13 + data.get(10).map_or(0, table);
    let mut index = None;
    while let Some([0x21, label]) = data.get(at..at + 2) {
        at += 2;
        if *label == 0xf9
            && let Some(&[len, flags, _, _, transparent]) = data.get(at..at + 5)
            && len >= 4
            && flags & 1 == 1
        {
            index = Some(transparent);
        }
        while let Some(&len) = data.get(at) {
            at += 1 + usize::from(len);
            if len == 0 {
                break;
            }
        }
    }
    index
}

fn palette_color(palette: &[u8], index: usize) -> Option<[u8; 3]> {
    palette.get(3 * index..)?.first_chunk().copied()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn corpus(name: &str) -> Vec<u8> {
        let images = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/mm_parity/images"
        );
        std::fs::read(format!("{images}/{name}")).unwrap()
    }

    /// The color that transformers 5.27.0 paints white, with Pillow 12.3.0.
    #[test]
    fn finds_the_transparency_color_that_pillow_keeps() {
        for (name, color) in [
            ("gray_trns_64x48.png", Some([96, 96, 96])),
            ("gray4_trns_64x48.png", Some([5, 5, 5])),
            ("bilevel_trns_64x48.png", Some([255, 0, 0])),
            ("gray16_trns_40x30.png", Some([77, 0, 0])),
            ("rgb_trns_64x48.png", Some([64, 64, 64])),
            ("rgb48_trns_40x30.png", Some([52, 205, 128])),
            ("palette_transparency_70x50.png", Some([0, 0, 0])),
            ("palette_trns_newline_40x30.png", Some([203, 170, 59])),
            ("transparent_56x56.gif", Some([0, 0, 0])),
            ("two_controls_40x30.gif", Some([204, 102, 51])),
            ("palette_64x48.png", None),
            ("rgba_80x60.png", None),
            ("rgb_333x251.jpg", None),
        ] {
            assert_eq!(transparency_color(&corpus(name)).unwrap(), color, "{name}");
        }
        // A logical screen one pixel wider than the frame, whose first extension
        // at 397 sets index 41 and whose second at 423 clears it.
        let mut wider = corpus("two_controls_40x30.gif");
        wider[6] += 1;
        let mut zero = wider.clone();
        zero[403] = 0;
        assert_eq!(transparency_color(&zero).unwrap(), Some([0, 0, 0]));
        // The decoder also reads a second sub-block of the first extension; Pillow does not.
        let second = [
            &wider[..404],
            b"\x04\x01\0\0\0",
            &wider[404..423],
            &wider[431..],
        ]
        .concat();
        for data in [wider, second] {
            assert!(matches!(
                transparency_color(&data),
                Err(MmError::Unsupported { .. })
            ));
        }
    }
}
