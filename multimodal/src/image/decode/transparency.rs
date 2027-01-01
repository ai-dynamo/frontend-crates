// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! vLLM 0.35.0 `convert_image_mode(image, "RGB")`: Pillow's `convert("RGBA")`, then a
//! paste over white.

use super::native::{decode_native, refuse_gray_ramp, refuse_header_gaps};
use super::smart::decode_rgb_over_white;
use super::{DecodeLimits, GifImage, decode_rgb, decode_rgb_exif_transposed, format, invalid};
use crate::processor::DecodedMedia;
use crate::{MmError, Result};
use image::ImageFormat;
use std::io::Cursor;

/// `convert_image_mode(ImageOps.exif_transpose(Image.open(f)), "RGB")`.
pub fn decode_rgb_on_white(data: &[u8], limits: &DecodeLimits) -> Result<(Vec<u8>, usize, usize)> {
    // `decode_native` refuses these forms too: the image crate decodes their pixels otherwise.
    let format = format(data)?;
    refuse_header_gaps(data, format)?;
    if format == ImageFormat::Gif {
        refuse_gray_ramp(&GifImage::new(data)?)?;
    }
    // Without a key, the image crate's alpha is the alpha of Pillow's `convert("RGBA")`.
    let Some(key) = pillow_key(data)? else {
        return decode_rgb_over_white(data, limits);
    };
    let (mut rgb, height, width) = decode_rgb_exif_transposed(data, limits)?;
    if let Some(color) = key {
        for pixel in rgb.chunks_exact_mut(3).filter(|pixel| **pixel == color) {
            pixel.fill(u8::MAX);
        }
    }
    Ok((rgb, height, width))
}

/// `Image.open(f)` with no EXIF transpose, then `convert("RGBA")` when Pillow's
/// `has_transparency_data` holds (an alpha band, or a `transparency` entry in
/// any mode), else `convert("RGB")`.
pub(crate) fn decode_with_transparency(data: &[u8], limits: &DecodeLimits) -> Result<DecodedMedia> {
    let format = format(data)?;
    refuse_header_gaps(data, format)?;
    if format == ImageFormat::Gif {
        refuse_gray_ramp(&GifImage::new(data)?)?;
    }
    let Some(key) = pillow_key(data)? else {
        let image = decode_native(data, limits)?;
        let (height, width) = (image.height, image.width);
        return Ok(if image.alpha {
            DecodedMedia::ImageRgba {
                rgba: image.pixels,
                height,
                width,
            }
        } else {
            DecodedMedia::Image {
                rgb: image.pixels,
                height,
                width,
            }
        });
    };
    let (rgb, height, width) = decode_rgb(data, limits)?;
    let rgba = (rgb.chunks_exact(3))
        .flat_map(|pixel| {
            let alpha = if key.is_some_and(|key| pixel == key) {
                0
            } else {
                u8::MAX
            };
            [pixel[0], pixel[1], pixel[2], alpha]
        })
        .collect();
    Ok(DecodedMedia::ImageRgba {
        rgba,
        height,
        width,
    })
}

/// The color of the pixels that Pillow makes transparent, `Some(None)` for none,
/// where Pillow reads the transparency entry by other rules than the image crate,
/// and for mode `RGB`, whose entry `decode_native` drops.
fn pillow_key(data: &[u8]) -> Result<Option<Option<[u8; 3]>>> {
    match format(data)? {
        ImageFormat::Png => png_key(data),
        ImageFormat::Gif => {
            let gif = GifImage::new(data)?;
            match gif.frame.transparent == gif_transparent_index(data) {
                true => Ok(None),
                false => gif_transparency_color(data).map(Some),
            }
        }
        _ => Ok(None),
    }
}

fn png_key(data: &[u8]) -> Result<Option<Option<[u8; 3]>>> {
    use png::{BitDepth, ColorType};
    let mut decoder = png::Decoder::new(Cursor::new(data));
    decoder.set_ignore_iccp_chunk(true);
    let reader = decoder.read_info().map_err(invalid("png probe failed"))?;
    let info = reader.info();
    let Some((trns, before_idat)) = png_last_chunk(data, b"tRNS") else {
        return Ok(None);
    };
    // The png crate reads only a tRNS chunk before IDAT, and Pillow the last one.
    if !before_idat {
        return Err(MmError::unsupported(
            "png: a tRNS chunk after IDAT is not mirrored",
        ));
    }
    if info.trns.is_none() {
        return Ok(None);
    }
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
            let Some(alpha) = trns.strip_suffix(b"\n") else {
                return Ok(None);
            };
            let simple = alpha.iter().filter(|&&a| a == 0).count() == 1
                && alpha.iter().all(|&a| a == 0 || a == u8::MAX);
            match alpha.iter().position(|&a| a == 0).filter(|_| simple) {
                Some(index) => {
                    let palette = info.palette.as_deref().unwrap_or_default();
                    let range = 1 << (info.bit_depth as u8);
                    Some(Some(key_color(palette, index, range)?.ok_or_else(
                        || {
                            MmError::unsupported(
                                "png: a transparent index past the palette is not mirrored",
                            )
                        },
                    )?))
                }
                None => None,
            }
        }
        // Mode `L` compares the low byte of the sample with the scaled 8-bit value.
        (ColorType::Grayscale, BitDepth::Two | BitDepth::Four | BitDepth::Eight) => {
            Some(Some([sample(0)?[1]; 3]))
        }
        // Pillow reads a key of 0 as black and any other key as white.
        (ColorType::Grayscale, BitDepth::One) => {
            let white = sample(0)? != [0, 0];
            Some(Some([u8::from(white) * u8::MAX; 3]))
        }
        // Mode `RGB` compares the low byte of each sample with the 8-bit pixel.
        (ColorType::Rgb, _) => Some(Some([sample(0)?[1], sample(1)?[1], sample(2)?[1]])),
        _ => None,
    })
}

/// The data of the last `tag` chunk of a PNG, and whether it comes before
/// IDAT. Pillow reads the chunks after IDAT too, and the last one wins.
pub(super) fn png_last_chunk<'a>(data: &'a [u8], tag: &[u8; 4]) -> Option<(&'a [u8], bool)> {
    let mut rest = data.get(8..)?;
    let (mut before_idat, mut last) = (true, None);
    while let Some((head, body)) = rest.split_at_checked(8) {
        let size = u32::from_be_bytes(*head.first_chunk()?) as usize;
        let Some(chunk) = body.get(..size) else { break };
        match &head[4..] {
            b"IDAT" => before_idat = false,
            b"IEND" => break,
            name if name == tag => last = Some((chunk, before_idat)),
            _ => {}
        }
        let Some(next) = body.get(size.saturating_add(4)..) else {
            break;
        };
        rest = next;
    }
    last
}

/// A chunk of a PNG: its name, its data, and where the whole chunk (length,
/// name, data and CRC) is in the file.
pub(super) struct PngChunk<'a> {
    pub(super) name: &'a [u8],
    pub(super) data: &'a [u8],
    span: std::ops::Range<usize>,
}

/// The chunks of a PNG in file order, as far as Pillow reads them for the
/// first frame (`PngImageFile.load_end` of Pillow 12.3): up to IEND, to the
/// first chunk that the file cuts off, or, in an animated PNG, to the frame
/// control chunk of the second frame. A PNG is animated for Pillow when one
/// `acTL` chunk before the pixel data names its frames, and they are more
/// than one, or the pixel data is no frame of the animation (no `fcTL`
/// chunk before it).
pub(super) fn png_chunks(data: &[u8]) -> impl Iterator<Item = PngChunk<'_>> {
    let mut at = Some(8usize);
    // The frames that `acTL` names, whether a frame came before the pixel
    // data, and whether the pixel data came.
    let (mut frames, mut frame, mut pixels) = (None, false, false);
    std::iter::from_fn(move || {
        let start = at.take()?;
        let head = data.get(start..start.checked_add(8)?)?;
        let size = u32::from_be_bytes(*head.first_chunk()?) as usize;
        let end = start.checked_add(12)?.checked_add(size)?;
        let chunk = PngChunk {
            name: &head[4..],
            data: data.get(start + 8..end)?.get(..size)?,
            span: start..end,
        };
        match chunk.name {
            b"IEND" => return None,
            b"IDAT" => pixels = true,
            // A second chunk, or a count of zero or above 2^31, is no
            // animation for Pillow.
            b"acTL" if !pixels => {
                let named = chunk
                    .data
                    .first_chunk()
                    .map(|count| u32::from_be_bytes(*count));
                frames = named.filter(|count| frames.is_none() && (1..=1 << 31).contains(count));
            }
            b"fcTL" if !pixels => frame = true,
            b"fcTL" if frames.is_some_and(|count| count > 1 || !frame) => return None,
            _ => {}
        }
        at = Some(end);
        Some(chunk)
    })
}

/// The data of the last `tag` chunk among [`png_chunks`].
pub(super) fn png_last_read<'a>(data: &'a [u8], tag: &[u8; 4]) -> Option<&'a [u8]> {
    let chunks = png_chunks(data).filter(|chunk| chunk.name == tag);
    chunks.last().map(|chunk| chunk.data)
}

/// A PNG with `tRNS` chunks, written again without them, and `None` for a
/// file with none. Pillow's ICO reader keeps no `transparency` entry of a
/// PNG, so the PNG entry of an icon decodes as this file.
pub(super) fn png_without_trns(data: &[u8]) -> Option<Vec<u8>> {
    let (mut png, mut kept) = (Vec::new(), 0);
    for chunk in png_chunks(data).filter(|chunk| chunk.name == b"tRNS") {
        png.extend(&data[kept..chunk.span.start]);
        kept = chunk.span.end;
    }
    (kept > 0).then(|| {
        png.extend(&data[kept..]);
        png
    })
}

/// A palette PNG whose `tRNS` chunk the png crate does not read as Pillow
/// reads it, written again so that it does. `None` for a file that needs no
/// change: a file of another color type, and a file with one such chunk
/// before the pixel data, unless its bytes are the form below.
///
/// Pillow keeps the last `tRNS` chunk of the file, before or after the pixel
/// data. The png crate reads the chunk only before IDAT, and keeps the first.
/// The file that comes back has the last chunk alone, before the first IDAT.
///
/// Pillow reads the alpha bytes `FF* 00 FF* 0A` as one transparent entry:
/// its pattern for that form, `^\xff*\x00\xff*$`, also matches before a
/// final newline byte. So the last entry, whose alpha is 10, is opaque in
/// Pillow, and the chunk that comes back holds 255 for it.
///
/// `Unsupported` when that chunk has more entries than the palette: Pillow
/// uses the alpha values of such a chunk, and the png crate drops them.
pub(super) fn png_palette_trns_as_pillow(data: &[u8]) -> Result<Option<Vec<u8>>> {
    // Byte 25 is the color type of IHDR, and 3 is a palette.
    if data.get(25) != Some(&3) {
        return Ok(None);
    }
    let (mut idat, mut entries, mut chunks) = (None, 0, Vec::new());
    for chunk in png_chunks(data) {
        match chunk.name {
            b"IDAT" if idat.is_none() => idat = Some(chunk.span.start),
            b"PLTE" if idat.is_none() => entries = chunk.data.len() / 3,
            b"tRNS" => chunks.push(chunk),
            _ => {}
        }
    }
    let (Some(idat), Some(last)) = (idat, chunks.last()) else {
        return Ok(None);
    };
    let newline = last.data.strip_suffix(b"\n").is_some_and(|alpha| {
        alpha.iter().filter(|&&alpha| alpha == 0).count() == 1
            && alpha.iter().all(|&alpha| alpha == 0 || alpha == u8::MAX)
    });
    if chunks.len() == 1 && last.span.start < idat && !newline {
        return Ok(None);
    }
    if last.data.len() > entries {
        return Err(MmError::unsupported(
            "png: a tRNS chunk that the png crate reads otherwise than Pillow has more entries than the palette",
        ));
    }
    // An empty chunk leaves every entry opaque, and Pillow still gives the
    // image an alpha channel. The png crate drops a chunk with no entries,
    // so the copy holds one that names the first entry as opaque.
    let alpha: &[u8] = match last.data {
        [] => &[u8::MAX],
        alpha => alpha,
    };
    let mut trns = (alpha.len() as u32).to_be_bytes().to_vec();
    trns.extend(b"tRNS");
    trns.extend(alpha);
    if newline {
        trns.pop();
        trns.push(u8::MAX);
    }
    trns.extend(crc32(&trns[4..]).to_be_bytes());
    // The file without its `tRNS` chunks, and `trns` before the first IDAT.
    let mut png = Vec::with_capacity(data.len() + trns.len());
    let mut kept = 0;
    let removed = chunks.iter().map(|chunk| chunk.span.clone());
    for removed in removed.chain(std::iter::once(data.len()..data.len())) {
        if (kept..removed.start).contains(&idat) {
            png.extend(&data[kept..idat]);
            png.extend(&trns);
            kept = idat;
        }
        png.extend(&data[kept..removed.start]);
        kept = removed.end;
    }
    Ok(Some(png))
}

/// The CRC of a PNG chunk, over its name and its data.
fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = u32::MAX;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

fn gif_transparency_color(data: &[u8]) -> Result<Option<[u8; 3]>> {
    let index = gif_transparent_index(data);
    let gif = GifImage::new(data)?;
    let frame = &gif.frame;
    let covers = (frame.left, frame.top) == (0, 0)
        && gif.dimensions() == (usize::from(frame.height), usize::from(frame.width));
    // The decoder fills the rest of the canvas with the frame's own index or zero,
    // and Pillow with its transparent index or zero.
    if frame.transparent.unwrap_or(0) != index.unwrap_or(0) && !covers {
        return Err(MmError::unsupported(
            "gif: a canvas fill other than Pillow's transparent index is not mirrored",
        ));
    }
    let Some(index) = index else {
        return Ok(None);
    };
    let palette = gif
        .decoder
        .palette()
        .map_err(invalid("gif palette missing"))?;
    key_color(palette, usize::from(index), 256)?
        .map(Some)
        .ok_or_else(|| MmError::invalid_input("gif palette index out of bounds"))
}

/// The index of the last Graphic Control Extension before the image that
/// sets one: Pillow keeps it when a later extension sets none.
pub(super) fn gif_transparent_index(data: &[u8]) -> Option<u8> {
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

/// The color of palette entry `index`. Pillow makes only that entry transparent, so
/// a color that another entry repeats is refused, as is black when one of `range`
/// indices passes the palette and the decoder gives it black.
fn key_color(palette: &[u8], index: usize, range: usize) -> Result<Option<[u8; 3]>> {
    let Some(&color) = palette.get(3 * index..).and_then(<[u8]>::first_chunk) else {
        return Ok(None);
    };
    let repeats = palette
        .chunks_exact(3)
        .filter(|entry| **entry == color)
        .count()
        > 1;
    if repeats || (color == [0; 3] && palette.len() / 3 < range) {
        return Err(MmError::unsupported(
            "a transparent palette color that another entry repeats is not mirrored",
        ));
    }
    Ok(Some(color))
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

    #[test]
    fn refuses_the_forms_that_the_native_decode_refuses() {
        let bmp = "bmp: only uncompressed 24-bit and 32-bit files are mirrored";
        for (name, refusal) in [
            ("bmp16_555_50x40.bmp", bmp),
            ("bmp16_565_50x40.bmp", bmp),
            ("bmp16_alpha_mask_50x40.bmp", bmp),
            ("palette_64x48.bmp", bmp),
            ("rle8_gap_40x30.bmp", bmp),
            ("two_color_8bit_40x30.bmp", bmp),
            (
                "local_ramp_table_40x30.gif",
                "gif: a gray-ramp local color table beside a global one is not mirrored",
            ),
            (
                "interlace_text_1x32.png",
                "png: a text chunk named interlace is not mirrored",
            ),
        ] {
            let limits = DecodeLimits::default();
            for result in [
                decode_rgb_on_white(&corpus(name), &limits).map(|_| ()),
                super::decode_native(&corpus(name), &limits).map(|_| ()),
                super::super::decode_native_image(&corpus(name), &limits, true).map(|_| ()),
            ] {
                assert!(
                    matches!(&result, Err(MmError::Unsupported { message, .. }) if message == refusal),
                    "{name}: {result:?}"
                );
            }
        }
    }

    /// The keys that Pillow 12.3.0 reads by other rules than the image crate, and
    /// the mode `RGB` keys that `decode_native` drops.
    #[test]
    fn finds_the_keys_that_pillow_reads_otherwise() {
        for (name, key) in [
            ("gray_trns_64x48.png", Some(Some([96, 96, 96]))),
            ("gray4_trns_64x48.png", Some(Some([5, 5, 5]))),
            ("palette_trns_newline_40x30.png", Some(Some([203, 170, 59]))),
            ("two_controls_40x30.gif", Some(Some([204, 102, 51]))),
            ("bilevel_trns_64x48.png", Some(Some([255, 255, 255]))),
            ("gray16_trns_40x30.png", None),
            ("rgb_trns_64x48.png", Some(Some([64, 64, 64]))),
            ("rgb48_trns_40x30.png", Some(Some([52, 205, 128]))),
            ("palette_transparency_70x50.png", None),
            ("transparent_56x56.gif", None),
            ("palette_64x48.png", None),
            ("rgba_80x60.png", None),
            ("rgb_333x251.jpg", None),
        ] {
            assert_eq!(pillow_key(&corpus(name)).unwrap(), key, "{name}");
        }
        // A logical screen one pixel wider than the frame, whose first extension
        // at 397 sets index 41 and whose second at 423 clears it.
        let mut wider = corpus("two_controls_40x30.gif");
        wider[6] += 1;
        let mut zero = wider.clone();
        zero[403] = 0;
        // Pillow makes only entry 0 transparent, and 55 other entries are black too.
        assert!(matches!(
            gif_transparency_color(&zero),
            Err(MmError::Unsupported { message, .. }) if message.contains("repeats")
        ));
        // The decoder also reads a second sub-block of the first extension; Pillow does not.
        let second = [
            &wider[..404],
            b"\x04\x01\0\0\0",
            &wider[404..423],
            &wider[431..],
        ]
        .concat();
        // Only a second sub-block sets index 41: the decoder fills the column with it,
        // and Pillow with index 0.
        let mut cleared = wider.clone();
        cleared[400] &= !1;
        let only_second = [
            &cleared[..404],
            b"\x04\x01\0\0\x29",
            &cleared[404..423],
            &cleared[431..],
        ]
        .concat();
        assert!(matches!(
            decode_rgb_on_white(&only_second, &DecodeLimits::default()),
            Err(MmError::Unsupported { .. })
        ));
        for data in [wider, second] {
            assert!(matches!(
                gif_transparency_color(&data),
                Err(MmError::Unsupported { .. })
            ));
        }
    }

    /// A chunk of a PNG. No reader of these tests checks the CRC.
    fn chunk(name: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut chunk = (data.len() as u32).to_be_bytes().to_vec();
        chunk.extend(name);
        chunk.extend(data);
        chunk.extend([0; 4]);
        chunk
    }

    /// A PNG header of color type `color`, then the chunks.
    fn file(color: u8, chunks: &[&[u8]]) -> Vec<u8> {
        let header = chunk(b"IHDR", &[0, 0, 0, 1, 0, 0, 0, 1, 8, color, 0, 0, 0]);
        [b"\x89PNG\r\n\x1a\n".as_slice(), &header, &chunks.concat()].concat()
    }

    /// Only a palette PNG whose last `tRNS` chunk is not the one chunk before
    /// IDAT is written again, with that chunk alone before IDAT.
    #[test]
    fn writes_the_last_palette_trns_chunk_before_the_pixel_data() {
        assert_eq!(crc32(b"IEND"), 0xae42_6082);
        let chunk = |name: &[u8; 4], data: &[u8]| {
            let mut chunk = (data.len() as u32).to_be_bytes().to_vec();
            chunk.extend(name);
            chunk.extend(data);
            chunk.extend(crc32(&chunk[4..]).to_be_bytes());
            chunk
        };
        // A header of color type `color`, then the chunks.
        let file = |color: u8, chunks: &[&[u8]]| {
            let header = chunk(b"IHDR", &[0, 0, 0, 1, 0, 0, 0, 1, 8, color, 0, 0, 0]);
            [b"\x89PNG\r\n\x1a\n".as_slice(), &header, &chunks.concat()].concat()
        };
        let plte = chunk(b"PLTE", &[1, 2, 3, 4, 5, 6]);
        let (idat, iend) = (chunk(b"IDAT", b"pixels"), chunk(b"IEND", b""));
        let (first, last) = (chunk(b"tRNS", &[0]), chunk(b"tRNS", &[255, 7]));
        let text = chunk(b"tEXt", b"key\0text");
        let expected = file(3, &[&plte, &text, &last, &idat, &idat, &text, &iend]);
        for chunks in [
            [&plte, &text, &idat, &idat, &last, &text, &iend].as_slice(),
            &[&plte, &first, &text, &idat, &idat, &text, &last, &iend],
            &[&first, &plte, &text, &last, &idat, &idat, &text, &iend],
            &[&plte, &text, &idat, &idat, &first, &text, &last, &iend],
        ] {
            let chunks: Vec<&[u8]> = chunks.iter().map(|chunk| chunk.as_slice()).collect();
            let png = png_palette_trns_as_pillow(&file(3, &chunks)).unwrap();
            assert_eq!(png.as_deref(), Some(expected.as_slice()));
        }
        // One chunk before IDAT, no chunk, and another color type.
        let unchanged = [
            file(3, &[&plte, &last, &idat, &iend]),
            file(3, &[&plte, &idat, &iend]),
            file(2, &[&idat, &last, &iend]),
            // The file ends inside the chunk after IDAT.
            file(3, &[&plte, &idat, &last[..last.len() - 1]]),
        ];
        for png in unchanged {
            assert_eq!(png_palette_trns_as_pillow(&png).unwrap(), None);
        }
        // An empty chunk after IDAT: one opaque entry, which the png crate
        // reads as an alpha channel.
        let (empty, opaque) = (chunk(b"tRNS", &[]), chunk(b"tRNS", &[255]));
        let png = png_palette_trns_as_pillow(&file(3, &[&plte, &first, &idat, &empty, &iend]));
        let expected = file(3, &[&plte, &opaque, &idat, &iend]);
        assert_eq!(png.unwrap().as_deref(), Some(expected.as_slice()));
        // `FF* 00 FF* 0A`: the last entry is opaque, wherever the chunk is.
        let (newline, opaque) = (chunk(b"tRNS", &[0, 10]), chunk(b"tRNS", &[0, 255]));
        let expected = file(3, &[&plte, &opaque, &idat, &iend]);
        for chunks in [
            [&plte, &newline, &idat, &iend],
            [&plte, &idat, &newline, &iend],
        ] {
            let chunks: Vec<&[u8]> = chunks.iter().map(|chunk| chunk.as_slice()).collect();
            let png = png_palette_trns_as_pillow(&file(3, &chunks)).unwrap();
            assert_eq!(png.as_deref(), Some(expected.as_slice()));
        }
        // No single zero before the newline byte: the bytes stay.
        for alpha in [
            [10].as_slice(),
            &[0, 0, 10],
            &[255, 10],
            &[0, 7, 10],
            &[0, 10, 10],
        ] {
            let png = file(3, &[&plte, &chunk(b"tRNS", alpha), &idat, &iend]);
            assert_eq!(png_palette_trns_as_pillow(&png).unwrap(), None, "{alpha:?}");
        }
        // Three alpha values for a palette of two entries.
        let long = chunk(b"tRNS", &[255, 7, 9]);
        assert!(matches!(
            png_palette_trns_as_pillow(&file(3, &[&plte, &idat, &long, &iend])),
            Err(MmError::Unsupported { .. })
        ));
    }

    /// The PNG entry of an icon decodes without its `tRNS` chunks.
    #[test]
    fn a_png_is_written_again_without_its_trns_chunks() {
        let plte = chunk(b"PLTE", &[1, 2, 3, 4, 5, 6]);
        let (idat, iend) = (chunk(b"IDAT", b"pixels"), chunk(b"IEND", b""));
        let (first, last) = (chunk(b"tRNS", &[0]), chunk(b"tRNS", &[255, 7]));
        let text = chunk(b"tEXt", b"key\0text");
        let plain = file(3, &[&plte, &text, &idat, &text, &iend]);
        for chunks in [
            [&plte, &first, &text, &idat, &text, &iend].as_slice(),
            &[&first, &plte, &text, &idat, &last, &text, &iend],
            &[&plte, &text, &idat, &text, &last, &iend],
        ] {
            let chunks: Vec<&[u8]> = chunks.iter().map(|chunk| chunk.as_slice()).collect();
            let png = png_without_trns(&file(3, &chunks));
            assert_eq!(png.as_deref(), Some(plain.as_slice()));
        }
        assert_eq!(png_without_trns(&plain), None);
    }

    /// In an animated PNG, Pillow reads the chunks up to the second frame.
    /// Pillow 12.3.0 turns an image by an `eXIf` chunk in the places that
    /// are read here, and not by one in the other places.
    #[test]
    fn the_chunks_of_an_animated_png_end_at_its_second_frame() {
        let actl = |frames: u32| chunk(b"acTL", &[frames.to_be_bytes(), [0; 4]].concat());
        let (fctl, fdat) = (chunk(b"fcTL", &[0; 26]), chunk(b"fdAT", b"frame"));
        let (idat, iend) = (chunk(b"IDAT", b"pixels"), chunk(b"IEND", b""));
        let exif = chunk(b"eXIf", b"exif");
        let read = |chunks: &[&Vec<u8>]| {
            let chunks: Vec<&[u8]> = chunks.iter().map(|chunk| chunk.as_slice()).collect();
            png_last_read(&file(2, &chunks), b"eXIf").is_some()
        };
        let two = actl(2);
        // Before the pixel data, and between it and the second frame.
        assert!(read(&[&two, &exif, &fctl, &idat, &fctl, &fdat, &iend]));
        assert!(read(&[&two, &fctl, &idat, &exif, &fctl, &fdat, &iend]));
        // After the frames.
        assert!(!read(&[&two, &fctl, &idat, &fctl, &fdat, &exif, &iend]));
        // The pixel data is no frame: the first `fcTL` after it ends the read,
        // also when the animation has one frame.
        assert!(!read(&[&two, &idat, &fctl, &fdat, &exif, &iend]));
        assert!(!read(&[&actl(1), &idat, &fctl, &fdat, &exif, &iend]));
        // No animation for Pillow: one frame that is the pixel data, no
        // frames, too many, two `acTL` chunks, and one after the pixel data.
        assert!(read(&[&actl(1), &fctl, &idat, &fctl, &fdat, &exif, &iend]));
        assert!(read(&[&actl(0), &fctl, &idat, &fctl, &fdat, &exif, &iend]));
        let many = actl(0x8000_0001);
        assert!(read(&[&many, &fctl, &idat, &fctl, &fdat, &exif, &iend]));
        assert!(read(&[
            &two, &two, &fctl, &idat, &fctl, &fdat, &exif, &iend
        ]));
        assert!(read(&[&fctl, &idat, &two, &fctl, &fdat, &exif, &iend]));
        assert!(read(&[&idat, &fctl, &fdat, &exif, &iend]));
    }

    fn png(
        color: png::ColorType,
        depth: png::BitDepth,
        row: &[u8],
        palette: &[u8],
        trns: &[u8],
    ) -> Vec<u8> {
        let width = match color {
            png::ColorType::Indexed => 3,
            _ => 2,
        };
        let mut data = Vec::new();
        let mut encoder = png::Encoder::new(&mut data, width, 1);
        encoder.set_color(color);
        encoder.set_depth(depth);
        if !palette.is_empty() {
            encoder.set_palette(palette.to_vec());
        }
        encoder.set_trns(trns.to_vec());
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(row).unwrap();
        writer.finish().unwrap();
        data
    }

    /// vLLM 0.35.0 with Pillow 12.3.0 gives each expected value.
    #[test]
    fn mirrors_the_pillow_keys_or_refuses() {
        use png::{BitDepth, ColorType};
        let decode = |data: &[u8]| decode_rgb_on_white(data, &DecodeLimits::default());
        // Mode `L` compares the low byte of key 257 with the pixel.
        let gray = png(ColorType::Grayscale, BitDepth::Eight, &[1, 2], &[], &[1, 1]);
        assert_eq!(decode(&gray).unwrap(), (vec![255, 255, 255, 2, 2, 2], 1, 2));
        // Pillow reads key 256 as white, which stays white, and key 0 as black.
        let bilevel = |key: &[u8]| png(ColorType::Grayscale, BitDepth::One, &[0x40], &[], key);
        assert_eq!(
            decode(&bilevel(&[1, 0])).unwrap().0,
            [0, 0, 0, 255, 255, 255]
        );
        assert_eq!(decode(&bilevel(&[0, 0])).unwrap().0, [255; 6]);
        // Pillow keeps entry 2 opaque, also when it repeats the color of entry 1.
        let palette = |colors: &[u8]| {
            png(
                ColorType::Indexed,
                BitDepth::Eight,
                &[0, 1, 2],
                colors,
                b"\xff\0\n",
            )
        };
        assert_eq!(
            decode(&palette(&[9, 9, 9, 50, 60, 70, 1, 2, 3])).unwrap().0,
            [9, 9, 9, 255, 255, 255, 1, 2, 3]
        );
        assert!(matches!(
            decode(&palette(&[9, 9, 9, 50, 60, 70, 50, 60, 70])),
            Err(MmError::Unsupported { .. })
        ));
        // Pillow keeps index 2 black, past a two-entry palette whose entry 1 is black.
        assert!(matches!(
            decode(&palette(&[9, 9, 9, 0, 0, 0])),
            Err(MmError::Unsupported { .. })
        ));
        // Pillow also reads a tRNS chunk after IDAT, and the last one wins.
        let gray = corpus("gray_trns_64x48.png");
        let at = gray.windows(4).position(|name| name == b"tRNS").unwrap() - 4;
        let size = u32::from_be_bytes(*gray[at..].first_chunk().unwrap()) as usize;
        let chunk = &gray[at..at + size + 12];
        let iend = gray.len() - 12;
        let moved = [
            &gray[..at],
            &gray[at + size + 12..iend],
            chunk,
            &gray[iend..],
        ]
        .concat();
        let both = [&gray[..iend], chunk, &gray[iend..]].concat();
        for data in [moved, both] {
            assert!(matches!(decode(&data), Err(MmError::Unsupported { .. })));
        }
    }
}
