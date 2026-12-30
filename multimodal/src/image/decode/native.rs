// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Decode as `PIL.Image.open` leaves an image, for pipelines that resize in
//! the native mode and convert afterwards.

use super::{DecodeLimits, GifImage, decode_8bit, decode_jpeg, dimensions, format, invalid, webp};
use crate::{MmError, Result};
use image::metadata::Orientation;
use image::{DynamicImage, ImageFormat};
use std::io::Cursor;

/// An image in the channels its PIL mode converts to.
pub(crate) struct NativeImage {
    /// HWC u8: straight-alpha RGBA when `alpha`, else RGB.
    pub(crate) pixels: Vec<u8>,
    /// PIL's mode is not RGB and has an alpha band or a `transparency` entry.
    pub(crate) alpha: bool,
    pub(crate) height: usize,
    pub(crate) width: usize,
    /// PIL resizes this source as RGB(A) or L(A), which `pixels` reproduce.
    /// False for palette, 1-bit, L with tRNS, 16-bit gray and CMYK sources.
    pub(crate) exact_resize: bool,
}

/// `Image.open(...)`, then `convert("RGBA")` when `alpha`, else `convert("RGB")`.
/// `Unsupported` for a format other than JPEG, PNG, GIF, BMP and WebP, and for the
/// forms known to differ from Pillow; an unknown form decodes.
pub(crate) fn decode_native(data: &[u8], limits: &DecodeLimits) -> Result<NativeImage> {
    let format = format(data)?;
    refuse_header_gaps(data, format)?;
    // The mode of a PNG, and the refusals a header decides, before any decode.
    let png = match format {
        // Pillow keeps a transparent index that a later extension clears.
        ImageFormat::Gif if gif_control_extensions(data) > 1 => {
            return Err(MmError::unsupported(
                "gif: more than one graphic control extension before the image is not mirrored",
            ));
        }
        ImageFormat::Jpeg | ImageFormat::Gif => None,
        ImageFormat::Png => Some(png_mode(data)?),
        ImageFormat::Bmp | ImageFormat::WebP => None,
        other => {
            return Err(MmError::unsupported(format!(
                "{other:?} images are not mirrored"
            )));
        }
    };
    let (height, width) = dimensions(data)?;
    limits.check(height, width)?;
    let (pixels, alpha, exact_resize) = match format {
        ImageFormat::Jpeg => {
            let header = turbojpeg::read_header(data).map_err(invalid("jpeg probe failed"))?;
            let cmyk = matches!(
                header.colorspace,
                turbojpeg::Colorspace::CMYK | turbojpeg::Colorspace::YCCK
            );
            (decode_jpeg(data)?, false, !cmyk)
        }
        // Mode P, or L for a gray-ramp palette; neither is told apart here.
        ImageFormat::Gif => {
            let gif = GifImage::new(data)?;
            refuse_gray_ramp(&gif)?;
            if gif.frame.transparent.is_some() {
                (gif.decode_rgba()?, true, false)
            } else {
                (gif.decode_rgb()?, false, false)
            }
        }
        fmt => {
            let image = if fmt == ImageFormat::WebP {
                webp::decode(data, height, width, true)?
            } else {
                decode_8bit(data, fmt, image::Limits::default())?
            };
            let (alpha, exact_resize) = png.unwrap_or_else(|| (image.color().has_alpha(), true));
            let pixels = if alpha {
                image.into_rgba8().into_raw()
            } else {
                image.into_rgb8().into_raw()
            };
            (pixels, alpha, exact_resize)
        }
    };
    Ok(NativeImage {
        pixels,
        alpha,
        height,
        width,
        exact_resize,
    })
}

/// [`decode_native`], after `ImageOps.exif_transpose` when `exif_transpose` is
/// set; `limits` bound the transposed size.
pub(crate) fn decode_native_image(
    data: &[u8],
    limits: &DecodeLimits,
    exif_transpose: bool,
) -> Result<NativeImage> {
    if !exif_transpose {
        return decode_native(data, limits);
    }
    let orientation = super::exif_orientation(data)?;
    let (height, width) = dimensions(data)?;
    let (height, width) = super::oriented_dimensions(height, width, orientation);
    limits.check(height, width)?;
    let image = decode_native(data, &DecodeLimits::default())?;
    if orientation == Orientation::NoTransforms {
        return Ok(image);
    }
    let (w, h) = (image.width as u32, image.height as u32);
    let mut oriented = if image.alpha {
        image::RgbaImage::from_raw(w, h, image.pixels).map(DynamicImage::ImageRgba8)
    } else {
        image::RgbImage::from_raw(w, h, image.pixels).map(DynamicImage::ImageRgb8)
    }
    .ok_or_else(|| MmError::internal("native image size disagrees with its pixels"))?;
    oriented.apply_orientation(orientation);
    Ok(NativeImage {
        pixels: oriented.into_bytes(),
        height,
        width,
        ..image
    })
}

/// `(alpha, exact_resize)` from the PNG header, as Pillow's mode table reads it.
fn png_mode(data: &[u8]) -> Result<(bool, bool)> {
    use png::{BitDepth, ColorType};
    let mut decoder = png::Decoder::new(Cursor::new(data));
    decoder.set_ignore_iccp_chunk(true);
    let reader = decoder.read_info().map_err(invalid("png probe failed"))?;
    let info = reader.info();
    let trns = info.trns.is_some();
    Ok(match (info.color_type, info.bit_depth) {
        (ColorType::Rgba | ColorType::GrayscaleAlpha, _) => (true, true),
        // Mode RGB: the tRNS color stays in `info` and RGB sources ignore it.
        (ColorType::Rgb, _) => (false, true),
        // Pillow reads `FF* 00 FF* 0A` as one transparent entry: its pattern's
        // `$` also matches before a final newline byte.
        (ColorType::Indexed, _)
            if info.trns.as_deref().is_some_and(|alpha| {
                alpha.last() == Some(&b'\n')
                    && alpha.iter().filter(|&&a| a == 0).count() == 1
                    && alpha[..alpha.len() - 1].iter().all(|&a| a == 0 || a == 255)
            }) =>
        {
            return Err(MmError::unsupported(
                "png: this palette tRNS is not mirrored",
            ));
        }
        (ColorType::Indexed, _) => (trns, false),
        // Pillow compares the unscaled tRNS sample with the scaled pixels at 2
        // and 4 bits, and reads a 1-bit sample above 1 as white.
        (ColorType::Grayscale, depth)
            if info.trns.as_deref().is_some_and(|sample| match depth {
                BitDepth::Eight | BitDepth::Sixteen => false,
                BitDepth::One => sample != [0] && sample != [1],
                _ => true,
            }) =>
        {
            return Err(MmError::unsupported(
                "png: this grayscale tRNS sample is not mirrored",
            ));
        }
        (ColorType::Grayscale, BitDepth::Eight) => (trns, !trns),
        // Pillow resizes these in mode `1` or `I;16`, before it converts them.
        (ColorType::Grayscale, BitDepth::One | BitDepth::Sixteen) => (trns, false),
        (ColorType::Grayscale, _) => (false, true),
    })
}

/// `Unsupported` for a PNG or BMP form whose pixels the image crate decodes
/// otherwise than Pillow.
pub(super) fn refuse_header_gaps(data: &[u8], format: ImageFormat) -> Result<()> {
    match format {
        ImageFormat::Png => refuse_interlace_text(data),
        // Pillow reads palette BMP, RLE gaps and 16-bit fields in its own way.
        ImageFormat::Bmp if !bmp_truecolor(data) => Err(MmError::unsupported(
            "bmp: only uncompressed 24-bit and 32-bit files are mirrored",
        )),
        _ => Ok(()),
    }
}

/// `Unsupported` for a PNG with a tEXt, zTXt or iTXt chunk before IDAT whose
/// keyword is `interlace`. Pillow keeps a text chunk in `info` under its
/// keyword, and reads `interlace` back from there to choose the
/// deinterlacing. With a text that is not empty, it reads the rows of a file
/// that is not interlaced in Adam7 order: other pixels, or an error where the
/// data does not fit. With an empty text, it reads an interlaced file as
/// plain rows.
pub(super) fn refuse_interlace_text(data: &[u8]) -> Result<()> {
    if png_interlace_text(data) {
        return Err(MmError::unsupported(
            "png: a text chunk named interlace is not mirrored",
        ));
    }
    Ok(())
}

/// Pillow paints a frame whose own table is an identity gray ramp with the
/// global table.
pub(super) fn refuse_gray_ramp(gif: &GifImage) -> Result<()> {
    if gif.frame.palette.as_deref().is_some_and(gray_ramp)
        && gif
            .decoder
            .global_palette()
            .is_some_and(|table| !gray_ramp(table))
    {
        return Err(MmError::unsupported(
            "gif: a gray-ramp local color table beside a global one is not mirrored",
        ));
    }
    Ok(())
}

/// A GIF color table whose entry `i` is the gray `i`. Pillow drops such a
/// table and opens the frame in mode `L`.
pub(super) fn gray_ramp(table: &[u8]) -> bool {
    (table.chunks_exact(3).zip(0..=u8::MAX)).all(|(rgb, i)| rgb == [i; 3])
}

/// A tEXt, zTXt or iTXt chunk before IDAT with the keyword `interlace`. Pillow
/// reads a chunk with no NUL as all keyword, so this does not parse the text.
fn png_interlace_text(data: &[u8]) -> bool {
    let mut rest = data.get(8..).unwrap_or_default();
    while let Some((head, body)) = rest.split_at_checked(8) {
        let size = u32::from_be_bytes([head[0], head[1], head[2], head[3]]) as usize;
        let Some(chunk) = body.get(..size) else {
            return false;
        };
        match &head[4..] {
            b"IDAT" => return false,
            b"tEXt" | b"zTXt" | b"iTXt"
                if chunk.split(|&byte| byte == 0).next() == Some(b"interlace".as_slice()) =>
            {
                return true;
            }
            _ => {}
        }
        rest = body.get(size.saturating_add(4)..).unwrap_or_default();
    }
    false
}

/// 24 or 32 bits per pixel, BI_RGB or BI_BITFIELDS, with a pixel offset. The
/// 12-byte core header has 16-bit fields and no compression field.
fn bmp_truecolor(data: &[u8]) -> bool {
    let u16_at = |at| {
        data.get(at..at + 2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
    };
    let u32_at = |at| Some(u32::from(u16_at(at)?) | u32::from(u16_at(at + 2)?) << 16);
    let core = u32_at(14) == Some(12);
    let bits = u16_at(if core { 24 } else { 28 });
    let compression = if core { Some(0) } else { u32_at(30) };
    matches!(bits, Some(24 | 32)) && matches!(compression, Some(0 | 3)) && u32_at(10) != Some(0)
}

/// Graphic Control Extensions between the screen descriptor, with its color
/// table, and the first block that is not an extension.
fn gif_control_extensions(data: &[u8]) -> usize {
    let table = |flags: &u8| usize::from(flags >> 7) * (3 << ((flags & 7) + 1));
    let mut at = 13 + data.get(10).map_or(0, table);
    let mut controls = 0;
    while let Some([0x21, label]) = data.get(at..at + 2) {
        controls += usize::from(*label == 0xf9);
        at += 2;
        while let Some(&len) = data.get(at) {
            at += 1 + usize::from(len);
            if len == 0 {
                break;
            }
        }
    }
    controls
}

#[cfg(test)]
mod tests {
    use super::*;

    const JPEG: &[u8] = include_bytes!("../../../tests/fixtures/decode/pillow_noise_13x9.jpg");

    #[test]
    fn limits_are_checked_before_the_pixel_decode() {
        let exact = DecodeLimits {
            max_width: Some(13),
            max_height: Some(9),
            max_pixels: Some(9 * 13),
        };
        let image = decode_native(JPEG, &exact).unwrap();
        assert_eq!(
            (image.height, image.width, image.pixels.len()),
            (9, 13, 351)
        );
        assert!(!image.alpha && image.exact_resize);

        // The file cut after its scan header: a size, and no pixels to decode.
        let sos = JPEG.windows(2).position(|m| m == [0xff, 0xda]).unwrap();
        let scan_header = usize::from(u16::from_be_bytes([JPEG[sos + 2], JPEG[sos + 3]]));
        let header = &JPEG[..sos + 2 + scan_header];
        assert!(matches!(
            decode_native(header, &exact),
            Err(MmError::InvalidInput { .. })
        ));
        for limits in [
            DecodeLimits {
                max_width: Some(12),
                ..exact
            },
            DecodeLimits {
                max_height: Some(8),
                ..exact
            },
            DecodeLimits {
                max_pixels: Some(9 * 13 - 1),
                ..exact
            },
        ] {
            for data in [JPEG, header] {
                assert!(matches!(
                    decode_native(data, &limits),
                    Err(MmError::LimitExceeded { .. })
                ));
            }
        }
    }

    /// A 1x1 24-bit BMP, then the same file as a palette, RLE or 16-bit
    /// header, and with no pixel offset; then the 12-byte core header.
    #[test]
    fn bmp_admits_plain_truecolor_only() {
        let mut bmp = Vec::from(*b"BM");
        for field in [58u32, 0, 54, 40, 1, 1] {
            bmp.extend(field.to_le_bytes());
        }
        bmp.extend([1, 0, 24, 0]);
        bmp.extend([0; 24]);
        bmp.extend([30, 20, 10, 0]);
        let image = decode_native(&bmp, &DecodeLimits::default()).unwrap();
        assert_eq!((image.pixels, image.alpha), (vec![10, 20, 30], false));
        assert!(image.exact_resize);

        for (at, value) in [(28, 8), (28, 16), (30, 1), (10, 0)] {
            let mut refused = bmp.clone();
            refused[at] = value;
            assert!(
                matches!(
                    decode_native(&refused, &DecodeLimits::default()),
                    Err(MmError::Unsupported { .. })
                ),
                "byte {at} = {value}"
            );
        }

        let mut core = Vec::from(*b"BM");
        for field in [30u32, 0, 26, 12] {
            core.extend(field.to_le_bytes());
        }
        core.extend([1, 0, 1, 0, 1, 0, 24, 0, 30, 20, 10, 0]);
        let image = decode_native(&core, &DecodeLimits::default()).unwrap();
        assert_eq!((image.pixels, image.alpha), (vec![10, 20, 30], false));
        core[24] = 8;
        assert!(matches!(
            decode_native(&core, &DecodeLimits::default()),
            Err(MmError::Unsupported { .. })
        ));
    }

    /// The keyword decides, with or without its NUL, and only before IDAT.
    #[test]
    fn png_interlace_text_is_a_keyword_before_idat() {
        let png = |chunks: &[(&[u8; 4], &[u8])]| {
            let mut data = vec![0; 8];
            for (tag, body) in chunks {
                data.extend((body.len() as u32).to_be_bytes());
                data.extend(*tag);
                data.extend(*body);
                data.extend([0; 4]);
            }
            data
        };
        let header: (&[u8; 4], &[u8]) = (b"IHDR", &[0; 13]);
        for (chunk, expected) in [
            ((b"tEXt", &b"interlace\x001"[..]), true),
            ((b"tEXt", &b"interlace"[..]), true),
            ((b"zTXt", &b"interlace\0\0"[..]), true),
            ((b"iTXt", &b"interlace\0\0\0\0\0"[..]), true),
            ((b"tEXt", &b"Interlace\x001"[..]), false),
            ((b"tEXt", &b"interlaced\x001"[..]), false),
            ((b"tIME", &b"interlace\x001"[..]), false),
        ] {
            let before = png(&[header, chunk, (b"IDAT", &[])]);
            assert_eq!(png_interlace_text(&before), expected, "{chunk:?}");
            let after = png(&[header, (b"IDAT", &[]), chunk]);
            assert!(!png_interlace_text(&after), "{chunk:?} after IDAT");
        }
    }

    /// A format outside the five is refused by name, before any decoder runs.
    #[test]
    fn other_formats_are_unsupported() {
        let tiff = b"II*\0\x08\0\0\0\0\0\0\0\0\0\0\0";
        assert_eq!(image::guess_format(tiff).unwrap(), ImageFormat::Tiff);
        assert!(matches!(
            decode_native(tiff, &DecodeLimits::default()),
            Err(MmError::Unsupported { .. })
        ));
    }
}
